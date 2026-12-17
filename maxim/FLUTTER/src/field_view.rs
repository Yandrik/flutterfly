//! Bounded, demand-driven FLF1 display stream. Never writes canonical state.
use super::*;
const SHADER:&str=include_str!("field_view.wgsl");
fn shader(feed:bool)->String {
    if !feed{return SHADER.into();}
    SHADER.replace("// FOOD_BIND","@group(0) @binding(3) var<storage,read> feed:array<u32>;")
        .replace("return 0.0;", "let lo=id*cfg.grid/cfg.width;let hi=(id+vec2<u32>(1u))*cfg.grid/cfg.width;var sum=0u;for(var y=lo.y;y<hi.y;y++){for(var x=lo.x;x<hi.x;x++){sum+=feed[y*cfg.grid+x];}}return f32(sum)/f32((hi.x-lo.x)*(hi.y-lo.y));")
}
const MAX_WIDTH:u32=128;
const MAX_RATE_BYTES:u64=12_000_000;
pub(super) fn request_mask(out:&std::path::Path,name:&str,default:u32,allowed:u32)->u32 {
    fs::read_to_string(out.join(name)).ok().and_then(|s|s.trim().parse::<u32>().ok()).filter(|v|v&!allowed==0).unwrap_or(default)
}
pub(super) fn simulation_mask(o:&Opt)->u32 {
    let mut mask=request_mask(&o.out,"fields.control",ALL_RUNTIME_FIELDS,ALL_RUNTIME_FIELDS);
    // The polar vector is one physical field, not two independent scalar signals.
    if o.polar_signals==1 && mask&0x6000!=0x6000 {mask&=!0x6000;}
    mask
}
struct Projection { settings:wgpu::Buffer, output:wgpu::Buffer, pipeline:wgpu::ComputePipeline, bind:wgpu::BindGroup }
impl Projection {
    fn new(w:&World,n:u32)->Self {
        let gpu=&w.gpu;
        let settings=gpu.device.create_buffer(&wgpu::BufferDescriptor{label:Some("field view settings"),size:32,usage:wgpu::BufferUsages::UNIFORM|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let output=gpu.zero_storage("field view planes",u64::from(n)*u64::from(n)*17*4);
        let module=gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("field view projection"),source:wgpu::ShaderSource::Wgsl(shader(w.feeding.is_some()).into())});
        let pipeline=gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("field view projection"),layout:None,module:&module,entry_point: Some("project"), compilation_options: Default::default(), cache: None, });
        let mut entries=vec![
            wgpu::BindGroupEntry{binding:0,resource:settings.as_entire_binding()},wgpu::BindGroupEntry{binding:1,resource:w.field.as_entire_binding()},wgpu::BindGroupEntry{binding:2,resource:output.as_entire_binding()},
        ];
        if let Some(feed)=&w.feeding {entries.push(wgpu::BindGroupEntry{binding:3,resource:feed.state.as_entire_binding()});}
        let bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("field view bind"),layout:&pipeline.get_bind_group_layout(0),entries:&entries});
        Self{settings,output,pipeline,bind}
    }
    fn schedule<'a>(&self,w:&'a World,o:&Opt,n:u32,mask:u32)->PendingReadback<'a>{
        let gpu=&w.gpu;let count=mask.count_ones();
        gpu.queue.write_buffer(&self.settings,0,bytemuck::cast_slice(&[o.grid,n,mask,o.native_fields,o.polar_signals,o.cic,0,0]));
        let mut enc=gpu.device.create_command_encoder(&Default::default());
        {let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("field view"),timestamp_writes:None});pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,&self.bind,&[]);pass.dispatch_workgroups((n*n).div_ceil(64),count,1);}
        gpu.queue.submit(Some(enc.finish()));
        gpu.schedule_read_packed_group(&[(&self.output,0,u64::from(n)*u64::from(n)*u64::from(count)*4)],&[],ReadbackClass::Field)
    }
}
struct Pending<'a>{tick:u32,grid:u32,n:u32,mask:u32,reads:Vec<PendingReadback<'a>>}
impl Pending<'_>{
    fn ready(&mut self)->bool{self.reads.iter_mut().all(|p|p.ready())}
    fn publish(self,stream:&mut Option<TcpStream>,send:bool)->u64{
        let size=self.n as usize*self.n as usize*self.mask.count_ones() as usize*4*self.reads.len();
        let mut packet=Vec::with_capacity(if send{24+size}else{0});
        if send {packet.extend_from_slice(b"FLF1");for v in [self.tick,self.grid,self.n,self.reads.len() as u32,self.mask]{packet.extend_from_slice(&v.to_le_bytes());}}
        for p in self.reads{p.finish_with(|bytes|{if send{packet.extend_from_slice(bytes);}});}
        if send {super::publish(stream,4,&packet).expect("publish fields");packet.len() as u64+5}else{0}
    }
}
#[derive(Default)]
pub(super) struct Stream<'a>{projections:Vec<Projection>,pending:Option<Pending<'a>>,last:Option<(Instant,u32,u32)>,requested:u32}
impl<'a> Stream<'a>{
    pub(super) fn service(&mut self,worlds:&'a [World],o:&Opt,stream:&mut Option<TcpStream>,tick:u32,mask:u32,terminal:bool)->u64 {
        let mut bytes=0;if self.requested!=mask {self.last=None;}self.requested=mask;
        if self.pending.as_mut().is_some_and(|p|terminal||p.ready()){
            let p=self.pending.take().unwrap();let send=mask!=0 && p.mask==mask;bytes+=p.publish(stream,send);
        }
        if mask==0||self.pending.is_some(){return bytes;}
        // While paused, sample only if the selected planes changed. No redundant work.
        let n=o.grid.min(MAX_WIDTH);
        let payload=24+u64::from(n)*u64::from(n)*4*u64::from(mask.count_ones())*worlds.len() as u64;
        let interval=Duration::from_millis(50.max((payload*1000).div_ceil(MAX_RATE_BYTES)));
        if self.last.is_some_and(|(t,m,k)|m==mask&&(k==tick||(!terminal&&t.elapsed()<interval))){return bytes;}
        if self.projections.is_empty(){self.projections=worlds.iter().map(|w|Projection::new(w,n)).collect();}
        let reads=self.projections.iter().zip(worlds).map(|(p,w)|p.schedule(w,o,n,mask)).collect();
        self.pending=Some(Pending{tick,grid:o.grid,n,mask,reads});self.last=Some((Instant::now(),mask,tick));
        if terminal{bytes+=self.finish(stream);}
        bytes
    }
    /// Synchronous, ordered video projection. Allocate only when a video requests fields.
    pub(super) fn video_packet(&mut self,worlds:&'a [World],o:&Opt,tick:u32,mask:u32)->Vec<u8>{
        if mask==0{return Vec::new();}
        let n=o.grid.min(MAX_WIDTH);
        if self.projections.is_empty(){self.projections=worlds.iter().map(|w|Projection::new(w,n)).collect();}
        let reads:Vec<_>=self.projections.iter().zip(worlds).map(|(p,w)|p.schedule(w,o,n,mask)).collect();
        let mut packet=Vec::with_capacity(24+n as usize*n as usize*4*mask.count_ones() as usize*worlds.len());
        packet.extend_from_slice(b"FLF1");for v in [tick,o.grid,n,worlds.len() as u32,mask]{packet.extend_from_slice(&v.to_le_bytes());}
        for p in reads{p.finish_with(|bytes|packet.extend_from_slice(bytes));}
        packet
    }
    pub(super) fn finish(&mut self,stream:&mut Option<TcpStream>)->u64{if let Some(p)=self.pending.take(){let send=self.requested!=0&&p.mask==self.requested;p.publish(stream,send)}else{0}}
    pub(super) fn bytes(&self)->u64{self.projections.iter().map(|p|p.output.size()+32).sum()}
}
#[cfg(test)]
#[test]
fn field_view_shader_validates(){for feed in [false,true]{let source=shader(feed);if feed{assert!(source.contains("feed[y*cfg.grid+x]"),"food projection must consume the feed buffer");}let m=naga::front::wgsl::parse_str(&source).expect("field projection WGSL");naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("field projection validation");}}

#[cfg(test)]
#[test]
fn runtime_field_shader_validates(){
    let o=Opt{stream_port:1,experiment_mode:1,hidden_size:16,developmental_controller:1,developmental_lifecycle:1,native_fields:1,sensor_frame:3,cic:1,polar_signals:1,medium_flow:2,corpse_field:1,donation:0,quorum_metabolism:1,..Opt::default()};
    assert!(o.live_field_control());
    for shader in [o.shader(),o.shader_with_shards(1024)] {let m=naga::front::wgsl::parse_str(&shader).expect("runtime field WGSL");naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("runtime field validation");}
}
#[cfg(test)]
#[test]
#[ignore="requires native GPU"]
fn native_field_controls_and_projection(){
    let instance=wgpu::Instance::default();let adapters=instance.enumerate_adapters(wgpu::Backends::all());
    let index=std::env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    let base=Opt{grid:24,initial:64,cap:128,hidden_size:16,developmental_controller:1,developmental_lifecycle:1,native_fields:1,sensor_frame:3,cic:1,polar_signals:1,medium_flow:2,corpse_field:1,donation:0,quorum_metabolism:1,cubic_sampling:1,neural_tanh:1,independent_steering:1,experiment_mode:1,..Opt::default()};
    let mut live=Opt{stream_port:1,..base.clone()};assert!(live.live_field_control());
    let (cells,weights,mut fields)=initial_state(&base);let fine=(base.grid*base.grid) as usize;
    for f in &mut fields[..fine]{f.v[0]=800;f.v[2]=512;f.v[15]=128;}
    for f in &mut fields[fine..fine+fine/4]{f.v[6]=2048;}
    // Baseline and runtime have different specialized pipelines. Do not request
    // two devices from one adapter object; retain both independent instances.
    let live_instance=wgpu::Instance::default();
    let live_adapters=live_instance.enumerate_adapters(wgpu::Backends::all());
    let base_adapter=adapters.get(index).expect("FLUTTER_TEST_ADAPTER out of range");
    let live_adapter=live_adapters.get(index).expect("FLUTTER_TEST_ADAPTER out of range");
    assert_eq!(format!("{:?}",base_adapter.get_info()),format!("{:?}",live_adapter.get_info()),"adapter changed between test instances");
    eprintln!("field controls: {:?}",base_adapter.get_info());
    let base_gpu=Arc::new(Gpu::new(base_adapter,&base));
    let live_gpu=Arc::new(Gpu::new(live_adapter,&live));
    let worlds=[World::new(base_gpu.clone(),&base,"baseline",&cells,&weights,&fields),World::new(live_gpu.clone(),&live,"runtime",&cells,&weights,&fields)];
    let project=Projection::new(&worlds[1],24);let values=project.schedule(&worlds[1],&live,24,1|4|64|32768).finish().bytes;
    for (plane,expected) in [800.0f32,512.0,512.0,128.0].iter().enumerate(){assert!(values[plane*fine*4..(plane+1)*fine*4].chunks_exact(4).all(|x|f32::from_le_bytes(x.try_into().unwrap())==*expected));}
    for tick in 0..8{submit_steps(&worlds,&[0],&base,tick,tick+1);submit_steps(&worlds,&[1],&live,tick,tick+1);}
    assert_eq!(worlds[0].read_cells_canonical(&base),worlds[1].read_cells_canonical(&live));
    assert_eq!(worlds[0].gpu.read(&worlds[0].field,base.field_slots()*64),worlds[1].gpu.read(&worlds[1].field,live.field_slots()*64));
    live.field_mask=0;submit_steps(&worlds,&[1],&live,8,9);
    let raw=worlds[1].gpu.read(&worlds[1].field,live.field_slots()*64);
    let values=|i:usize,c:usize|i32::from_le_bytes(raw[i*64+c*4..i*64+c*4+4].try_into().unwrap());
    for i in 0..fine{for c in [0,2,3,4,5,13,14,15]{assert_eq!(values(i,c),0,"fine {i} lane {c}");}}
    for i in fine..fine+fine/4{for c in [2,3,6,7,8,9,10]{assert_eq!(values(i,c),0,"medium {i} lane {c}");}}
    for i in fine+fine/4..live.field_slots() as usize{for c in [11,12]{assert_eq!(values(i,c),0,"long {i} lane {c}");}}
}

#[cfg(test)]
#[test]
#[ignore="requires native GPU"]
fn native_food_projection_matches_state(){
    let index=std::env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    for food in [0u32,1u32]{
        let o=Opt{grid:24,cap:129,initial:65,hidden_size:16,developmental_controller:1,food_particles:food,..Opt::default()};
        let (cells,weights,mut fields)=initial_state(&o);
        let fine=(o.grid*o.grid) as usize;
        for f in &mut fields[..fine]{f.v[0]=800;}
        let instance=wgpu::Instance::default();
        let adapters=instance.enumerate_adapters(wgpu::Backends::all());
        let adapter=adapters.get(index).expect("FLUTTER_TEST_ADAPTER out of range");
        eprintln!("food projection food={food}: {:?}",adapter.get_info());
        let gpu=Arc::new(Gpu::new(adapter,&o));
        let w=World::new(gpu.clone(),&o,"food projection",&cells,&weights,&fields);
        let mut pellets=vec![0u32;fine];
        if let Some(feed)=&w.feeding{
            for (i,p) in pellets.iter_mut().enumerate(){*p=(i as u32*37)%513;}
            w.gpu.queue.write_buffer(&feed.state,0,bytemuck::cast_slice(&pellets));
        }
        let before=w.read_cells_canonical(&o);
        for n in [24u32,16u32,8u32]{
            let p=Projection::new(&w,n);
            let raw=p.schedule(&w,&o,n,1|(1<<16)).finish().bytes;
            let values:Vec<_>=raw.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap())).collect();
            let count=(n*n) as usize;
            assert_eq!(values.len(),2*count);
            assert!(values[..count].iter().all(|&x|x==800.0));
            for y in 0..n{for x in 0..n{
                let (x0,x1,y0,y1)=(x*o.grid/n,(x+1)*o.grid/n,y*o.grid/n,(y+1)*o.grid/n);
                let mut sum=0u32;
                for yy in y0..y1{for xx in x0..x1{sum+=pellets[(yy*o.grid+xx) as usize];}}
                assert_eq!(values[count+(y*n+x) as usize],sum as f32/((x1-x0)*(y1-y0)) as f32);
            }}
        }
        assert_eq!(before,w.read_cells_canonical(&o));
        gpu.device.poll(wgpu::Maintain::Wait);
        eprintln!("food projection case passed: food={food}");
    }
}
