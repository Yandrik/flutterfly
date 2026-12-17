//! Interactive telemetry only: exact integer sums, no canonical state mutation or files.
use super::*;
const SHADER:&str=include_str!("telemetry.wgsl");
const N:usize=13;
fn shader(feed:bool)->String{
    if !feed{return SHADER.into();}
    SHADER.replace("// FEED_BIND","@group(0) @binding(4) var<storage,read> feed:array<u32>;")
        .replace("METRICS:u32=10u","METRICS:u32=13u")
        .replace("vec2<u32>,640>","vec2<u32>,832>")
        .replace("array<u32,10>","array<u32,13>")
        .replace("// FEED_TOTALS","if i<cfg.fine {v[10]=feed[i];} if i<cfg.cap {v[11]=feed[cfg.fine+2u*i];v[12]=feed[cfg.fine+2u*i+1u];}")
}
#[derive(Serialize,Debug,PartialEq)]
pub(super) struct Totals {
    pub(super) population:u64,births:u64,deaths:u64,immigrants:u64,total_energy:u64,
    field_energy:u64,reserve_energy:u64,corpse_units:u64,mean_generation:f64,mean_age:f64,food_energy:u64,kills:u64,grazes:u64,
}
impl Totals {
    fn from_sums(s:[u64;N])->Self{Self{population:s[0],births:s[1],deaths:s[2],immigrants:s[3],total_energy:s[4],field_energy:s[5],reserve_energy:s[6],corpse_units:s[7],mean_generation:s[8] as f64/s[0].max(1) as f64,mean_age:s[9] as f64/s[0].max(1) as f64,food_energy:s[10],kills:s[11],grazes:s[12]}}
    pub(super) fn from_snapshot(s:&Snapshot)->Self{Self{population:s.population as u64,births:s.births,deaths:s.deaths,immigrants:s.immigrants,total_energy:s.total_energy,field_energy:s.field_energy,reserve_energy:s.reserve_energy,corpse_units:s.corpse_units,mean_generation:s.mean_generation,mean_age:s.mean_age,food_energy:s.food_energy,kills:s.kills,grazes:s.grazes}}
}
pub(super) struct Reduction {pipeline:wgpu::ComputePipeline,bind:wgpu::BindGroup,partial:wgpu::Buffer,groups:u32,metrics:usize}
impl Reduction {
    pub(super) fn new(w:&World,o:&Opt)->Self {
        let gpu=&w.gpu;
        let groups=o.cap.max(o.grid*o.grid).div_ceil(64);
        let metrics=if w.feeding.is_some(){N}else{10};
        let cfg=gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:Some("telemetry settings"),contents:bytemuck::cast_slice(&[o.cap,o.grid*o.grid,(o.cell_stride()/4) as u32,o.banked() as u32,o.corpse_field,0,0,0]),usage:wgpu::BufferUsages::UNIFORM});
        let partial=gpu.zero_storage("telemetry partial sums",u64::from(groups)*metrics as u64*8);
        let module=gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("telemetry reduction"),source:wgpu::ShaderSource::Wgsl(shader(w.feeding.is_some()).into())});
        let pipeline=gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("telemetry reduction"),layout:None,module:&module,entry_point: Some("reduce"), compilation_options: Default::default(), cache: None, });
        let mut entries=vec![
            wgpu::BindGroupEntry{binding:0,resource:cfg.as_entire_binding()},wgpu::BindGroupEntry{binding:1,resource:w.cells.as_entire_binding()},wgpu::BindGroupEntry{binding:2,resource:w.field.as_entire_binding()},wgpu::BindGroupEntry{binding:3,resource:partial.as_entire_binding()},
        ];
        if let Some(feed)=&w.feeding {entries.push(wgpu::BindGroupEntry{binding:4,resource:feed.state.as_entire_binding()});}
        let bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("telemetry bind"),layout:&pipeline.get_bind_group_layout(0),entries:&entries});
        Self{pipeline,bind,partial,groups,metrics}
    }
    pub(super) fn bytes(&self)->u64{self.partial.size()+32}
    pub(super) fn sample(&self,w:&World)->Totals{
        let gpu=&w.gpu;
        let mut enc=gpu.device.create_command_encoder(&Default::default());
        {let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("telemetry"),timestamp_writes:None});pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,&self.bind,&[]);pass.dispatch_workgroups(self.groups,1,1);}
        gpu.queue.submit(Some(enc.finish()));
        let data=gpu.read(&self.partial,self.partial.size());
        let mut sums=[0u64;N];
        for group in data.chunks_exact(self.metrics*8){for (k,bytes) in group.chunks_exact(8).enumerate(){sums[k]+=u64::from_le_bytes(bytes.try_into().unwrap());}}
        Totals::from_sums(sums)
    }
}
#[cfg(test)]
#[test]
fn telemetry_shader_validates(){for feed in [false,true]{let m=naga::front::wgsl::parse_str(&shader(feed)).expect("telemetry WGSL parse");naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("telemetry WGSL validation");}}
#[cfg(test)]
#[test]
#[ignore="requires native GPU"]
fn native_telemetry_matches_snapshot(){
    let index=std::env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    for (h,dev,bank,corpse,food,predation) in [(8,0,0,0,0,0),(16,1,0,0,0,0),(16,1,1,1,0,0),(32,1,0,0,0,0),(16,1,0,1,1,1),(16,1,4,0,1,0),(8,0,0,0,0,1)]{
        let o=Opt{grid:24,initial:70,cap:129,hidden_size:h,developmental_controller:dev,genome_groups:bank,controller_mode:if bank>0{1}else{0},corpse_field:corpse,native_fields:dev,donation:0,food_particles:food,predation,..Opt::default()};
        let (mut cells,weights,mut fields)=initial_state(&o);
        cells[0].births=u32::MAX;cells[1].births=100;cells[100].deaths=7;
        if bank==0{cells[128].immigrants=23;}
        fields[0].v[0]=i32::MAX;fields[1].v[0]=i32::MAX;fields[2].v[0]=i32::MAX;fields[3].v[15]=1234;
        // Fresh instance/adapter per device request; keep the GPU alive until all
        // World and Reduction buffers have been dropped (reverse local drop order).
        let instance=wgpu::Instance::default();
        let adapters=instance.enumerate_adapters(wgpu::Backends::all());
        let adapter=adapters.get(index).expect("FLUTTER_TEST_ADAPTER out of range");
        eprintln!("telemetry H{h} dev={dev} bank={bank} corpse={corpse} food={food} predation={predation}: {:?}",adapter.get_info());
        let gpu=Arc::new(Gpu::new(adapter,&o));
        let w=World::new(gpu.clone(),&o,"telemetry",&cells,&weights,&fields);
        if let Some(feed)=&w.feeding {
            let mut state=vec![0u32;feeding::state_words(&o)];let fine=(o.grid*o.grid) as usize;
            if food!=0 {state[0]=256;state[fine-1]=4096;}
            // Counters belong to slots even when those slots are vacant.
            if predation!=0 {state[fine]=u32::MAX;state[fine+2]=73;}
            if food!=0 {state[fine+1]=u32::MAX;state[fine+2*128+1]=19;}
            w.gpu.queue.write_buffer(&feed.state,0,bytemuck::cast_slice(&state));
        }
        let r=Reduction::new(&w,&o);let before=w.read_cells_canonical(&o);
        let (s,_)=w.finish_snapshot(&o,false,w.begin_snapshot(&o,false));
        let totals=r.sample(&w);assert_eq!(totals,Totals::from_snapshot(&s));
        assert_eq!(totals.food_energy,if food!=0{4352}else{0});
        assert_eq!(totals.kills,if predation!=0{u32::MAX as u64+73}else{0});
        assert_eq!(totals.grazes,if food!=0{u32::MAX as u64+19}else{0});
        assert_eq!(before,w.read_cells_canonical(&o));
        gpu.device.poll(wgpu::Maintain::Wait);
        eprintln!("telemetry case passed: H{h} dev={dev} bank={bank} corpse={corpse} food={food} predation={predation}");
    }
}
