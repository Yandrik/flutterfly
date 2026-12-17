//! Optional GPU feeding subsystem. Canonical ecology stays untouched when off.
use super::*;
const SOURCE:&str=include_str!("feeding.wgsl");
pub(super) const PHASES:[&str;5]=["index_feeding","hunt_feeding","credit_hunts","graze_feeding","apply_feeding"];
pub(super) fn enabled(o:&Opt)->bool{o.food_particles!=0||o.predation!=0}
pub(super) fn state_words(o:&Opt)->usize{if enabled(o){(o.grid*o.grid+2*o.cap) as usize}else{0}}
pub(super) fn shader(o:&Opt)->String{
    // Reuse the exact generated layout, not a second hand-maintained Cell ABI.
    let base=o.shader_with_shards(u32::MAX);
    let prefix=base.split("@group(0) @binding(0)").next().unwrap();
    let lineage_capacity=if o.predation_lineage_diagnostics{o.lineage_founder_capacity().unwrap_or(1)}else{1};
    format!("{prefix}\nconst PREDATION_RATIO:u32={}u;\nconst PREDATION_EFFICIENCY:u32={}u;\nconst FOOD_SPAWN:u32={}u;\nconst FOOD_ENERGY:u32={}u;\nconst FOOD_DECAY:u32={}u;\nconst FOOD_EFFICIENCY:u32={}u;\nconst LINEAGE_DIAGNOSTICS:u32={}u;\nconst LINEAGE_FOUNDER_CAPACITY:u32={}u;\nconst LINEAGE_METRIC_STRIDE:u32=6u;\n{SOURCE}",o.predation_ratio_percent,o.predation_efficiency_percent,o.food_spawn_permille,o.food_energy,o.food_decay,o.food_efficiency_percent,o.predation_lineage_diagnostics as u32,lineage_capacity)
}
pub(super) struct Pipelines{layout:wgpu::BindGroupLayout,pipes:Vec<wgpu::ComputePipeline>}
impl Pipelines{
    pub(super) fn new(device:&wgpu::Device,o:&Opt)->Self{
        let entries:Vec<_>=(0..8).map(|binding|wgpu::BindGroupLayoutEntry{binding,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Buffer{ty:if binding==0{wgpu::BufferBindingType::Uniform}else{wgpu::BufferBindingType::Storage{read_only:binding==2}},has_dynamic_offset:false,min_binding_size:None},count:None}).collect();
        let layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("feeding"),entries:&entries});
        let pl=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:Some("feeding"),bind_group_layouts:&[&layout],push_constant_ranges:&[]});
        let module=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("feeding"),source:wgpu::ShaderSource::Wgsl(shader(o).into())});
        let pipes=PHASES.iter().map(|&entry|device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some(entry),layout:Some(&pl),module:&module,entry_point: Some(entry), compilation_options: Default::default(), cache: None, })).collect();
        Self{layout,pipes}
    }
}
pub(super) struct Feeding{pub(super) state:wgpu::Buffer,pub(super) lineage_metrics:Option<wgpu::Buffer>,heads:wgpu::Buffer,meals:wgpu::Buffer,bind:wgpu::BindGroup}
impl Feeding{
    pub(super) fn new(gpu:&Gpu,o:&Opt,cfg:&wgpu::Buffer,cells:&wgpu::Buffer,mid:&wgpu::Buffer,acc:&wgpu::Buffer)->Option<Self>{
        let pipes=gpu.feeding.as_ref()?;
        let heads=gpu.zero_storage("feeding spatial heads",u64::from(o.grid*o.grid)*4);
        let meals=gpu.zero_storage("feeding scratch",u64::from(o.cap)*20);
        let state=gpu.zero_storage("feeding committed state",state_words(o) as u64*4);
        let metric_words=if o.predation_lineage_diagnostics{o.lineage_founder_capacity().unwrap_or(1) as u64*6}else{1};
        let lineage_metrics=gpu.zero_storage("transient predation lineage metrics",metric_words*4);
        let entries:Vec<_>=[cfg,cells,mid,acc,&heads,&meals,&state,&lineage_metrics].iter().enumerate().map(|(i,b)|wgpu::BindGroupEntry{binding:i as u32,resource:b.as_entire_binding()}).collect();
        let bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("feeding"),layout:&pipes.layout,entries:&entries});
        Some(Self{state,lineage_metrics:o.predation_lineage_diagnostics.then_some(lineage_metrics),heads,meals,bind})
    }
    pub(super) fn bytes(&self)->u64{self.state.size()+self.heads.size()+self.meals.size()+self.lineage_metrics.as_ref().map_or(0,wgpu::Buffer::size)}
    pub(super) fn encode(&self,gpu:&Gpu,o:&Opt,enc:&mut wgpu::CommandEncoder,query_set:Option<&wgpu::QuerySet>,cursor:&mut u32,ranges:&mut Vec<ProfileRange>){
        enc.clear_buffer(&self.heads,0,None);
        for (i,pipeline) in gpu.feeding.as_ref().unwrap().pipes.iter().enumerate(){
            if (i==1||i==2)&&o.predation==0 || i==3&&o.food_particles==0 {continue;}
            let timestamp_writes=query_set.map(|query_set|{let start=*cursor;*cursor+=2;ranges.push(ProfileRange{phase:PHASES[i],start,end:start+1});wgpu::ComputePassTimestampWrites{query_set,beginning_of_pass_write_index:Some(start),end_of_pass_write_index:Some(start+1)}});
            let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some(PHASES[i]),timestamp_writes});
            pass.set_pipeline(pipeline);pass.set_bind_group(0,&self.bind,&[]);
            pass.dispatch_workgroups(if i==3{(o.grid*o.grid).div_ceil(64)}else{o.cap.div_ceil(64)},1,1);
        }
    }
}
#[cfg(test)]
#[test]
fn feeding_shader_validates(){
    for (h,dev,full,lineage) in [(8,0,false,false),(16,1,false,false),(32,1,false,false),(64,0,true,false),(16,1,true,false),(16,1,false,true)]{
        let o=Opt{hidden_size:h,developmental_controller:dev,full_cell_layout:full,food_particles:1,predation:1,predation_lineage_diagnostics:lineage,..Opt::default()};
        let m=naga::front::wgsl::parse_str(&shader(&o)).expect("feeding WGSL parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("feeding WGSL validation");
    }
}
#[cfg(test)]
#[test]
#[ignore="requires native GPU"]
fn native_feeding_conflicts_and_seam(){
    let adapters=wgpu::Instance::default().enumerate_adapters(wgpu::Backends::all());
    let index=env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    let o=Opt{grid:8,cap:4,initial:3,hidden_size:16,developmental_controller:1,food_particles:1,predation:1,food_spawn_permille:0,food_efficiency_percent:100,..Opt::default()};
    let (mut c,w,f)=initial_state(&o);
    for (i,(x,e,founder)) in [(0.1,1000,1),(7.9,400,2),(0.2,800,1)].into_iter().enumerate(){c[i].x=x;c[i].y=0.5;c[i].energy=e;c[i].founder=founder;c[i].a[2]=1.0;}
    let world=World::new(Arc::new(Gpu::new(&adapters[index],&o)),&o,"feeding",&c,&w,&f);
    let feed=world.feeding.as_ref().unwrap();
    world.gpu.queue.write_buffer(&feed.state,0,&64u32.to_le_bytes());
    let mut enc=world.gpu.device.create_command_encoder(&Default::default());
    feed.encode(&world.gpu,&o,&mut enc,None,&mut 0,&mut Vec::new());world.gpu.queue.submit(Some(enc.finish()));
    let bytes=world.read_cells_canonical(&o);let result:Vec<Cell>=bytes.chunks_exact(CELL_CANONICAL_BYTES).map(bytemuck::pod_read_unaligned).collect();
    assert_eq!(result[0].energy,1344);assert_eq!(result[1].alive,0);assert_eq!(result[1].deaths,c[1].deaths+1);assert_eq!(result[2].energy,800);
    let state=world.gpu.read(&feed.state,feed.state.size());assert_eq!(u32::from_le_bytes(state[0..4].try_into().unwrap()),0);assert_eq!(u32::from_le_bytes(state[256..260].try_into().unwrap()),1);assert_eq!(u32::from_le_bytes(state[260..264].try_into().unwrap()),1);
}

#[cfg(test)]
#[test]
#[ignore="requires native GPU"]
fn native_feeding_capacity_and_zero_yield(){
    let adapters=wgpu::Instance::default().enumerate_adapters(wgpu::Backends::all());
    let index=env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    let o=Opt{grid:8,cap:8,initial:5,hidden_size:16,developmental_controller:1,developmental_lifecycle:1,food_particles:1,predation:1,food_spawn_permille:0,food_efficiency_percent:80,predation_efficiency_percent:70,food_decay:2,..Opt::default()};
    let (mut c,w,f)=initial_state(&o);
    for (i,(x,e,founder)) in [(0.1,5120,1),(0.3,1000,1),(7.9,400,2),(0.4,1,2),(4.5,5120,3)].into_iter().enumerate(){c[i].x=x;c[i].y=0.5;c[i].energy=e;c[i].founder=founder;c[i].a[2]=1.0;}
    let world=World::new(Arc::new(Gpu::new(&adapters[index],&o)),&o,"feeding capacity",&c,&w,&f);
    let feed=world.feeding.as_ref().unwrap();
    let mut pellets=[0u32;64];pellets[0]=64;pellets[4]=64;pellets[7]=1;
    world.gpu.queue.write_buffer(&feed.state,0,bytemuck::cast_slice(&pellets));
    let mut enc=world.gpu.device.create_command_encoder(&Default::default());
    feed.encode(&world.gpu,&o,&mut enc,None,&mut 0,&mut Vec::new());world.gpu.queue.submit(Some(enc.finish()));
    let bytes=world.read_cells_canonical(&o);let result:Vec<Cell>=bytes.chunks_exact(CELL_CANONICAL_BYTES).map(bytemuck::pod_read_unaligned).collect();
    assert_eq!(result[0].energy,5120);assert_eq!(result[1].energy,1331);assert_eq!(result[2].alive,0);assert_eq!(result[3].energy,1);assert_eq!(result[4].energy,5120);
    let raw=world.gpu.read(&feed.state,feed.state.size());let word=|i:usize|u32::from_le_bytes(raw[i*4..(i+1)*4].try_into().unwrap());
    assert_eq!(word(0),0);assert_eq!(word(4),62);assert_eq!(word(7),0);
    assert_eq!(word(64),0);assert_eq!(word(65),0);assert_eq!(word(66),1);assert_eq!(word(67),1);
}
