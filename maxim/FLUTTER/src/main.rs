//! Native wgpu compute host. Local manager owns lifecycle; snapshots are immutable commits.
use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::{collections::HashMap, env, fs, path::PathBuf, sync::{Arc, Mutex, mpsc}, time::Instant};
use wgpu::util::DeviceExt;
use std::{io::Write, net::TcpStream, time::Duration};

const H: usize = 64;
const O: usize = 18;
const I: usize = 51;
const P: usize = H * (I + H + 1) + O * (H + 1);
const F: usize = 16;
const WORKGROUP: u32 = 64;
const PHASES: [&str; 12] = ["clear", "diffuse", "blur_horizontal", "blur_vertical", "propose", "settle", "claim_birth", "spawn", "immigrate", "deposit", "finalize", "project_coarse"];
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params { grid: u32, cap: u32, tick: u32, seed: u32, supply: u32, basal: u32, move_cost: u32, crowd: u32, max_age: u32, mutation_rate: f32, mutation_step: f32, signal_decay: u32, resource_mode: u32, donation: u32, uptake: u32, signal_diff: u32, pressure: u32, affinity: u32, chemotaxis: u32, reach: u32, source_period: u32, source_radius: u32, reserve_diff: u32, reserve_decay: u32, morphogen_scale: u32, sensor_frame: u32, brain_period: u32, memory_percent: u32, birth_density: u32, controller_mode: u32, pulse_period: u32, signal_cost: u32, cic: u32, ambient: u32, immigration_period: u32, smooth_transport: u32, directional_signals: u32, niche_strength: u32, chemistry_strength: u32, age_cost: u32, division_cost: u32, trait_mutation: f32, polar_signals: u32, alignment_strength: u32, polar_turn: u32, polar_decay: u32, native_fields: u32, resource_decay: u32, source_count: u32 }
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Cell {
    x: f32, y: f32, vx: f32, vy: f32,
    energy: u32, alive: u32, founder: u32, born: u32,
    generation: u32, age: u32, demand: u32, immigrants: u32,
    h: [f32; H], a: [f32; O], births: u32, deaths: u32,
    polarity_x:f32, polarity_y:f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Texel { v: [i32; F] }
const _: () = assert!(std::mem::size_of::<Cell>() == 392);
const _: () = assert!(P == 8594);
fn hash32(mut x: u32) -> u32 { x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d); x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b); x ^ (x >> 16) }
struct Rng(u32);
impl Rng {
    fn unit(&mut self) -> f32 { self.0 = self.0.wrapping_add(0x9e3779b9); ((hash32(self.0) >> 8) as f32) / 16777216.0 }
    fn signed(&mut self, s: f32) -> f32 { (2.0 * self.unit() - 1.0) * s }
}
#[derive(Clone, Debug)]
struct Opt { ungrouped_live: bool, legacy_submit: bool, final_only_files: bool, hash_genomes: bool, stream_port: u16, record_snapshots: bool, analysis_min_ms: u32, grid: u32, initial: u32, cap: u32, seed: u32, ticks: u32, every: u32, adapters: Vec<usize>, out: PathBuf, delta: f32, perturb: String, slot: usize, intervention_tick: u32, weight_index: usize, target_mode: u32, verify_weights: bool, legacy_live: bool, supply: u32, basal: u32, move_cost: u32, crowd: u32, max_age: u32, mutation_rate: f32, mutation_step: f32, signal_decay: u32, resource_mode: u32, donation: u32, uptake: u32, signal_diff: u32, pressure: u32, affinity: u32, chemotaxis: u32, reach: u32, source_period: u32, source_radius: u32, reserve_diff: u32, reserve_decay: u32, morphogen_scale: u32, sensor_frame: u32, brain_period: u32, memory_percent: u32, birth_density: u32, controller_mode: u32, pulse_period: u32, signal_cost: u32, cic: u32, ambient: u32, immigration_period: u32, smooth_transport: u32, directional_signals: u32, niche_strength: u32, chemistry_strength: u32, age_cost: u32, division_cost: u32, trait_mutation: f32, polar_signals: u32, alignment_strength: u32, polar_turn: u32, polar_decay: u32, native_fields: u32, mutation_budget: f32, hidden_size: usize, resource_decay: u32, founder_mode: u32, source_count: u32 }
impl Default for Opt {
    fn default() -> Self { Self { ungrouped_live:false, legacy_submit:false, final_only_files:false, hash_genomes:false, stream_port:0, record_snapshots:false, analysis_min_ms:0, grid: 64, initial: 256, cap: 3072, seed: 42, ticks: 2000, every: 20, adapters: vec![0,0,0], out: "out".into(), delta: 0.001, perturb: "position".into(), slot: 0, intervention_tick: 0, weight_index: 0, target_mode: 0, verify_weights: false, legacy_live: false, supply: 75, basal: 10, move_cost: 6, crowd: 2, max_age: 0, mutation_rate: 0.005, mutation_step: 0.12, signal_decay: 16, resource_mode: 2, donation: 1, uptake: 64, signal_diff: 8, pressure: 0, affinity: 0, chemotaxis: 0, reach: 3, source_period: 3000, source_radius: 7, reserve_diff: 32, reserve_decay: 128, morphogen_scale: 0, sensor_frame: 0, brain_period: 1, memory_percent: 100, birth_density: 0, controller_mode: 0, pulse_period: 0, signal_cost: 0, cic: 0, ambient: 0, immigration_period: 0, smooth_transport: 0, directional_signals: 0, niche_strength: 0, chemistry_strength: 0, age_cost: 0, division_cost: 0, trait_mutation: 0.06, polar_signals: 0, alignment_strength: 0, polar_turn: 15, polar_decay: 32, native_fields: 0, mutation_budget: -1.0, hidden_size: 64, resource_decay: 0, founder_mode: 0, source_count: 3 } }
}
impl Opt { fn params(&self,tick:u32)->Params { Params{grid:self.grid,cap:self.cap,tick,seed:self.seed,supply:self.supply,basal:self.basal,move_cost:self.move_cost,crowd:self.crowd,max_age:self.max_age,mutation_rate:if self.mutation_budget>=0.0 {self.mutation_budget/self.parameters() as f32} else {self.mutation_rate},mutation_step:self.mutation_step,signal_decay:self.signal_decay,resource_mode:self.resource_mode,donation:self.donation,uptake:self.uptake,signal_diff:self.signal_diff,pressure:self.pressure,affinity:self.affinity,chemotaxis:self.chemotaxis,reach:self.reach,source_period:self.source_period,source_radius:self.source_radius,reserve_diff:self.reserve_diff,reserve_decay:self.reserve_decay,morphogen_scale:self.morphogen_scale,sensor_frame:self.sensor_frame,brain_period:self.brain_period,memory_percent:self.memory_percent,birth_density:self.birth_density,controller_mode:self.controller_mode,pulse_period:self.pulse_period,signal_cost:self.signal_cost,cic:self.cic,ambient:self.ambient,immigration_period:self.immigration_period,smooth_transport:self.smooth_transport,directional_signals:self.directional_signals,niche_strength:self.niche_strength,chemistry_strength:self.chemistry_strength,age_cost:self.age_cost,division_cost:self.division_cost,trait_mutation:self.trait_mutation,polar_signals:self.polar_signals,alignment_strength:self.alignment_strength,polar_turn:self.polar_turn,polar_decay:self.polar_decay,native_fields:self.native_fields,resource_decay:self.resource_decay,source_count:self.source_count} }
 fn field_slots(&self)->u64 {let g=self.grid as u64;g*g+if self.native_fields==1 {(g/2)*(g/2)+(g/8)*(g/8)}else{0}}
 fn parameters(&self)->usize {self.hidden_size*(I+self.hidden_size+1)+O*(self.hidden_size+1)}
 fn genome_stride(&self)->usize {self.parameters()+4}
 fn resolved_weight(&self)->usize {if self.weight_index>=P-O {self.parameters()-O+self.weight_index-(P-O)} else {self.weight_index}}
 fn shader(&self)->String {include_str!("sim.wgsl").replace("const H: u32 = 64u;",&format!("const H: u32 = {}u;",self.hidden_size)).replace("const P: u32 = 8594u;",&format!("const P: u32 = {}u;",self.parameters()))}
}
fn parse() -> Result<Opt,String> {
    let mut o=Opt::default(); let mut args=env::args().skip(1);
    while let Some(k)=args.next() {
        if k=="--ungrouped-live" {o.ungrouped_live=true;continue;}
        if k=="--legacy-submit" {o.legacy_submit=true;continue;}
        if k=="--final-only-files" {o.final_only_files=true;continue;}
        if k=="--hash-genomes" {o.hash_genomes=true;continue;}
        if k=="--verify-weights" {o.verify_weights=true;continue;}
        if k=="--record-snapshots" {o.record_snapshots=true;continue;}
        if k=="--legacy-live-readback" {o.legacy_live=true;continue;}
        let v=args.next().ok_or_else(||format!("missing value for {k}"))?;
        macro_rules! num { ($field:ident) => {o.$field=v.parse().map_err(|_|format!("invalid {k}: {v}"))?} }
        match k.as_str() {
            "--stream-port"=>num!(stream_port), "--analysis-min-ms"=>num!(analysis_min_ms), "--grid"=>num!(grid), "--initial"=>num!(initial), "--capacity"=>num!(cap), "--seed"=>num!(seed), "--ticks"=>num!(ticks), "--every"=>num!(every), "--delta"=>num!(delta), "--slot"=>num!(slot), "--intervention-tick"=>num!(intervention_tick), "--weight-index"=>num!(weight_index), "--target-mode"=>num!(target_mode),
            "--adapters"=>o.adapters=v.split(',').map(|s|s.parse().map_err(|_|format!("bad adapter: {s}"))).collect::<Result<_,_>>()?,
            "--supply"=>num!(supply), "--basal"=>num!(basal), "--move-cost"=>num!(move_cost), "--crowd"=>num!(crowd), "--max-age"=>num!(max_age), "--mutation-rate"=>num!(mutation_rate), "--mutation-step"=>num!(mutation_step), "--signal-decay"=>num!(signal_decay), "--resource-mode"=>num!(resource_mode), "--donation"=>num!(donation), "--uptake"=>num!(uptake), "--signal-diff"=>num!(signal_diff), "--pressure"=>num!(pressure), "--affinity"=>num!(affinity), "--chemotaxis"=>num!(chemotaxis), "--reach"=>num!(reach), "--source-period"=>num!(source_period), "--source-radius"=>num!(source_radius), "--reserve-diff"=>num!(reserve_diff), "--reserve-decay"=>num!(reserve_decay),"--morphogen-scale"=>num!(morphogen_scale),"--sensor-frame"=>num!(sensor_frame),"--brain-period"=>num!(brain_period),"--memory-percent"=>num!(memory_percent),"--birth-density"=>num!(birth_density),"--controller-mode"=>num!(controller_mode),"--pulse-period"=>num!(pulse_period),"--signal-cost"=>num!(signal_cost),"--cic"=>num!(cic),"--ambient"=>num!(ambient),"--immigration-period"=>num!(immigration_period),"--smooth-transport"=>num!(smooth_transport),"--directional-signals"=>num!(directional_signals), "--niche-strength"=>num!(niche_strength),"--chemistry-strength"=>num!(chemistry_strength),"--age-cost"=>num!(age_cost),"--division-cost"=>num!(division_cost),"--trait-mutation"=>num!(trait_mutation),"--hidden-size"=>num!(hidden_size),"--polar-signals"=>num!(polar_signals),"--alignment-strength"=>num!(alignment_strength),"--polar-turn"=>num!(polar_turn),"--polar-decay"=>num!(polar_decay),"--native-fields"=>num!(native_fields),"--mutation-budget"=>num!(mutation_budget),"--resource-decay"=>num!(resource_decay),"--founder-mode"=>num!(founder_mode),"--source-count"=>num!(source_count),
            "--out"=>o.out=v.into(), "--perturb"=>o.perturb=v,
            _=>return Err(format!("unknown option: {k}")),
        }
    }
    if !(8..=1024).contains(&o.grid) || o.initial==0 || o.initial>o.cap || o.cap>32768 || o.every==0 || o.ticks>2147483647 || o.slot>=o.initial as usize || !o.delta.is_finite() || o.delta==0.0 || !["position","weight","none"].contains(&o.perturb.as_str()) || ![1,3].contains(&o.adapters.len()) || o.delta.abs()>0.1 {return Err("invalid config: grid 8..1024, 0<initial<=capacity<=32768, ticks 0=continuous, every >0, slot<initial, finite nonzero |delta|<=0.1, perturb position/weight/none, adapters list length 1 or 3".into());}
    if o.supply>400 || !(1..=128).contains(&o.basal) || o.move_cost>128 || o.crowd>64 || o.max_age>1_000_000 || !o.mutation_rate.is_finite() || !(0.0..=0.25).contains(&o.mutation_rate) || !o.mutation_step.is_finite() || !(0.0..=1.0).contains(&o.mutation_step) || !(2..=256).contains(&o.signal_decay) || o.resource_mode>2 || o.donation>1 || !(1..=64).contains(&o.uptake) || !(4..=128).contains(&o.signal_diff) || o.pressure>200 || o.affinity>200 || o.chemotaxis>200 || !(1..=8).contains(&o.reach) || !(1..=1000000).contains(&o.source_period) || !(1..=128).contains(&o.source_radius) || !(4..=128).contains(&o.reserve_diff) || !(2..=1024).contains(&o.reserve_decay) {return Err("invalid ecological parameters; see manager presets or README".into());}
    if !(0..=3).contains(&o.morphogen_scale) || !(0..=3).contains(&o.sensor_frame) || !(1..=8).contains(&o.brain_period) || !(1..=100).contains(&o.memory_percent) || !(0..=32).contains(&o.birth_density) || !(0..=2).contains(&o.controller_mode) || !(0..=1000000).contains(&o.pulse_period) || !(0..=1).contains(&o.signal_cost) {return Err("invalid multiscale configuration".into());}
    if o.cic>1 || o.ambient>32 || o.immigration_period>1_000_000 || o.smooth_transport>1 || o.directional_signals>1 {return Err("invalid continuous-field settings".into());}
    if ![8,16,32,64].contains(&o.hidden_size) || o.niche_strength>200 || o.chemistry_strength>100 || o.age_cost>100 || o.division_cost>1024 || !o.trait_mutation.is_finite() || !(0.0..=1.0).contains(&o.trait_mutation) {return Err("invalid neural ecology parameters".into());}
    if o.source_count>48 || o.resource_decay>4096 || o.resource_decay==1 || o.founder_mode>1 || (o.sensor_frame==3 && o.polar_signals==0) {return Err("invalid resource decay, founder mode or polarity motor (requires vector field)".into());}
    if o.native_fields>1 || (o.native_fields==1 && o.grid%8!=0) {return Err("native fields require grid divisible by 8".into());}
    if o.polar_signals>1 || o.alignment_strength>200 || !(1..=100).contains(&o.polar_turn) || !(2..=1024).contains(&o.polar_decay) || !o.mutation_budget.is_finite() || !(o.mutation_budget == -1.0 || (0.0..=64.0).contains(&o.mutation_budget)) {return Err("invalid polar ecology or mutation budget".into());}
    if (o.ticks!=0 && o.intervention_tick>o.ticks) || o.weight_index>=P || o.resolved_weight()>=o.parameters() || o.target_mode>1 {return Err("invalid intervention schedule/index/target".into());}
    Ok(o)
}
fn density_footprint(o:&Opt,x:f32,y:f32)->[(usize,i32);4]{
    let gx=x.floor() as u32;let gy=y.floor() as u32;let idx=|dx:u32,dy:u32|(((gy+dy)%o.grid)*o.grid+(gx+dx)%o.grid) as usize;
    if o.cic==0{return [(idx(0,0),1),(idx(0,0),0),(idx(0,0),0),(idx(0,0),0)];}
    let qx=x-x.floor();let qy=y-y.floor();let a=((1.0-qx)*(1.0-qy)*256.0).clamp(0.0,256.0) as i32;
    let b=(qx*(1.0-qy)*256.0).clamp(0.0,(256-a) as f32) as i32;
    let c=((1.0-qx)*qy*256.0).clamp(0.0,(256-a-b) as f32) as i32;
    [(idx(0,0),a),(idx(1,0),b),(idx(0,1),c),(idx(1,1),256-a-b-c)]
}
fn initial_state(o:&Opt)->(Vec<Cell>,Vec<f32>,Vec<Texel>) {
    let mut rng=Rng(o.seed); let mut c=vec![Cell::zeroed();o.cap as usize]; let mut w=vec![0.0;o.cap as usize*o.genome_stride()]; let mut field=vec![Texel::zeroed();o.field_slots() as usize];
    for (i,f) in field.iter_mut().take((o.grid*o.grid) as usize).enumerate(){ let x=i as u32%o.grid;let y=i as u32/o.grid;let tile=(o.grid/8).max(1); let key=hash32(x/tile+131*(y/tile)+o.seed); f.v[0]=if o.resource_mode==2 {32} else if o.resource_mode==1 && key%9<6 {32} else {256+128*(key%12) as i32}; }
    for j in 0..o.initial as usize {
        // Anchor positions and per-founder random streams to the old full architecture.
        rng.0=o.seed.wrapping_add((j as u32).wrapping_mul((2+H*(I+H+O)) as u32).wrapping_mul(0x9e3779b9));
        let x=rng.unit()*o.grid as f32;let y=rng.unit()*o.grid as f32;
        c[j]=Cell{x,y,energy:2048,alive:1,founder:j as u32,..Cell::zeroed()};if o.polar_signals==1 {let angle=(hash32(o.seed ^ hash32(j as u32) ^ 0xa17c)>>8) as f32*(std::f32::consts::TAU/16777216.0);let (py,px)=angle.sin_cos();c[j].polarity_x=px;c[j].polarity_y=py;}for (idx,units) in density_footprint(o,x,y){field[idx].v[1]+=units;}
        let h=o.hidden_size;let b=j*o.genome_stride();for k in 0..h*I {w[b+k]=rng.signed(1.0/(I as f32).sqrt());}for k in h*I..h*(I+h) {w[b+k]=rng.signed(0.5/(h as f32).sqrt());}
        let start=h*(I+h+1);for k in start..start+O*h {w[b+k]=rng.signed(1.0/(h as f32).sqrt());}
        for k in 0..4 {w[b+o.parameters()+k]=2.0*((hash32(o.seed ^ hash32(j as u32) ^ hash32(0x5e71+k as u32))>>8) as f32/16777216.0)-1.0;}
    }
    if o.founder_mode==1 {let stride=o.genome_stride();for j in 1..o.initial as usize {w.copy_within(0..stride,j*stride);}}
    (c,w,field)
}
struct Gpu { device: wgpu::Device, queue: wgpu::Queue, layout: wgpu::BindGroupLayout, pipelines: Vec<wgpu::ComputePipeline>, density_commit: wgpu::ComputePipeline, live_layout: wgpu::BindGroupLayout, live_pipeline: wgpu::ComputePipeline, staging: Mutex<HashMap<u64,wgpu::Buffer>>, name: String }
impl Gpu {
    fn new(adapter:&wgpu::Adapter, o:&Opt)->Self {
        let limits=adapter.limits();let largest=(o.cap as u64*o.genome_stride() as u64*4).max(o.field_slots()*80);
        assert!(largest<=limits.max_storage_buffer_binding_size as u64 && largest<=limits.max_buffer_size,"storage buffer limit too small for this capacity; reduce --capacity or --grid");
        let (device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label:Some("FLUTTER"),required_features:wgpu::Features::empty(),required_limits:limits },None)).expect("request_device");
        let entries:Vec<_>=(0..7).map(|binding|wgpu::BindGroupLayoutEntry{binding,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Buffer{ty:if binding==0{wgpu::BufferBindingType::Uniform}else{wgpu::BufferBindingType::Storage{read_only:false}},has_dynamic_offset:false,min_binding_size:None},count:None}).collect();
        let layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("simulation ABI"),entries:&entries});
        let pl=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:Some("simulation layout"),bind_group_layouts:&[&layout],push_constant_ranges:&[]});
        let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("neural particle fields"),source:wgpu::ShaderSource::Wgsl(o.shader().into())});
        let pipelines=PHASES.iter().map(|&entry|device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some(entry),layout:Some(&pl),module:&shader,entry_point:entry})).collect();
        let density_commit=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("commit intervention density"),layout:Some(&pl),module:&shader,entry_point:"commit_density"});
        let live_layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("live packing layout"),entries:&[
            wgpu::BindGroupLayoutEntry{binding:0,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Storage{read_only:true},has_dynamic_offset:false,min_binding_size:None},count:None},
            wgpu::BindGroupLayoutEntry{binding:1,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Storage{read_only:false},has_dynamic_offset:false,min_binding_size:None},count:None}]});
        let live_pl=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:Some("live packing"),bind_group_layouts:&[&live_layout],push_constant_ranges:&[]});
        let live_shader=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("live packing"),source:wgpu::ShaderSource::Wgsl(include_str!("live.wgsl").into())});
        let live_pipeline=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("pack live cells"),layout:Some(&live_pl),module:&live_shader,entry_point:"pack_live"});
        Self{device,queue,layout,pipelines,density_commit,live_layout,live_pipeline,staging:Mutex::new(HashMap::new()),name:adapter.get_info().name}
    }
    fn storage(&self,label:&str,data:&[u8])->wgpu::Buffer { self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:Some(label),contents:data,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST}) }
    fn zero_storage(&self,label:&str,size:u64)->wgpu::Buffer {self.device.create_buffer(&wgpu::BufferDescriptor{label:Some(label),size,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false})}
    fn read(&self,src:&wgpu::Buffer,size:u64)->Vec<u8>{
        self.read_at(src,0,size)
    }
    fn read_at(&self,src:&wgpu::Buffer,offset:u64,size:u64)->Vec<u8>{
        self.read_many(&[(src,offset,size)],None)
    }
    // Single reusable staging allocation and one mapping for a group of copies.
    // The optional pack pass executes before the copies in the same command buffer.
    fn read_many(&self,srcs:&[(&wgpu::Buffer,u64,u64)],pack:Option<(&wgpu::BindGroup,u32)>)->Vec<u8>{
        let packs:Vec<_>=pack.into_iter().collect();
        self.read_packed_group(srcs,&packs)
    }
    // Pack all worlds on this device before a single staging map/wait.
    fn read_packed_group(&self,srcs:&[(&wgpu::Buffer,u64,u64)],packs:&[(&wgpu::BindGroup,u32)])->Vec<u8>{
        let size=srcs.iter().map(|(_,_,n)|*n).sum::<u64>();
        let mut pool=self.staging.lock().expect("readback pool lock");
        let staging=pool.entry(size).or_insert_with(||self.device.create_buffer(&wgpu::BufferDescriptor{label:Some("reusable readback"),size,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false}));
        let mut enc=self.device.create_command_encoder(&Default::default());
        for &(bind,cap) in packs {
            let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("pack live"),timestamp_writes:None});
            pass.set_pipeline(&self.live_pipeline);pass.set_bind_group(0,bind,&[]);pass.dispatch_workgroups(cap.div_ceil(WORKGROUP),1,1);
        }
        let mut dest=0;for &(src,offset,n) in srcs{enc.copy_buffer_to_buffer(src,offset,staging,dest,n);dest+=n;}
        let submission=self.queue.submit(Some(enc.finish()));
        let slice=staging.slice(..);let (tx,rx)=mpsc::channel();slice.map_async(wgpu::MapMode::Read,move|result|{let _=tx.send(result);});
        self.device.poll(wgpu::Maintain::WaitForSubmissionIndex(submission));rx.recv().expect("map callback").expect("readback map");
        let data=slice.get_mapped_range().to_vec();staging.unmap();data
    }
}
struct World { gpu:Arc<Gpu>, bind:wgpu::BindGroup, cfg:wgpu::Buffer, cells:wgpu::Buffer, weights:wgpu::Buffer, field:wgpu::Buffer, _mid:wgpu::Buffer, _acc:wgpu::Buffer, _birth:wgpu::Buffer, name:String, live:wgpu::Buffer, live_bind:wgpu::BindGroup }
impl World {
    fn new(gpu:Arc<Gpu>,o:&Opt,name:&str,c:&[Cell],w:&[f32],f:&[Texel])->Self {
        let cfg=gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:Some("params"),contents:bytemuck::bytes_of(&o.params(0)),usage:wgpu::BufferUsages::UNIFORM|wgpu::BufferUsages::COPY_DST});
        let cells=gpu.storage("cells",bytemuck::cast_slice(c));let weights=gpu.storage("private genomes",bytemuck::cast_slice(w));let field=gpu.storage("committed fields",bytemuck::cast_slice(f));
        let mid=gpu.zero_storage("diffusion intermediate",o.field_slots()*64);let acc=gpu.zero_storage("integer reductions",o.field_slots()*80);let birth=gpu.zero_storage("birth claims",o.cap as u64*8);
        let buffers=[&cfg,&cells,&weights,&field,&mid,&acc,&birth];let entries:Vec<_>=buffers.iter().enumerate().map(|(i,b)|wgpu::BindGroupEntry{binding:i as u32,resource:b.as_entire_binding()}).collect();
        let bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some(name),layout:&gpu.layout,entries:&entries});
        let live=gpu.zero_storage("packed live cells",o.cap as u64*48);
        let live_bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("pack live bind"),layout:&gpu.live_layout,entries:&[wgpu::BindGroupEntry{binding:0,resource:cells.as_entire_binding()},wgpu::BindGroupEntry{binding:1,resource:live.as_entire_binding()}]});
        Self{gpu,bind,cfg,cells,weights,field,_mid:mid,_acc:acc,_birth:birth,name:name.into(),live,live_bind}
    }
    fn encode_step(&self,o:&Opt,tick:u32,enc:&mut wgpu::CommandEncoder){
        self.gpu.queue.write_buffer(&self.cfg,0,bytemuck::bytes_of(&o.params(tick)));
        for (i,pipeline) in self.gpu.pipelines.iter().enumerate(){
            if (i==2||i==3)&&(o.smooth_transport==0||o.morphogen_scale==0||o.native_fields==1){continue;}
            if i==11{continue;} // Display projection is needed only for analytical snapshots.
            if i==8&&(o.immigration_period==0||(tick+1)%o.immigration_period!=0){continue;}
            let count=match i{0=>o.cap.max(o.field_slots() as u32),1|10=>o.field_slots() as u32,2|3|11=>o.grid*o.grid,8=>1,_=>o.cap};
            // Separate compute passes establish explicit phase boundaries.
            let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some(PHASES[i]),timestamp_writes:None});pass.set_pipeline(pipeline);pass.set_bind_group(0,&self.bind,&[]);pass.dispatch_workgroups(count.div_ceil(WORKGROUP),1,1);
        }
    }
    fn rebuild_density(&self,o:&Opt){
        let mut enc=self.gpu.device.create_command_encoder(&Default::default());
        for (pipe,count) in [(&self.gpu.pipelines[0],o.cap.max(o.grid*o.grid)),(&self.gpu.pipelines[9],o.cap),(&self.gpu.density_commit,o.grid*o.grid)]{
            let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("intervention density"),timestamp_writes:None});pass.set_pipeline(pipe);pass.set_bind_group(0,&self.bind,&[]);pass.dispatch_workgroups(count.div_ceil(WORKGROUP),1,1);
        }self.gpu.queue.submit(Some(enc.finish()));
    }
    fn snapshot(&self,o:&Opt)->Snapshot {
        if o.native_fields==1 {
            let mut enc=self.gpu.device.create_command_encoder(&Default::default());
            {let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("coarse display projection"),timestamp_writes:None});pass.set_pipeline(&self.gpu.pipelines[11]);pass.set_bind_group(0,&self.bind,&[]);pass.dispatch_workgroups((o.grid*o.grid).div_ceil(WORKGROUP),1,1);}
            self.gpu.queue.submit(Some(enc.finish()));
        }
        let mut cb=self.gpu.read_many(&[(&self.cells,0,o.cap as u64*392),(&self.field,0,o.field_slots()*64)],None);let fb=cb.split_off(o.cap as usize*392);
        // Vec<u8> alignment is not guaranteed: use unaligned POD reads.
        let cells=cb.chunks_exact(392).map(bytemuck::pod_read_unaligned::<Cell>);let field:Vec<Texel>=fb.chunks_exact(64).take((o.grid*o.grid) as usize).map(bytemuck::pod_read_unaligned).collect();
        let mut points=Vec::new();let mut total_energy=0u64;let mut age_sum=0u64;let mut gen_sum=0u64;let (mut births,mut deaths,mut immigrants)=(0u64,0u64,0u64);let mut generations=0u32;let mut lineages=std::collections::BTreeSet::new();
        let mut density=vec![0u32;(o.grid*o.grid) as usize];
        for (id,c) in cells.enumerate(){births+=c.births as u64;deaths+=c.deaths as u64;immigrants+=c.immigrants as u64;if c.alive==0{continue;}
            total_energy+=c.energy as u64;age_sum+=c.age as u64;gen_sum+=c.generation as u64;generations=generations.max(c.generation);lineages.insert(c.founder);
            density[(c.y as u32%o.grid*o.grid+c.x as u32%o.grid) as usize]+=1;
            points.push(Point{x:c.x,y:c.y,vx:c.vx,vy:c.vy,energy:c.energy,founder:c.founder,slot:id as u32,born:c.born,age:c.age,generation:c.generation,polarity:[c.polarity_x,c.polarity_y],actions:c.a.map(|v|(v*1000.0).round() as i16),hidden:c.h.map(|v|(v*1000.0).round() as i16)});
        }
        assert_eq!(field.iter().map(|f|i64::from(f.v[1])).sum::<i64>(),points.len() as i64*(if o.cic==1{256}else{1}),"committed density mass mismatch");
        let resources:Vec<u32>=field.iter().map(|f|f.v[0].max(0) as u32).collect();let field_energy=resources.iter().map(|&x|x as u64).sum();
        let reserve:Vec<u32>=field.iter().map(|f|f.v[15].max(0) as u32).collect();let reserve_energy=reserve.iter().map(|&x|x as u64).sum::<u64>();
        let signals:Vec<Vec<i32>>=(2..15).map(|k|field.iter().map(|f|f.v[k]).collect()).collect();let mean_age=age_sum as f64/points.len().max(1) as f64;let mean_generation=gen_sum as f64/points.len().max(1) as f64;
        let mut hasher=Fnv::new();hasher.add(&cb);hasher.add(&fb);
        Snapshot{name:self.name.clone(),adapter:self.gpu.name.clone(),population:points.len(),total_energy,field_energy,generations,lineages:lineages.len(),births,deaths,immigrants,immigration_energy:immigrants*2048,mean_age,mean_generation,state_hash:format!("{:016x}",hasher.0),points,density,resources,reserve,reserve_energy,signals,cell_bytes:cb,field_bytes:fb}
    }
}
struct Fnv(u64);
impl Fnv {fn new()->Self{Self(0xcbf29ce484222325)}fn add(&mut self,bytes:&[u8]){for &b in bytes{self.0=(self.0^b as u64).wrapping_mul(0x100000001b3);}}}
fn serialize_hidden<S:serde::Serializer>(v:&[i16;H],s:S)->Result<S::Ok,S::Error>{v.as_slice().serialize(s)}
#[derive(Serialize)]
struct Point {x:f32,y:f32,vx:f32,vy:f32,energy:u32,founder:u32,slot:u32,born:u32,age:u32,generation:u32,polarity:[f32;2],actions:[i16; O],#[serde(serialize_with="serialize_hidden")]hidden:[i16;H]}
#[derive(Serialize)]
struct Snapshot {name:String,adapter:String,population:usize,total_energy:u64,field_energy:u64,generations:u32,lineages:usize,births:u64,deaths:u64,immigrants:u64,immigration_energy:u64,mean_age:f64,mean_generation:f64,state_hash:String,points:Vec<Point>,density:Vec<u32>,resources:Vec<u32>,reserve:Vec<u32>,reserve_energy:u64,signals:Vec<Vec<i32>>,#[serde(skip)]cell_bytes:Vec<u8>,#[serde(skip)]field_bytes:Vec<u8>}
#[derive(Serialize)]
struct Intervention {kind:String,slot:usize,requested_delta:f32,before:f32,after:f32,before_bits:String,after_bits:String,scheduled_tick:u32,applied_tick:Option<u32>,weight_index:usize,resolved_weight_index:usize,target_born:Option<u32>,status:&'static str}
#[derive(Default,Serialize)]
struct Trace {pre_intervention_equal:Option<bool>,first_state:Option<u32>,first_neural:Option<u32>,first_motion:Option<u32>,first_field:Option<u32>,first_population:Option<u32>,first_founder:Option<u32>,target_alive_a:bool,target_alive_b:bool,matched_cells:usize,neural_difference_cells:usize,max_neural_delta:f32,ab_state_equal:Option<bool>,ab_genomes_equal_final:Option<bool>}
fn apply_intervention(o:&Opt,worlds:&[World],i:&mut Intervention,tick:u32){
    if o.perturb=="none" {return;}
    let b=&worlds[1];let raw=b.gpu.read(&b.cells,o.cap as u64*392);let cells:Vec<Cell>=raw.chunks_exact(392).map(bytemuck::pod_read_unaligned).collect();
    let slot=if o.target_mode==1 {cells.iter().enumerate().filter(|(_,c)|c.alive!=0).max_by_key(|(j,c)|(c.energy,std::cmp::Reverse(*j))).map(|(j,_)|j)}else{Some(o.slot)};
    let Some(slot)=slot else{i.status="no living target";return};let mut c=cells[slot];i.slot=slot;
    if c.alive==0 || (o.target_mode==0 && c.born!=0) {i.status="founder no longer alive";return;}
    i.target_born=Some(c.born);
    let (before,after)=if o.perturb=="weight" {let offset=((slot*o.genome_stride()+o.resolved_weight())*4) as u64;let raw=b.gpu.read_at(&b.weights,offset,4);let old=f32::from_le_bytes(raw.try_into().unwrap());let next=old+o.delta;b.gpu.queue.write_buffer(&b.weights,offset,&next.to_le_bytes());(old,next)}else{
        let old=c.x;let next=(old+o.delta).rem_euclid(o.grid as f32);let next=if next>=o.grid as f32{0.0}else{next};c.x=next;b.gpu.queue.write_buffer(&b.cells,slot as u64*392,bytemuck::bytes_of(&c));if old.to_bits()!=next.to_bits(){b.rebuild_density(o);}(old,next)};
    i.before=before;i.after=after;i.before_bits=format!("{:08x}",before.to_bits());i.after_bits=format!("{:08x}",after.to_bits());i.applied_tick=Some(tick);i.status=if before.to_bits()==after.to_bits(){"rounded away"}else{"applied"};
}
impl Trace {fn observe(&mut self,s:&[Snapshot],i:&Intervention,tick:u32){
    if s.len()!=3{return;}let a=&s[0];let b=&s[1];let equal=a.cell_bytes==b.cell_bytes&&a.field_bytes==b.field_bytes;self.ab_state_equal=Some(equal);
    if i.status!="applied"{return;}
    let (mut matched,mut different,mut motion,mut max_delta)=(0,0,false,0.0f32);
    for (x,y) in a.cell_bytes.chunks_exact(392).zip(b.cell_bytes.chunks_exact(392)){
        let x:Cell=bytemuck::pod_read_unaligned(x);let y:Cell=bytemuck::pod_read_unaligned(y);
        if x.alive==0||y.alive==0||x.born!=y.born||x.founder!=y.founder {continue;}
        matched+=1;let mut diff=false;for (u,v) in x.h.iter().chain(x.a.iter()).zip(y.h.iter().chain(y.a.iter())){diff|=u.to_bits()!=v.to_bits();max_delta=max_delta.max((u-v).abs());}if diff{different+=1;}
        motion|=x.vx.to_bits()!=y.vx.to_bits()||x.vy.to_bits()!=y.vy.to_bits();
    }
    self.matched_cells=matched;self.neural_difference_cells=different;self.max_neural_delta=max_delta;
    let target=|s:&Snapshot|s.points.iter().any(|p|p.slot as usize==i.slot&&Some(p.born)==i.target_born);
    self.target_alive_a=target(a);self.target_alive_b=target(b);
    let hist=|s:&Snapshot|{let mut h=std::collections::BTreeMap::<u32,usize>::new();for p in &s.points{*h.entry(p.founder).or_default()+=1;}h};
    for (flag,dest) in [(!equal,&mut self.first_state),(different>0,&mut self.first_neural),(motion,&mut self.first_motion),(a.field_bytes!=b.field_bytes,&mut self.first_field),(a.population!=b.population||a.births!=b.births||a.deaths!=b.deaths||a.immigrants!=b.immigrants,&mut self.first_population),(hist(a)!=hist(b),&mut self.first_founder)] {if flag&&dest.is_none(){*dest=Some(tick);}}
}}
fn final_genomes(worlds:&[World],o:&Opt)->(Option<bool>,Option<bool>,Option<String>){
    let compare=o.verify_weights&&worlds.len()==3;
    if !compare&&!o.hash_genomes{return (None,None,None);}
    let n=o.cap as u64*o.genome_stride() as u64*4;let mut offset=0;let mut ab=true;let mut ac=true;let mut hash=Fnv::new();
    while offset<n{let size=(n-offset).min(4*1024*1024);let a=worlds[0].gpu.read_at(&worlds[0].weights,offset,size);
        if o.hash_genomes{hash.add(&a);}
        if compare{let b=worlds[1].gpu.read_at(&worlds[1].weights,offset,size);ab &= a==b;drop(b);let c=worlds[2].gpu.read_at(&worlds[2].weights,offset,size);ac &= a==c;}
        offset+=size;
    }
    (compare.then_some(ac&&(o.perturb!="none"||ab)),compare.then_some(ab),o.hash_genomes.then(||format!("{:016x}",hash.0)))
}
#[derive(Serialize)]
struct Frame<'a>{model:&'static str,tick:u32,grid:u32,seed:u32,elapsed_seconds:f64,wall_ticks_per_second:f64,control_matches_twin:Option<bool>,genomes_match_at_final:Option<bool>,final_genome_hash:Option<String>,density_distance:Option<f64>,resource_distance:Option<f64>,intervention:&'a Intervention,trace:&'a Trace,worlds:&'a [Snapshot]}
fn distance(a:&[u32],b:&[u32])->f64{let diff:u64=a.iter().zip(b).map(|(&x,&y)|x.abs_diff(y) as u64).sum();let total:u64=a.iter().zip(b).map(|(&x,&y)|x as u64+y as u64).sum();diff as f64/total.max(1) as f64}
// Coarse mass signature for headless discovery; normalized by the evaluator.
fn density_signature(a:&[u32],grid:u32)->Vec<u32>{let mut b=vec![0u32;64];for (i,&v) in a.iter().enumerate(){let x=i as u32%grid;let y=i as u32/grid;b[((y*8/grid)*8+x*8/grid) as usize]+=v;}b}
// Visualization is separate from authoritative analytics. No random draws or writes to the GPU.
// FLV1: magic, tick, grid, world count, then for each world count + 48-byte records.
// Only live cells are sent. Floats are transported by their IEEE-754 bits, not JSON.
fn push_u32(out:&mut Vec<u8>,value:u32){out.extend_from_slice(&value.to_le_bytes());}
fn pack_legacy(c:&Cell)->[u32;12]{[c.alive,c.born,c.founder,c.x.to_bits(),c.y.to_bits(),c.vx.to_bits(),c.vy.to_bits(),c.energy,c.age,c.generation,c.a[17].to_bits(),0]}
fn live_frame(worlds:&[World],o:&Opt,tick:u32)->Vec<u8> {
    let mut out=Vec::with_capacity(16+worlds.len()*(4+o.cap as usize*48));
    out.extend_from_slice(b"FLV1");push_u32(&mut out,tick);push_u32(&mut out,o.grid);push_u32(&mut out,worlds.len() as u32);
    // Legacy execution remains a reference arm; the optimized path groups
    // by actual shared device, not by adapter name or world index.
    let mut groups:Vec<Vec<usize>>=Vec::new();
    for (i,w) in worlds.iter().enumerate(){
        if !o.legacy_live && !o.ungrouped_live {
            if let Some(group)=groups.iter_mut().find(|g|Arc::ptr_eq(&worlds[g[0]].gpu,&w.gpu)){group.push(i);continue;}
        }
        groups.push(vec![i]);
    }
    let mut sections:Vec<Vec<u8>>=(0..worlds.len()).map(|_|Vec::new()).collect();
    for group in groups {
        let gpu=&worlds[group[0]].gpu;
        let stride:usize=if o.legacy_live{392}else{48};
        let size=o.cap as u64*stride as u64;
        let srcs:Vec<_>=group.iter().map(|&i|{let w=&worlds[i];(if o.legacy_live{&w.cells}else{&w.live},0,size)}).collect();
        let packs:Vec<_>=if o.legacy_live{Vec::new()}else{group.iter().map(|&i|(&worlds[i].live_bind,o.cap)).collect()};
        let bytes=gpu.read_packed_group(&srcs,&packs);
        for (&i,part) in group.iter().zip(bytes.chunks_exact(size as usize)){
            let section=&mut sections[i];push_u32(section,0);let mut count=0u32;
            for (id,b) in part.chunks_exact(stride).enumerate(){
                let mut record:[u32;12]=if o.legacy_live{pack_legacy(&bytemuck::pod_read_unaligned::<Cell>(b))}else{bytemuck::pod_read_unaligned(b)};
                if record[0]==0{continue;}record[11]=id as u32;count+=1;
                for v in record{push_u32(section,v);}
            }
            section[..4].copy_from_slice(&count.to_le_bytes());
        }
    }
    for section in sections{out.extend_from_slice(&section);}
    out
}
fn commit_live(out:&std::path::Path,frame:&[u8]) -> std::io::Result<()> {
    let temp=out.join("live.tmp");let dest=out.join("live.bin");fs::write(&temp,frame)?;
    // A transient sharing violation must not stop the scientific simulation.
    match fs::rename(&temp,&dest){Ok(())=>Ok(()),Err(e)=>{let _=fs::remove_file(&temp);Err(e)}}
}
// One bounded local stream. The receiver retains only the latest packet of each type.
// Blocking writes deliberately apply backpressure rather than allocating unbounded queues.
fn publish(stream:&mut Option<TcpStream>,kind:u8,bytes:&[u8]) -> std::io::Result<()> {
    if let Some(s)=stream {let n=u32::try_from(bytes.len()).map_err(|_|std::io::Error::new(std::io::ErrorKind::InvalidData,"frame too large"))?;let mut header=[0u8;5];header[0]=kind;header[1..].copy_from_slice(&n.to_le_bytes());s.write_all(&header)?;s.write_all(bytes)?;} Ok(())
}
fn view_settings(out:&std::path::Path)->(u32,u32) {
    let Ok(text)=fs::read_to_string(out.join("view.settings")) else{return (0,0)};
    let mut parts=text.split_whitespace();
    let hz=parts.next().and_then(|v|v.parse::<u32>().ok()).unwrap_or(0).min(30);
    let rate=parts.next().and_then(|v|v.parse::<u32>().ok()).unwrap_or(0).min(1000);
    (hz,rate)
}

fn main(){
    let instance=wgpu::Instance::default();let adapters=instance.enumerate_adapters(wgpu::Backends::all());
    if env::args().any(|x|x=="--list-adapters"){for (i,a) in adapters.iter().enumerate(){println!("{i}: {:?}",a.get_info());}return;}
    if env::args().any(|x|x=="--help"){println!("flutter-wgpu --list-adapters | --adapters 0,0,0 --grid 64 --initial 256 --capacity 3072 --seed 42 --ticks 2000 --every 20 --out out --perturb position|weight|none --slot 0 --delta 0.001 [--intervention-tick 0 --weight-index 0 --target-mode 0] [--verify-weights] [--supply 75 --basal 10 --move-cost 6 --crowd 2 --max-age 0 --mutation-rate 0.005 --mutation-step 0.12 --signal-decay 16 --resource-mode 2 --donation 1 --uptake 64 --signal-diff 8 --pressure 0 --affinity 0 --chemotaxis 0 --reach 3 --source-period 3000 --source-radius 7 --reserve-diff 32 --reserve-decay 128 --morphogen-scale 0 --sensor-frame 0 --brain-period 1 --memory-percent 100 --birth-density 0 --controller-mode 0 --pulse-period 0 --signal-cost 0 --cic 0 --ambient 0 --immigration-period 0 --smooth-transport 0 --directional-signals 0 --hidden-size 64 --niche-strength 0 --chemistry-strength 0 --age-cost 0 --division-cost 0 --trait-mutation 0.06 --polar-signals 0 --alignment-strength 0 --polar-turn 15 --polar-decay 32 --native-fields 0 --mutation-budget -1] [--legacy-live-readback] [--legacy-submit] [--ungrouped-live] [--hash-genomes] [--final-only-files] [--stream-port PORT --analysis-min-ms N --record-snapshots]");return;}
    let o=parse().unwrap_or_else(|e|panic!("{e}"));assert!(o.adapters.iter().all(|&i|i<adapters.len()),"adapter missing; run --list-adapters");
    fs::create_dir_all(&o.out).unwrap();
    let mut stream=if o.stream_port==0 {None} else {let mut s=TcpStream::connect(("127.0.0.1",o.stream_port)).expect("manager frame stream");s.set_nodelay(true).unwrap();s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();let token=env::var("FLUTTER_STREAM_TOKEN").expect("stream token");s.write_all(token.as_bytes()).unwrap();Some(s)};
    let write_files=o.stream_port==0||o.record_snapshots;
    let mut analysis_bytes=0u64;let mut wire_bytes=0u64;let mut disk_bytes=0u64;let mut last_analysis:Option<Instant>=None;
    // One device per distinct adapter; repeated indices share a device, but not world buffers.
    let mut devices:HashMap<usize,Arc<Gpu>>=HashMap::new();for &index in &o.adapters{devices.entry(index).or_insert_with(||Arc::new(Gpu::new(&adapters[index],&o)));}
    let (c,w,f)=initial_state(&o);let mut worlds=Vec::new();let mut intervention=Intervention{kind:o.perturb.clone(),slot:o.slot,requested_delta:o.delta,before:0.0,after:0.0,before_bits:"00000000".into(),after_bits:"00000000".into(),scheduled_tick:o.intervention_tick,applied_tick:None,weight_index:o.weight_index,resolved_weight_index:o.resolved_weight(),target_born:None,status:if o.perturb=="none"{"no-op"}else{"scheduled"}};
    for (i,&index) in o.adapters.iter().enumerate(){worlds.push(World::new(devices[&index].clone(),&o,["A — control","B — perturbation","C — no-op twin"][i],&c,&w,&f));}
    drop(c);drop(w);drop(f);let mut trace=Trace::default();
    // Group only worlds that share a device. Each world has private uniform and storage buffers.
    // Per-world compute pass order remains identical, with the same tick written before submission.
    let mut groups:Vec<Vec<usize>>=Vec::new();
    for (i,world) in worlds.iter().enumerate(){
        if let Some(g)=groups.iter_mut().find(|g| !o.legacy_submit && Arc::ptr_eq(&worlds[g[0]].gpu,&world.gpu)){g.push(i);}else{groups.push(vec![i]);}
    }
    let mut submission_count=0u64;let mut analysis_cpu=0.0f64;
    let start=Instant::now();let mut paused_time=std::time::Duration::ZERO;let mut all_match=true;
    let mut visual=view_settings(&o.out);let mut checked=Instant::now();let mut last_live:Option<Instant>=None;let mut perf=[0.0f64;4];let mut counts=[0u64;4];
    // A finite u32 safety horizon avoids slot IDs, counters and tick arithmetic wrapping.
    let horizon=if o.ticks==0 {2_147_483_647} else {o.ticks};let mut final_tick=0;
    let pause=o.out.join("pause.request");let stop=o.out.join("stop.request");let mut stop_requested=stop.exists();let mut pausing=pause.exists();
    for tick in 0..=horizon {
        final_tick=tick;
        let tick_start=Instant::now();
        if checked.elapsed().as_millis()>=50 {visual=view_settings(&o.out);stop_requested=stop.exists();pausing=pause.exists();checked=Instant::now();}
        let ending=tick==horizon||stop_requested;
        if tick>0 {let t=Instant::now();for group in &groups{let gpu=&worlds[group[0]].gpu;let mut enc=gpu.device.create_command_encoder(&Default::default());for &i in group{worlds[i].encode_step(&o,tick-1,&mut enc);}gpu.queue.submit(Some(enc.finish()));submission_count+=1;}perf[0]+=t.elapsed().as_secs_f64();counts[0]+=1;}
        if tick==o.intervention_tick && o.perturb!="none" && worlds.len()==3 {
            let a=worlds[0].snapshot(&o);let b=worlds[1].snapshot(&o);let c=worlds[2].snapshot(&o);
            let equal=a.cell_bytes==b.cell_bytes&&a.cell_bytes==c.cell_bytes&&a.field_bytes==b.field_bytes&&a.field_bytes==c.field_bytes;
            trace.pre_intervention_equal=Some(equal);
            if !equal{all_match=false;intervention.status="pre-intervention mismatch";eprintln!("PRE-INTERVENTION MISMATCH at tick {tick}");}else{apply_intervention(&o,&worlds,&mut intervention,tick);}
        }
        let early=tick.checked_sub(o.intervention_tick).map_or(false,|dt|o.perturb!="none"&&[0,1,2,4,8,16,32,64].contains(&dt));
        let routine=tick%o.every==0 && last_analysis.map_or(true,|t|t.elapsed()>=Duration::from_millis(o.analysis_min_ms as u64));
        if routine || ending || early || pausing {
            let profile_start=Instant::now();let snapshots:Vec<_>=worlds.iter().map(|w|w.snapshot(&o)).collect();perf[1]+=profile_start.elapsed().as_secs_f64();counts[1]+=1;for snapshot in &snapshots {assert_eq!(o.initial as u64+snapshot.births+snapshot.immigrants,snapshot.population as u64+snapshot.deaths,"population accounting mismatch");}// Small validation runs check that GPU projection agrees byte-for-byte with authoritative state.
            if o.verify_weights && o.cap<=1024 && (tick==0||ending) {
                // Check the entire FLV1 wire, including device grouping and world order.
                let mut grouped=o.clone();grouped.legacy_live=false;grouped.ungrouped_live=false;
                let mut reference=o.clone();reference.legacy_live=true;reference.ungrouped_live=true;
                assert_eq!(live_frame(&worlds,&grouped,tick),live_frame(&worlds,&reference,tick),"grouped live wire mismatch at tick {tick}");
                for (w,snapshot) in worlds.iter().zip(&snapshots) {
                    let packed=w.gpu.read_many(&[(&w.live,0,o.cap as u64*48)],Some((&w.live_bind,o.cap)));
                    for (raw,compact) in snapshot.cell_bytes.chunks_exact(392).zip(packed.chunks_exact(48)) {
                        let expected=pack_legacy(&bytemuck::pod_read_unaligned::<Cell>(raw));
                        let actual:[u32;12]=bytemuck::pod_read_unaligned(compact);
                        assert_eq!(actual,expected,"live projection mismatch at tick {tick}");
                    }
                }
            }
            let twin=(snapshots.len()==3).then(||snapshots[0].cell_bytes==snapshots[2].cell_bytes&&snapshots[0].field_bytes==snapshots[2].field_bytes);if twin==Some(false){all_match=false;eprintln!("CONTROL DIVERGED at tick {tick}");}if snapshots.len()==3&&(o.perturb=="none"||tick<o.intervention_tick)&&(snapshots[0].cell_bytes!=snapshots[1].cell_bytes||snapshots[0].field_bytes!=snapshots[1].field_bytes){all_match=false;eprintln!("NO-OP B DIVERGED at tick {tick}");}
            trace.observe(&snapshots,&intervention,tick);
            let (genomes,ab_genomes,genome_hash)=if ending{final_genomes(&worlds,&o)}else{(None,None,None)};trace.ab_genomes_equal_final=ab_genomes;if genomes==Some(false){all_match=false;}
            let secs=start.elapsed().saturating_sub(paused_time).as_secs_f64();let frame=Frame{model:"NPF-WGPU-14",tick,grid:o.grid,seed:o.seed,elapsed_seconds:secs,wall_ticks_per_second:tick as f64/secs.max(1e-9),control_matches_twin:twin,genomes_match_at_final:genomes,final_genome_hash:genome_hash,density_distance:(snapshots.len()==3).then(||distance(&snapshots[0].density,&snapshots[1].density)),resource_distance:(snapshots.len()==3).then(||distance(&snapshots[0].resources,&snapshots[1].resources)),intervention:&intervention,trace:&trace,worlds:&snapshots};
            let analysis_start=Instant::now();let save_frame=write_files&&(!o.final_only_files||ending);
            if stream.is_some()||save_frame{let bytes=serde_json::to_vec(&frame).unwrap();analysis_bytes+=bytes.len() as u64;
            if stream.is_some(){publish(&mut stream,1,&bytes).expect("publish analytical frame");wire_bytes+=bytes.len() as u64+5;}
            if save_frame {disk_bytes+=bytes.len() as u64;let temp=o.out.join("latest.tmp");fs::write(&temp,&bytes).unwrap();// Windows readers/antivirus can briefly hold a destination handle. Retry
            // replacement without deleting the last committed snapshot.
            let dest=o.out.join("latest.json");let mut tries=0;
            loop {match fs::rename(&temp,&dest){Ok(())=>break,Err(e) if cfg!(windows)&&tries<40&&(e.kind()==std::io::ErrorKind::PermissionDenied||matches!(e.raw_os_error(),Some(32|33)))=>{tries+=1;std::thread::sleep(std::time::Duration::from_millis(25));},Err(e)=>panic!("snapshot commit failed: {e}")}}}}
            last_analysis=Some(Instant::now());
            if write_files || ending {let mut summary=serde_json::json!({"tick":tick,"intervention":&intervention,"trace":&trace,"population":snapshots.iter().map(|s|s.population).collect::<Vec<_>>(),"generation":snapshots.iter().map(|s|s.generations).collect::<Vec<_>>(),"mean_generation":snapshots.iter().map(|s|s.mean_generation).collect::<Vec<_>>(),"mean_age":snapshots.iter().map(|s|s.mean_age).collect::<Vec<_>>(),"births":snapshots.iter().map(|s|s.births).collect::<Vec<_>>(),"deaths":snapshots.iter().map(|s|s.deaths).collect::<Vec<_>>(),"immigrants":snapshots.iter().map(|s|s.immigrants).collect::<Vec<_>>(),"immigration_energy":snapshots.iter().map(|s|s.immigration_energy).collect::<Vec<_>>(),"lineages":snapshots.iter().map(|s|s.lineages).collect::<Vec<_>>(),"total_energy":snapshots.iter().map(|s|s.total_energy).collect::<Vec<_>>(),"field_energy":snapshots.iter().map(|s|s.field_energy).collect::<Vec<_>>(),"reserve_energy":snapshots.iter().map(|s|s.reserve_energy).collect::<Vec<_>>(),"density_signature":snapshots.iter().map(|s|density_signature(&s.density,o.grid)).collect::<Vec<_>>(),"hashes":snapshots.iter().map(|s|&s.state_hash).collect::<Vec<_>>(),"control_matches_twin":twin,"genomes_match_at_final":genomes,"density_distance":frame.density_distance,"resource_distance":frame.resource_distance,"wall_ticks_per_second":frame.wall_ticks_per_second});
            // Compact headless sample for offline morphology. No additional GPU readback.
            if snapshots.len()==1 {summary["morphology_points"]=serde_json::json!(snapshots[0].points.iter().map(|p|(p.slot,p.born,p.x,p.y,p.vx,p.vy)).collect::<Vec<_>>());}
            println!("{summary}");}
            analysis_cpu+=analysis_start.elapsed().as_secs_f64();
        }
        if visual.0>0 && (tick==0 || ending || pausing || last_live.map_or(true,|t|t.elapsed().as_secs_f64()>=1.0/visual.0 as f64)) {
            let t=Instant::now();let frame=live_frame(&worlds,&o,tick);
            if stream.is_some(){publish(&mut stream,2,&frame).expect("publish live frame");wire_bytes+=frame.len() as u64+5;}else{let _=commit_live(&o.out,&frame);disk_bytes+=frame.len() as u64;}perf[2]+=t.elapsed().as_secs_f64();counts[2]+=1;
            last_live=Some(Instant::now());
        }
        if pausing && pause.exists() && !ending {
            for gpu in devices.values(){gpu.device.poll(wgpu::Maintain::Wait);}
            let ack=o.out.join("paused.ack");fs::write(&ack,tick.to_string()).unwrap();
            let pause_start=Instant::now();while pause.exists()&&!o.out.join("stop.request").exists(){std::thread::sleep(std::time::Duration::from_millis(50));}
            paused_time+=pause_start.elapsed();let _=fs::remove_file(ack);visual=view_settings(&o.out);pausing=false;stop_requested=stop.exists();
        }
        // Bound in-flight submissions in headless intervals, preventing unbounded queue growth.
        if tick%32==0 {let t=Instant::now();for gpu in devices.values(){gpu.device.poll(wgpu::Maintain::Wait);}perf[3]+=t.elapsed().as_secs_f64();counts[3]+=1;}
        if ending {break;}
        if visual.1>0 {let period=std::time::Duration::from_secs_f64(1.0/visual.1 as f64);std::thread::sleep(period.saturating_sub(tick_start.elapsed()));}
    }
    let report=serde_json::json!({"ticks":final_tick,"configured_ticks":o.ticks,"worlds":worlds.len(),"capacity":o.cap,"wall_seconds":start.elapsed().saturating_sub(paused_time).as_secs_f64(),"cpu_wall_stage_seconds":{"submit":perf[0],"analytics_read_and_decode":perf[1],"live_pack_read_and_publish":perf[2],"queue_backpressure":perf[3]},"counts":counts,"live_readback_groups_per_sample":if o.legacy_live||o.ungrouped_live{worlds.len()}else{devices.len()},"live_bytes_per_slot":if o.legacy_live{392}else{48},"old_live_bytes_per_slot":392,"live_wire_format":"FLV1","analysis_json_bytes":analysis_bytes,"stream_bytes":wire_bytes,"frame_file_bytes_attempted":disk_bytes,"analysis_min_ms":o.analysis_min_ms,"record_snapshots":write_files,"final_only_files":o.final_only_files,"tick_submissions":submission_count,"analysis_encode_publish_seconds":analysis_cpu,"notes":"CPU wall intervals include GPU wait and overlap with previously submitted work; not GPU timestamp measurements. Excludes serialization of analytical snapshots and intentional speed limiting from stage sums."});
    let _=fs::write(o.out.join("performance.json"),serde_json::to_vec_pretty(&report).unwrap());
    if !all_match {std::process::exit(2);}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]fn mutation_budget_matches_width() {for hidden_size in [8,16,32,64] {let o=Opt{hidden_size,mutation_budget:0.8364,..Opt::default()};assert!((o.params(0).mutation_rate*o.parameters() as f32-0.8364).abs()<1e-6);}}
    #[test]fn clonal_initialization_preserves_positions_and_labels(){let a=Opt{initial:8,cap:16,grid:16,founder_mode:0,..Opt::default()};let b=Opt{initial:8,cap:16,grid:16,founder_mode:1,..Opt::default()};let (ca,wa,fa)=initial_state(&a);let (cb,wb,fb)=initial_state(&b);assert_eq!(bytemuck::cast_slice::<_,u8>(&ca),bytemuck::cast_slice::<_,u8>(&cb));assert_eq!(bytemuck::cast_slice::<_,u8>(&fa),bytemuck::cast_slice::<_,u8>(&fb));let n=a.genome_stride();for j in 0..8 {assert_eq!(&wb[j*n..(j+1)*n],&wa[..n]);}}
    #[test]fn initial_polarity_is_unit_and_seeded() {let o=Opt{initial:8,cap:16,grid:16,polar_signals:1,..Opt::default()};let (a,_,_)=initial_state(&o);let (b,_,_)=initial_state(&o);for (x,y) in a.iter().take(8).zip(&b) {assert!((x.polarity_x*x.polarity_x+x.polarity_y*x.polarity_y-1.0).abs()<1e-5);assert_eq!(x.polarity_x.to_bits(),y.polarity_x.to_bits());}}
    #[test]fn native_grid_layout(){let o=Opt{grid:64,native_fields:1,initial:4,cap:8,..Opt::default()};let (_,_,f)=initial_state(&o);assert_eq!(f.len(),4096+1024+64);assert!(f[4096..].iter().all(|x|x.v==[0;F]));}
    #[test]fn layout(){assert_eq!(std::mem::size_of::<Cell>(),392);assert_eq!(std::mem::size_of::<Texel>(),64);assert_eq!(P,8594);assert_eq!(std::mem::size_of::<Params>(),196);}
    #[test]fn cic_density_mass(){let o=Opt{grid:16,initial:32,cap:64,cic:1,..Opt::default()};let (_,_,f)=initial_state(&o);assert_eq!(f.iter().map(|x|x.v[1]).sum::<i32>(),32*256);assert_eq!(density_footprint(&o,15.5,15.5),[(255,64),(240,64),(15,64),(0,64)]);}
    #[test]fn same_seed(){let o=Opt{initial:8,cap:16,grid:16,..Opt::default()};let (a,b,c)=initial_state(&o);let (d,e,f)=initial_state(&o);assert_eq!(bytemuck::cast_slice::<_,u8>(&a),bytemuck::cast_slice::<_,u8>(&d));assert_eq!(b,e);assert_eq!(bytemuck::cast_slice::<_,u8>(&c),bytemuck::cast_slice::<_,u8>(&f));}
    #[test]fn shader_parses_and_validates(){for hidden_size in [8,16,32,64] {let o=Opt{hidden_size,..Opt::default()};let module=naga::front::wgsl::parse_str(&o.shader()).expect("WGSL parse");naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module).expect("WGSL validation");assert_eq!(o.genome_stride(),o.parameters()+4);}}
    #[test]fn live_pack_layout(){let mut c=Cell::zeroed();c.alive=1;c.born=7;c.founder=11;c.x=3.5;c.y=9.0;c.vx=-0.1;c.vy=0.2;c.energy=1024;c.age=4;c.generation=3;c.a[17]=-0.25;let raw:&[u32]=bytemuck::cast_slice(std::slice::from_ref(&c));let a=pack_legacy(&c);assert_eq!(a,[raw[5],raw[7],raw[6],raw[0],raw[1],raw[2],raw[3],raw[4],raw[9],raw[8],raw[93],0]);}
    #[test]fn live_shader_validates(){let m=naga::front::wgsl::parse_str(include_str!("live.wgsl")).expect("live WGSL parse");naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("live WGSL validation");}
    #[test]fn compact_initialization(){let a=Opt{initial:8,cap:16,grid:16,hidden_size:64,..Opt::default()};let b=Opt{initial:8,cap:16,grid:16,hidden_size:16,weight_index:8576,..Opt::default()};let (ca,wa,fa)=initial_state(&a);let (cb,wb,fb)=initial_state(&b);assert_eq!(bytemuck::cast_slice::<_,u8>(&ca),bytemuck::cast_slice::<_,u8>(&cb));assert_eq!(bytemuck::cast_slice::<_,u8>(&fa),bytemuck::cast_slice::<_,u8>(&fb));assert_eq!(wa.len(),16*8598);assert_eq!(wb.len(),16*1398);assert_eq!(b.resolved_weight(),1376);}
    #[test]fn neural_parameter_layout(){assert_eq!(H*(I+H+1)+O*H,8576);assert_eq!(8576+O-1,P-1);}
    #[test]fn trace_defaults(){let t=Trace::default();assert!(t.first_neural.is_none());assert!(t.ab_state_equal.is_none());}
    #[test]fn metric(){assert_eq!(distance(&[1,0],&[0,1]),1.0);assert_eq!(distance(&[0,0],&[0,0]),0.0);}
}
