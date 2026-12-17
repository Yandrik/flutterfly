//! Explicit final-state GPU spatial reduction, no default allocation/dispatch.
use super::*;
use std::io::{BufWriter, Write};
const WIDTH:u32=256;
const BYTES:u64=WIDTH as u64*WIDTH as u64*24;
const SHADER:&str=include_str!("evaluation_map.wgsl");

fn extract(w:&World,o:&Opt)->Vec<u8> {
    let gpu=&w.gpu;
    let cfg=gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:Some("evaluation map config"),contents:bytemuck::cast_slice(&[o.grid,o.cap,(o.cell_stride()/4) as u32,WIDTH]),
        usage:wgpu::BufferUsages::UNIFORM,
    });
    let bins=gpu.zero_storage("evaluation map bins",BYTES);
    let entries:Vec<_>=(0..3).map(|binding|wgpu::BindGroupLayoutEntry {
        binding,visibility:wgpu::ShaderStages::COMPUTE,
        ty:wgpu::BindingType::Buffer {ty:if binding==0 {wgpu::BufferBindingType::Uniform} else {wgpu::BufferBindingType::Storage{read_only:binding==1}},has_dynamic_offset:false,min_binding_size:None},count:None,
    }).collect();
    let layout=gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("evaluation map"),entries:&entries});
    let pl=gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:None,bind_group_layouts:&[&layout],push_constant_ranges:&[]});
    let module=gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("evaluation map"),source:wgpu::ShaderSource::Wgsl(SHADER.into())});
    let scatter=gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("bin cells"),layout:Some(&pl),module:&module,entry_point: Some("bin_cells"), compilation_options: Default::default(), cache: None, });
    let resolve=gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("resolve bins"),layout:Some(&pl),module:&module,entry_point: Some("resolve_bins"), compilation_options: Default::default(), cache: None, });
    let bind=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&layout,entries:&[
        wgpu::BindGroupEntry{binding:0,resource:cfg.as_entire_binding()},
        wgpu::BindGroupEntry{binding:1,resource:w.cells.as_entire_binding()},
        wgpu::BindGroupEntry{binding:2,resource:bins.as_entire_binding()},
    ]});
    let mut enc=gpu.device.create_command_encoder(&Default::default());
    enc.clear_buffer(&bins,0,None);
    for (pipeline,count) in [(&scatter,o.cap),(&resolve,WIDTH*WIDTH)] {
        let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("evaluation map"),timestamp_writes:None});
        pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(count.div_ceil(WORKGROUP),1,1);
    }
    gpu.queue.submit(Some(enc.finish()));
    gpu.read(&bins,BYTES)
}

pub(super) fn save(path:&std::path::Path,w:&World,o:&Opt,tick:u32)->std::io::Result<()> {
    let bytes=extract(w,o);
    let mut out=BufWriter::new(fs::File::create_new(path)?);
    out.write_all(b"FLE1")?;
    for n in [WIDTH,WIDTH,tick,o.grid,24] {out.write_all(&n.to_le_bytes())?;}
    out.write_all(&bytes)?;out.flush()
}
#[cfg(test)]
#[test]
fn evaluation_map_shader_validates() {
    let m=naga::front::wgsl::parse_str(SHADER).expect("evaluation map WGSL parse");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("evaluation map WGSL validate");
}

#[cfg(test)]
#[test]
#[ignore = "requires native GPU"]
fn native_evaluation_map() {
    let instance=wgpu::Instance::default();
    let adapters=instance.enumerate_adapters(wgpu::Backends::all());
    let index=std::env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    let o=Opt{grid:24,initial:2,cap:8,hidden_size:8,..Opt::default()};
    let (mut cells,weights,fields)=initial_state(&o);
    for i in 0..2 {cells[i].x=0.25;cells[i].y=0.25;cells[i].vx=if i==0 {0.125}else{-0.125};cells[i].vy=0.0;cells[i].energy=1024*(i as u32+1);}
    let w=World::new(Arc::new(Gpu::new(&adapters[index],&o)),&o,"map",&cells,&weights,&fields);
    let before=w.read_cells_canonical(&o);let bytes=extract(&w,&o);let after=w.read_cells_canonical(&o);
    assert_eq!(before,after);
    let bin=(2*WIDTH+2) as usize*24;
    let vals:Vec<u32>=bytes[bin..bin+24].chunks_exact(4).map(|p|u32::from_le_bytes(p.try_into().unwrap())).collect();
    assert_eq!(vals,vec![2,0,0,256,768,1]);
    assert_eq!(bytes.chunks_exact(24).map(|p|u32::from_le_bytes(p[..4].try_into().unwrap())).sum::<u32>(),2);
}
