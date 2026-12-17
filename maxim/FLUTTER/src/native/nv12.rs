//! Portable GPU color conversion. Staged output, not external-memory interop.
use std::borrow::Cow;
pub(super) fn row(w:u32)->u32 { (w+3)&!3 }
pub(super) fn size(w:u32,h:u32)->u64 { u64::from(row(w))*u64::from(h+h/2) }
pub(super) fn supported(w:u32,h:u32)->bool { w>=2 && h>=2 && w%2==0 && h%2==0 }
pub(super) struct Converter { pipeline:wgpu::ComputePipeline, bind:wgpu::BindGroup, buffer:wgpu::Buffer }
impl Converter {
    pub fn new(device:&wgpu::Device, view:&wgpu::TextureView,w:u32,h:u32)->Result<Self,String> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("NV12 pack"),source:wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("shaders/nv12.wgsl")))});
        let layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("NV12 pack"),entries:&[
            wgpu::BindGroupLayoutEntry{binding:0,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Texture{sample_type:wgpu::TextureSampleType::Float{filterable:false},view_dimension:wgpu::TextureViewDimension::D2,multisampled:false},count:None},
            wgpu::BindGroupLayoutEntry{binding:1,visibility:wgpu::ShaderStages::COMPUTE,ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Storage{read_only:false},has_dynamic_offset:false,min_binding_size:None},count:None},
        ]});
        let pipeline_layout=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:Some("NV12 pack"),bind_group_layouts:&[&layout],push_constant_ranges:&[]});
        let pipeline=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("NV12 pack"),layout:Some(&pipeline_layout),module:&module,entry_point: Some("pack_nv12"), compilation_options: Default::default(), cache: None, });
        let buffer=device.create_buffer(&wgpu::BufferDescriptor{label:Some("packed NV12"),size:size(w,h),usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let bind=device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("NV12 pack"),layout:&layout,entries:&[
            wgpu::BindGroupEntry{binding:0,resource:wgpu::BindingResource::TextureView(view)},
            wgpu::BindGroupEntry{binding:1,resource:buffer.as_entire_binding()},
        ]});
        match pollster::block_on(device.pop_error_scope()) { Some(e)=>Err(e.to_string()),None=>Ok(Self{pipeline,bind,buffer}) }
    }
    pub fn encode(&self,enc:&mut wgpu::CommandEncoder,dst:&wgpu::Buffer,w:u32,h:u32){
        {let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("NV12 conversion"),timestamp_writes:None});
         pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,&self.bind,&[]);
         pass.dispatch_workgroups((row(w)/4+15)/16,(h/2+7)/8,1);}
        enc.copy_buffer_to_buffer(&self.buffer,0,dst,0,size(w,h));
    }
}
#[cfg(test)]
#[test]
fn nv12_layout_and_shader(){
    assert_eq!(row(1526),1528);assert_eq!(size(1526,1080),2475360);
    assert!(!supported(1525,1080));assert!(supported(1526,1080));
    let module=naga::front::wgsl::parse_str(include_str!("shaders/nv12.wgsl")).unwrap();
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module).unwrap();
}

#[cfg(test)]
#[test]
#[ignore = "requires native GPU"]
fn nv12_gpu_color_bars_and_tail(){
    let instance=wgpu::Instance::default();
    let adapter=pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("adapter");
    let (device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor{label:Some("NV12 test"),required_features:wgpu::Features::empty(),required_limits:wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::Performance, },None)).unwrap();
    let extent=wgpu::Extent3d{width:6,height:2,depth_or_array_layers:1};
    let tex=device.create_texture(&wgpu::TextureDescriptor{label:Some("NV12 bars"),size:extent,mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST,view_formats:&[]});
    let rgb=[255u8,0,0,255,255,0,0,255,0,255,0,255,0,255,0,255,0,0,255,255,0,0,255,255].repeat(2);
    queue.write_texture(wgpu::TexelCopyTextureInfo{texture:&tex,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},&rgb,wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(24),rows_per_image:Some(2)},extent);
    let converter=Converter::new(&device,&tex.create_view(&Default::default()),6,2).unwrap();
    let staging=device.create_buffer(&wgpu::BufferDescriptor{label:None,size:size(6,2),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut enc=device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label:None});converter.encode(&mut enc,&staging,6,2);queue.submit(Some(enc.finish()));
    let(tx,rx)=std::sync::mpsc::channel();staging.slice(..).map_async(wgpu::MapMode::Read,move|r|{let _=tx.send(r);});device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let mapped=staging.slice(..).get_mapped_range();
    // width=6 tests the partial 32-bit group; padding is a repeated blue pixel.
    let expected=[63u8,63,173,173,32,32,32,32,63,63,173,173,32,32,32,32,102,240,42,26,240,118,240,118];
    for (a,b) in mapped.iter().zip(expected) {assert!(a.abs_diff(b)<=1,"got {a}, expected {b}");}
    drop(mapped);staging.unmap();
}
