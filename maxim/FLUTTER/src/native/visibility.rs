//! Optional renderer-only compaction. No simulation mutation or count readback.
use super::{FrameUniforms, images_along_axis, pixels_per_world, tissue_fill_lod};
use wgpu::{Buffer, BufferUsages as Usage, Device};

const SOURCE: &str = include_str!("shaders/visibility.wgsl");

pub(super) struct Visibility {
    pub ids: Buffer,
    pub args: Buffer,
    params: Buffer,
    group: wgpu::BindGroup,
    stages: [wgpu::ComputePipeline; 3],
    blocks: u32,
}

impl Visibility {
    pub fn new(device: &Device, cells: &Buffer, cap: u32) -> Result<Self, String> {
        let blocks = cap.div_ceil(128);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        let params = buffer("visibility params", 32, Usage::UNIFORM | Usage::COPY_DST);
        let ids = buffer("visible slots", 4 * u64::from(1 + cap + 5 * blocks), Usage::STORAGE | Usage::COPY_SRC);
        let args = buffer("visible draw", 16, Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC);
        let entries = [0,1,2,3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 0 { wgpu::BufferBindingType::Uniform }
                    else { wgpu::BufferBindingType::Storage { read_only: binding == 1 } },
                has_dynamic_offset: false, min_binding_size: None,
            }, count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visibility"), entries: &entries,
        });
        let buffers = [&params, cells, &ids, &args];
        let bindings = [0,1,2,3].map(|binding| wgpu::BindGroupEntry {
            binding, resource: buffers[binding as usize].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visibility"), layout: &layout, entries: &bindings,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("visibility"), source: wgpu::ShaderSource::Wgsl(SOURCE.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visibility"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let stages = ["classify", "prefix", "scatter"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name), layout: Some(&pl), module: &module, entry_point: Some(name),
                compilation_options: Default::default(), cache: None,
            })
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) { return Err(e.to_string()); }
        Ok(Self { ids, args, params, group, stages, blocks })
    }

    pub fn encode(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, f: &FrameUniforms) -> u32 {
        let u = &f.base;
        let ppw = pixels_per_world(f);
        let period = u.world_size * ppw;
        // Bound halo, stable subpixel core, peer macro and Voronoi support.
        let half = (u.splat_radius_cells * u.cell_diameter_texels * ppw)
            .max(if tissue_fill_lod(f) > 0.001 { 1.5 * f.mean_spacing * ppw } else { 0.0 })
            .max(super::MACRO_HALF_CELLS * u.cell_diameter_texels * ppw)
            .max(f.halo_radius * ppw)
            .max((f.mean_spacing * 0.42 * ppw).max(0.32 * u.viewport_w.min(u.viewport_h) / 640.0) * 1.6)
            .max(super::MACRO_MIN_HALF_PX * f.px_scale) + f.px_scale + 1.0;
        let nx = images_along_axis(u.viewport_w, half, period);
        let ny = images_along_axis(u.viewport_h, half, period);
        let words = [u.cam_cx.to_bits(), u.cam_cy.to_bits(),
            ((u.viewport_w * 0.5 + half) / ppw).to_bits(),
            ((u.viewport_h * 0.5 + half) / ppw).to_bits(),
            u.world_size.to_bits(), u.max_cells, nx * ny, self.blocks];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&words));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ordered visibility"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group, &[]);
        for (stage, groups) in self.stages.iter().zip([self.blocks, 1, self.blocks]) {
            pass.set_pipeline(stage);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        nx
    }
}

#[test]
fn validate_visibility_shader() {
    let m = naga::front::wgsl::parse_str(SOURCE).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SOURCE)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all())
        .validate(&m).unwrap();
}
