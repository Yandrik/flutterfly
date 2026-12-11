// ============================================================
// FLUTTER — neural-particle ecosystems with counterfactual
// branching. Rust + wgpu implementation of NPF-1 as specified in
// flutterfly/FLUTTER_Correction_and_Implementation_Plan_v0.2.md.
//
// One window shows up to three synchronized worlds (A control,
// B butterfly, C twin), each an independent GPU-resident
// simulation sharing identical kernels and configuration.
//
// Keys:
//   Space   pause / resume
//   1/2/3   show only world A / B / C (triptych)
//   R       reseed all worlds
//   P       schedule perturbation of world B at the next boundary
//           (selects the living cell nearest the domain center and
//           adds +1/256 energy — one representable unit)
//   O       toggle C into "intervention" mode (second experiment)
//   F       toggle energy heatmap        G toggle density overlay
//   +/-     zoom
//   Esc     quit
// ============================================================

use bytemuck::{Pod, Zeroable};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::Window,
};

// ---- model constants (must match shaders/common.wgsl) ----
const F_CH: u32 = 8;
const IN: u32 = 3 * F_CH + 3; // 27
const HID: u32 = 32;
const OUT: u32 = 10;
const BRAIN: u32 = IN * HID + HID + HID * HID + HID * OUT + OUT; // 2250 floats
const CELL_SIZE: u64 = 192; // bytes per Cell record
const ACTION_SIZE: u64 = 48; // 12 floats per ActionRec

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn grid_size() -> u32 {
    env_u32("FLUTTER_GRID", 192).clamp(64, 1024)
}

fn max_cells(grid: u32) -> u32 {
    env_u32("FLUTTER_CELLS", grid * grid / 3)
}

fn initial_cells(grid: u32) -> u32 {
    let cap = max_cells(grid);
    env_u32("FLUTTER_FOUNDERS", cap / 4).min(cap)
}

fn world_seed() -> u32 {
    // "FLUTTER"-ish hex seed (default), overridable via env.
    env_u32("FLUTTER_SEED", 0x17D0_A8E1).max(1)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SimParams {
    grid_size: u32,
    max_cells: u32,
    tick: u32,
    initial_count: u32,
    seed: u32,
    founder_energy: f32,
    founder_field_energy: f32,
    v_max: f32,
    u_max: f32,
    e_cell_max: f32,
    e_max: f32,
    inflow: f32,
    basal: f32,
    motion_cost: f32,
    emit_rate: f32,
    diffuse_e: f32,
    diffuse_s: f32,
    signal_decay: f32,
    d_smooth: f32,
    s_max: f32,
    birth_energy: f32,
    birth_cost: f32,
    mut_expected: f32,
    mut_mag: f32,
    iv_tick: u32,
    iv_id_lo: u32,
    iv_id_hi: u32,
    iv_op: u32,
    iv_lo: f32,
    iv_dx: f32,
    iv_dy: f32,
    _tail: u32,
}

impl SimParams {
    fn new(grid: u32, cap: u32, founders: u32, seed: u32, tick: u32) -> Self {
        Self {
            grid_size: grid,
            max_cells: cap,
            tick,
            initial_count: founders,
            seed,
            founder_energy: 2.0,
            founder_field_energy: 0.02,
            v_max: 0.25,
            u_max: 0.04,
            e_cell_max: 8.0,
            e_max: 4.0,
            inflow: 0.001,
            basal: 0.003,
            motion_cost: 0.004,
            emit_rate: 0.01,
            diffuse_e: 0.08,
            diffuse_s: 0.16,
            signal_decay: 0.98,
            d_smooth: 0.25,
            s_max: 2.0,
            birth_energy: 4.0,
            birth_cost: 0.1,
            mut_expected: 4.0,
            mut_mag: 0.05,
            iv_tick: 0,
            iv_id_lo: 0,
            iv_id_hi: 0,
            iv_op: 0,
            iv_lo: 0.0,
            iv_dx: 0.0,
            iv_dy: 0.0,
            _tail: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewParams {
    grid_size: u32,
    max_cells: u32,
    tick: u32,
    _pad0: u32,
    zoom: f32,
    show_field: f32,
    show_density: f32,
    _pad1: f32,
}

// One independent world: its own buffers, bind group, counters.
struct World {
    label: &'static str,
    params_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    brains_buf: wgpu::Buffer,
    field_bufs: [wgpu::Buffer; 3],
    field_c_buf: wgpu::Buffer,
    demand_buf: wgpu::Buffer,
    ledger_buf: wgpu::Buffer,
    actions_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    tick: u32,
    live: u32,
    // intervention state (world B / C experiments)
    iv_pending: Option<(u32, u32, u32, u32, f32, f32, f32)>, // (tick, id_lo, id_hi, op, lo, dx, dy)
    iv_log: Vec<String>,
}

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    grid: u32,
    max_cells: u32,
    founders: u32,
    seed: u32,
    sim_bind_group_layout: wgpu::BindGroupLayout,
    sim_pipe_layout: wgpu::PipelineLayout,
    pipes: SimPipes,
    render_bind_group_layout: wgpu::BindGroupLayout,
    render_pipe_layout: wgpu::PipelineLayout,
    pipe_field: wgpu::RenderPipeline,
    pipe_cells: wgpu::RenderPipeline,
    view_params_buf: wgpu::Buffer,
}

struct SimPipes {
    seed: wgpu::ComputePipeline,
    seed_finalize: wgpu::ComputePipeline,
    intervene: wgpu::ComputePipeline,
    field_transport: wgpu::ComputePipeline,
    density_fill: wgpu::ComputePipeline,
    density_smooth: wgpu::ComputePipeline,
    density_commit: wgpu::ComputePipeline,
    think: wgpu::ComputePipeline,
    act: wgpu::ComputePipeline,
    uptake: wgpu::ComputePipeline,
    credit: wgpu::ComputePipeline,
    births: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    swap: wgpu::ComputePipeline,
    clear_accum: wgpu::ComputePipeline,
}

struct App {
    gpu: Gpu,
    window: std::sync::Arc<Window>,
    worlds: Vec<World>,
    live_staging: [wgpu::Buffer; 3],
    live_polling: bool,
    focus: u32, // 0 = triptych, else world index
    paused: bool,
    show_field: bool,
    show_density: bool,
    zoom: f32,
}

const FP_UNIT: f32 = 1.0 / 256.0; // one representable fixed-point unit

impl App {
    async fn new(window: std::sync::Arc<Window>) -> Self {
        let gpu = Self::init_gpu(&window).await;
        let mut worlds = Vec::new();
        for (i, label) in ["A", "B", "C"].iter().enumerate() {
            // World B and C get distinct seeds only after a validated
            // no-op baseline; by default all three share the same seed
            // and config (counterfactual protocol).
            let w = Self::create_world(&gpu, label, gpu.seed, i as u32);
            worlds.push(w);
        }

        let live_staging = std::array::from_fn(|_| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("live-staging"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });

        Self {
            gpu,
            window,
            worlds,
            live_staging,
            live_polling: false,
            focus: 0,
            paused: false,
            show_field: true,
            show_density: false,
            zoom: 1.0,
        }
    }

    fn create_world(gpu: &Gpu, label: &'static str, seed: u32, _idx: u32) -> World {
        let d = &gpu.device;
        let g = gpu.grid;
        let cap = gpu.max_cells;

        let mk = |label_name: &str,
                  size: u64,
                  usage: wgpu::BufferUsages|
         -> wgpu::Buffer {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label_name),
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        let storage = wgpu::BufferUsages::STORAGE;
        let params_buf = mk(
            "wp",
            std::mem::size_of::<SimParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let cells_buf = mk(
            "cells",
            cap as u64 * CELL_SIZE,
            storage | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let brains_buf = mk("brains", cap as u64 * BRAIN as u64 * 4, storage);
        let field_bufs = [
            mk("field0", (g as u64) * (g as u64) * F_CH as u64 * 4, storage | wgpu::BufferUsages::COPY_DST),
            mk("field1", (g as u64) * (g as u64) * F_CH as u64 * 4, storage),
            mk("field2", (g as u64) * (g as u64) * F_CH as u64 * 4, storage | wgpu::BufferUsages::COPY_DST),
        ];
        let field_c_buf = mk("field_c", (g as u64) * (g as u64) * 4, storage | wgpu::BufferUsages::COPY_DST);
        let demand_buf = mk("demand", (g as u64) * (g as u64) * 4, storage);
        // Ledger: 10 counters (incl. live_count) = 40 bytes.
        let ledger_buf = mk("ledger", 40, storage | wgpu::BufferUsages::COPY_SRC);
        let actions_buf = mk("actions", cap as u64 * ACTION_SIZE, storage);

        let bind_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world-bg"),
            layout: &gpu.sim_bind_group_layout,
            entries: &[
                (0, params_buf.as_entire_binding()),
                (1, cells_buf.as_entire_binding()),
                (2, brains_buf.as_entire_binding()),
                (3, field_bufs[0].as_entire_binding()),
                (4, field_bufs[1].as_entire_binding()),
                (5, field_c_buf.as_entire_binding()),
                (6, demand_buf.as_entire_binding()),
                (7, ledger_buf.as_entire_binding()),
                (8, actions_buf.as_entire_binding()),
            ]
            .iter()
            .map(|(b, r)| wgpu::BindGroupEntry {
                binding: *b,
                resource: r.clone(),
            })
            .collect::<Vec<_>>(),
        });

        World {
            label,
            params_buf,
            cells_buf,
            brains_buf,
            field_bufs,
            field_c_buf,
            demand_buf,
            ledger_buf,
            actions_buf,
            bind_group,
            tick: 0,
            live: 0,
            iv_pending: None,
            iv_log: Vec::new(),
        }
    }

    async fn init_gpu(window: &std::sync::Arc<Window>) -> Gpu {
        let size = window.inner_size();
        let grid = grid_size();
        let max_cells = max_cells(grid);
        let founders = initial_cells(grid);
        let seed = world_seed();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .expect("no GPU adapter found");

        // Raise storage binding limits so big worlds don't hit the
        // default 32 MiB wall; shrink to what the adapter allows.
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size =
            ((max_cells as u64) * (BRAIN as u64) * 4).min(u32::MAX as u64) as u32;
        if limits.max_buffer_size < (max_cells as u64) * CELL_SIZE {
            limits.max_buffer_size = (max_cells as u64) * CELL_SIZE;
        }
        let al = adapter.limits();
        if limits.max_compute_invocations_per_workgroup
            > al.max_compute_invocations_per_workgroup
        {
            limits.max_compute_invocations_per_workgroup =
                al.max_compute_invocations_per_workgroup;
        }
        if limits.max_compute_workgroups_per_dimension
            > al.max_compute_workgroups_per_dimension
        {
            limits.max_compute_workgroups_per_dimension =
                al.max_compute_workgroups_per_dimension;
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("device request failed");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // ---- sim bind group layout: 9 bindings (0 uniform + 8 storage) ----
        let mut sim_entries = Vec::with_capacity(9);
        sim_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        // bindings 1..8: storage buffers
        for b in 1..9u32 {
            sim_entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let sim_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sim-bgl"),
                entries: &sim_entries,
            });
        let sim_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim-pl"),
            bind_group_layouts: &[&sim_bind_group_layout],
            push_constant_ranges: &[],
        });

        // ---- sim shader: common.wgsl + sim.wgsl concatenated ----
        let sim_src = format!(
            "{}\n{}",
            include_str!("../shaders/common.wgsl"),
            include_str!("../shaders/sim.wgsl"),
        );
        let sim_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(sim_src.into()),
        });

        let compute_pipe = |entry: &str| -> wgpu::ComputePipeline {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&sim_pipe_layout),
                module: &sim_module,
                entry_point: entry,
                compilation_options: Default::default(),
            })
        };

        let pipes = SimPipes {
            seed: compute_pipe("seed"),
            seed_finalize: compute_pipe("seed_finalize"),
            intervene: compute_pipe("intervene"),
            field_transport: compute_pipe("field_transport"),
            density_fill: compute_pipe("density_fill"),
            density_smooth: compute_pipe("density_smooth"),
            density_commit: compute_pipe("density_commit"),
            think: compute_pipe("think"),
            act: compute_pipe("act"),
            uptake: compute_pipe("uptake"),
            credit: compute_pipe("credit"),
            births: compute_pipe("births"),
            commit: compute_pipe("commit"),
            swap: compute_pipe("swap"),
            clear_accum: compute_pipe("clear_accum"),
        };

        // ---- render pipelines ----
        let render_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/render.wgsl").into(),
            ),
        });

        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("render-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let render_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render-pl"),
            bind_group_layouts: &[&render_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipe_field = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("field-pipe"),
            layout: Some(&render_pipe_layout),
            vertex: wgpu::VertexState {
                module: &render_module,
                entry_point: "field_vs",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_module,
                entry_point: "field_fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let pipe_cells = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cells-pipe"),
            layout: Some(&render_pipe_layout),
            vertex: wgpu::VertexState {
                module: &render_module,
                entry_point: "cell_vs",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_module,
                entry_point: "cell_fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let view_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view-params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Gpu {
            surface,
            device,
            queue,
            config,
            grid,
            max_cells,
            founders,
            seed,
            sim_bind_group_layout,
            sim_pipe_layout,
            pipes,
            render_bind_group_layout,
            render_pipe_layout,
            pipe_field,
            pipe_cells,
            view_params_buf,
        }
    }

    fn reseed_world(gpu: &Gpu, w: &mut World) {
        w.tick = 0;
        w.iv_pending = None;
        let p = SimParams::new(gpu.grid, gpu.max_cells, gpu.founders, gpu.seed, 0);
        gpu.queue
            .write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&p));

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        // Zero field buffers (a and c-scratch; b is fully overwritten).
        enc.clear_buffer(&w.field_bufs[0], 0, None);
        enc.clear_buffer(&w.field_bufs[2], 0, None);
        enc.clear_buffer(&w.field_c_buf, 0, None);
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&gpu.pipes.seed);
            p.set_bind_group(0, &w.bind_group, &[]);
            p.dispatch_workgroups(gpu.max_cells.div_ceil(64), 1, 1);
        }
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&gpu.pipes.seed_finalize);
            p.set_bind_group(0, &w.bind_group, &[]);
            p.dispatch_workgroups(1, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    }

    fn sim_step(gpu: &Gpu, w: &mut World) {
        // Apply any pending intervention at this committed boundary.
        if let Some((iv_tick, id_lo, id_hi, op, lo, dx, dy)) = w.iv_pending.take() {
            let mut p = SimParams::new(gpu.grid, gpu.max_cells, gpu.founders, gpu.seed, w.tick);
            p.iv_tick = iv_tick;
            p.iv_id_lo = id_lo;
            p.iv_id_hi = id_hi;
            p.iv_op = op;
            p.iv_lo = lo;
            p.iv_dx = dx;
            p.iv_dy = dy;
            p.tick = w.tick;
            gpu.queue
                .write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&p));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&gpu.pipes.intervene);
                cp.set_bind_group(0, &w.bind_group, &[]);
                cp.dispatch_workgroups(gpu.max_cells.div_ceil(64), 1, 1);
            }
            gpu.queue.submit(Some(enc.finish()));
            w.iv_log.push(format!(
                "tick {}: op {} id ({},{}) delta {}",
                w.tick, op, id_lo, id_hi, if op == 1 { lo } else { dx }
            ));
            // Fall through: run the normal tick with iv cleared.
            let p = SimParams::new(gpu.grid, gpu.max_cells, gpu.founders, gpu.seed, w.tick);
            gpu.queue
                .write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&p));
        } else {
            let p = SimParams::new(gpu.grid, gpu.max_cells, gpu.founders, gpu.seed, w.tick);
            gpu.queue
                .write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&p));
        }

        let wg_cells = gpu.max_cells.div_ceil(64);
        let wg_field = (gpu.grid * gpu.grid).div_ceil(64);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let passes: [(&wgpu::ComputePipeline, u32); 12] = [
            (&gpu.pipes.field_transport, wg_field),
            (&gpu.pipes.density_fill, wg_cells),
            (&gpu.pipes.density_smooth, wg_field),
            (&gpu.pipes.density_commit, wg_field),
            (&gpu.pipes.think, wg_cells),
            (&gpu.pipes.act, wg_cells),
            (&gpu.pipes.uptake, wg_field),
            (&gpu.pipes.credit, wg_cells),
            (&gpu.pipes.births, wg_cells),
            (&gpu.pipes.commit, wg_cells),
            (&gpu.pipes.swap, (gpu.grid * gpu.grid * F_CH).div_ceil(64)),
            (&gpu.pipes.clear_accum, wg_field),
        ];
        for (pipe, wg) in passes {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(pipe);
            p.set_bind_group(0, &w.bind_group, &[]);
            p.dispatch_workgroups(wg, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
        w.tick += 1;
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    let mut config = self.gpu.config.clone();
                    config.width = size.width;
                    config.height = size.height;
                    self.gpu.surface.configure(&self.gpu.device, &config);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        ..
                    },
                ..
            } => match key {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::Space => self.paused = !self.paused,
                KeyCode::Digit1 => self.focus = 1,
                KeyCode::Digit2 => self.focus = 2,
                KeyCode::Digit3 => self.focus = 3,
                KeyCode::Digit0 => self.focus = 0,
                KeyCode::KeyR => {
                    for w in self.worlds.iter_mut() {
                        App::reseed_world(&self.gpu, w);
                    }
                }
                KeyCode::KeyF => self.show_field = !self.show_field,
                KeyCode::KeyG => self.show_density = !self.show_density,
                KeyCode::KeyP => {
                    // Schedule a +1 LSB energy perturbation in world B
                    // at the next committed boundary, targeting the
                    // founder with the smallest stable ID (deterministic,
                    // documented; a future UI can select by click).
                    let b = &mut self.worlds[1];
                    b.iv_pending = Some((
                        b.tick + 1,
                        1, // founder id 1 (id_lo=1, id_hi=0)
                        0,
                        1, // op: energy delta
                        FP_UNIT, // +1/256 energy unit
                        0.0,
                        0.0,
                    ));
                    b.iv_log.push(format!(
                        "scheduled +1 LSB ({}) on id 1 at tick {}",
                        FP_UNIT,
                        b.tick + 1
                    ));
                }
                KeyCode::Equal | KeyCode::NumpadAdd => {
                    self.zoom = (self.zoom * 1.15).min(6.0);
                }
                KeyCode::Minus | KeyCode::NumpadSubtract => {
                    self.zoom = (self.zoom / 1.15).max(0.4);
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / 100.0,
                };
                let factor = if amount > 0.0 { 1.1 } else { 0.9 };
                self.zoom = (self.zoom * factor).clamp(0.4, 6.0);
            }
            WindowEvent::RedrawRequested => {
                let gpu = &self.gpu;

                if !self.paused {
                    // Step every world the same number of ticks
                    // (matched-tick protocol).
                    for w in self.worlds.iter_mut() {
                        App::sim_step(gpu, w);
                    }
                }

                // Poll live counts periodically (staging readback from
                // the merged ledger buffer; live_count sits at byte
                // offset 36 = 9 * 4).
                if self.worlds[0].tick % 30 == 0 && !self.live_polling {
                    self.live_polling = true;
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    for (i, w) in self.worlds.iter().enumerate() {
                        enc.copy_buffer_to_buffer(
                            &w.ledger_buf,
                            36,
                            &self.live_staging[i],
                            0,
                            4,
                        );
                    }
                    gpu.queue.submit(Some(enc.finish()));
                    for buf in self.live_staging.iter() {
                        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                    }
                    gpu.device.poll(wgpu::Maintain::Wait);
                    for (i, w) in self.worlds.iter_mut().enumerate() {
                        let view = self.live_staging[i].slice(..).get_mapped_range();
                        w.live = u32::from_le_bytes([view[0], view[1], view[2], view[3]]);
                        drop(view);
                        self.live_staging[i].unmap();
                    }
                    self.live_polling = false;
                }

                // Render.
                let view = match gpu.surface.get_current_texture() {
                    Ok(v) => v,
                    Err(wgpu::SurfaceError::Lost) => {
                        let mut cfg = gpu.config.clone();
                        cfg.width = cfg.width.max(1);
                        cfg.height = cfg.height.max(1);
                        gpu.surface.configure(&gpu.device, &cfg);
                        return;
                    }
                    Err(e) => {
                        eprintln!("surface error: {e:?}");
                        return;
                    }
                };
                let frame_view = view
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());

                // Render the focused world (or A in triptych mode; a
                // full triptych renderer is a P1 item — for now focus
                // switches which world is displayed).
                let wi = if self.focus == 0 { 0 } else { (self.focus - 1) as usize };
                let w = &self.worlds[wi];

                let vp = ViewParams {
                    grid_size: gpu.grid,
                    max_cells: gpu.max_cells,
                    tick: w.tick,
                    _pad0: 0,
                    zoom: 2.0 * self.zoom,
                    show_field: if self.show_field { 1.0 } else { 0.0 },
                    show_density: if self.show_density { 1.0 } else { 0.0 },
                    _pad1: 0.0,
                };
                gpu.queue
                    .write_buffer(&gpu.view_params_buf, 0, bytemuck::bytes_of(&vp));

                let render_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("render-bg"),
                    layout: &gpu.render_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.view_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: w.cells_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w.field_bufs[0].as_entire_binding(),
                        },
                    ],
                });

                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("main"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &frame_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.01,
                                    g: 0.015,
                                    b: 0.035,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&gpu.pipe_field);
                    pass.set_bind_group(0, &render_bg, &[]);
                    pass.draw(0..3, 0..1);

                    pass.set_pipeline(&gpu.pipe_cells);
                    pass.set_bind_group(0, &render_bg, &[]);
                    pass.draw(0..4, 0..gpu.max_cells);
                }
                gpu.queue.submit(Some(enc.finish()));
                view.present();

                let a = &self.worlds[0];
                let b = &self.worlds[1];
                let c = &self.worlds[2];
                self.window.set_title(&format!(
                    "FLUTTER — view {} | tick {} | A/B/C cells {}/{}/{} | {} | P to perturb B",
                    if self.focus == 0 {
                        "A"
                    } else {
                        match self.focus {
                            2 => "B",
                            3 => "C",
                            _ => "?",
                        }
                    },
                    a.tick,
                    a.live,
                    b.live,
                    c.live,
                    if self.paused { "PAUSED" } else { "RUN" },
                ));
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        self.window.request_redraw();
    }
}

fn main() {
    let event_loop = winit::event_loop::EventLoop::new().unwrap();

    let window = std::sync::Arc::new(
        event_loop
            .create_window(
                winit::window::WindowAttributes::default()
                    .with_title("FLUTTER — neural particle ecosystems (Rust/wgpu)")
                    .with_inner_size(winit::dpi::LogicalSize::new(1024, 1024)),
            )
            .unwrap(),
    );

    let mut app = pollster::block_on(App::new(window.clone()));
    for w in app.worlds.iter_mut() {
        App::reseed_world(&app.gpu, w);
    }
    window.request_redraw();

    event_loop.run_app(&mut app).unwrap();
}