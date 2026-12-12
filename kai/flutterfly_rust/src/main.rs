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
use std::io::{Read as _, Write as _};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

// ---- model constants (must match shaders/common.wgsl) ----
const F_CH: u32 = 8;
const IN: u32 = 3 * F_CH + 3; // 27
const HID: u32 = 32;
const OUT: u32 = 10;
const BRAIN: u32 = IN * HID + HID + HID * HID + HID * OUT + OUT; // 2250 floats
const NT: u32 = 5; // number of traits (cell_specifications_final.md)
// The spec's ATP economy (production 71, upkeep 10-30, kill 100,
// divide 350) is scaled to the existing field-energy scale so both
// economies coexist on one ATP pool. 0.02 keeps spec numbers at a
// readable magnitude while fitting e_cell_max = 8.
const ATP_SCALE: f32 = 0.02;
const CELL_SIZE: u64 = 288; // bytes per Cell record (28 scalars + 32 hidden
                            // + 5 traits + 4 bind slots + pad = 288, 32-byte
                            // aligned; must match shaders/common.wgsl struct Cell)
const ACTION_SIZE: u64 = 64; // 16 floats per ActionRec (12 base + spec eligibility)

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn grid_size() -> u32 {
    env_u32("FLUTTER_GRID", 192).clamp(64, 1024)
}

// Cached at startup so the API can report the domain size without
// re-reading the environment.
static GRID_N: AtomicU32 = AtomicU32::new(0);

fn grid_n() -> u32 {
    GRID_N.load(Ordering::Relaxed)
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
    _hdr_pad: u32,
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
    e_norm: f32,          // sensor normalization bound for E channel
    // ---- cell_specifications_final.md parameters ----
    t_init: f32,          // initial trait value (0.5)
    t_mut: f32,           // per-trait mutation magnitude (0.04 absolute)
    start_atp: f32,       // ATP every cell/founder starts with (20)
    e_prod_max: f32,      // max ATP/tick produced per unit trait (71)
    upkeep_repro: f32,    // ATP/tick upkeep per unit reproduction trait (20)
    upkeep_struct: f32,   // ATP/tick upkeep per unit structural trait (10)
    upkeep_move: f32,     // ATP/tick upkeep per unit movement trait (10)
    upkeep_overtake: f32, // ATP/tick upkeep per unit overtaking trait (30)
    kill_atp_min: f32,    // ATP needed to initiate a kill (100)
    kill_cost: f32,       // base ATP cost of a kill (100)
    divide_base: f32,     // base CellEnergy division threshold (400)
    divide_repro_cut: f32, // threshold reduction per unit repro trait (100)
    divide_parent_cost: f32, // ATP the parent pays to divide (350)
    divide_child_atp: f32,   // ATP the newborn starts with (20)
    field_regen: f32,     // background energy regen per texel per tick (0.1)
    base_speed: f32,      // base movement speed expression (1.0)
    base_resil: f32,      // base resilience expression (1.0)
    base_overtake: f32,   // base overtaking expression (0.5)
}

impl SimParams {
    fn new(grid: u32, cap: u32, founders: u32, seed: u32, tick: u32) -> Self {
        Self {
            grid_size: grid,
            max_cells: cap,
            tick,
            initial_count: founders,
            seed,
            _hdr_pad: 0,
            founder_energy: 2.0,
            founder_field_energy: 0.02,
            v_max: 0.25,
            u_max: 0.04,
            e_cell_max: 8.0,
            e_max: 4.0,
            e_norm: 0.5,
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
            // Spec-layer parameters (cell_specifications_final.md),
            // scaled by ATP_SCALE so the spec's ATP economy lives on the
            // same scale as the existing field energy (0..e_cell_max).
            t_init: 0.5,
            t_mut: 0.04,
            start_atp: 20.0 * ATP_SCALE,
            e_prod_max: 71.0 * ATP_SCALE,
            upkeep_repro: 20.0 * ATP_SCALE,
            upkeep_struct: 10.0 * ATP_SCALE,
            upkeep_move: 10.0 * ATP_SCALE,
            upkeep_overtake: 30.0 * ATP_SCALE,
            kill_atp_min: 100.0 * ATP_SCALE,
            kill_cost: 100.0 * ATP_SCALE,
            divide_base: 400.0 * ATP_SCALE,
            divide_repro_cut: 100.0 * ATP_SCALE,
            divide_parent_cost: 350.0 * ATP_SCALE,
            divide_child_atp: 20.0 * ATP_SCALE,
            field_regen: 0.1,
            base_speed: 1.0,
            base_resil: 1.0,
            base_overtake: 0.5,
        }
    }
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
    device: wgpu::Device,
    queue: wgpu::Queue,
    grid: u32,
    max_cells: u32,
    founders: u32,
    seed: u32,
    sim_bind_group_layout: wgpu::BindGroupLayout,
    sim_pipe_layout: wgpu::PipelineLayout,
    pipes: SimPipes,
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
    binds: wgpu::ComputePipeline,
    bind_springs: wgpu::ComputePipeline,
    kills: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    swap: wgpu::ComputePipeline,
    clear_accum: wgpu::ComputePipeline,
}

// One record per living cell, written by the read_cells pass.
// Layout must match shaders/sim.wgsl struct ReadRec:
// 8 base floats/u32s + 5 traits + n_bind + attacking = 60 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReadRec {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    energy: f32,
    speed: f32,
    id_lo: u32,
    id_hi: u32,
    traits: [f32; 5],
    n_bind: u32,
    attacking: u32,
}

const READREC_SIZE: usize = std::mem::size_of::<ReadRec>();

// Coarse energy-field texture side length for the frontend.
const FIELD_N: u32 = 96;

// Shared snapshot the HTTP API serves. Refreshed from the GPU every
// poll interval; the server thread only touches the Arc<Mutex<...>>.
struct CellSnapshot {
    tick: u32,
    recs: Vec<ReadRec>,
    field: Vec<f32>, // FIELD_N x FIELD_N downsampled E channel
    captured_at_ms: u64,
}

struct Readback {
    bind_group_layout: wgpu::BindGroupLayout,
    pipe_layout: wgpu::PipelineLayout,
    pipes: ReadbackPipes,
    // Per world: staging buffers + bind group for that world's cells.
    worlds: Vec<WorldReadback>,
    // CPU-side snapshot per world, refreshed by the render loop.
    snapshots: Arc<Vec<Mutex<CellSnapshot>>>,
    api_running: Arc<AtomicBool>,
}

struct ReadbackPipes {
    read_cells: wgpu::ComputePipeline,
    read_field: wgpu::ComputePipeline,
}

struct WorldReadback {
    recs_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    staging_recs: wgpu::Buffer,
    staging_count: wgpu::Buffer,
    // Downsampled energy field for the frontend heatmap.
    field_buf: wgpu::Buffer,
    staging_field: wgpu::Buffer,
}

struct App {
    gpu: Gpu,
    worlds: Vec<World>,
    live_staging: [wgpu::Buffer; 3],
    live_polling: bool,
    readback: Readback,
    // Staging buffer for reading the full ledger (spec-layer telemetry).
    ledger_staging: wgpu::Buffer,
    ledger_polling: bool,
    last_spec_log_tick: u32,
}

// Shared pause flag: the API server thread flips it from
// GET/POST /pause?1|0; the main loop reads it each iteration.
static PAUSED: AtomicBool = AtomicBool::new(false);

const FP_UNIT: f32 = 1.0 / 256.0; // one representable fixed-point unit

impl App {
    async fn new() -> Self {
        let gpu = Self::init_gpu().await;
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

        let readback = Self::init_readback(&gpu, gpu.founders);

        let ledger_staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ledger-staging"),
            size: 64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            gpu,
            worlds,
            live_staging,
            live_polling: false,
            readback,
            ledger_staging,
            ledger_polling: false,
            last_spec_log_tick: 0,
        }
    }

    // ---- inspection API (read_cells pass + HTTP server) ----

    fn init_readback(gpu: &Gpu, max_recs: u32) -> Readback {
        let d = &gpu.device;
        let queue = &gpu.queue;

        // group(1) for the readback shaders: [0] out_recs, [1] out_count,
        // [2] out_field (downsampled E for the frontend heatmap).
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("readback-bgl"),
            entries: &[storage_entry(0), storage_entry(1), storage_entry(2)],
        });

        // The read_cells pipeline needs group(0) = sim layout AND
        // group(1) = readback layout (borrowed; kept alive by Gpu).
        let pipe_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("readback-pl"),
            bind_group_layouts: &[&gpu.sim_bind_group_layout, &bind_group_layout],
            push_constant_ranges: &[],
        });

        // Separate shader module: only the read_cells entry point, so we
        // don't recompile every sim pass.
        let read_cells_src = format!(
            "{}\n{}",
            include_str!("../shaders/common.wgsl"),
            include_str!("../shaders/sim.wgsl"),
        );
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim-readback.wgsl"),
            source: wgpu::ShaderSource::Wgsl(read_cells_src.into()),
        });
        let read_cells = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read_cells"),
            layout: Some(&pipe_layout),
            module: &module,
            entry_point: "read_cells",
            compilation_options: Default::default(),
        });
        let read_field = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read_field"),
            layout: Some(&pipe_layout),
            module: &module,
            entry_point: "read_field",
            compilation_options: Default::default(),
        });

        let rec_bytes = (max_recs as u64) * READREC_SIZE as u64;
        let field_bytes = (FIELD_N as u64) * (FIELD_N as u64) * 4;
        let mut worlds = Vec::with_capacity(3);
        for _ in 0..3 {
            let recs_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-recs"),
                size: rec_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let count_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-count"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&count_buf, 0, &0u32.to_le_bytes());

            let field_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-field"),
                size: field_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let staging_recs = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-staging-recs"),
                size: rec_bytes.max(4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let staging_count = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-staging-count"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let staging_field = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-staging-field"),
                size: field_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let bind_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("readback-bg"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: recs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: field_buf.as_entire_binding(),
                    },
                ],
            });

            worlds.push(WorldReadback {
                recs_buf,
                count_buf,
                bind_group,
                staging_recs,
                staging_count,
                field_buf,
                staging_field,
            });
        }

        let snapshots = Arc::new(
            (0..3)
                .map(|_| {
                    Mutex::new(CellSnapshot {
                        tick: 0,
                        recs: Vec::new(),
                        field: Vec::new(),
                        captured_at_ms: 0,
                    })
                })
                .collect::<Vec<_>>(),
        );

        let api_running = Arc::new(AtomicBool::new(false));

        Readback {
            bind_group_layout,
            pipe_layout,
            pipes: ReadbackPipes {
                read_cells,
                read_field,
            },
            worlds,
            snapshots: snapshots.clone(),
            api_running: api_running.clone(),
        }
    }

    fn start_api(&mut self) {
        let snapshots = self.readback.snapshots.clone();
        let running = self.readback.api_running.clone();
        running.store(true, Ordering::Relaxed);
        std::thread::spawn(move || api_server(snapshots, running));
    }

    /// Run the read_cells + read_field passes for one world and read
    /// back cell records and the downsampled energy field.
    fn poll_cells(&self, wi: usize) {
        let gpu = &self.gpu;
        let w = &self.worlds[wi];
        let rb = &self.readback.worlds[wi];
        let cell_pipe = &self.readback.pipes.read_cells;
        let field_pipe = &self.readback.pipes.read_field;

        // Phase 1: read_cells accumulates the living-cell count into
        // count_buf (starts at zero).
        gpu.queue
            .write_buffer(&rb.count_buf, 0, &0u32.to_le_bytes());

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(cell_pipe);
            p.set_bind_group(0, &w.bind_group, &[]);
            p.set_bind_group(1, &rb.bind_group, &[]);
            p.dispatch_workgroups(gpu.max_cells.div_ceil(64), 1, 1);
        }
        // Snapshot the count before read_field repurposes count_buf.
        // Submit + wait so the copy is guaranteed to observe the count
        // read_cells produced before we overwrite count_buf.
        enc.copy_buffer_to_buffer(&rb.count_buf, 0, &rb.staging_count, 0, 4);
        gpu.queue.submit(Some(enc.finish()));

        rb.staging_count
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        // Phase 2: read_field needs grid/field dims packed into
        // count_buf; overwrite it now that the count is safe.
        let meta = gpu.grid | (FIELD_N << 16);
        gpu.queue
            .write_buffer(&rb.count_buf, 0, &meta.to_le_bytes());

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(field_pipe);
            p.set_bind_group(0, &w.bind_group, &[]);
            p.set_bind_group(1, &rb.bind_group, &[]);
            p.dispatch_workgroups((FIELD_N * FIELD_N).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(
            &rb.recs_buf,
            0,
            &rb.staging_recs,
            0,
            gpu.founders as u64 * READREC_SIZE as u64,
        );
        enc.copy_buffer_to_buffer(
            &rb.field_buf,
            0,
            &rb.staging_field,
            0,
            (FIELD_N as u64) * (FIELD_N as u64) * 4,
        );
        gpu.queue.submit(Some(enc.finish()));

        rb.staging_recs
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        rb.staging_field
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        // The count was already read back synchronously in phase 1.
        let count = {
            let v = rb.staging_count.slice(..).get_mapped_range();
            u32::from_le_bytes([v[0], v[1], v[2], v[3]])
        };
        rb.staging_count.unmap();

        // Read back as many records as were written, but never more
        // than the staging buffer holds (count can overflow the cap).
        let n_slots = (gpu.founders as usize).min(count as usize);
        let recs: Vec<ReadRec> = {
            let v = rb.staging_recs.slice(..).get_mapped_range();
            let bytes =
                &v[..n_slots * std::mem::size_of::<ReadRec>()];
            bytes
                .chunks_exact(std::mem::size_of::<ReadRec>())
                .map(|c| *bytemuck::from_bytes::<ReadRec>(c))
                .filter(|r| r.x.is_finite() && r.y.is_finite())
                .collect()
        };
        rb.staging_recs.unmap();

        let field: Vec<f32> = {
            let v = rb.staging_field.slice(..).get_mapped_range();
            v.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        rb.staging_field.unmap();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        if let Ok(mut snap) = self.readback.snapshots[wi].lock() {
            snap.tick = w.tick;
            snap.recs = recs;
            snap.field = field;
            snap.captured_at_ms = now;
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
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let brains_buf = mk("brains", cap as u64 * BRAIN as u64 * 4, storage);
        let field_bufs = [
            mk("field0", (g as u64) * (g as u64) * F_CH as u64 * 4, storage | wgpu::BufferUsages::COPY_DST),
            mk("field1", (g as u64) * (g as u64) * F_CH as u64 * 4, storage),
            mk("field2", (g as u64) * (g as u64) * F_CH as u64 * 4, storage | wgpu::BufferUsages::COPY_DST),
        ];
        let field_c_buf = mk("field_c", (g as u64) * (g as u64) * 4, storage | wgpu::BufferUsages::COPY_DST);
        let demand_buf = mk("demand", (g as u64) * (g as u64) * 4, storage);
        // Ledger: 16 counters (10 original incl. live_count at offset 36 +
        // 6 spec-layer) = 64 bytes, 16-byte aligned as WGSL requires.
        let ledger_buf = mk("ledger", 64, storage | wgpu::BufferUsages::COPY_SRC);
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

    async fn init_gpu() -> Gpu {
        let grid = grid_size();
        GRID_N.store(grid, Ordering::Relaxed);
        let max_cells = max_cells(grid);
        let founders = initial_cells(grid);
        let seed = world_seed();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());

        // Compute-only device: no surface, no render pipelines. The
        // web frontend does all rendering from the API snapshots.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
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
            binds: compute_pipe("binds"),
            bind_springs: compute_pipe("bind_springs"),
            kills: compute_pipe("kills"),
            commit: compute_pipe("commit"),
            swap: compute_pipe("swap"),
            clear_accum: compute_pipe("clear_accum"),
        };

        Gpu {
            device,
            queue,
            grid,
            max_cells,
            founders,
            seed,
            sim_bind_group_layout,
            sim_pipe_layout,
            pipes,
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
        let passes: [(&wgpu::ComputePipeline, u32); 15] = [
            (&gpu.pipes.field_transport, wg_field),
            (&gpu.pipes.density_fill, wg_cells),
            (&gpu.pipes.density_smooth, wg_field),
            (&gpu.pipes.density_commit, wg_field),
            (&gpu.pipes.think, wg_cells),
            (&gpu.pipes.act, wg_cells),
            (&gpu.pipes.uptake, wg_field),
            (&gpu.pipes.credit, wg_cells),
            (&gpu.pipes.births, wg_cells),
            (&gpu.pipes.binds, wg_cells),
            (&gpu.pipes.bind_springs, wg_cells),
            (&gpu.pipes.kills, wg_cells),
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

impl App {
    /// Refresh the inspection API snapshot for every world every 5
    /// ticks (the frontend triptych shows all three). The readback
    /// passes are cheap; the old 30-tick cadence made the webpage feel
    /// badly laggy.
    fn refresh_api_snapshots(&mut self) {
        if PAUSED.load(Ordering::Relaxed) || self.worlds[0].tick % 5 != 0 {
            return;
        }
        for wi in 0..3 {
            self.poll_cells(wi);
        }
    }

    /// Poll live counts periodically (staging readback from the merged
    /// ledger buffer; live_count sits at byte offset 36 = counter 9,
    /// unchanged by the spec-layer counters appended after it).
    fn refresh_live_counts(&mut self) {
        if self.worlds[0].tick % 30 != 0 || self.live_polling {
            return;
        }
        let gpu = &self.gpu;
        self.live_polling = true;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for (i, w) in self.worlds.iter().enumerate() {
            enc.copy_buffer_to_buffer(&w.ledger_buf, 36, &self.live_staging[i], 0, 4);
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

    /// Read the full ledger of world A every 60 ticks and log the
    /// spec-layer counters (kills, binds, spills, trait mutations).
    /// Uses a "last logged tick" watermark instead of exact modulo so
    /// multi-step loop iterations cannot skip the logging window.
    fn log_spec_stats(&mut self) {
        let tick = self.worlds[0].tick;
        if tick - self.last_spec_log_tick < 60 || self.ledger_polling {
            return;
        }
        self.last_spec_log_tick = tick;
        let gpu = &self.gpu;
        self.ledger_polling = true;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.worlds[0].ledger_buf, 0, &self.ledger_staging, 0, 64);
        gpu.queue.submit(Some(enc.finish()));
        self.ledger_staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);
        let view = self.ledger_staging.slice(..).get_mapped_range();
        let c = |off: usize| u32::from_le_bytes([view[off], view[off + 1], view[off + 2], view[off + 3]]);
        eprintln!(
            "[spec] tick {} live={} births={} deaths={} kills={} attempts={} binds={} spills_fp={} trait_muts={} upkeep_fp={}",
            self.worlds[0].tick,
            c(36), c(0), c(4), c(40), c(44), c(48), c(52), c(56), c(60)
        );
        drop(view);
        self.ledger_staging.unmap();
        self.ledger_polling = false;
    }

}

fn main() {
    let mut app = pollster::block_on(App::new());
    for w in app.worlds.iter_mut() {
        App::reseed_world(&app.gpu, w);
    }
    app.start_api();
    eprintln!("headless compute + API mode; open http://127.0.0.1:8090/index.html");

    // Windowless main loop: step the simulation on a fixed cadence.
    // All rendering happens in the web frontend, which polls the
    // inspection API; no native window is created.
    let tick_period = std::time::Duration::from_micros(2_000); // ~500 ticks/s
    let mut last = std::time::Instant::now();
    let mut acc = std::time::Duration::ZERO;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1));
        let now = std::time::Instant::now();
        acc += now.duration_since(last);
        last = now;
        if PAUSED.load(Ordering::Relaxed) {
            // Frozen: drop any accumulated time so resuming does not
            // burst-catch-up.
            acc = std::time::Duration::ZERO;
            continue;
        }
        let mut steps = 0;
        while acc >= tick_period && steps < 8 {
            {
                let gpu = &app.gpu;
                for w in app.worlds.iter_mut() {
                    App::sim_step(gpu, w);
                }
            }
            acc -= tick_period;
            steps += 1;
        }
        if steps > 0 {
            app.refresh_api_snapshots();
            app.refresh_live_counts();
            app.log_spec_stats();
        }
    }
}

// ============================================================
// Inspection HTTP API (127.0.0.1:7878)
//   GET /health            -> {ok, tick}
//   GET /cells             -> all living cells of world A
//   GET /cells?world=0|1|2 -> living cells of one world
//   GET /cells?limit=N     -> cap returned records (default 512)
// Each record: {id, x, y, vx, vy, speed, energy}
// Positions are in texel units on [0,G); velocity in texels/tick.
// ============================================================

const API_PORT: u16 = 7878;

fn api_server(snapshots: Arc<Vec<Mutex<CellSnapshot>>>, running: Arc<AtomicBool>) {
    let listener = match std::net::TcpListener::bind(("127.0.0.1", API_PORT)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("inspection API: cannot bind 127.0.0.1:{API_PORT}: {e}");
            running.store(false, Ordering::Relaxed);
            return;
        }
    };
    eprintln!("inspection API listening on http://127.0.0.1:{API_PORT}/cells");
    listener
        .set_nonblocking(false)
        .expect("set_nonblocking");

    while running.load(Ordering::Relaxed) {
        let (stream, _) = match listener.accept() {
            Ok(v) => v,
            Err(_) => continue,
        };
        // Serve each connection on its own thread. The frontend polls
        // several endpoints in parallel; a single-threaded accept loop
        // made requests queue behind slow clients (multi-second lag).
        let snapshots = snapshots.clone();
        std::thread::spawn(move || {
            // 50ms read timeout: enough for the request head to
            // arrive locally, short enough that an idle connection
            // cannot pin a thread or stall the loop.
            let mut stream = stream;
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(50)));

            // Read the request head (until a lone \n or a small cap).
            let mut buf = [0u8; 2048];
            let mut head_len = 0usize;
            loop {
                let n = match stream.read(&mut buf[head_len..]) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(_) => break,
                };
                head_len += n;
                if buf[head_len - 1] == b'\n' {
                    break;
                }
                if head_len >= buf.len() {
                    break;
                }
            }
            let request = String::from_utf8_lossy(&buf[..head_len]);
            let first_line = request.lines().next().unwrap_or("");
            let mut parts = first_line.split_whitespace();
            let method = parts.next().unwrap_or("GET").to_string();
            let path = parts.next().unwrap_or("/").to_string();

            let (status, body) = route_request(&method, &path, &snapshots);
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        });
    }
}

fn parse_query(path: &str) -> (Option<u32>, Option<usize>) {
    let mut world = None;
    let mut limit = None;
    if let Some(q) = path.split_once('?') {
        for pair in q.1.split('&') {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            match k {
                "world" => world = v.parse().ok(),
                "limit" => limit = v.parse().ok(),
                _ => {}
            }
        }
    }
    (world, limit)
}

fn route_request(
    method: &str,
    path: &str,
    snapshots: &Arc<Vec<Mutex<CellSnapshot>>>,
) -> (&'static str, String) {
    let clean = path.split('?').next().unwrap_or("/");
    match clean {
        "/health" => {
            let ticks: Vec<u32> = snapshots
                .iter()
                .map(|m| m.lock().map(|s| s.tick).unwrap_or(0))
                .collect();
            (
                "200 OK",
                format!(
                    "{{\"ok\":true,\"ticks\":{},\"field_n\":{},\"grid_n\":{},\"paused\":{}}}",
                    json_u32_array(&ticks),
                    FIELD_N,
                    grid_n(),
                    if PAUSED.load(Ordering::Relaxed) { "true" } else { "false" }
                ),
            )
        }
        "/pause" => {
            // GET  -> report state; ?1 pauses, ?0 resumes (also via POST).
            if let Some((_, v)) = path.split_once('?') {
                let v = v.split('&').next().unwrap_or("");
                match v {
                    "1" | "true" => PAUSED.store(true, Ordering::Relaxed),
                    "0" | "false" => PAUSED.store(false, Ordering::Relaxed),
                    _ => {}
                }
            } else if method == "POST" {
                // Bare POST toggles.
                let cur = PAUSED.load(Ordering::Relaxed);
                PAUSED.store(!cur, Ordering::Relaxed);
            }
            (
                "200 OK",
                format!(
                    "{{\"ok\":true,\"paused\":{}}}",
                    if PAUSED.load(Ordering::Relaxed) { "true" } else { "false" }
                ),
            )
        }
        "/cells" | "/cells/" => {
            let (world, limit) = parse_query(path);
            let wi = world.unwrap_or(0).clamp(0, 2) as usize;
            // Default: return everything (frontend triptych needs all).
            let limit = limit.unwrap_or(usize::MAX).clamp(1, 1 << 20);

            let snap = match snapshots[wi].lock() {
                Ok(s) => s,
                Err(_) => return ("500 Internal Server Error", "{\"error\":\"lock\"}".into()),
            };
            let tick = snap.tick;
            let captured_at_ms = snap.captured_at_ms;
            let n = snap.recs.len().min(limit);

            let mut out = String::with_capacity(n * 160 + 128);
            out.push_str(&format!(
                "{{\"world\":{},\"tick\":{},\"captured_at_ms\":{},\"count\":{},\"grid_units\":\"texels, toroidal [0,G)\",\"cells\":[",
                wi, tick, captured_at_ms, n
            ));
            for (i, r) in snap.recs.iter().take(n).enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "{{\"id\":{},\"x\":{:.4},\"y\":{:.4},\"vx\":{:.5},\"vy\":{:.5},\"speed\":{:.5},\"energy\":{:.4},\"traits\":[{:.3},{:.3},{:.3},{:.3},{:.3}],\"binds\":{},\"attacking\":{}}}",
                    ((r.id_hi as u64) << 32) | r.id_lo as u64,
                    r.x, r.y, r.vx, r.vy, r.speed, r.energy,
                    r.traits[0], r.traits[1], r.traits[2], r.traits[3], r.traits[4],
                    r.n_bind, r.attacking
                ));
            }
            out.push_str("]}");
            drop(snap);
            ("200 OK", out)
        }
        "/field" | "/field/" => {
            let (world, _) = parse_query(path);
            let wi = world.unwrap_or(0).clamp(0, 2) as usize;
            let snap = match snapshots[wi].lock() {
                Ok(s) => s,
                Err(_) => return ("500 Internal Server Error", "{\"error\":\"lock\"}".into()),
            };
            let mut out = String::with_capacity(snap.field.len() * 12 + 128);
            out.push_str(&format!(
                "{{\"world\":{},\"tick\":{},\"n\":{},\"field\":[",
                wi,
                snap.tick,
                snap.field.len()
            ));
            for (i, v) in snap.field.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{v:.4}"));
            }
            out.push_str("]}");
            drop(snap);
            ("200 OK", out)
        }
        "/" => (
            "200 OK",
            "{\"endpoints\":[\"/health\",\"/cells?world=0|1|2&limit=N\",\"/field?world=0|1|2\",\"/pause?1|0\"]}"
                .into(),
        ),
        _ => ("404 Not Found", "{\"error\":\"unknown path\"}".into()),
    }
}

fn json_u32_array(v: &[u32]) -> String {
    let items: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", items.join(","))
}