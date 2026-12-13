use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use sim_core::config::{CameraState, RenderConfig, RenderMode, SimConfig};
use sim_core::{GpuContext, SimEngine, SimRenderer};

fn run_bench_profile(
    gpu: &GpuContext,
    label: &str,
    cfg: SimConfig,
    warmup_ticks: u32,
    bench_ticks: u32,
) -> Result<(f64, sim_core::SimStats)> {
    println!(
        "\n=== Benchmark: {label} (G={}, max_cells={}, target_pop={}) ===",
        cfg.grid_size, cfg.max_cells, cfg.target_pop
    );
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;

    engine.step(warmup_ticks);
    gpu.device.poll(wgpu::Maintain::Wait);
    let s0 = engine.read_stats();
    println!(
        "  after {} warmup ticks: live={} births={} deaths={} non_finite={} oasis_eff={:.3}",
        warmup_ticks,
        s0.live_count,
        s0.births_accepted,
        s0.deaths_this_tick,
        s0.non_finite_count,
        s0.oasis_power_eff
    );

    let t0 = Instant::now();
    // Batch submits in chunks of 32 ticks to measure true steady-state GPU throughput
    let mut remaining = bench_ticks;
    while remaining > 0 {
        let chunk = remaining.min(32);
        engine.step(chunk);
        remaining -= chunk;
    }
    gpu.device.poll(wgpu::Maintain::Wait);
    let elapsed = t0.elapsed().as_secs_f64();
    let sps = bench_ticks as f64 / elapsed;
    let ms = elapsed * 1000.0 / bench_ticks as f64;
    let s1 = engine.read_stats();
    let mean_speed = if s1.live_count > 0 {
        (s1.speed_sum_fixed as f32 / 1024.0) / s1.live_count as f32
    } else {
        0.0
    };
    let mean_energy = if s1.live_count > 0 {
        (s1.energy_sum_fixed as f32 / 256.0) / s1.live_count as f32
    } else {
        0.0
    };

    println!(
        "  {bench_ticks} ticks in {:.3}s => {:.1} steps/s ({:.2} ms/tick)",
        elapsed, sps, ms
    );
    println!(
        "  final stats: live={} births={} deaths={} mean_spd={:.3} mean_E={:.3} non_finite={} oasis_eff={:.3}",
        s1.live_count,
        s1.births_accepted,
        s1.deaths_this_tick,
        mean_speed,
        mean_energy,
        s1.non_finite_count,
        s1.oasis_power_eff
    );
    anyhow::ensure!(
        s1.non_finite_count == 0,
        "Non-finite values detected in {label}: {}",
        s1.non_finite_count
    );
    Ok((sps, s1))
}

fn verify_determinism(gpu: &GpuContext, cfg: SimConfig, ticks: u32) -> Result<()> {
    println!(
        "\n=== Determinism Verification ({ticks} ticks, seed={}) ===",
        cfg.seed
    );
    let mut e1 = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    e1.step(ticks);
    gpu.device.poll(wgpu::Maintain::Wait);
    let h1 = e1.compute_state_hash();
    let s1 = e1.read_stats();

    let mut e2 = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;
    e2.step(ticks);
    gpu.device.poll(wgpu::Maintain::Wait);
    let h2 = e2.compute_state_hash();
    let s2 = e2.read_stats();

    let hex1: String = h1.iter().map(|b| format!("{b:02x}")).collect();
    let hex2: String = h2.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        "  run 1: hash={hex1} live={} deaths={}",
        s1.live_count, s1.deaths_this_tick
    );
    println!(
        "  run 2: hash={hex2} live={} deaths={}",
        s2.live_count, s2.deaths_this_tick
    );
    anyhow::ensure!(h1 == h2, "DETERMINISM FAILURE: state hashes differed!");
    println!("  PASS: 100% bit-exact same-GPU replay verified!");
    Ok(())
}

fn render_verification_snaps(
    gpu: &GpuContext,
    cfg: SimConfig,
    ticks: u32,
    out_dir: &PathBuf,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    println!(
        "\n=== Rendering Visual Snapshots ({}, {ticks} ticks) -> {:?} ===",
        cfg.preset_name, out_dir
    );
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    let mut remaining = ticks;
    while remaining > 0 {
        let chunk = remaining.min(50);
        engine.step(chunk);
        remaining -= chunk;
    }
    gpu.device.poll(wgpu::Maintain::Wait);
    let stats = engine.read_stats();
    println!(
        "  at tick {}: live={} births={} deaths={} non_finite={}",
        engine.tick(),
        stats.live_count,
        stats.births_accepted,
        stats.deaths_this_tick,
        stats.non_finite_count
    );

    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        768,
        768,
    )?;

    let res = engine.resources();
    let base_render = RenderConfig::default();

    // 1x macro overview
    let cam_1x = CameraState::centered(cfg.grid_size);
    renderer.save_png(
        &res,
        &cam_1x,
        &base_render,
        768,
        768,
        &out_dir.join(format!("{}_1x_macro.png", cfg.preset_name)),
    )?;

    // 8x mid-zoom Voronoi + contours
    let cam_8x = CameraState {
        cx: cfg.grid_size as f32 * 0.5,
        cy: cfg.grid_size as f32 * 0.5,
        zoom: 8.0,
    };
    renderer.save_png(
        &res,
        &cam_8x,
        &base_render,
        768,
        768,
        &out_dir.join(format!("{}_8x_stained.png", cfg.preset_name)),
    )?;

    // 24x close-up stained glass
    let cam_24x = CameraState {
        cx: cfg.grid_size as f32 * 0.5,
        cy: cfg.grid_size as f32 * 0.5,
        zoom: 24.0,
    };
    renderer.save_png(
        &res,
        &cam_24x,
        &base_render,
        768,
        768,
        &out_dir.join(format!("{}_24x_stained.png", cfg.preset_name)),
    )?;

    // 24x Voronoi dome
    let mut dome_cfg = base_render.clone();
    dome_cfg.mode = RenderMode::VoronoiDome;
    renderer.save_png(
        &res,
        &cam_24x,
        &dome_cfg,
        768,
        768,
        &out_dir.join(format!("{}_24x_dome.png", cfg.preset_name)),
    )?;

    // 24x Brightfield
    let mut bf_cfg = base_render.clone();
    bf_cfg.mode = RenderMode::Brightfield;
    renderer.save_png(
        &res,
        &cam_24x,
        &bf_cfg,
        768,
        768,
        &out_dir.join(format!("{}_24x_brightfield.png", cfg.preset_name)),
    )?;

    // Verify pick_slot_at_pixel works cleanly
    let picked = renderer.pick_slot_at_pixel(&res, &cam_24x, &base_render, 384, 384);
    println!("  pick_slot_at_pixel(384, 384) => {:?}", picked);
    if let Some(slot) = picked {
        if let Some(info) = engine.inspect_cell(slot) {
            println!(
                "  inspected slot {}: lineage={} E={:.2} age={:.0} pos=({:.1},{:.1})",
                info.slot_id,
                info.cell.lineage_id,
                info.cell.energy,
                info.cell.age,
                info.cell.pos[0],
                info.cell.pos[1]
            );
        }
    }

    Ok(())
}

/// Cost of the network size alone: a full world (`max_cells` of the search preset) of cells that
/// neither divide nor die, so every size does the same work, followed by a normal evolving world.
fn bench_network_sizes(gpu: &GpuContext, sizes: &str) -> Result<()> {
    println!("\n=== Network sizes (search preset, full world of fixed cells) ===");
    println!("  neurons fan-in  bytes/cell | fixed population | evolving world");
    for size in sizes.split(',') {
        let (hidden, fan_in) = size.split_once('/').unwrap_or((size, "0"));
        let evolving = SimConfig {
            rnn_hidden: hidden.trim().parse()?,
            rnn_fan_in: fan_in.trim().parse()?,
            ..SimConfig::search_default()
        };
        let fixed = SimConfig {
            initial_pop: evolving.max_cells,
            divide_threshold: 1e6,
            cost_basal: 0.0,
            cost_move: 0.0,
            cost_emit: 0.0,
            affinity_bias: -100.0,
            ..evolving.clone()
        };
        let shape = evolving.rnn_shape()?;
        print!(
            "  {:7} {:6} {:11} |",
            shape.hidden(),
            shape.fan_in(),
            shape.weight_words() * 4
        );
        for cfg in [fixed, evolving] {
            let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;
            engine.step(200);
            engine.read_stats();
            let start = Instant::now();
            engine.step(400);
            let stats = engine.read_stats();
            let ms = start.elapsed().as_secs_f64() * 1000.0 / 400.0;
            anyhow::ensure!(stats.non_finite_count == 0, "non-finite values");
            print!(
                " {ms:6.3} ms {:6.0}/s live {:6} |",
                1000.0 / ms,
                stats.live_count
            );
        }
        println!();
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let gpu_idx: usize = args
        .iter()
        .position(|a| a == "--gpu")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let snap_dir = args
        .iter()
        .position(|a| a == "--snaps")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    let snap_ticks: u32 = args
        .iter()
        .position(|a| a == "--ticks")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1500);

    println!("Detected GPUs:");
    for info in GpuContext::list_adapters() {
        println!(
            "  [{}] {} ({}, {}) max_storage={} MiB, max_bindings={}",
            info.index,
            info.name,
            info.backend,
            info.driver_info,
            info.max_storage_buffer_binding_size / (1024 * 1024),
            info.max_storage_buffers_per_shader_stage,
        );
    }

    let gpu = GpuContext::new_headless(gpu_idx)?;

    // `--materials` adds the search preset with materials on (see below).
    // `--rnn 8,32,64,64/64`: only compare network sizes (`neurons` or `neurons/fan-in`).
    if let Some(sizes) = args
        .iter()
        .position(|a| a == "--rnn")
        .and_then(|i| args.get(i + 1))
    {
        return bench_network_sizes(&gpu, sizes);
    }

    // 1. Determinism gate
    verify_determinism(&gpu, SimConfig::search_default(), 200)?;

    // 2. Day-1 micro-benchmark gate: 250k @ 512^2
    let (sps_250k, _) = run_bench_profile(
        &gpu,
        "Search 250k @ 512x512",
        SimConfig::search_default(),
        100,
        500,
    )?;

    // 3. Hero benchmark: 1M @ 1024^2
    let (sps_1m, _) =
        run_bench_profile(&gpu, "Hero 1M @ 1024x1024", SimConfig::hero_1m(), 50, 200)?;

    // `--materials`: the search preset again with minerals, materials & crafting (automatic mode).
    let sps_materials = if args.iter().any(|a| a == "--materials") {
        let cfg = SimConfig {
            materials: sim_core::MaterialsConfig {
                enabled: true,
                auto: true,
                ..Default::default()
            },
            ..SimConfig::search_default()
        };
        Some(run_bench_profile(&gpu, "Search 250k @ 512x512 + materials", cfg, 100, 500)?.0)
    } else {
        None
    };

    println!("\n=== SUMMARY ===");
    println!(
        "  Search 250k @ 512^2: {:.1} steps/s (gate > 100 steps/s)",
        sps_250k
    );
    println!("  Hero   1M   @ 1024^2: {:.1} steps/s", sps_1m);
    if let Some(sps) = sps_materials {
        println!(
            "  Search 250k @ 512^2 + materials: {sps:.1} steps/s ({:+.1}%)",
            (sps / sps_250k - 1.0) * 100.0
        );
    }

    // 4. Optional visual snapshots for inspection
    if let Some(dir) = snap_dir {
        render_verification_snaps(&gpu, SimConfig::search_default(), snap_ticks, &dir)?;
        render_verification_snaps(&gpu, SimConfig::clonal_butterfly_512(), snap_ticks, &dir)?;
    }

    Ok(())
}
