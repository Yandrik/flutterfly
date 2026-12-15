use sim_core::{GpuContext, SimConfig, SimEngine};
use std::time::Instant;
fn main() {
    let index = GpuContext::list_adapters()
        .iter()
        .find(|a| a.backend.contains("Vulkan"))
        .unwrap()
        .index;
    let gpu = GpuContext::new_headless(index).unwrap();
    eprintln!("{:?}", gpu.info);
    let new = |cfg| SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).unwrap();
    let mut cfg = SimConfig::search_default();
    cfg.grid_size = 64;
    cfg.max_cells = 3072;
    cfg.target_pop = 2400;
    cfg.initial_pop = 1536;
    cfg.oasis_radius = 6.;
    cfg.num_oases = 3;
    let mut hashes = vec![];
    println!("batch,initial,warm100,final1000,seconds900,tps,nonfinite,hash");
    for batch in [8, 32] {
        let mut sim = new(cfg.clone());
        sim.step(100);
        let warm = sim.read_stats().live_count;
        let start = Instant::now();
        for _ in 0..9 {
            for k in (0..100).step_by(batch) {
                sim.step((batch as u32).min(100 - k));
            }
            let stats = sim.read_stats();
            assert_eq!(stats.non_finite_count, 0);
        }
        let seconds = start.elapsed().as_secs_f64();
        let stats = sim.read_stats();
        let hash = sim.compute_state_hash();
        println!(
            "{batch},1536,{warm},{},{seconds},{},{},{}",
            stats.live_count,
            900. / seconds,
            stats.non_finite_count,
            hash.iter().map(|v| format!("{v:02x}")).collect::<String>()
        );
        hashes.push(hash);
    }
    assert_eq!(hashes[0], hashes[1]);
    cfg.oasis_power = 0.;
    cfg.ambient_energy = 0.;
    cfg.decay_energy = 0.;
    cfg.affinity_eta_max = 1.;
    cfg.affinity_bias = -100.;
    cfg.cost_basal = 0.;
    cfg.cost_move = 0.;
    cfg.cost_emit = 0.;
    cfg.divide_cost = 0.;
    cfg.max_cell_energy = 1e6;
    let mut sim = new(cfg);
    let energy = |s: sim_core::EngineState| {
        s.cells
            .iter()
            .filter(|c| c.flags_color & sim_core::layout::ALIVE_BIT != 0)
            .map(|c| f64::from(c.energy))
            .sum::<f64>()
            + s.fine_a.iter().map(|v| f64::from(v[0])).sum::<f64>()
    };
    let before = energy(sim.download_state());
    sim.step(30);
    let after = energy(sim.download_state());
    let bound = 30. * f64::from(sim.read_stats().live_count) / 1024.;
    eprintln!("uptake {before} to {after}, maximum floor loss {bound}");
    assert!(after <= before * 1.000001 && after >= before - bound);
}
