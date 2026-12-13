//! Continues a checkpoint with this build's shaders, so that a change to the physics can be
//! compared on the same evolved genomes.
//!
//! ```sh
//! cargo run --release -p sim-core --example continue_world -- world.flf 3000 out.flf
//! ```
//!
//! An optional fourth argument is a JSON object of `SimConfig` fields to change before continuing.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sim_core::{GpuContext, SimEngine, load_checkpoint, read_checkpoint_meta, save_checkpoint};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(ticks), Some(output)) = (args.next(), args.next(), args.next()) else {
        bail!("usage: continue_world <in.flf> <ticks> <out.flf>");
    };
    let ticks: u32 = ticks.parse().context("ticks")?;
    let input = PathBuf::from(input);
    let meta = read_checkpoint_meta(&input)?;
    let gpu = GpuContext::new_headless(0)?;
    let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), meta.config.clone())?;
    load_checkpoint(&mut sim, &input)?;
    if let Some(patch) = args.next() {
        let mut cfg = serde_json::to_value(sim.config())?;
        let patch: serde_json::Value = serde_json::from_str(&patch).context("config patch")?;
        for (key, value) in patch.as_object().context("config patch must be an object")? {
            cfg[key] = value.clone();
        }
        sim.update_config(serde_json::from_value(cfg)?);
    }
    sim.step(ticks);
    save_checkpoint(&sim, &gpu.info.name, "", &PathBuf::from(&output))?;
    let stats = sim.read_stats();
    println!("{output} tick {} live {} non_finite {}", sim.tick(), stats.live_count, stats.non_finite_count);
    Ok(())
}
