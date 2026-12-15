use anyhow::{Context, Result, ensure};
use serde_json::json;
use sim_core::{GpuContext, SimConfig, SimEngine, WorldGenome, load_checkpoint, save_checkpoint};
use std::{
    env, fs,
    io::Write,
    net::TcpStream,
    path::Path,
    time::{Duration, Instant},
};

fn hash(engine: &SimEngine) -> String {
    blake3::Hash::from_bytes(engine.compute_state_hash())
        .to_hex()
        .to_string()
}

// Project native units only at the viewer boundary. Never feed display values back.
fn publish(
    s: &mut TcpStream,
    e: &SimEngine,
    adapter: &str,
    tps: f64,
    state_hash: &str,
) -> Result<()> {
    let state = e.download_state();
    let n = e.config().grid_size;
    let mut points = Vec::new();
    let mut energy = 0.;
    let mut age = 0.;
    let mut lineages = std::collections::HashSet::new();
    for (slot, c) in state.cells.iter().enumerate() {
        if c.flags_color & sim_core::layout::ALIVE_BIT == 0 {
            continue;
        }
        energy += c.energy;
        age += c.age;
        lineages.insert(c.lineage_id);
        let hidden: Vec<i16> = c
            .hidden_packed
            .iter()
            .chain(
                state
                    .hidden_ext
                    .chunks_exact(state.cells.len())
                    .map(|plane| &plane[slot]),
            )
            .flat_map(|v| [*v as i16, (v >> 16) as i16])
            .map(|h| (f32::from(h) * 1000. / 32767.).round() as i16)
            .collect();
        points.push(
            json!({"slot":slot,"x":c.pos[0],"y":c.pos[1],"vx":c.vel[0],"vy":c.vel[1],
            "native_energy":c.energy,"energy":c.energy*1024.,"founder":c.lineage_id,"cell_id":state.cell_ids[slot],"born":state.cell_ids[slot],"age":c.age,
            "generation":null,"hidden":hidden,"actions":[],"polarity":c.polarity}),
        );
    }
    let field = |k: usize| state.fine_a.iter().map(|p| p[k]).collect::<Vec<_>>();
    let food = field(0);
    let mut w = json!({"name":"Reference","adapter":adapter,"population":points.len(),"points":points,
        "density":field(1),"resources":food,"field_energy":food.iter().sum::<f32>(),
        "total_energy":energy,"mean_age":age/points.len().max(1) as f32,"lineages":lineages.len(),
        "births":state.stats.births_accepted,"deaths":state.stats.deaths_this_tick,
        "state_hash":state_hash,"reserve":[],"signals":[]});
    w["signals"] = json!(
        (0..4)
            .map(|k| state.fine_b.iter().map(|p| p[k]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    let bytes = serde_json::to_vec(
        &json!({"model":"developmental","grid":n,"tick":e.tick(),"seed":e.config().seed,
        "wall_ticks_per_second":tps,"final_genome_hash":e.genome().hash(),"intervention":{"kind":"none"},"worlds":[w]}),
    )?;
    s.write_all(&[1])?;
    s.write_all(&u32::try_from(bytes.len())?.to_le_bytes())?;
    s.write_all(&bytes)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() == 6,
        "CONFIG OUT END_TICK INTERVAL GPU (optional input.json or resume.flf inside OUT)"
    );
    let mut cfg: SimConfig = serde_json::from_slice(&fs::read(&args[1])?)?;
    cfg.validate()?;
    cfg.rnn_fan_in = cfg.rnn_shape()?.fan_in();
    let out = Path::new(&args[2]);
    fs::create_dir_all(out)?;
    for name in [
        "world.flf",
        "genome.json",
        "identity.json",
        "metrics.jsonl",
        "spatial.json",
    ] {
        ensure!(!out.join(name).exists(), "choose a fresh output directory");
    }
    let end: u32 = args[3].parse()?;
    let interval: u32 = args[4].parse()?;
    ensure!(interval > 0);
    let gpu = GpuContext::new_headless(args[5].parse()?)?;
    let input = out.join("input.json");
    let resume = out.join("resume.flf");
    ensure!(!(input.exists() && resume.exists()));
    let mut e = if input.exists() {
        let g = WorldGenome::load_json(&input)?;
        ensure!(
            g.as_bytes()
                .chunks_exact(4)
                .all(|x| f32::from_ne_bytes(x.try_into().unwrap()).is_finite())
        );
        SimEngine::new_with_genome(gpu.device, gpu.queue, cfg, g)?
    } else {
        SimEngine::new(gpu.device, gpu.queue, cfg)?
    };
    if let Some(dir) = env::var_os("FLUTTER_ABLATION_SHADERS") {
        e.reload_shaders_from_dir(Path::new(&dir))?;
    }
    if let Some(path) = env::var_os("FLUTTER_ABLATION_CONFIG") {
        ensure!(!resume.exists());
        let mut change: SimConfig = serde_json::from_slice(&fs::read(path)?)?;
        change.validate()?;
        change.rnn_fan_in = change.rnn_shape()?.fan_in();
        let expected = serde_json::to_value(&change)?;
        e.update_config(change);
        ensure!(serde_json::to_value(e.config())? == expected);
    }
    if resume.exists() {
        let meta = sim_core::read_checkpoint_meta(&resume)?;
        ensure!(
            serde_json::to_value(&meta.config)? == serde_json::to_value(e.config())?,
            "config mismatch"
        );
        ensure!(
            meta.compute_shader_hash == e.shader_hash(),
            "checkpoint compute shader mismatch"
        );
        ensure!(
            meta.adapter_name == gpu.info.name,
            "checkpoint GPU mismatch"
        );
        load_checkpoint(&mut e, &resume)?;
        ensure!(hash(&e) == meta.state_hash, "restored state mismatch");
    }
    ensure!(end == 0 || end >= e.tick());
    e.genome().save_json(&out.join("genome.json"))?;
    fs::write(
        out.join("identity.json"),
        serde_json::to_vec_pretty(&json!({"adapter":gpu.info,"config":e.config(),
        "shader":e.shader_hash(),"genome":e.genome().hash(),"clonal_defaults":SimConfig::clonal_butterfly_512()}))?,
    )?;
    let mut stream = None;
    if let Ok(port) = env::var("FLUTTER_REFERENCE_PORT") {
        let mut socket = TcpStream::connect(("127.0.0.1", port.parse::<u16>()?))?;
        socket.set_write_timeout(Some(Duration::from_secs(10)))?;
        socket.write_all(env::var("FLUTTER_STREAM_TOKEN")?.as_bytes())?;
        stream = Some(socket);
    }
    let mut log = fs::File::create_new(out.join("metrics.jsonl"))
        .context("choose a fresh output directory")?;
    let start = e.tick();
    let clock = Instant::now();

    loop {
        let stop = out.join("stop.request").exists();
        let done = stop || e.tick() == end && end != 0;
        if done || e.tick() == start || e.tick() % interval == 0 {
            let st = e.read_stats();
            let tps = (e.tick() - start) as f64 / clock.elapsed().as_secs_f64().max(1e-6);
            let row = json!({"tick":e.tick(),"population":st.live_count,"requests":st.birth_requests,
                "accepted":st.births_accepted,"deaths":st.deaths_this_tick,"ambient_eff":st.ambient_energy_eff,
                "life_mu":st.life_mu,"nonfinite":st.non_finite_count,"wall_tps":tps,"hash":hash(&e)});
            if stream.is_none() || done || e.tick() == start {
                writeln!(log, "{row}")?;
            }
            ensure!(st.non_finite_count == 0, "non-finite guard");
            if let Some(s) = &mut stream {
                publish(s, &e, &gpu.info.name, tps, row["hash"].as_str().unwrap())?;
            }
        }
        if done {
            break;
        }
        let pause = out.join("pause.request");
        if pause.exists() {
            let ack = out.join("paused.ack");
            fs::write(&ack, e.tick().to_string())?;
            while pause.exists() && !out.join("stop.request").exists() {
                std::thread::sleep(Duration::from_millis(50))
            }
            fs::remove_file(ack)?;
            if out.join("stop.request").exists() {
                continue;
            }
        }
        let mut steps = (interval - e.tick() % interval).min(32);
        if end != 0 {
            steps = steps.min(end - e.tick())
        }
        e.step(steps);
    }

    let state = e.download_state();
    let mut bins = vec![0u32; state.fine_a.len()];
    let n = e.config().grid_size as usize;
    let mut speed = 0.;
    for c in &state.cells {
        if c.flags_color & sim_core::layout::ALIVE_BIT != 0 {
            bins[(c.pos[1] as usize % n) * n + c.pos[0] as usize % n] += 1;
            speed += c.vel[0].hypot(c.vel[1]);
        }
    }
    fs::write(
        out.join("spatial.json"),
        serde_json::to_vec(&json!({
            "empty_fraction":bins.iter().filter(|&&x|x==0).count() as f64/bins.len() as f64,
            "mean_speed":speed/state.stats.live_count.max(1) as f32,
            "nutrient":state.fine_a.iter().map(|x|x[0] as f64).sum::<f64>()
        }))?,
    )?;
    if stream.is_none() || out.join("save.request").exists() {
        save_checkpoint(&e, &gpu.info.name, "", &out.join("world.flf"))?;
    }
    Ok(())
}
