//! Checkpoints (`.flf`), genome banks (`.flgb`) and specimens (`.flsp`).
//!
//! All three share one container: a 4-byte magic, a little-endian `u32` JSON length, uncompressed
//! JSON metadata (so directory listings never touch the payload) and a zstd-compressed body of raw
//! little-endian GPU words. Files are written to a temporary sibling and renamed into place.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::SimConfig;
use crate::engine::{EngineState, SimEngine};
use crate::layout::{
    ALIVE_BIT, Cell, SimStats, WEIGHT_WORDS, hsv_to_rgb, pack_flags_color, pack2x16snorm, pcg4d,
};

const _: () = assert!(
    cfg!(target_endian = "little"),
    "GPU words are written to disk as they are in memory"
);

const CHECKPOINT_MAGIC: [u8; 4] = *b"FLF1";
const GENOME_BANK_MAGIC: [u8; 4] = *b"FLGB";
const SPECIMEN_MAGIC: [u8; 4] = *b"FLSP";
const FORMAT_VERSION: u32 = 1;
const ZSTD_LEVEL: i32 = 3;
/// Upper bound on the JSON header, so a corrupt length cannot trigger a huge allocation.
const MAX_META_LEN: u32 = 16 * 1024 * 1024;
const WORDS: usize = WEIGHT_WORDS as usize;

type Genome = [u32; WORDS];

/// Header metadata stored uncompressed at the front of a `.flf` checkpoint file
/// so directory listings can inspect runs without decompressing the GPU state blob.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub format_version: u32,
    pub preset_name: String,
    pub seed: u64,
    pub tick: u32,
    pub grid_size: u32,
    pub max_cells: u32,
    pub live_count: u32,
    pub adapter_name: String,
    pub compute_shader_hash: String,
    pub render_shader_hash: String,
    pub state_hash: String,
    pub created_unix_ms: u64,
    pub config: SimConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenomeBankMeta {
    pub format_version: u32,
    pub source_preset: String,
    pub source_seed: u64,
    pub source_tick: u32,
    pub count: u32,
}

/// Single heritable cell genome exported into a `.flgb` genome bank.
#[derive(Clone, Debug)]
pub struct GenomeEntry {
    pub traits_packed: [u32; 2],
    pub lineage_id: u32,
    pub weights: [u32; WEIGHT_WORDS as usize],
}

/// Single cell inside an exported multicellular specimen (positions relative to specimen centroid).
#[derive(Clone, Debug)]
pub struct SpecimenEntry {
    pub cell: Cell,
    pub weights: [u32; WEIGHT_WORDS as usize],
}

/// JSON header of a `.flsp` specimen.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SpecimenMeta {
    format_version: u32,
    source_preset: String,
    source_seed: u64,
    source_tick: u32,
    source_grid_size: u32,
    cell_diameter_texels: f32,
    count: u32,
}

// ================================================================================================
// Container
// ================================================================================================

/// Creates missing parent directories, streams `write` into a temporary sibling of `path` and
/// renames it into place: `path` is either the old file or the complete new one, never a partial.
pub(crate) fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    // Unique per call, so concurrent writers of the same path cannot interleave.
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let mut tmp = OsString::from(path);
    tmp.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(tmp);

    let write_and_rename = || -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = BufWriter::new(File::create(&tmp)?);
        write(&mut file)?;
        file.into_inner()
            .map_err(|error| error.into_error())?
            .sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    };
    let result = write_and_rename();
    if result.is_err() {
        // Best effort: the write error is the one worth reporting.
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("cannot write {}", path.display()))
}

fn write_container(
    path: &Path,
    magic: [u8; 4],
    meta_json: &[u8],
    body: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<()> {
    ensure!(
        meta_json.len() <= MAX_META_LEN as usize,
        "metadata is too large"
    );
    write_atomic(path, |file| {
        file.write_all(&magic)?;
        file.write_all(&(meta_json.len() as u32).to_le_bytes())?;
        file.write_all(meta_json)?;
        let mut encoder = zstd::stream::Encoder::new(file, ZSTD_LEVEL)?;
        body(&mut encoder)?;
        encoder.finish()?;
        Ok(())
    })
}

/// Reads the uncompressed header and leaves `reader` at the start of the body.
fn read_header<M: DeserializeOwned>(reader: &mut impl Read, magic: [u8; 4]) -> Result<M> {
    #[derive(Deserialize)]
    struct Version {
        format_version: u32,
    }

    let mut head = [0u8; 8];
    reader.read_exact(&mut head).context("truncated header")?;
    let [m0, m1, m2, m3, len @ ..] = head;
    ensure!(
        [m0, m1, m2, m3] == magic,
        "not a {} file",
        magic.escape_ascii()
    );
    let len = u32::from_le_bytes(len);
    ensure!(len <= MAX_META_LEN, "corrupt metadata length {len}");
    let mut json = vec![0u8; len as usize];
    reader.read_exact(&mut json).context("truncated metadata")?;
    let Version { format_version } =
        serde_json::from_slice(&json).context("corrupt metadata JSON")?;
    ensure!(
        format_version == FORMAT_VERSION,
        "unsupported format version {format_version} (expected {FORMAT_VERSION})"
    );
    serde_json::from_slice(&json).context("corrupt metadata JSON")
}

/// Reads a whole container; `body` must consume the payload exactly.
fn read_container<M: DeserializeOwned, T>(
    path: &Path,
    magic: [u8; 4],
    body: impl FnOnce(&M, &mut dyn Read) -> Result<T>,
) -> Result<(M, T)> {
    let read = || -> Result<(M, T)> {
        let mut file = BufReader::new(File::open(path)?);
        let meta = read_header(&mut file, magic)?;
        let mut decoder = zstd::stream::Decoder::with_buffer(file)?;
        let value = body(&meta, &mut decoder)?;
        ensure!(
            decoder.read(&mut [0u8])? == 0,
            "unexpected data after the payload"
        );
        Ok((meta, value))
    };
    read().with_context(|| format!("cannot read {}", path.display()))
}

fn read_pod<T: bytemuck::Pod>(reader: &mut dyn Read) -> Result<T> {
    let mut value = T::zeroed();
    reader
        .read_exact(bytemuck::bytes_of_mut(&mut value))
        .context("truncated payload")?;
    Ok(value)
}

fn read_pods<T: bytemuck::Pod>(reader: &mut dyn Read, len: usize) -> Result<Vec<T>> {
    let mut values = vec![T::zeroed(); len];
    reader
        .read_exact(bytemuck::cast_slice_mut(&mut values))
        .context("truncated payload")?;
    Ok(values)
}

// ================================================================================================
// Checkpoints
// ================================================================================================

/// Writes the complete simulation state to `path`. Blocks until all submitted ticks are done.
pub fn save_checkpoint(
    engine: &SimEngine,
    adapter_name: &str,
    render_shader_hash: &str,
    path: &Path,
) -> Result<CheckpointMeta> {
    let state = engine.download_state();
    let config = engine.config();
    let meta = CheckpointMeta {
        format_version: FORMAT_VERSION,
        preset_name: config.preset_name.clone(),
        seed: config.seed,
        tick: state.tick,
        grid_size: config.grid_size,
        max_cells: config.max_cells,
        live_count: state.stats.live_count,
        adapter_name: adapter_name.to_owned(),
        compute_shader_hash: engine.shader_hash(),
        render_shader_hash: render_shader_hash.to_owned(),
        state_hash: state_hash(&state),
        created_unix_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock is before 1970")?
            .as_millis() as u64,
        config: config.clone(),
    };
    let json = serde_json::to_vec(&meta)?;
    // JSON has no NaN or infinity. Refuse now rather than write a checkpoint that cannot resume.
    let parsed: CheckpointMeta = serde_json::from_slice(&json)
        .context("config contains values that JSON cannot represent")?;
    ensure!(
        serde_json::to_vec(&parsed)? == json,
        "config does not survive a JSON round trip"
    );

    write_container(path, CHECKPOINT_MAGIC, &json, |body| {
        body.write_all(&state.tick.to_le_bytes())?;
        body.write_all(bytemuck::bytes_of(&state.stats))?;
        let sections = state_sections(&state);
        for (len, _) in sections {
            body.write_all(&(len as u32).to_le_bytes())?;
        }
        for (_, bytes) in sections {
            body.write_all(bytes)?;
        }
        Ok(())
    })?;
    Ok(meta)
}

/// Reads only the uncompressed header of a checkpoint.
pub fn read_checkpoint_meta(path: &Path) -> Result<CheckpointMeta> {
    File::open(path)
        .map_err(anyhow::Error::from)
        .and_then(|mut file| read_header(&mut file, CHECKPOINT_MAGIC))
        .with_context(|| format!("cannot read {}", path.display()))
}

/// Restores a checkpoint, including its config. The file is fully decoded and verified against its
/// state hash first, so a damaged checkpoint leaves the running world untouched.
///
/// On the same GPU model and shaders, stepping on is bit-identical to never having stopped.
pub fn load_checkpoint(engine: &mut SimEngine, path: &Path) -> Result<CheckpointMeta> {
    let (meta, state) = read_container(path, CHECKPOINT_MAGIC, read_state)?;
    ensure!(
        state_hash(&state) == meta.state_hash,
        "cannot read {}: state does not match its recorded hash",
        path.display()
    );
    if meta.compute_shader_hash != engine.shader_hash() {
        tracing::warn!(
            path = %path.display(),
            "checkpoint was recorded with different compute shaders; continuation will diverge \
             from the original run"
        );
    }

    let current = engine.config();
    if (current.grid_size, current.max_cells) != (meta.grid_size, meta.max_cells) {
        engine.reset(meta.config.clone())?;
    } else {
        engine.update_config(meta.config.clone());
    }
    engine.upload_state(&state)?;
    Ok(meta)
}

fn read_state(meta: &CheckpointMeta, body: &mut dyn Read) -> Result<EngineState> {
    let config = &meta.config;
    // `SimEngine::update_config` would silently ignore an invalid config.
    config.validate()?;
    ensure!(
        (config.grid_size, config.max_cells) == (meta.grid_size, meta.max_cells),
        "header and config disagree about the world size"
    );
    let tick = read_pod::<u32>(body)?;
    ensure!(
        tick == meta.tick,
        "payload is tick {tick}, header says {}",
        meta.tick
    );
    let stats = read_pod::<SimStats>(body)?;

    // Check every length before allocating anything.
    let slots = config.max_cells as usize;
    let lo = slots.div_ceil(2);
    let texels = |n: u32| n as usize * n as usize;
    let fine = texels(config.grid_size);
    let expected = [
        slots,
        lo * WORDS,
        (slots - lo) * WORDS,
        fine,
        fine,
        texels(config.grid_size / 2),
        texels(config.grid_size / 8),
    ];
    let lengths = read_pod::<[u32; 7]>(body)?.map(|n| n as usize);
    ensure!(
        lengths == expected,
        "section lengths {lengths:?} do not match the config (expected {expected:?})"
    );
    let [cells, weights_lo, weights_hi, fine_a, fine_b, med, coarse] = lengths;
    Ok(EngineState {
        tick,
        stats,
        cells: read_pods(body, cells)?,
        weights_lo: read_pods(body, weights_lo)?,
        weights_hi: read_pods(body, weights_hi)?,
        fine_a: read_pods(body, fine_a)?,
        fine_b: read_pods(body, fine_b)?,
        med: read_pods(body, med)?,
        coarse: read_pods(body, coarse)?,
    })
}

/// Element count and raw bytes of every state array, in file and hash order.
fn state_sections(state: &EngineState) -> [(usize, &[u8]); 7] {
    fn section<T: bytemuck::Pod>(values: &[T]) -> (usize, &[u8]) {
        (values.len(), bytemuck::cast_slice(values))
    }
    [
        section(&state.cells),
        section(&state.weights_lo),
        section(&state.weights_hi),
        section(&state.fine_a),
        section(&state.fine_b),
        section(&state.med),
        section(&state.coarse),
    ]
}

/// Hex [`SimEngine::compute_state_hash`] of a downloaded state, without a second GPU readback.
fn state_hash(state: &EngineState) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&state.tick.to_le_bytes());
    hasher.update(bytemuck::bytes_of(&state.stats));
    for (_, bytes) in state_sections(state) {
        hasher.update(bytes);
    }
    hasher.finalize().to_hex().to_string()
}

// ================================================================================================
// State access helpers
// ================================================================================================

fn is_alive(cell: &Cell) -> bool {
    cell.flags_color & ALIVE_BIT != 0
}

fn weight_mut(state: &mut EngineState, slot: usize, word: usize) -> &mut u32 {
    let lo = state.weights_lo.len() / WORDS;
    let hi = state.weights_hi.len() / WORDS;
    if slot < lo {
        &mut state.weights_lo[word * lo + slot]
    } else {
        &mut state.weights_hi[word * hi + slot - lo]
    }
}

/// Gathers one genome out of the structure-of-arrays weight shards.
fn genome_of(state: &EngineState, slot: usize) -> Genome {
    let lo = state.weights_lo.len() / WORDS;
    let hi = state.weights_hi.len() / WORDS;
    std::array::from_fn(|word| {
        if slot < lo {
            state.weights_lo[word * lo + slot]
        } else {
            state.weights_hi[word * hi + slot - lo]
        }
    })
}

fn set_genome(state: &mut EngineState, slot: usize, genome: &Genome) {
    for (word, &value) in genome.iter().enumerate() {
        *weight_mut(state, slot, word) = value;
    }
}

/// Wraps a coordinate into `[0, g)`.
fn wrap(v: f32, g: f32) -> f32 {
    let wrapped = v.rem_euclid(g);
    // rem_euclid can round up to exactly `g` for tiny negative inputs.
    if wrapped < g { wrapped } else { 0.0 }
}

// ================================================================================================
// Genome bank
// ================================================================================================

/// Exports up to `max_genomes` genomes of live cells, best first, and returns how many.
///
/// The bank takes the highest-energy cell of every lineage, most numerous lineage first, then every
/// lineage's second-best cell, and so on. Fails if nothing is alive.
pub fn export_genome_bank(engine: &SimEngine, max_genomes: usize, path: &Path) -> Result<usize> {
    let state = engine.download_state();
    let slots = select_representatives(&state.cells, max_genomes);
    ensure!(!slots.is_empty(), "there are no live cells to export");

    let config = engine.config();
    let meta = GenomeBankMeta {
        format_version: FORMAT_VERSION,
        source_preset: config.preset_name.clone(),
        source_seed: config.seed,
        source_tick: state.tick,
        count: slots.len() as u32,
    };
    write_container(
        path,
        GENOME_BANK_MAGIC,
        &serde_json::to_vec(&meta)?,
        |body| {
            for &slot in &slots {
                let cell = &state.cells[slot];
                body.write_all(bytemuck::bytes_of(&cell.traits_packed))?;
                body.write_all(&cell.lineage_id.to_le_bytes())?;
                body.write_all(bytemuck::cast_slice(&genome_of(&state, slot)))?;
            }
            Ok(())
        },
    )?;
    Ok(slots.len())
}

fn select_representatives(cells: &[Cell], max: usize) -> Vec<usize> {
    let mut live: Vec<usize> = (0..cells.len()).filter(|&i| is_alive(&cells[i])).collect();
    let by_energy =
        |a: usize, b: usize| cells[b].energy.total_cmp(&cells[a].energy).then(a.cmp(&b));
    let lineage = |slot: usize| cells[slot].lineage_id;
    live.sort_unstable_by(|&a, &b| lineage(a).cmp(&lineage(b)).then(by_energy(a, b)));

    // (rank within the lineage, lineage size, slot)
    let mut ranked: Vec<(usize, usize, usize)> = live
        .chunk_by(|&a, &b| lineage(a) == lineage(b))
        .flat_map(|members| {
            members
                .iter()
                .enumerate()
                .map(|(rank, &slot)| (rank, members.len(), slot))
        })
        .collect();
    ranked.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(by_energy(a.2, b.2)));
    ranked.truncate(max);
    ranked.into_iter().map(|(_, _, slot)| slot).collect()
}

pub fn load_genome_bank(path: &Path) -> Result<(GenomeBankMeta, Vec<GenomeEntry>)> {
    read_container(
        path,
        GENOME_BANK_MAGIC,
        |meta: &GenomeBankMeta, body: &mut dyn Read| {
            (0..meta.count)
                .map(|_| {
                    Ok(GenomeEntry {
                        traits_packed: read_pod(body)?,
                        lineage_id: read_pod(body)?,
                        weights: read_pod::<Weights>(body)?.0,
                    })
                })
                .collect()
        },
    )
}

/// Cells per founder pocket, like the engine's own clonal initialization.
const POCKET_CELLS: usize = 12;
/// Founder energy multiplier; pockets need reserves to survive until they found a colony.
const POCKET_ENERGY_BOOST: f32 = 1.25;
/// `seed_hi` tweak separating this from the engine's initialization and per-tick streams.
const SEED_SALT: u32 = 0x6E0_BA2C;
const STREAM_POCKET: u32 = 0x3000;
const STREAM_CELL: u32 = 0x3001;
const STREAM_HIDDEN: u32 = 0x3002; // and 0x3003

/// Restarts the world at tick 0 with the current config and `config.initial_pop` cells in small
/// clonal pockets, one genome per pocket in bank order (cycling if there are more pockets than
/// genomes). Deterministic in the config and `genomes`; returns the number of live cells.
///
/// Lineage ids are kept, so ancestry can be traced back to the bank. They are only unique within
/// one source run: genomes merged from several banks may share ids.
pub fn seed_engine_from_genome_bank(
    engine: &mut SimEngine,
    genomes: &[GenomeEntry],
) -> Result<usize> {
    ensure!(!genomes.is_empty(), "the genome bank is empty");
    // Start from the engine's own tick-0 fields and stats; only the population is replaced.
    engine.reset(engine.config().clone())?;
    let mut state = engine.download_state();
    let config = engine.config();
    let count = config.initial_pop as usize;

    let genome_at = |slot: usize| &genomes[(slot / POCKET_CELLS) % genomes.len()];
    state.cells.fill(Cell::zeroed());
    for (slot, cell) in state.cells[..count].iter_mut().enumerate() {
        *cell = pocket_cell(config, slot, genome_at(slot));
    }
    state.weights_lo.fill(0);
    state.weights_hi.fill(0);
    // Word by word, i.e. along the rows of the structure-of-arrays layout.
    for word in 0..WORDS {
        for slot in 0..count {
            *weight_mut(&mut state, slot, word) = genome_at(slot).weights[word];
        }
    }
    state.stats = SimStats {
        live_count: config.initial_pop,
        free_count: config.max_cells - config.initial_pop,
        pop_ema: config.initial_pop as f32,
        oasis_power_eff: config.oasis_power,
        ..SimStats::zeroed()
    };
    engine.upload_state(&state)?;
    Ok(count)
}

fn pocket_cell(config: &SimConfig, slot: usize, genome: &GenomeEntry) -> Cell {
    // Four uniforms in [0, 1).
    let unit = |id: usize, stream: u32| {
        pcg4d([
            config.seed as u32,
            (config.seed >> 32) as u32 ^ SEED_SALT,
            id as u32,
            stream,
        ])
        .map(|r| (r >> 8) as f32 / 16_777_216.0)
    };
    let g = config.grid_size as f32;
    let pocket = unit(slot / POCKET_CELLS, STREAM_POCKET);
    let own = unit(slot, STREAM_CELL);

    // Uniform disc at roughly unit density: pocket cells touch but do not overlap.
    let pocket_radius =
        (POCKET_CELLS as f32 / std::f32::consts::PI).sqrt() * config.cell_diameter_texels;
    let radius = pocket_radius * own[0].sqrt();
    let (sin, cos) = (std::f32::consts::TAU * own[1]).sin_cos();
    let pos = [pocket[0] * g + radius * cos, pocket[1] * g + radius * sin].map(|v| wrap(v, g));

    // Pocket mates share a heading up to +-0.3 rad, so they start out cohesive.
    let (sin, cos) = (std::f32::consts::TAU * pocket[2] + 0.6 * (own[2] - 0.5)).sin_cos();
    // Small random activations break the symmetry between clones.
    let h = [unit(slot, STREAM_HIDDEN), unit(slot, STREAM_HIDDEN + 1)]
        .map(|r| r.map(|x| 0.4 * (x - 0.5)));
    let [r, g, b] = hsv_to_rgb(genome.lineage_id as f32 / 4_294_967_296.0, 0.85, 0.8);
    Cell {
        pos,
        vel: [0.0; 2],
        polarity: [cos, sin],
        // +-20% energy and staggered ages de-synchronize the first divisions and deaths.
        energy: (config.initial_energy * POCKET_ENERGY_BOOST * (0.8 + 0.4 * own[3]))
            .min(config.max_cell_energy),
        age: 100.0 * own[2],
        hidden_packed: [
            pack2x16snorm(h[0][0], h[0][1]),
            pack2x16snorm(h[0][2], h[0][3]),
            pack2x16snorm(h[1][0], h[1][1]),
            pack2x16snorm(h[1][2], h[1][3]),
        ],
        traits_packed: genome.traits_packed,
        lineage_id: genome.lineage_id,
        flags_color: pack_flags_color(r, g, b, true),
    }
}

/// `[u32; 104]` is not `Pod` on its own: bytemuck only covers common array sizes.
#[repr(transparent)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Weights(Genome);

// ================================================================================================
// Specimens
// ================================================================================================

/// Exports every live cell inside the box (texel coordinates, edges included) with its complete
/// state and genome, and returns how many. Fails if the box contains none.
///
/// The box may cross the seam of the torus, either with `bbox_max < bbox_min` or by reaching
/// outside `[0, grid_size)`; an axis at least `grid_size` long covers the whole world.
pub fn export_specimen(
    engine: &SimEngine,
    bbox_min: [f32; 2],
    bbox_max: [f32; 2],
    path: &Path,
) -> Result<usize> {
    ensure!(
        bbox_min.iter().chain(&bbox_max).all(|v| v.is_finite()),
        "specimen box {bbox_min:?}..{bbox_max:?} is not finite"
    );
    let state = engine.download_state();
    let config = engine.config();
    let g = config.grid_size as f32;
    let extent: [f32; 2] = std::array::from_fn(|axis| {
        let length = bbox_max[axis] - bbox_min[axis];
        if length < 0.0 {
            wrap(length, g)
        } else {
            length
        }
    });
    // A normalized corner makes the export independent of how the caller wrote the box.
    let corner = bbox_min.map(|v| wrap(v, g));

    // Offsets from the box corner are continuous across the seam, so a plain mean of them is the
    // toroidal centroid.
    let mut centroid = [0.0f64; 2];
    let mut members: Vec<(usize, [f32; 2])> = Vec::new();
    for (slot, cell) in state.cells.iter().enumerate() {
        let offset: [f32; 2] = std::array::from_fn(|axis| wrap(cell.pos[axis] - corner[axis], g));
        if is_alive(cell) && offset[0] <= extent[0] && offset[1] <= extent[1] {
            members.push((slot, offset));
            centroid[0] += f64::from(offset[0]);
            centroid[1] += f64::from(offset[1]);
        }
    }
    ensure!(
        !members.is_empty(),
        "no live cells inside {bbox_min:?}..{bbox_max:?}"
    );
    let centroid = centroid.map(|sum| (sum / members.len() as f64) as f32);

    let meta = SpecimenMeta {
        format_version: FORMAT_VERSION,
        source_preset: config.preset_name.clone(),
        source_seed: config.seed,
        source_tick: state.tick,
        source_grid_size: config.grid_size,
        cell_diameter_texels: config.cell_diameter_texels,
        count: members.len() as u32,
    };
    write_container(path, SPECIMEN_MAGIC, &serde_json::to_vec(&meta)?, |body| {
        for &(slot, offset) in &members {
            let cell = Cell {
                pos: [offset[0] - centroid[0], offset[1] - centroid[1]],
                ..state.cells[slot]
            };
            body.write_all(bytemuck::bytes_of(&cell))?;
            body.write_all(bytemuck::cast_slice(&genome_of(&state, slot)))?;
        }
        Ok(())
    })?;
    Ok(members.len())
}

fn load_specimen(path: &Path) -> Result<(SpecimenMeta, Vec<SpecimenEntry>)> {
    read_container(
        path,
        SPECIMEN_MAGIC,
        |meta: &SpecimenMeta, body: &mut dyn Read| {
            (0..meta.count)
                .map(|_| {
                    Ok(SpecimenEntry {
                        cell: read_pod(body)?,
                        weights: read_pod::<Weights>(body)?.0,
                    })
                })
                .collect()
        },
    )
}

/// Adds a specimen to the running world, centred on `target_center` (wrapped onto the torus), and
/// returns the number of cells placed.
///
/// Cells go into free slots; once those run out they replace the lowest-energy residents. Resident
/// cells at the landing site are not cleared, and the morphogen fields are left as they are.
/// Offsets and velocities are rescaled if the two worlds use different cell diameters.
pub fn transplant_specimen(
    engine: &mut SimEngine,
    path: &Path,
    target_center: [f32; 2],
) -> Result<usize> {
    ensure!(
        target_center.iter().all(|v| v.is_finite()),
        "target centre {target_center:?} is not finite"
    );
    let (meta, specimen) = load_specimen(path)?;
    let config = engine.config();
    let g = config.grid_size as f32;
    let scale = config.cell_diameter_texels / meta.cell_diameter_texels;
    ensure!(
        scale.is_finite() && scale > 0.0,
        "specimen has an invalid cell diameter {}",
        meta.cell_diameter_texels
    );
    let mut state = engine.download_state();

    let (residents, mut targets): (Vec<usize>, Vec<usize>) =
        (0..state.cells.len()).partition(|&slot| is_alive(&state.cells[slot]));
    if targets.len() < specimen.len() {
        let mut residents = residents;
        residents.sort_unstable_by(|&a, &b| {
            let [a_energy, b_energy] = [a, b].map(|slot| state.cells[slot].energy);
            a_energy.total_cmp(&b_energy).then(a.cmp(&b))
        });
        targets.extend(residents);
    }

    let mut placed = 0;
    for (&slot, entry) in targets.iter().zip(&specimen) {
        state.cells[slot] = Cell {
            pos: std::array::from_fn(|axis| {
                wrap(target_center[axis] + entry.cell.pos[axis] * scale, g)
            }),
            vel: entry.cell.vel.map(|v| v * scale),
            flags_color: entry.cell.flags_color | ALIVE_BIT,
            ..entry.cell
        };
        set_genome(&mut state, slot, &entry.weights);
        placed += 1;
    }
    let live = state.cells.iter().filter(|cell| is_alive(cell)).count() as u32;
    state.stats.live_count = live;
    state.stats.free_count = state.cells.len() as u32 - live;
    engine.upload_state(&state)?;
    Ok(placed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InitMode;
    use crate::gpu::GpuContext;

    /// Every hardware GPU of this machine (empty on GPU-less CI, where GPU tests pass vacuously).
    fn gpus() -> Vec<GpuContext> {
        (0..GpuContext::list_adapters().len())
            .filter_map(|i| GpuContext::new_headless(i).ok())
            .collect()
    }

    fn engine(gpu: &GpuContext, cfg: SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).unwrap()
    }

    /// Odd `max_cells` gives unequal weight shards; non-default floats test the JSON round trip.
    fn small() -> SimConfig {
        SimConfig {
            seed: 0xDEAD_BEEF_1234_5678,
            grid_size: 136,
            max_cells: 20_001,
            target_pop: 15_000,
            initial_pop: 9_000,
            oasis_radius: 14.1,
            chirality_scale: 1.0 / 3.0,
            ..SimConfig::search_default()
        }
    }

    /// A directory that is removed again when the test ends.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("flutterfly-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn live(state: &EngineState) -> Vec<usize> {
        (0..state.cells.len())
            .filter(|&i| is_alive(&state.cells[i]))
            .collect()
    }

    fn hex(hash: [u8; 32]) -> String {
        blake3::Hash::from_bytes(hash).to_hex().to_string()
    }

    #[test]
    fn checkpoint_continuation_is_bit_exact() {
        let dir = TempDir::new("checkpoint");
        for gpu in gpus() {
            let mut continuous = engine(&gpu, small());
            continuous.step(200);
            let reference = continuous.compute_state_hash();

            let mut sim = engine(&gpu, small());
            sim.step(120);
            let path = dir.file("nested/run.flf");
            let meta = save_checkpoint(&sim, &gpu.info.name, "render-hash", &path).unwrap();
            assert_eq!(meta.state_hash, hex(sim.compute_state_hash()));
            assert_eq!(meta.compute_shader_hash, sim.shader_hash());
            assert_eq!(meta.live_count, sim.read_stats().live_count);
            assert_eq!((meta.tick, meta.seed), (120, small().seed));
            let files = std::fs::read_dir(path.parent().unwrap()).unwrap().count();
            assert_eq!(files, 1, "temporary file left behind");

            // Fresh engines: one of the same size, one that has to reallocate.
            let other_size = SimConfig {
                grid_size: 256,
                max_cells: 30_000,
                ..SimConfig::clonal_butterfly_512()
            };
            let other_params = SimConfig {
                seed: 1,
                drag: 0.5,
                ..small()
            };
            for cfg in [other_params, other_size] {
                let mut fresh = engine(&gpu, cfg);
                fresh.step(5);
                let loaded = load_checkpoint(&mut fresh, &path).unwrap();
                assert_eq!(
                    serde_json::to_string(&loaded).unwrap(),
                    serde_json::to_string(&meta).unwrap()
                );
                assert_eq!(fresh.tick(), 120);
                assert_eq!(hex(fresh.compute_state_hash()), meta.state_hash);
                fresh.step(80);
                assert_eq!(fresh.compute_state_hash(), reference, "{}", gpu.info.name);
            }
        }
    }

    #[test]
    fn checkpoint_header_is_readable_without_the_body_and_damage_is_rejected() {
        let dir = TempDir::new("header");
        for gpu in gpus() {
            let mut sim = engine(&gpu, small());
            sim.step(3);
            let path = dir.file("run.flf");
            let meta = save_checkpoint(&sim, &gpu.info.name, "", &path).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[..4], b"FLF1");
            let header = 8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;

            let damaged = dir.file("damaged.flf");
            let hash = sim.compute_state_hash();
            let mut rejects = |bytes: &[u8]| {
                std::fs::write(&damaged, bytes).unwrap();
                assert!(load_checkpoint(&mut sim, &damaged).is_err());
                assert_eq!(
                    sim.compute_state_hash(),
                    hash,
                    "world changed by a failed load"
                );
            };
            // Header only: the metadata is intact, the state is not.
            rejects(&bytes[..header]);
            let peeked = read_checkpoint_meta(&damaged).unwrap();
            assert_eq!(peeked.state_hash, meta.state_hash);
            rejects(&bytes[..bytes.len() - 100]);
            let mut flipped = bytes.clone();
            let middle = (header + bytes.len()) / 2;
            flipped[middle] ^= 0x10;
            rejects(&flipped);
            rejects(b"FLGB\0\0\0\0");
            assert!(read_checkpoint_meta(&damaged).is_err());
            assert!(read_checkpoint_meta(&dir.file("missing.flf")).is_err());
        }
    }

    #[test]
    fn representatives_cover_lineages_before_repeating_them() {
        let cell = |lineage_id, energy, alive| Cell {
            lineage_id,
            energy,
            flags_color: if alive { ALIVE_BIT } else { 0 },
            ..Cell::zeroed()
        };
        let cells = [
            cell(7, 1.0, true),
            cell(7, 3.0, true),
            cell(9, 4.0, true),
            cell(7, 2.0, true),
            cell(5, 9.0, false),
            cell(8, 4.5, true),
        ];
        // Lineage 7 is the largest, then the singletons by energy, then 7 again.
        assert_eq!(select_representatives(&cells, 10), [1, 5, 2, 3, 0]);
        assert_eq!(select_representatives(&cells, 2), [1, 5]);
    }

    #[test]
    fn genome_bank_seeds_a_living_world() {
        let dir = TempDir::new("bank");
        for gpu in gpus() {
            let mut source = engine(&gpu, small());
            source.step(150);
            let path = dir.file("elite.flgb");
            assert_eq!(export_genome_bank(&source, 500, &path).unwrap(), 500);
            let (meta, genomes) = load_genome_bank(&path).unwrap();
            assert_eq!((meta.count, meta.source_tick), (500, 150));
            assert_eq!(genomes.len(), 500);

            // Every entry is the unscrambled genome of its cell.
            let state = source.download_state();
            let slots = select_representatives(&state.cells, 500);
            let lo = source.weights_half_slots() as usize;
            assert!(slots.iter().any(|&s| s < lo) && slots.iter().any(|&s| s >= lo));
            for (&slot, entry) in slots.iter().zip(&genomes) {
                assert_eq!(entry.lineage_id, state.cells[slot].lineage_id);
                assert_eq!(entry.traits_packed, state.cells[slot].traits_packed);
                for (word, &value) in entry.weights.iter().enumerate() {
                    let stored = if slot < lo {
                        state.weights_lo[word * lo + slot]
                    } else {
                        state.weights_hi[word * (20_001 - lo) + slot - lo]
                    };
                    assert_eq!(value, stored);
                }
            }

            // 15,000 cells reach into the second weight shard; 1,250 pockets cycle the bank.
            let cfg = SimConfig {
                seed: 7,
                init_mode: InitMode::GenomeBank,
                grid_size: 256,
                initial_pop: 15_000,
                ..small()
            };
            let mut sim = engine(&gpu, cfg.clone());
            sim.step(10);
            assert_eq!(
                seed_engine_from_genome_bank(&mut sim, &genomes).unwrap(),
                15_000
            );
            assert_eq!(sim.tick(), 0);
            let seeded = sim.download_state();
            assert_eq!(live(&seeded).len(), 15_000);
            assert_eq!(seeded.stats.live_count, 15_000);
            for slot in [0, 11, 12, 6_000, 10_000, 10_001, 14_999] {
                let genome = &genomes[slot / 12 % 500];
                assert_eq!(genome_of(&seeded, slot), genome.weights, "slot {slot}");
                assert_eq!(seeded.cells[slot].traits_packed, genome.traits_packed);
            }
            assert!(
                seeded
                    .cells
                    .iter()
                    .all(|c| c.pos.iter().all(|v| (0.0..256.0).contains(v)))
            );
            let hash = sim.compute_state_hash();

            sim.step(50);
            let stats = sim.read_stats();
            assert_eq!(stats.non_finite_count, 0);
            assert!(stats.live_count > 5_000, "{} survived", stats.live_count);

            // Seeding is a pure function of config and bank.
            let mut again = engine(&gpu, cfg);
            seed_engine_from_genome_bank(&mut again, &genomes).unwrap();
            assert_eq!(again.compute_state_hash(), hash);
            assert!(seed_engine_from_genome_bank(&mut again, &[]).is_err());
            assert_eq!(again.compute_state_hash(), hash);
        }
    }

    #[test]
    fn specimen_transplant_preserves_shape_state_and_genomes() {
        let dir = TempDir::new("specimen");
        for gpu in gpus() {
            let mut source = engine(&gpu, small());
            source.step(60);
            let path = dir.file("organism.flsp");
            let g = 136.0f32;
            // A 20x20 box straddling both seams, given in both supported notations.
            let count = export_specimen(&source, [126.0, 126.0], [10.0, 10.0], &path).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[..4], b"FLSP");
            export_specimen(&source, [-10.0, -10.0], [10.0, 10.0], &path).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), bytes);

            let state = source.download_state();
            let inside = |v: f32| !(10.0..126.0).contains(&v) || v == 10.0;
            let members: Vec<usize> = live(&state)
                .into_iter()
                .filter(|&i| state.cells[i].pos.iter().all(|&v| inside(v)))
                .collect();
            assert!(count > 0);
            assert_eq!(members.len(), count);

            let mut target = engine(
                &gpu,
                SimConfig {
                    seed: 99,
                    grid_size: 256,
                    max_cells: 12_000,
                    ..small()
                },
            );
            target.step(10);
            let before = live(&target.download_state()).len();
            // Near the seam of the target world, so the specimen wraps there too.
            let center = [2.0, 250.0];
            assert_eq!(
                transplant_specimen(&mut target, &path, center).unwrap(),
                count
            );
            assert_eq!(target.tick(), 10);
            let after = target.download_state();
            assert_eq!(live(&after).len(), before + count);
            assert_eq!(after.stats.live_count as usize, before + count);

            // Signed toroidal difference.
            let diff = |a: f32, b: f32, g: f32| (a - b + 1.5 * g).rem_euclid(g) - 0.5 * g;
            let placed: Vec<usize> = members
                .iter()
                .map(|&i| {
                    let weights = genome_of(&state, i);
                    let cell = &state.cells[i];
                    live(&after)
                        .into_iter()
                        .find(|&j| {
                            after.cells[j].hidden_packed == cell.hidden_packed
                                && after.cells[j].energy == cell.energy
                                && genome_of(&after, j) == weights
                        })
                        .expect("specimen cell missing from the target world")
                })
                .collect();
            let mut centroid = [0.0f32; 2];
            for (&i, &j) in members.iter().zip(&placed) {
                let (a, b) = (&state.cells[i], &after.cells[j]);
                let (a0, b0) = (&state.cells[members[0]], &after.cells[placed[0]]);
                assert_eq!((a.vel, a.polarity), (b.vel, b.polarity));
                assert_eq!(a.lineage_id, b.lineage_id);
                for axis in 0..2 {
                    assert!((0.0..256.0).contains(&b.pos[axis]));
                    let d_source = diff(a.pos[axis], a0.pos[axis], g);
                    let d_target = diff(b.pos[axis], b0.pos[axis], 256.0);
                    assert!((d_source - d_target).abs() < 1e-3);
                    centroid[axis] += diff(b.pos[axis], center[axis], 256.0) / count as f32;
                }
            }
            assert!(centroid.iter().all(|c| c.abs() < 1e-2), "{centroid:?}");

            target.step(20);
            let stats = target.read_stats();
            assert_eq!(stats.non_finite_count, 0);
            assert!(stats.live_count > 0);
            assert_eq!(
                live(&target.download_state()).len(),
                stats.live_count as usize
            );

            assert!(export_specimen(&source, [5.0, 5.0], [5.0, 5.0], &path).is_err());
        }
    }

    #[test]
    fn transplant_into_a_full_world_replaces_the_weakest_cells() {
        let dir = TempDir::new("full");
        for gpu in gpus() {
            let cfg = SimConfig {
                max_cells: 9_001,
                initial_pop: 8_990,
                ..small()
            };
            let source = engine(&gpu, SimConfig { seed: 3, ..small() });
            let path = dir.file("organism.flsp");
            let count = export_specimen(&source, [20.0, 20.0], [40.0, 40.0], &path).unwrap();
            assert!(count > 11);

            let mut sim = engine(&gpu, cfg);
            let before = sim.download_state();
            assert_eq!(
                transplant_specimen(&mut sim, &path, [68.0, 68.0]).unwrap(),
                count
            );
            let after = sim.download_state();
            assert_eq!(after.stats.live_count, 9_001);
            assert_eq!(live(&after).len(), 9_001);
            // 11 free slots, everything else evicts residents from the low-energy end.
            let replaced: Vec<usize> = (0..8_990)
                .filter(|&i| after.cells[i].pos != before.cells[i].pos)
                .collect();
            assert_eq!(replaced.len(), count - 11);
            let strongest_evicted = replaced
                .iter()
                .map(|&i| before.cells[i].energy)
                .fold(0.0, f32::max);
            let weaker = (0..8_990)
                .filter(|&i| before.cells[i].energy < strongest_evicted)
                .count();
            assert!(weaker < count - 11);
            sim.step(10);
            assert_eq!(sim.read_stats().non_finite_count, 0);
        }
    }
}
