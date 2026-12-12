//! Checkpoints (`.flf`) and specimens (`.flsp`) for the shared-genome developmental engine.
//!
//! Both share one container: a 4-byte magic, a little-endian `u32` JSON length, uncompressed JSON
//! metadata (so directory listings never touch the payload) and a zstd-compressed body of raw
//! little-endian GPU words. Files are written to a temporary sibling and renamed into place.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::SimConfig;
use crate::engine::{EngineState, SimEngine};
use crate::genome::{GENOME_FORMAT_VERSION, WorldGenome};
use crate::layout::{
    ALIVE_BIT, Cell, GENOME_MASK, IDENTITY_WORDS, SimStats, cell_genome, fresh_cell_id,
};
use crate::rnn::RnnShape;

const _: () = assert!(
    cfg!(target_endian = "little"),
    "GPU words are written to disk as they are in memory"
);

const CHECKPOINT_MAGIC: [u8; 4] = *b"FLF1";
const SPECIMEN_MAGIC: [u8; 4] = *b"FLSP";
/// Version 4 switched from per-cell i8 weight shards to a single shared `f32` `WorldGenome`.
/// Legacy versions <= 3 belong to `yannik_singlecell/` and are rejected explicitly.
const FORMAT_VERSION: u32 = 5;
const ZSTD_LEVEL: i32 = 3;
/// Upper bound on the JSON header, so a corrupt length cannot trigger a huge allocation.
const MAX_META_LEN: u32 = 16 * 1024 * 1024;

/// Network size of specimens (checkpoints record it in their config).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RnnMeta {
    pub rnn_hidden: u32,
    pub rnn_fan_in: u32,
}

impl Default for RnnMeta {
    fn default() -> Self {
        RnnShape::default().into()
    }
}

impl From<RnnShape> for RnnMeta {
    fn from(shape: RnnShape) -> Self {
        Self {
            rnn_hidden: shape.hidden(),
            rnn_fan_in: shape.fan_in(),
        }
    }
}

impl RnnMeta {
    fn shape(self) -> Result<RnnShape> {
        RnnShape::new(self.rnn_hidden, self.rnn_fan_in)
    }
}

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
    #[serde(default)]
    pub genome_hash: String,
    pub created_unix_ms: u64,
    /// Always names the fan-in explicitly, so that files outlive changes of the default.
    #[serde(deserialize_with = "config_with_fan_in")]
    pub config: SimConfig,
}

fn config_with_fan_in<'de, D: serde::Deserializer<'de>>(de: D) -> Result<SimConfig, D::Error> {
    let mut config = SimConfig::deserialize(de)?;
    if config.rnn_fan_in == 0 {
        config.rnn_fan_in = config.rnn_hidden;
    }
    Ok(config)
}

/// Single cell inside an exported multicellular specimen (positions relative to specimen centroid).
#[derive(Clone, Debug)]
pub struct SpecimenEntry {
    pub cell: Cell,
    /// Activations that do not fit into `cell`.
    pub hidden_ext: Vec<u32>,
    /// The cell's `IDENTITY_WORDS` identity words.
    pub identity: Vec<u32>,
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
    #[serde(flatten)]
    rnn: RnnMeta,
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
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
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
        "unsupported format version {format_version} (expected {FORMAT_VERSION}; files from before the identity vector, <= 4, are unsupported)"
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
    capture_checkpoint(engine, adapter_name, render_shader_hash)(path)
}

/// Download once on the simulation thread. The returned writer owns the snapshot so hashing
/// and compression can overlap subsequent ticks without touching the live engine.
pub fn capture_checkpoint(
    engine: &SimEngine,
    adapter_name: &str,
    render_shader_hash: &str,
) -> impl FnOnce(&Path) -> Result<CheckpointMeta> + Send + 'static {
    let state = engine.download_state();
    let config = engine.config().clone();
    let compute_shader_hash = engine.shader_hash();
    let adapter_name = adapter_name.to_owned();
    let render_shader_hash = render_shader_hash.to_owned();
    let created = SystemTime::now();
    move |path| {
        let meta = CheckpointMeta {
            format_version: FORMAT_VERSION,
            preset_name: config.preset_name.clone(),
            seed: config.seed,
            tick: state.tick,
            grid_size: config.grid_size,
            max_cells: config.max_cells,
            live_count: state.stats.live_count,
            adapter_name,
            compute_shader_hash,
            render_shader_hash,
            state_hash: state_hash(&state),
            genome_hash: WorldGenome::set_hash(&state.genomes),
            created_unix_ms: created
                .duration_since(UNIX_EPOCH)
                .context("system clock is before 1970")?
                .as_millis() as u64,
            config: SimConfig {
                rnn_fan_in: state.shape.fan_in(),
                ..config
            },
        };
        let json = serde_json::to_vec(&meta)?;
        let parsed: CheckpointMeta = serde_json::from_slice(&json)
            .context("config contains values that JSON cannot represent")?;
        ensure!(
            serde_json::to_vec(&parsed)? == json,
            "config does not survive a JSON round trip"
        );

        write_container(path, CHECKPOINT_MAGIC, &json, |body| {
            body.write_all(&state.tick.to_le_bytes())?;
            body.write_all(bytemuck::bytes_of(&state.stats))?;
            let weights = all_weights(&state);
            let sections = state_sections(&state, &weights);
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
}

/// Reads only the uncompressed header of a checkpoint.
pub fn read_checkpoint_meta(path: &Path) -> Result<CheckpointMeta> {
    File::open(path)
        .map_err(anyhow::Error::from)
        .and_then(|mut file| read_header(&mut file, CHECKPOINT_MAGIC))
        .with_context(|| format!("cannot read {}", path.display()))
}

/// Restores a checkpoint, including its config and shared `WorldGenome`.
/// On the same GPU model and shaders, stepping on is bit-identical to never having stopped.
pub fn load_checkpoint(engine: &mut SimEngine, path: &Path) -> Result<CheckpointMeta> {
    let (meta, state) = read_container(path, CHECKPOINT_MAGIC, read_state)?;
    ensure!(
        state_hash(&state) == meta.state_hash,
        "cannot read {}: state does not match its recorded hash",
        path.display()
    );

    let current = engine.config();
    if (current.grid_size, current.max_cells) != (meta.grid_size, meta.max_cells)
        || engine.rnn_shape() != state.shape
        || current.num_genomes != meta.config.num_genomes
    {
        engine.reset_with_genomes(meta.config.clone(), state.genomes.clone())?;
    } else {
        engine.update_config(meta.config.clone());
    }
    if meta.compute_shader_hash != engine.shader_hash() {
        tracing::warn!(
            path = %path.display(),
            "checkpoint was recorded with different compute shaders; continuation may diverge \
             from the original run"
        );
    }
    engine.upload_state(&state)?;
    Ok(meta)
}

fn read_state(meta: &CheckpointMeta, body: &mut dyn Read) -> Result<EngineState> {
    let config = &meta.config;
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

    let shape = config.rnn_shape()?;
    let genome_floats = shape.weight_vec4s() as usize * 4;
    // Genomes are stored back to back; files from before multiple genomes hold exactly one.
    let weight_floats = genome_floats * config.num_genomes as usize;
    let slots = config.max_cells as usize;
    let texels = |n: u32| n as usize * n as usize;
    let fine = texels(config.grid_size);
    let expected = [
        slots,
        weight_floats,
        slots * IDENTITY_WORDS as usize,
        slots * shape.hidden_ext_words() as usize,
        fine,
        fine,
        texels(config.grid_size / 2),
        texels(config.grid_size / 8),
        slots,
    ];
    let lengths = read_pod::<[u32; 9]>(body)?.map(|n| n as usize);
    ensure!(
        lengths == expected,
        "section lengths {lengths:?} do not match the config (expected {expected:?})"
    );
    let [cells, weights, identity, hidden_ext, fine_a, fine_b, med, coarse, cell_ids] = lengths;
    let cells = read_pods(body, cells)?;
    let weights: Vec<f32> = read_pods(body, weights)?;
    let genomes: Vec<WorldGenome> = weights
        .chunks_exact(genome_floats)
        .map(|weights| WorldGenome {
            format_version: GENOME_FORMAT_VERSION,
            rnn_hidden: shape.hidden(),
            rnn_fan_in: shape.fan_in(),
            weights: weights.to_vec(),
        })
        .collect();
    genomes.iter().try_for_each(|genome| genome.validate(shape))?;
    Ok(EngineState {
        shape,
        tick,
        stats,
        cells,
        genomes,
        identity: read_pods(body, identity)?,
        hidden_ext: read_pods(body, hidden_ext)?,
        fine_a: read_pods(body, fine_a)?,
        fine_b: read_pods(body, fine_b)?,
        med: read_pods(body, med)?,
        coarse: read_pods(body, coarse)?,
        cell_ids: read_pods(body, cell_ids)?,
    })
}

/// Element count and raw bytes of every state array, in file and hash order.
/// Every genome's weights back to back, as stored in a checkpoint.
fn all_weights(state: &EngineState) -> Vec<f32> {
    state
        .genomes
        .iter()
        .flat_map(|genome| genome.weights.iter().copied())
        .collect()
}

fn state_sections<'a>(state: &'a EngineState, weights: &'a [f32]) -> [(usize, &'a [u8]); 9] {
    fn section<T: bytemuck::Pod>(values: &[T]) -> (usize, &[u8]) {
        (values.len(), bytemuck::cast_slice(values))
    }
    [
        section(&state.cells),
        section(weights),
        section(&state.identity),
        section(&state.hidden_ext),
        section(&state.fine_a),
        section(&state.fine_b),
        section(&state.med),
        section(&state.coarse),
        section(&state.cell_ids),
    ]
}

/// Hex [`SimEngine::compute_state_hash`] of a downloaded state, without a second GPU readback.
fn state_hash(state: &EngineState) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&state.tick.to_le_bytes());
    hasher.update(bytemuck::bytes_of(&state.stats));
    let weights = all_weights(state);
    for (_, bytes) in state_sections(state, &weights) {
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

fn hidden_ext_of(state: &EngineState, slot: usize) -> Vec<u32> {
    let slots = state.cells.len();
    let rows = state.hidden_ext.chunks_exact(slots);
    rows.map(|row| row[slot]).collect()
}

fn identity_of(state: &EngineState, slot: usize) -> &[u32] {
    &state.identity[slot * IDENTITY_WORDS as usize..][..IDENTITY_WORDS as usize]
}

fn set_hidden_ext(state: &mut EngineState, slot: usize, values: &[u32]) {
    let slots = state.cells.len();
    for (row, &value) in state.hidden_ext.chunks_exact_mut(slots).zip(values) {
        row[slot] = value;
    }
}

fn wrap(v: f32, g: f32) -> f32 {
    let wrapped = v.rem_euclid(g);
    if wrapped < g { wrapped } else { 0.0 }
}

// ================================================================================================
// Specimens
// ================================================================================================

/// Exports every live cell inside the box (texel coordinates, edges included) with its state and
/// the genome most of those cells run, and returns how many cells were exported.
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
    let corner = bbox_min.map(|v| wrap(v, g));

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
        rnn: state.shape.into(),
    };
    // A specimen carries one genome: the one most of its cells run.
    let mut votes = vec![0usize; state.genomes.len()];
    for &(slot, _) in &members {
        votes[cell_genome(state.cells[slot].flags_color) as usize] += 1;
    }
    let dominant = (0..votes.len()).max_by_key(|&i| (votes[i], std::cmp::Reverse(i)));
    let genome = &state.genomes[dominant.unwrap_or(0)];
    write_container(path, SPECIMEN_MAGIC, &serde_json::to_vec(&meta)?, |body| {
        body.write_all(genome.as_bytes())?;
        for &(slot, offset) in &members {
            let cell = Cell {
                pos: [offset[0] - centroid[0], offset[1] - centroid[1]],
                ..state.cells[slot]
            };
            body.write_all(bytemuck::bytes_of(&cell))?;
            body.write_all(bytemuck::cast_slice(&hidden_ext_of(&state, slot)))?;
            body.write_all(bytemuck::cast_slice(identity_of(&state, slot)))?;
        }
        Ok(())
    })?;
    Ok(members.len())
}

fn load_specimen(path: &Path) -> Result<(SpecimenMeta, WorldGenome, Vec<SpecimenEntry>)> {
    let (meta, (genome, entries)) = read_container(
        path,
        SPECIMEN_MAGIC,
        |meta: &SpecimenMeta, body: &mut dyn Read| {
            let shape = meta.rnn.shape()?;
            let weights: Vec<f32> = read_pods(body, shape.weight_vec4s() as usize * 4)?;
            let genome = WorldGenome {
                format_version: GENOME_FORMAT_VERSION,
                rnn_hidden: shape.hidden(),
                rnn_fan_in: shape.fan_in(),
                weights,
            };
            genome.validate(shape)?;
            let entries = (0..meta.count)
                .map(|_| {
                    Ok(SpecimenEntry {
                        cell: read_pod(body)?,
                        hidden_ext: read_pods(body, shape.hidden_ext_words() as usize)?,
                        identity: read_pods(body, IDENTITY_WORDS as usize)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((genome, entries))
        },
    )?;
    Ok((meta, genome, entries))
}

/// Adds a specimen to the running world, centred on `target_center` (wrapped onto the torus),
/// installs its genome as the world's first one, which its cells run, and returns the number of
/// cells placed.
pub fn transplant_specimen(
    engine: &mut SimEngine,
    path: &Path,
    target_center: [f32; 2],
) -> Result<usize> {
    ensure!(
        target_center.iter().all(|v| v.is_finite()),
        "target centre {target_center:?} is not finite"
    );
    let (meta, genome, specimen) = load_specimen(path)?;
    ensure!(
        meta.rnn.shape()? == engine.rnn_shape(),
        "the specimen has {}, but this world uses {}",
        meta.rnn.shape()?,
        engine.rnn_shape()
    );
    let config = engine.config();
    let g = config.grid_size as f32;
    let scale = config.cell_diameter_texels / meta.cell_diameter_texels;
    ensure!(
        scale.is_finite() && scale > 0.0,
        "specimen has an invalid cell diameter {}",
        meta.cell_diameter_texels
    );
    let mut state = engine.download_state();
    state.genomes[0] = genome;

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
            flags_color: (entry.cell.flags_color & !GENOME_MASK) | ALIVE_BIT,
            ..entry.cell
        };
        set_hidden_ext(&mut state, slot, &entry.hidden_ext);
        state.identity[slot * IDENTITY_WORDS as usize..][..IDENTITY_WORDS as usize]
            .copy_from_slice(&entry.identity);
        state.cell_ids[slot] = fresh_cell_id(state.tick, slot as u32);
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
    use crate::gpu::GpuContext;

    fn gpus() -> Vec<GpuContext> {
        (0..GpuContext::list_adapters().len())
            .filter_map(|i| GpuContext::new_headless(i).ok())
            .collect()
    }

    fn engine(gpu: &GpuContext, cfg: SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).unwrap()
    }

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
    fn deferred_checkpoint_keeps_the_captured_tick() {
        let dir = TempDir::new("deferred");
        for gpu in gpus() {
            let mut sim = engine(&gpu, small());
            sim.step(3);
            let expected = sim.compute_state_hash();
            let write = capture_checkpoint(&sim, &gpu.info.name, "");
            sim.step(5);
            let path = dir.file("deferred.flf");
            assert_eq!(write(&path).unwrap().tick, 3);
            load_checkpoint(&mut sim, &path).unwrap();
            assert_eq!(sim.compute_state_hash(), expected);
        }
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
            assert_eq!(meta.genome_hash, sim.genome().hash());
            assert_eq!(meta.compute_shader_hash, sim.shader_hash());
            assert_eq!(meta.live_count, sim.read_stats().live_count);
            assert_eq!((meta.tick, meta.seed), (120, small().seed));
            let files = std::fs::read_dir(path.parent().unwrap()).unwrap().count();
            assert_eq!(files, 1, "temporary file left behind");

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
    fn checkpoints_keep_every_genome() {
        let dir = TempDir::new("genomes");
        for gpu in gpus().into_iter().take(1) {
            let cfg = SimConfig {
                num_genomes: 3,
                ..small()
            };
            let mut continuous = engine(&gpu, cfg.clone());
            continuous.step(60);
            let reference = continuous.compute_state_hash();

            let mut sim = engine(&gpu, cfg.clone());
            sim.step(40);
            let path = dir.file("three.flf");
            let meta = save_checkpoint(&sim, &gpu.info.name, "render-hash", &path).unwrap();
            assert_eq!(meta.config.num_genomes, 3);
            assert_eq!(meta.genome_hash, WorldGenome::set_hash(sim.genomes()));
            assert_ne!(meta.genome_hash, sim.genome().hash());

            // Loads into a world with another number of genomes, and continues bit-exactly.
            let mut fresh = engine(&gpu, small());
            load_checkpoint(&mut fresh, &path).unwrap();
            assert_eq!(fresh.genomes(), sim.genomes());
            fresh.step(20);
            assert_eq!(fresh.compute_state_hash(), reference);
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
    fn legacy_checkpoint_versions_are_rejected() {
        let dir = TempDir::new("legacy-v3");
        let gpu = &gpus()[0];
        let sim = engine(gpu, small());
        let path = dir.file("v4.flf");
        let meta = save_checkpoint(&sim, "", "", &path).unwrap();
        for old_ver in [1u32, 2, 3] {
            let mut json_val = serde_json::to_value(&meta).unwrap();
            json_val["format_version"] = old_ver.into();
            let json = serde_json::to_vec(&json_val).unwrap();
            let old_path = dir.file(&format!("v{old_ver}.flf"));
            write_container(&old_path, CHECKPOINT_MAGIC, &json, |_| Ok(())).unwrap();
            let err = format!("{:#}", read_checkpoint_meta(&old_path).unwrap_err());
            assert!(
                err.contains("unsupported format version"),
                "expected legacy rejection for v{old_ver}, got: {err}"
            );
        }
    }

    #[test]
    fn specimen_transplant_preserves_shape_state_and_genome() {
        let dir = TempDir::new("specimen");
        for gpu in gpus() {
            let mut source = engine(&gpu, small());
            source.step(60);
            let path = dir.file("organism.flsp");
            let g = 136.0f32;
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
            let center = [2.0, 250.0];
            assert_eq!(
                transplant_specimen(&mut target, &path, center).unwrap(),
                count
            );
            assert_eq!(target.tick(), 10);
            let after = target.download_state();
            assert_eq!(after.genomes, state.genomes);
            assert_eq!(live(&after).len(), before + count);
            assert_eq!(after.stats.live_count as usize, before + count);

            let diff = |a: f32, b: f32, g: f32| (a - b + 1.5 * g).rem_euclid(g) - 0.5 * g;
            let placed: Vec<usize> = members
                .iter()
                .map(|&i| {
                    let cell = &state.cells[i];
                    live(&after)
                        .into_iter()
                        .find(|&j| {
                            after.cells[j].hidden_packed == cell.hidden_packed
                                && after.cells[j].energy == cell.energy
                                && after.cells[j].age == cell.age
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
    fn larger_networks_survive_every_file_type() {
        let dir = TempDir::new("network");
        for gpu in gpus() {
            let cfg = SimConfig {
                rnn_hidden: 24,
                rnn_fan_in: 12,
                ..small()
            };
            let mut source = engine(&gpu, cfg.clone());
            source.step(60);
            let state = source.download_state();

            let path = dir.file("run.flf");
            let meta = save_checkpoint(&source, &gpu.info.name, "", &path).unwrap();
            assert_eq!(meta.state_hash, hex(source.compute_state_hash()));
            let mut sim = engine(&gpu, small());
            load_checkpoint(&mut sim, &path).unwrap();
            assert_eq!(sim.shader_hash(), meta.compute_shader_hash);
            sim.step(20);
            source.step(20);
            assert_eq!(sim.compute_state_hash(), source.compute_state_hash());

            sim.upload_state(&state).unwrap();
            let specimen = dir.file("a.flsp");
            let count = export_specimen(&sim, [10.0, 10.0], [40.0, 40.0], &specimen).unwrap();
            let mut other = engine(&gpu, small());
            let untouched = other.compute_state_hash();
            let err = transplant_specimen(&mut other, &specimen, [5.0, 5.0]).unwrap_err();
            assert!(err.to_string().contains("24 neurons"), "{err}");
            assert_eq!(other.compute_state_hash(), untouched);

            let mut target = engine(&gpu, SimConfig { seed: 99, ..cfg });
            let placed = transplant_specimen(&mut target, &specimen, [5.0, 5.0]).unwrap();
            assert_eq!(placed, count);
            let after = target.download_state();
            assert_eq!(after.genomes, state.genomes);
            let (_, _, entries) = load_specimen(&specimen).unwrap();
            for (slot, entry) in (9_000..).zip(&entries) {
                assert_eq!(after.cells[slot].hidden_packed, entry.cell.hidden_packed);
                assert_eq!(hidden_ext_of(&after, slot), entry.hidden_ext);
            }
            target.step(20);
            assert_eq!(target.read_stats().non_finite_count, 0);
        }
    }

    #[test]
    fn checkpoints_name_their_fan_in() {
        let dir = TempDir::new("fan-in");
        let gpu = &gpus()[0];
        for (rnn_fan_in, resolved) in [(0, 32), (40, 40)] {
            let config = SimConfig { rnn_hidden: 40, rnn_fan_in, ..small() };
            let saved =
                save_checkpoint(&engine(gpu, config), "", "", &dir.file("c.flf")).unwrap();
            assert_eq!(saved.config.rnn_fan_in, resolved);
            let mut json = serde_json::to_value(&saved).unwrap();
            json["config"]["rnn_fan_in"] = 0.into();
            let old: CheckpointMeta = serde_json::from_value(json).unwrap();
            assert_eq!(old.config.rnn_fan_in, 40);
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
