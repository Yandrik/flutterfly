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

use anyhow::{Context, Result, bail, ensure};
use bytemuck::Zeroable;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::SimConfig;
use crate::crafting::{CraftingTree, MAX_ITEMS, MaterialCounter, MaterialStats};
use crate::engine::{EngineState, SimEngine};
use crate::layout::{
    ALIVE_BIT, CELL_HIDDEN, Cell, SimStats, fresh_cell_id, hsv_to_rgb, pack_flags_color,
    pack2x16snorm, pcg4d,
};
use crate::rnn::RnnShape;

const _: () = assert!(
    cfg!(target_endian = "little"),
    "GPU words are written to disk as they are in memory"
);

const CHECKPOINT_MAGIC: [u8; 4] = *b"FLF1";
const GENOME_BANK_MAGIC: [u8; 4] = *b"FLGB";
const SPECIMEN_MAGIC: [u8; 4] = *b"FLSP";
// Version 2 added configurable network sizes. Version 1 files always hold the default network.
// Version 3 added cell ids to checkpoints; older ones get fresh ids when they are loaded.
// Particle worlds added a stats word and a food plane after the nine v3 sections.
const FOOD_VERSION: u32 = 4;
// Version 5 packed pellet positions, which older readers would take for additional energy.
/// Checkpoints with contact adhesion: genomes carry the contact and adhesion weights behind the
/// core network, and a tenth section holds every cell's adhesion values. Whether there is a food
/// plane now follows from the config. Older checkpoints are brought up to this on loading.
const CHECKPOINT_VERSION: u32 = 6;
/// Genome banks and specimens whose genomes carry the contact and adhesion weights. Older ones
/// hold the core network only and get zeros for the rest.
const GENOME_VERSION: u32 = 4;
const ZSTD_LEVEL: i32 = 3;
/// Upper bound on the JSON header, so a corrupt length cannot trigger a huge allocation.
const MAX_META_LEN: u32 = 16 * 1024 * 1024;

/// Network size of genome banks and specimens (checkpoints record it in their config).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RnnMeta {
    pub rnn_hidden: u32,
    pub rnn_fan_in: u32,
    /// Genomes of worlds with materials end with the enzyme word. Left out of the JSON otherwise,
    /// so banks without materials are written exactly as before.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub enzymes: bool,
    /// Phase-2 inputs and outputs. Missing means the phase-1 enzyme-only layout.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub materials_io: bool,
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
            enzymes: shape.enzymes(),
            materials_io: shape.materials_io(),
        }
    }
}

impl RnnMeta {
    fn shape(self) -> Result<RnnShape> {
        Ok(RnnShape::new(self.rnn_hidden, self.rnn_fan_in)?
            .with_enzymes(self.enzymes)
            .with_materials(self.materials_io))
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
    pub created_unix_ms: u64,
    /// Full records keep a world's generated tree stable across generator changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree: Option<CraftingTree>,
    /// Always names the fan-in explicitly, so that files outlive changes of the default.
    #[serde(deserialize_with = "config_with_fan_in")]
    pub config: SimConfig,
}

/// Files that left the fan-in to the default were written when that meant fully connected.
fn config_with_fan_in<'de, D: serde::Deserializer<'de>>(de: D) -> Result<SimConfig, D::Error> {
    let mut config = SimConfig::deserialize(de)?;
    if config.rnn_fan_in == 0 {
        config.rnn_fan_in = config.rnn_hidden;
    }
    Ok(config)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenomeBankMeta {
    pub format_version: u32,
    pub source_preset: String,
    pub source_seed: u64,
    pub source_tick: u32,
    pub count: u32,
    #[serde(flatten)]
    pub rnn: RnnMeta,
}

/// Single heritable cell genome exported into a `.flgb` genome bank.
#[derive(Clone, Debug)]
pub struct GenomeEntry {
    pub traits_packed: [u32; 2],
    pub lineage_id: u32,
    pub shape: RnnShape,
    pub weights: Vec<u32>,
}

/// Single cell inside an exported multicellular specimen (positions relative to specimen centroid).
#[derive(Clone, Debug)]
pub struct SpecimenEntry {
    pub cell: Cell,
    /// Activations that do not fit into `cell`.
    pub hidden_ext: Vec<u32>,
    pub weights: Vec<u32>,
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
    let latest = if magic == CHECKPOINT_MAGIC {
        CHECKPOINT_VERSION
    } else {
        GENOME_VERSION
    };
    ensure!(
        (1..=latest).contains(&format_version),
        "unsupported format version {format_version} (expected 1..={latest})"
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
    let tree = engine.crafting_tree().cloned();
    let created = SystemTime::now();
    move |path| {
        let format_version = CHECKPOINT_VERSION;
        let food = config.food_particles;
        let meta = CheckpointMeta {
            format_version,
            preset_name: config.preset_name.clone(),
            seed: config.seed,
            tick: state.tick,
            grid_size: config.grid_size,
            max_cells: config.max_cells,
            live_count: state.stats.live_count,
            adapter_name,
            compute_shader_hash,
            render_shader_hash,
            state_hash: state_hash_with_tree(&state, format_version, food, tree.as_ref()),
            created_unix_ms: created
                .duration_since(UNIX_EPOCH)
                .context("system clock is before 1970")?
                .as_millis() as u64,
            tree: tree.clone(),
            config: SimConfig {
                rnn_fan_in: state.shape.fan_in(),
                ..config
            },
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
            body.write_all(state.stats.checkpoint_bytes(food))?;
            let sections = state_sections(&state);
            for (len, _) in sections {
                body.write_all(&(len as u32).to_le_bytes())?;
            }
            for (_, bytes) in sections {
                body.write_all(bytes)?;
            }
            if food {
                body.write_all(bytemuck::cast_slice(&state.food))?;
            }
            if meta.tree.is_some() {
                let lengths = [
                    state.cell_items.len(),
                    state.items.len(),
                    state.material_outputs.len(),
                    1,
                    state.material_counters.len(),
                ];
                for len in lengths {
                    body.write_all(&(len as u32).to_le_bytes())?;
                }
                body.write_all(bytemuck::cast_slice(&state.cell_items))?;
                body.write_all(bytemuck::cast_slice(&state.items))?;
                body.write_all(bytemuck::cast_slice(&state.material_outputs))?;
                body.write_all(bytemuck::bytes_of(&state.material_stats))?;
                body.write_all(bytemuck::cast_slice(&state.material_counters))?;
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

/// Restores a checkpoint, including its config. The file is fully decoded and verified against its
/// state hash first, so a damaged checkpoint leaves the running world untouched.
///
/// On the same GPU model and shaders, stepping on is bit-identical to never having stopped.
pub fn load_checkpoint(engine: &mut SimEngine, path: &Path) -> Result<CheckpointMeta> {
    let (meta, mut state) = read_container(path, CHECKPOINT_MAGIC, read_state)?;
    ensure!(
        state_hash_with_tree(
            &state,
            meta.format_version,
            stores_food(&meta),
            meta.tree.as_ref()
        ) == meta.state_hash,
        "cannot read {}: state does not match its recorded hash",
        path.display()
    );
    upgrade_state(&mut state, meta.config.rnn_shape()?)?;

    let current = engine.config();
    if (current.grid_size, current.max_cells) != (meta.grid_size, meta.max_cells)
        || engine.rnn_shape() != state.shape
        || !crate::engine::same_materials_world(&current.materials, &meta.config.materials)
    {
        engine.reset(meta.config.clone())?;
    } else {
        engine.update_config(meta.config.clone());
    }
    if let Some(tree) = meta.tree.clone() {
        engine.restore_crafting_tree(tree)?;
    }
    // Only now is the engine running the shaders for the checkpoint's network size.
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

/// Whether the file has a food plane and the stats word that goes with it.
fn stores_food(meta: &CheckpointMeta) -> bool {
    if meta.format_version >= CHECKPOINT_VERSION {
        meta.config.food_particles
    } else {
        meta.format_version >= FOOD_VERSION
    }
}

/// Brings a state read from a file older than [`CHECKPOINT_VERSION`] up to the current layout: the
/// contact and adhesion weights are appended as zeros, with which every network computes exactly
/// what it did, and no cell shows any adhesion yet. Does nothing to a current state.
fn upgrade_state(state: &mut EngineState, target: RnnShape) -> Result<()> {
    let slots = state.cells.len();
    let lo = slots.div_ceil(2);
    let target_words = target.weight_words() as usize;
    for (shard, rows) in [
        (&mut state.weights_lo, lo),
        (&mut state.weights_hi, slots - lo),
    ] {
        ensure!(
            rows > 0 && shard.len() % rows == 0,
            "checkpoint genome rows are malformed"
        );
        let old_words = shard.len() / rows;
        ensure!(
            old_words <= target_words,
            "checkpoint genome has more words than {target}"
        );
        if old_words != target_words {
            let mut extended = vec![0; rows * target_words];
            for word in 0..old_words {
                extended[word * rows..(word + 1) * rows]
                    .copy_from_slice(&shard[word * rows..(word + 1) * rows]);
            }
            *shard = extended;
        }
    }
    state.shape = target;
    state.adhesion.resize(slots, 0);
    Ok(())
}

/// Reads the state as the file stores it; see [`upgrade_state`].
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
    let mut stats = SimStats::zeroed();
    let current = meta.format_version >= CHECKPOINT_VERSION;
    let len = stats.checkpoint_bytes(stores_food(meta)).len();
    body.read_exact(&mut bytemuck::bytes_of_mut(&mut stats)[..len])?;

    // Check every length before allocating anything.
    let target_shape = config.rnn_shape()?;
    let legacy_phase1 = meta.format_version == CHECKPOINT_VERSION
        && config.materials.enabled
        && meta.tree.is_none();
    let shape = if legacy_phase1 {
        RnnShape::new(config.rnn_hidden, config.rnn_fan_in)?.with_enzymes(true)
    } else {
        target_shape
    };
    let words = if current {
        shape.weight_words()
    } else {
        shape.core_weight_words()
    } as usize;
    let slots = config.max_cells as usize;
    let lo = slots.div_ceil(2);
    let texels = |n: u32| n as usize * n as usize;
    let fine = texels(config.grid_size);
    let expected = [
        slots,
        lo * words,
        (slots - lo) * words,
        slots * shape.hidden_ext_words() as usize,
        fine,
        fine,
        texels(config.grid_size / 2),
        texels(config.grid_size / 8),
        slots,
        if current { slots } else { 0 },
    ];
    let lengths = match meta.format_version {
        1 => {
            let [cells, lo, hi, grids @ ..] = read_pod::<[u32; 7]>(body)?;
            let [fine_a, fine_b, med, coarse] = grids;
            [
                cells,
                lo,
                hi,
                0,
                fine_a,
                fine_b,
                med,
                coarse,
                config.max_cells,
                0,
            ]
        }
        2 => {
            let [cells, lo, hi, ext, grids @ ..] = read_pod::<[u32; 8]>(body)?;
            let [fine_a, fine_b, med, coarse] = grids;
            [
                cells,
                lo,
                hi,
                ext,
                fine_a,
                fine_b,
                med,
                coarse,
                config.max_cells,
                0,
            ]
        }
        3..CHECKPOINT_VERSION => {
            let [sections @ .., cell_ids] = read_pod::<[u32; 9]>(body)?;
            let [cells, lo, hi, ext, fine_a, fine_b, med, coarse] = sections;
            [cells, lo, hi, ext, fine_a, fine_b, med, coarse, cell_ids, 0]
        }
        _ => read_pod::<[u32; 10]>(body)?,
    }
    .map(|n| n as usize);
    ensure!(
        lengths == expected,
        "section lengths {lengths:?} do not match the config (expected {expected:?})"
    );
    let [
        cells,
        weights_lo,
        weights_hi,
        hidden_ext,
        fine_a,
        fine_b,
        med,
        coarse,
        cell_ids,
        adhesion,
    ] = lengths;
    ensure!(
        config.food_particles == stores_food(meta),
        "inconsistent food plane"
    );
    let mut state = EngineState {
        shape,
        tick,
        stats,
        cells: read_pods(body, cells)?,
        weights_lo: read_pods(body, weights_lo)?,
        weights_hi: read_pods(body, weights_hi)?,
        hidden_ext: read_pods(body, hidden_ext)?,
        fine_a: read_pods(body, fine_a)?,
        fine_b: read_pods(body, fine_b)?,
        med: read_pods(body, med)?,
        coarse: read_pods(body, coarse)?,
        cell_ids: if meta.format_version < 3 {
            (0..config.max_cells)
                .map(|slot| fresh_cell_id(tick, slot))
                .collect()
        } else {
            read_pods(body, cell_ids)?
        },
        adhesion: read_pods(body, adhesion)?,
        food: if config.food_particles {
            read_pods(body, fine)?
        } else {
            vec![0; fine]
        },
        ..EngineState::default()
    };
    if meta.tree.is_some() {
        ensure!(
            meta.format_version >= CHECKPOINT_VERSION && config.materials.enabled,
            "material tree is only valid in a version 6 materials checkpoint"
        );
        let [cell_items, items, outputs, material_stats, counters] =
            read_pod::<[u32; 5]>(body)?.map(|n| n as usize);
        let expected = [slots, fine, slots, 1, MAX_ITEMS as usize];
        let lengths = [cell_items, items, outputs, material_stats, counters];
        ensure!(
            lengths == expected,
            "material section lengths {lengths:?} do not match {expected:?}"
        );
        state.cell_items = read_pods(body, cell_items)?;
        state.items = read_pods(body, items)?;
        state.material_outputs = read_pods(body, outputs)?;
        state.material_stats = read_pod(body)?;
        state.material_counters = read_pods(body, counters)?;
    }
    Ok(state)
}

/// Element count and raw bytes of every state array, in file and hash order.
fn state_sections(state: &EngineState) -> [(usize, &[u8]); 10] {
    fn section<T: bytemuck::Pod>(values: &[T]) -> (usize, &[u8]) {
        (values.len(), bytemuck::cast_slice(values))
    }
    [
        section(&state.cells),
        section(&state.weights_lo),
        section(&state.weights_hi),
        section(&state.hidden_ext),
        section(&state.fine_a),
        section(&state.fine_b),
        section(&state.med),
        section(&state.coarse),
        section(&state.cell_ids),
        section(&state.adhesion),
    ]
}

/// Hex [`SimEngine::compute_state_hash`] of a downloaded state, without a second GPU readback.
/// For older format versions this covers only what their files store, i.e. not the cell ids or
/// the adhesion values. `food` says whether the state has a food plane, see [`stores_food`].
#[cfg(test)]
fn state_hash(state: &EngineState, format_version: u32, food: bool) -> String {
    state_hash_with_tree(state, format_version, food, None)
}

fn state_hash_with_tree(
    state: &EngineState,
    format_version: u32,
    food: bool,
    tree: Option<&CraftingTree>,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&state.tick.to_le_bytes());
    hasher.update(state.stats.checkpoint_bytes(food));
    let sections = state_sections(state);
    let stored = match format_version {
        ..3 => &sections[..8],
        3..CHECKPOINT_VERSION => &sections[..9],
        _ => &sections[..],
    };
    for (_, bytes) in stored {
        hasher.update(bytes);
    }
    if food {
        hasher.update(bytemuck::cast_slice(&state.food));
    }
    if let Some(tree) = tree {
        hasher.update(bytemuck::cast_slice(&state.cell_items));
        hasher.update(bytemuck::cast_slice(&state.items));
        hasher.update(bytemuck::cast_slice(&state.material_outputs));
        let mut material_bytes = bytemuck::bytes_of(&state.material_stats).to_vec();
        material_bytes.extend_from_slice(bytemuck::cast_slice(&state.material_counters));
        for item in 0..MAX_ITEMS as usize {
            let at = std::mem::size_of::<MaterialStats>()
                + item * std::mem::size_of::<MaterialCounter>();
            for field in [0usize, 4, 20] {
                material_bytes[at + field..at + field + 4].fill(0);
            }
        }
        hasher.update(&material_bytes);
        hasher.update(&serde_json::to_vec(tree).expect("crafting tree serializes"));
    }
    hasher.finalize().to_hex().to_string()
}

// ================================================================================================
// State access helpers
// ================================================================================================

fn is_alive(cell: &Cell) -> bool {
    cell.flags_color & ALIVE_BIT != 0
}

/// Finds a genome in the structure-of-arrays shards: whether it is in the second shard, its column,
/// and the row length.
fn weight_column(state: &EngineState, slot: usize) -> (bool, usize, usize) {
    let lo = state.cells.len().div_ceil(2);
    if slot < lo {
        (false, slot, lo)
    } else {
        (true, slot - lo, state.cells.len() - lo)
    }
}

fn genome_of(state: &EngineState, slot: usize) -> Vec<u32> {
    let (second, column, row) = weight_column(state, slot);
    let shard = if second {
        &state.weights_hi
    } else {
        &state.weights_lo
    };
    shard[column..].iter().step_by(row).copied().collect()
}

fn set_genome(state: &mut EngineState, slot: usize, genome: &[u32]) {
    let (second, column, row) = weight_column(state, slot);
    let shard = if second {
        &mut state.weights_hi
    } else {
        &mut state.weights_lo
    };
    for (stored, &value) in shard[column..].iter_mut().step_by(row).zip(genome) {
        *stored = value;
    }
}

/// Gathers the activations of one cell that do not fit into `Cell`.
fn hidden_ext_of(state: &EngineState, slot: usize) -> Vec<u32> {
    let slots = state.cells.len();
    let rows = state.hidden_ext.chunks_exact(slots);
    rows.map(|row| row[slot]).collect()
}

fn set_hidden_ext(state: &mut EngineState, slot: usize, values: &[u32]) {
    let slots = state.cells.len();
    for (row, &value) in state.hidden_ext.chunks_exact_mut(slots).zip(values) {
        row[slot] = value;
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
        format_version: GENOME_VERSION,
        source_preset: config.preset_name.clone(),
        source_seed: config.seed,
        source_tick: state.tick,
        count: slots.len() as u32,
        rnn: state.shape.into(),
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

/// One genome of a bank or specimen. Files older than [`GENOME_VERSION`] hold the core network
/// only; the contact and adhesion weights behind it start as zeros, which leaves the network's
/// behaviour as it was.
fn read_genome(body: &mut dyn Read, shape: RnnShape, format_version: u32) -> Result<Vec<u32>> {
    let stored = if format_version >= GENOME_VERSION {
        shape.weight_words()
    } else {
        shape.core_weight_words()
    };
    let mut weights = read_pods(body, stored as usize)?;
    weights.resize(shape.weight_words() as usize, 0);
    Ok(weights)
}

pub fn load_genome_bank(path: &Path) -> Result<(GenomeBankMeta, Vec<GenomeEntry>)> {
    read_container(
        path,
        GENOME_BANK_MAGIC,
        |meta: &GenomeBankMeta, body: &mut dyn Read| {
            let shape = meta.rnn.shape()?;
            (0..meta.count)
                .map(|_| {
                    Ok(GenomeEntry {
                        traits_packed: read_pod(body)?,
                        lineage_id: read_pod(body)?,
                        shape,
                        weights: read_genome(body, shape, meta.format_version)?,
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
/// First of one stream per four neurons.
const STREAM_HIDDEN: u32 = 0x3002;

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
    let shape = engine.rnn_shape();
    if let Some(other) = genomes
        .iter()
        .find(|genome| !genome.shape.can_zero_pad_to(shape))
    {
        bail!(
            "the genome bank was bred with {}, but this world uses {shape}",
            other.shape
        );
    }
    // Start from the engine's own tick-0 fields and stats; only the population is replaced.
    engine.reset(engine.config().clone())?;
    let converted_genomes: Vec<Vec<u32>> = genomes
        .iter()
        .enumerate()
        .map(|(index, genome)| {
            let mut weights = genome.shape.zero_pad_genome(shape, &genome.weights)?;
            if !genome.shape.enzymes() {
                if let Some(word) = shape.enzyme_word() {
                    // Legacy genomes start with the target world's founder-density distribution;
                    // repeated cells from one bank entry still share the same enzyme word.
                    weights[word as usize] = engine.founder_enzymes_for(index as u32);
                }
            }
            Ok(weights)
        })
        .collect::<Result<_>>()?;
    let mut state = engine.download_state();
    let config = engine.config();
    let count = config.initial_pop as usize;

    let genome_at = |slot: usize| &genomes[(slot / POCKET_CELLS) % genomes.len()];
    state.cells.fill(Cell::zeroed());
    for (slot, cell) in state.cells[..count].iter_mut().enumerate() {
        *cell = pocket_cell(config, slot, genome_at(slot));
    }
    state.hidden_ext.fill(0);
    state.adhesion.fill(0);
    let slots = state.cells.len();
    for (row, pair) in state
        .hidden_ext
        .chunks_exact_mut(slots)
        .zip(CELL_HIDDEN as usize / 2..)
    {
        for (slot, packed) in row[..count].iter_mut().enumerate() {
            *packed = pocket_hidden_pair(config, slot, pair);
        }
    }
    // Word by word, i.e. along the rows of the structure-of-arrays layout.
    let lo = engine.weights_half_slots() as usize;
    for (shard, row_len, first) in [
        (&mut state.weights_lo, lo, 0),
        (&mut state.weights_hi, slots - lo, lo),
    ] {
        for (word, row) in shard.chunks_exact_mut(row_len).enumerate() {
            for (slot, value) in (first..).zip(row) {
                *value = if slot < count {
                    converted_genomes[(slot / POCKET_CELLS) % genomes.len()][word]
                } else {
                    0
                };
            }
        }
    }
    state.stats = SimStats {
        live_count: config.initial_pop,
        free_count: config.max_cells - config.initial_pop,
        pop_ema: config.initial_pop as f32,
        oasis_power_eff: state.stats.oasis_power_eff,
        ambient_energy_eff: state.stats.ambient_energy_eff,
        ..SimStats::zeroed()
    };
    engine.upload_state(&state)?;
    Ok(count)
}

/// Four uniforms in `[0, 1)`.
fn pocket_unit(config: &SimConfig, id: usize, stream: u32) -> [f32; 4] {
    pcg4d([
        config.seed as u32,
        (config.seed >> 32) as u32 ^ SEED_SALT,
        id as u32,
        stream,
    ])
    .map(|r| (r >> 8) as f32 / 16_777_216.0)
}

/// Activations `2 * pair` and `2 * pair + 1`: small and random, to break the symmetry between clones.
fn pocket_hidden_pair(config: &SimConfig, slot: usize, pair: usize) -> u32 {
    let r = pocket_unit(config, slot, STREAM_HIDDEN + pair as u32 / 2);
    let [a, b] = [r[pair % 2 * 2], r[pair % 2 * 2 + 1]].map(|x| 0.4 * (x - 0.5));
    pack2x16snorm(a, b)
}

fn pocket_cell(config: &SimConfig, slot: usize, genome: &GenomeEntry) -> Cell {
    let unit = |id, stream| pocket_unit(config, id, stream);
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
    let [r, g, b] = hsv_to_rgb(genome.lineage_id as f32 / 4_294_967_296.0, 0.85, 0.8);
    Cell {
        pos,
        vel: [0.0; 2],
        polarity: [cos, sin],
        // +-20% energy and staggered ages de-synchronize the first divisions and deaths.
        energy: (config.initial_energy * POCKET_ENERGY_BOOST * (0.8 + 0.4 * own[3]))
            .min(config.max_cell_energy),
        age: 100.0 * own[2],
        hidden_packed: std::array::from_fn(|pair| pocket_hidden_pair(config, slot, pair)),
        traits_packed: genome.traits_packed,
        lineage_id: genome.lineage_id,
        flags_color: pack_flags_color(r, g, b, true),
    }
}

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
        format_version: GENOME_VERSION,
        source_preset: config.preset_name.clone(),
        source_seed: config.seed,
        source_tick: state.tick,
        source_grid_size: config.grid_size,
        cell_diameter_texels: config.cell_diameter_texels,
        count: members.len() as u32,
        rnn: state.shape.into(),
    };
    write_container(path, SPECIMEN_MAGIC, &serde_json::to_vec(&meta)?, |body| {
        for &(slot, offset) in &members {
            let cell = Cell {
                pos: [offset[0] - centroid[0], offset[1] - centroid[1]],
                ..state.cells[slot]
            };
            body.write_all(bytemuck::bytes_of(&cell))?;
            body.write_all(bytemuck::cast_slice(&hidden_ext_of(&state, slot)))?;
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
            let shape = meta.rnn.shape()?;
            (0..meta.count)
                .map(|_| {
                    Ok(SpecimenEntry {
                        cell: read_pod(body)?,
                        hidden_ext: read_pods(body, shape.hidden_ext_words() as usize)?,
                        weights: read_genome(body, shape, meta.format_version)?,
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
    let source_shape = meta.rnn.shape()?;
    let target_shape = engine.rnn_shape();
    ensure!(
        source_shape.can_zero_pad_to(target_shape),
        "the specimen has {}, and cannot be zero-padded to {}",
        source_shape,
        target_shape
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
        set_hidden_ext(&mut state, slot, &entry.hidden_ext);
        let mut genome = source_shape.zero_pad_genome(target_shape, &entry.weights)?;
        if !source_shape.enzymes() {
            if let Some(word) = target_shape.enzyme_word() {
                // Cells of one source lineage share the target world's founder-density genes.
                genome[word as usize] = engine.founder_enzymes_for(entry.cell.lineage_id);
            }
        }
        set_genome(&mut state, slot, &genome);
        if slot < state.material_outputs.len() {
            state.material_outputs[slot] = 0;
        }
        // Shown again after the cell's first tick here.
        state.adhesion[slot] = 0;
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
    use crate::config::{InitMode, MaterialsConfig};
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

    fn tiny() -> SimConfig {
        SimConfig {
            seed: 812,
            grid_size: 64,
            max_cells: 1_024,
            initial_pop: 32,
            target_pop: 64,
            ..small()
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

    /// `state` as files from before contact adhesion stored it: core weights only, no adhesion values.
    fn core_only(state: &EngineState) -> EngineState {
        let core = state.shape.core_weight_words() as usize;
        let lo = state.cells.len().div_ceil(2);
        let mut old = state.clone();
        old.weights_lo.truncate(lo * core);
        old.weights_hi.truncate((state.cells.len() - lo) * core);
        old.adhesion.clear();
        old
    }

    /// Writes `state` (see [`core_only`]) as a checkpoint of format 1 to 5.
    fn write_old_checkpoint(path: &Path, meta: &CheckpointMeta, json: &[u8], state: &EngineState) {
        let version = meta.format_version;
        write_container(path, CHECKPOINT_MAGIC, json, |body| {
            body.write_all(&state.tick.to_le_bytes())?;
            body.write_all(state.stats.checkpoint_bytes(version >= FOOD_VERSION))?;
            let sections = state_sections(state);
            let stored = || {
                (0..9)
                    .filter(|&i| version >= 3 || (i != 8 && (version == 2 || i != 3)))
                    .map(|i| sections[i])
            };
            for (len, _) in stored() {
                body.write_all(&(len as u32).to_le_bytes())?;
            }
            for (_, bytes) in stored() {
                body.write_all(bytes)?;
            }
            if version >= FOOD_VERSION {
                body.write_all(bytemuck::cast_slice(&state.food))?;
            }
            Ok(())
        })
        .unwrap();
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
    fn feeding_checkpoint_replays_particles_and_predation() {
        let dir = TempDir::new("feeding");
        for gpu in gpus() {
            let cfg = SimConfig {
                food_particles: true,
                predation: true,
                replace_energy: true,
                food_spawn: crate::config::FoodSpawn::Relocating,
                food_oasis_lifetime: 20,
                ..small()
            };
            let mut sim = engine(&gpu, cfg);
            sim.step(12);
            assert!(sim.download_state().food.iter().any(|&e| e > 0));
            let path = dir.file("feeding.flf");
            let meta = save_checkpoint(&sim, "", "", &path).unwrap();
            assert_eq!(meta.format_version, CHECKPOINT_VERSION);
            assert_eq!(meta.state_hash, hex(sim.compute_state_hash()));
            sim.step(16);
            let mut loaded = engine(&gpu, small());
            load_checkpoint(&mut loaded, &path).unwrap();
            loaded.step(16);
            assert_eq!(sim.compute_state_hash(), loaded.compute_state_hash());
        }
    }

    #[test]
    fn adhesion_checkpoint_continues_exactly() {
        let dir = TempDir::new("adhesion");
        for gpu in gpus() {
            let cfg = SimConfig {
                adhesion: true,
                ..small()
            };
            let mut sim = engine(&gpu, cfg);
            sim.step(30);
            let path = dir.file("adhesion.flf");
            save_checkpoint(&sim, "", "", &path).unwrap();
            sim.step(20);
            let mut loaded = engine(&gpu, small());
            let meta = load_checkpoint(&mut loaded, &path).unwrap();
            assert!(meta.config.adhesion);
            assert!(loaded.download_state().adhesion.iter().any(|&v| v != 0));
            loaded.step(20);
            assert_eq!(sim.compute_state_hash(), loaded.compute_state_hash());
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
    fn materials_checkpoint_v6_keeps_tree_and_continues_exactly() {
        let dir = TempDir::new("materials-v6");
        for gpu in gpus() {
            let cfg = SimConfig {
                materials: MaterialsConfig {
                    enabled: true,
                    auto: true,
                    num_minerals: 3,
                    num_materials: 4,
                    enzyme_founder_density: 1.0,
                    mineral_spawn_rate: 0.04,
                    deposit_radius: 20.0,
                    ..MaterialsConfig::default()
                },
                ..tiny()
            };
            let mut sim = engine(&gpu, cfg.clone());
            sim.step(24);
            let mut stored_tree = sim.crafting_tree().unwrap().clone();
            stored_tree.items[0].name = "checkpoint-tree-record".into();
            sim.restore_crafting_tree(stored_tree.clone()).unwrap();
            let at_save = sim.compute_state_hash();
            let path = dir.file("materials.flf");
            let meta = save_checkpoint(&sim, &gpu.info.name, "", &path).unwrap();
            assert_eq!(meta.format_version, CHECKPOINT_VERSION);
            assert_eq!(meta.tree.as_ref(), Some(&stored_tree));
            assert_eq!(meta.state_hash, hex(at_save));

            let mut loaded = engine(&gpu, small());
            load_checkpoint(&mut loaded, &path).unwrap();
            assert_eq!(loaded.crafting_tree(), Some(&stored_tree));
            assert_eq!(loaded.compute_state_hash(), at_save);
            sim.step(12);
            loaded.step(12);
            assert_eq!(loaded.compute_state_hash(), sim.compute_state_hash());
        }
    }

    #[test]
    fn legacy_genomes_gain_material_rows_and_founder_enzymes() {
        let dir = TempDir::new("materials-bank-convert");
        for gpu in gpus() {
            let source = engine(&gpu, tiny());
            let bank = dir.file("old.flgb");
            export_genome_bank(&source, 4, &bank).unwrap();
            let (_, genomes) = load_genome_bank(&bank).unwrap();
            let source_shape = genomes[0].shape;

            let target_cfg = SimConfig {
                init_mode: InitMode::GenomeBank,
                materials: MaterialsConfig {
                    enabled: true,
                    auto: false,
                    enzyme_founder_density: 0.5,
                    ..MaterialsConfig::default()
                },
                ..tiny()
            };
            let mut target = engine(&gpu, target_cfg);
            seed_engine_from_genome_bank(&mut target, &genomes).unwrap();
            let state = target.download_state();
            let shape = target.rnn_shape();
            let converted = genome_of(&state, 0);
            assert_eq!(
                converted[..source_shape.weight_words() as usize],
                genomes[0].weights
            );
            assert_eq!(
                converted[shape.enzyme_word().unwrap() as usize],
                target.founder_enzymes_for(0)
            );
            assert!(
                converted[shape.offsets().m_in as usize..]
                    .iter()
                    .all(|&w| w == 0)
            );

            let specimen = dir.file("old.flsp");
            export_specimen(&source, [0.0, 0.0], [64.0, 64.0], &specimen).unwrap();
            let (meta, entries) = load_specimen(&specimen).unwrap();
            assert!(meta.rnn.shape().unwrap().can_zero_pad_to(shape));
            let mut target = engine(&gpu, target.config().clone());
            let target_initial_pop = target.config().initial_pop as usize;
            let placed = transplant_specimen(&mut target, &specimen, [32.0, 32.0]).unwrap();
            assert_eq!(placed, entries.len());
            let state = target.download_state();
            let first_slot = (target_initial_pop..state.cells.len())
                .find(|&slot| is_alive(&state.cells[slot]))
                .unwrap();
            let genome = genome_of(&state, first_slot);
            assert_eq!(
                genome[..source_shape.weight_words() as usize],
                entries[0].weights
            );
            assert_eq!(
                genome[shape.enzyme_word().unwrap() as usize],
                target.founder_enzymes_for(entries[0].cell.lineage_id)
            );
            assert!(
                genome[shape.offsets().m_in as usize..]
                    .iter()
                    .all(|&w| w == 0)
            );
            assert_eq!(state.material_outputs[first_slot], 0);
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

            // A checkpoint switches a running world to its own network size.
            let path = dir.file("run.flf");
            let meta = save_checkpoint(&source, &gpu.info.name, "", &path).unwrap();
            assert_eq!(meta.state_hash, hex(source.compute_state_hash()));
            let mut sim = engine(&gpu, small());
            load_checkpoint(&mut sim, &path).unwrap();
            assert_eq!(sim.shader_hash(), meta.compute_shader_hash);
            sim.step(20);
            source.step(20);
            assert_eq!(sim.compute_state_hash(), source.compute_state_hash());

            // Banks and specimens need a world with the same network, and say so otherwise.
            sim.upload_state(&state).unwrap();
            let (bank, specimen) = (dir.file("a.flgb"), dir.file("a.flsp"));
            export_genome_bank(&sim, 200, &bank).unwrap();
            let count = export_specimen(&sim, [10.0, 10.0], [40.0, 40.0], &specimen).unwrap();
            let (_, genomes) = load_genome_bank(&bank).unwrap();
            let mut other = engine(&gpu, small());
            let untouched = other.compute_state_hash();
            for error in [
                seed_engine_from_genome_bank(&mut other, &genomes).unwrap_err(),
                transplant_specimen(&mut other, &specimen, [5.0, 5.0]).unwrap_err(),
            ] {
                assert!(error.to_string().contains("24 neurons"), "{error}");
            }
            assert_eq!(other.compute_state_hash(), untouched);

            seed_engine_from_genome_bank(&mut sim, &genomes).unwrap();
            let seeded = sim.download_state();
            let slots = select_representatives(&state.cells, 200);
            for slot in [0, 13, 8_999] {
                let original = slots[slot / POCKET_CELLS % 200];
                assert_eq!(genome_of(&seeded, slot), genome_of(&state, original));
                assert_ne!(hidden_ext_of(&seeded, slot), [0; 8]);
            }
            let placed = transplant_specimen(&mut sim, &specimen, [5.0, 5.0]).unwrap();
            assert_eq!(placed, count);
            let after = sim.download_state();
            let (_, entries) = load_specimen(&specimen).unwrap();
            for (slot, entry) in (9_000..).zip(&entries) {
                assert_eq!(after.cells[slot].hidden_packed, entry.cell.hidden_packed);
                assert_eq!(hidden_ext_of(&after, slot), entry.hidden_ext);
                assert_eq!(genome_of(&after, slot), entry.weights);
                assert!(live(&state).iter().any(|&i| {
                    genome_of(&state, i) == entry.weights
                        && hidden_ext_of(&state, i) == entry.hidden_ext
                }));
            }
            sim.step(20);
            assert_eq!(sim.read_stats().non_finite_count, 0);
        }
    }

    #[test]
    fn checkpoints_name_their_fan_in() {
        let dir = TempDir::new("fan-in");
        let gpu = &gpus()[0];
        for (rnn_fan_in, resolved) in [(0, 32), (40, 40)] {
            let config = SimConfig {
                rnn_hidden: 40,
                rnn_fan_in,
                ..small()
            };
            let saved = save_checkpoint(&engine(gpu, config), "", "", &dir.file("c.flf")).unwrap();
            assert_eq!(saved.config.rnn_fan_in, resolved);
            // Older files say 0, which used to mean fully connected.
            let mut json = serde_json::to_value(&saved).unwrap();
            json["config"]["rnn_fan_in"] = 0.into();
            let old: CheckpointMeta = serde_json::from_value(json).unwrap();
            assert_eq!(old.config.rnn_fan_in, 40);
        }
    }

    /// Version 2 checkpoints have no cell ids. Version 1 files also have no network size in their
    /// metadata and no `hidden_ext` section.
    #[test]
    fn older_files_load() {
        let dir = TempDir::new("old");
        let without_network = |meta: serde_json::Value| {
            let mut meta = meta;
            meta["format_version"] = 1.into();
            for fields in ["", "config"] {
                let object = if fields.is_empty() {
                    &mut meta
                } else {
                    &mut meta[fields]
                };
                if let Some(object) = object.as_object_mut() {
                    object.remove("rnn_hidden");
                    object.remove("rnn_fan_in");
                }
            }
            serde_json::to_vec(&meta).unwrap()
        };
        for gpu in gpus() {
            let mut source = engine(&gpu, small());
            source.step(30);
            let state = core_only(&source.download_state());
            let mut meta = save_checkpoint(&source, "", "", &dir.file("new.flf")).unwrap();
            meta.state_hash = state_hash(&state, 2, false);
            let mut sim = engine(
                &gpu,
                SimConfig {
                    rnn_hidden: 16,
                    ..small()
                },
            );

            for version in [1, 2] {
                meta.format_version = version;
                let old = dir.file(&format!("v{version}.flf"));
                let json = if version == 1 {
                    without_network(serde_json::to_value(&meta).unwrap())
                } else {
                    serde_json::to_vec(&meta).unwrap()
                };
                write_old_checkpoint(&old, &meta, &json, &state);
                load_checkpoint(&mut sim, &old).unwrap();
                assert_eq!(sim.rnn_shape(), RnnShape::default());
                let loaded = sim.download_state();
                assert_eq!(state_hash(&core_only(&loaded), 2, false), meta.state_hash);
                let distinct: std::collections::HashSet<_> = loaded.cell_ids.iter().collect();
                assert!(distinct.len() > loaded.cells.len() - 5);
            }

            // The payload of banks did not change for the default network, only the header.
            let (bank, old_bank) = (dir.file("v2.flgb"), dir.file("v1.flgb"));
            export_genome_bank(&source, 50, &bank).unwrap();
            let (bank_meta, genomes) = load_genome_bank(&bank).unwrap();
            let json = without_network(serde_json::to_value(&bank_meta).unwrap());
            let core = RnnShape::default().core_weight_words() as usize;
            write_container(&old_bank, GENOME_BANK_MAGIC, &json, |body| {
                for genome in &genomes {
                    body.write_all(bytemuck::bytes_of(&genome.traits_packed))?;
                    body.write_all(&genome.lineage_id.to_le_bytes())?;
                    body.write_all(bytemuck::cast_slice(&genome.weights[..core]))?;
                }
                Ok(())
            })
            .unwrap();
            let (_, loaded) = load_genome_bank(&old_bank).unwrap();
            assert_eq!(
                seed_engine_from_genome_bank(&mut sim, &loaded).unwrap(),
                9_000
            );
        }
    }

    /// Files written before contact adhesion hold the core network only. They load without being
    /// asked to, get zeros for the weights they lack, and the world then runs exactly as it would
    /// have: the same as a world that never stopped, whose contact and adhesion weights are random
    /// but idle while adhesion is off.
    #[test]
    fn worlds_from_before_adhesion_load_and_continue_exactly() {
        let dir = TempDir::new("pre-adhesion");
        for gpu in gpus() {
            for (food_particles, rnn_hidden) in [(false, 8), (true, 8), (false, 16)] {
                let cfg = SimConfig {
                    food_particles,
                    rnn_hidden,
                    mutations_per_genome: 1.0,
                    ..small()
                };
                let shape = cfg.rnn_shape().unwrap();
                let core = shape.core_weight_words() as usize;
                let mut continuous = engine(&gpu, cfg.clone());
                continuous.step(30);
                let state = core_only(&continuous.download_state());
                let mut meta = save_checkpoint(&continuous, "", "", &dir.file("new.flf")).unwrap();
                meta.format_version = if food_particles { 5 } else { 3 };
                meta.state_hash = state_hash(&state, meta.format_version, food_particles);
                // Configs of that time knew nothing about adhesion.
                let mut json = serde_json::to_value(&meta).unwrap();
                json["config"]
                    .as_object_mut()
                    .unwrap()
                    .retain(|key, _| !key.contains("adhesion") && key != "contact_inhibition");
                let old = dir.file("old.flf");
                write_old_checkpoint(&old, &meta, &serde_json::to_vec(&json).unwrap(), &state);

                let mut loaded = engine(&gpu, small());
                load_checkpoint(&mut loaded, &old).unwrap();
                assert!(!loaded.config().adhesion);
                let upgraded = loaded.download_state();
                let lo = upgraded.cells.len().div_ceil(2);
                assert_eq!(
                    upgraded.weights_lo.len(),
                    lo * shape.weight_words() as usize
                );
                assert!(upgraded.weights_lo[lo * core..].iter().all(|&w| w == 0));
                assert!(upgraded.adhesion.iter().all(|&a| a == 0));
                assert_eq!(
                    state_hash(&core_only(&upgraded), meta.format_version, food_particles),
                    meta.state_hash
                );

                continuous.step(40);
                loaded.step(40);
                assert!(loaded.read_stats().births_accepted > 0);
                assert_eq!(
                    loaded.core_state_hash(),
                    continuous.core_state_hash(),
                    "{}",
                    gpu.info.name
                );

                // Saved again, it is a current file.
                let again = dir.file("again.flf");
                let meta = save_checkpoint(&loaded, "", "", &again).unwrap();
                assert_eq!(meta.format_version, CHECKPOINT_VERSION);
                let hash = loaded.compute_state_hash();
                loaded.step(3);
                load_checkpoint(&mut loaded, &again).unwrap();
                assert_eq!(loaded.compute_state_hash(), hash);
            }

            // Specimens: the payload per cell was the cell, its overflow activations and the core genome.
            let source = engine(&gpu, small());
            let (new, old) = (dir.file("new.flsp"), dir.file("old.flsp"));
            let count = export_specimen(&source, [20.0, 20.0], [40.0, 40.0], &new).unwrap();
            let (mut meta, cells) = load_specimen(&new).unwrap();
            meta.format_version = 3;
            let core = RnnShape::default().core_weight_words() as usize;
            write_container(
                &old,
                SPECIMEN_MAGIC,
                &serde_json::to_vec(&meta).unwrap(),
                |body| {
                    for entry in &cells {
                        body.write_all(bytemuck::bytes_of(&entry.cell))?;
                        body.write_all(bytemuck::cast_slice(&entry.hidden_ext))?;
                        body.write_all(bytemuck::cast_slice(&entry.weights[..core]))?;
                    }
                    Ok(())
                },
            )
            .unwrap();
            let (_, loaded) = load_specimen(&old).unwrap();
            for (old, new) in loaded.iter().zip(&cells) {
                assert_eq!(old.weights[..core], new.weights[..core]);
                assert!(old.weights[core..].iter().all(|&w| w == 0));
            }
            let mut target = engine(&gpu, small());
            assert_eq!(
                transplant_specimen(&mut target, &old, [68.0, 68.0]).unwrap(),
                count
            );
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
