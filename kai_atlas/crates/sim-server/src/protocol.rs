use std::path::Path;

use serde::{Deserialize, Serialize};
use sim_core::config::{
    CameraState, ColorSource, FieldView, RenderConfig, RenderMode, SensorFrame, SimConfig,
};
use sim_core::{CellInspectInfo, CheckpointMeta, WorldGenome, read_checkpoint_meta};

/// 4-byte little-endian magic `"FLFR"` (`0x52464C46`).
pub const FRAME_MAGIC: u32 = u32::from_le_bytes(*b"FLFR");
pub const FRAME_HEADER_LEN: usize = 16;

/// Encode the 16-byte binary header (`FLFR | tick | seq | width | height`) + JPEG payload.
pub fn pack_binary_frame(tick: u32, seq: u32, width: u16, height: u16, jpeg: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEADER_LEN + jpeg.len());
    out.extend_from_slice(&FRAME_MAGIC.to_le_bytes());
    out.extend_from_slice(&tick.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(jpeg);
    out
}

/// Summary returned by `GET /api/gpus`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuWorkerSummary {
    pub gpu_id: usize,
    pub name: String,
    pub backend: String,
    pub driver: String,
    pub preset_name: String,
    pub seed: u64,
    pub grid_size: u32,
    pub max_cells: u32,
    pub tick: u32,
    pub live_count: u32,
    pub target_pop: u32,
    pub paused: bool,
    pub active_viewers: usize,
    pub ws_path: String,
}

/// Entry returned by `GET /api/presets`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetEntry {
    pub id: String,
    pub label: String,
    pub config: SimConfig,
}

/// Entry returned by `GET /api/checkpoints`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointListEntry {
    pub id: String,
    pub meta: CheckpointMeta,
}

pub fn builtin_presets() -> Vec<PresetEntry> {
    vec![
        PresetEntry {
            id: "dev_bilateral".to_string(),
            label: "Developmental Bilateral 160k (512², O(2))".to_string(),
            config: SimConfig::dev_bilateral_512(),
        },
        PresetEntry {
            id: "dev_polar".to_string(),
            label: "Developmental Polar 160k (512², SO(2))".to_string(),
            config: SimConfig::dev_polar_512(),
        },
        PresetEntry {
            id: "dev_cartesian".to_string(),
            label: "Developmental Cartesian 160k (512²)".to_string(),
            config: SimConfig::dev_cartesian_512(),
        },
        PresetEntry {
            id: "search".to_string(),
            label: "Search 60k (512², Uniform)".to_string(),
            config: SimConfig::search_default(),
        },
        PresetEntry {
            id: "membrane".to_string(),
            label: "Membrane Vesicles (512², Clonal)".to_string(),
            config: SimConfig::membrane_vesicles_512(),
        },
        PresetEntry {
            id: "clonal".to_string(),
            label: "Clonal Butterfly (512², Clonal)".to_string(),
            config: SimConfig::clonal_butterfly_512(),
        },
        PresetEntry {
            id: "hero_1m".to_string(),
            label: "Hero 1M (1024², Shared DNA)".to_string(),
            config: SimConfig::hero_1m(),
        },
        PresetEntry {
            id: "dense_2m".to_string(),
            label: "Dense Hero 2M (1024²)".to_string(),
            config: SimConfig::dense_hero_2m(),
        },
        PresetEntry {
            id: "dense_3m".to_string(),
            label: "Dense Hero 3M (1024²)".to_string(),
            config: SimConfig::dense_hero_3m(),
        },
    ]
}

pub fn resolve_preset(name_or_path: &str, seed_override: Option<u64>) -> anyhow::Result<SimConfig> {
    let mut cfg = match name_or_path {
        "dev_bilateral" | "bilateral" | "dev" | "dev_bilateral_512" => SimConfig::dev_bilateral_512(),
        "dev_polar" | "polar" | "dev_polar_512" => SimConfig::dev_polar_512(),
        "dev_cartesian" | "cartesian" | "dev_cartesian_512" => SimConfig::dev_cartesian_512(),
        "membrane" | "vesicles" | "membrane_vesicles_512" => SimConfig::membrane_vesicles_512(),
        "search" | "default" | "butterfly_search_512" => SimConfig::search_default(),
        "clonal" | "clonal_butterfly_512" => SimConfig::clonal_butterfly_512(),
        "hero" | "hero_1m" | "hero_1m_1024" => SimConfig::hero_1m(),
        "dense" | "dense_2m" | "dense_hero_2m_1024" => SimConfig::dense_hero_2m(),
        "dense_3m" | "hero_3m" | "dense_hero_3m_1024" => SimConfig::dense_hero_3m(),
        path => {
            let text = std::fs::read_to_string(path)?;
            serde_json::from_str(&text)?
        }
    };
    if let Some(seed) = seed_override {
        cfg.seed = seed;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Command-line overrides for the size of the per-cell network and the number of genomes.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct NetworkArgs {
    /// Hidden neurons per cell, a multiple of 8 (default: from the preset, normally 8).
    #[arg(long)]
    pub rnn_hidden: Option<u32>,

    /// Hidden neurons each neuron listens to, a multiple of 4 (default: 32, or all if fewer).
    #[arg(long)]
    pub rnn_fan_in: Option<u32>,

    /// Connect every neuron to all others, whatever the network size.
    #[arg(long, conflicts_with = "rnn_fan_in")]
    pub dense: bool,

    /// Genomes per world, 1 to 16 (default: from the preset, normally 1).
    #[arg(long)]
    pub genomes: Option<u32>,
}

impl NetworkArgs {
    pub fn apply(&self, mut cfg: SimConfig) -> anyhow::Result<SimConfig> {
        if let Some(hidden) = self.rnn_hidden {
            cfg.rnn_hidden = hidden;
            cfg.rnn_fan_in = 0; // the preset's fan-in belongs to the preset's size
        }
        if let Some(fan_in) = self.rnn_fan_in {
            cfg.rnn_fan_in = fan_in;
        }
        if self.dense {
            cfg.rnn_fan_in = cfg.rnn_hidden;
        }
        if let Some(genomes) = self.genomes {
            cfg.num_genomes = genomes;
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Fast scan of `.flf` checkpoints in `dir` (reads only uncompressed headers).
pub fn list_checkpoints(dir: &Path) -> Vec<CheckpointListEntry> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("flf") {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Ok(meta) = read_checkpoint_meta(&path) {
            out.push(CheckpointListEntry {
                id: file_name.to_string(),
                meta,
            });
        }
    }
    out.sort_by(|a, b| b.meta.created_unix_ms.cmp(&a.meta.created_unix_ms));
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderStyleSnapshot {
    pub mode: RenderMode,
    pub contours_enabled: bool,
    pub contour_opacity: f32,
    pub contour_freq: f32,
    pub bloom_strength: f32,
    pub exposure: f32,
    pub splat_radius_cells: f32,
    pub bokeh_gamma: f32,
    pub seam_strength: f32,
    pub macro_gain: f32,
    pub field_view: FieldView,
    pub field_opacity: f32,
    pub field_auto_range: bool,
    /// Field magnitude at the end of the heatmap's colour scale.
    pub field_range: f32,
}

impl From<&RenderConfig> for RenderStyleSnapshot {
    fn from(r: &RenderConfig) -> Self {
        Self {
            mode: r.mode,
            contours_enabled: r.contours_enabled,
            contour_opacity: r.contour_opacity,
            contour_freq: r.contour_freq,
            bloom_strength: r.bloom_strength,
            exposure: r.exposure,
            splat_radius_cells: r.splat_radius_cells,
            bokeh_gamma: r.bokeh_gamma,
            seam_strength: r.seam_strength,
            macro_gain: r.macro_gain,
            field_view: r.field_view,
            field_opacity: r.field_opacity,
            field_auto_range: r.field_auto_range,
            field_range: r.field_range,
        }
    }
}

/// One genome of the running world.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenomeSummary {
    pub slot: u32,
    /// Live cells that run it, as of the last tick.
    pub cells: u32,
    pub hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysicsSnapshot {
    pub sensor_frame: SensorFrame,
    pub motor_strength: f32,
    pub swirl_strength: f32,
    pub turnover_rate: f32,
    pub coarse_diff_passes: u32,
    pub chirality_scale: f32,
    pub lenia_strength: f32,
    pub oasis_power: f32,
    pub ambient_energy: f32,
    pub adhesion_strength: f32,
    pub identity_rate: f32,
    pub color_source: ColorSource,
}

impl From<&SimConfig> for PhysicsSnapshot {
    fn from(c: &SimConfig) -> Self {
        Self {
            sensor_frame: c.sensor_frame,
            motor_strength: c.motor_strength,
            swirl_strength: c.swirl_strength,
            turnover_rate: c.turnover_rate,
            coarse_diff_passes: c.coarse_diff_passes,
            chirality_scale: c.chirality_scale,
            lenia_strength: c.lenia_strength,
            oasis_power: c.oasis_power,
            ambient_energy: c.ambient_energy,
            adhesion_strength: c.adhesion_strength,
            identity_rate: c.identity_rate,
            color_source: c.color_source,
        }
    }
}

/// Server -> Client JSON messages on WebSocket Channel 1.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    Telemetry {
        gpu_id: usize,
        gpu_name: String,
        preset_name: String,
        seed: u64,
        grid_size: u32,
        rnn_hidden: u32,
        /// Whether worlds launched by preset get fully connected networks (`--dense`).
        rnn_dense: bool,
        tick: u32,
        pop: u32,
        target_pop: u32,
        births: u32,
        deaths: u32,
        steps_per_sec: f32,
        target_steps_per_sec: f32,
        render_fps: f32,
        jpeg_quality: u8,
        stream_kbps: f32,
        field_gini: f32,
        mean_speed: f32,
        mean_energy: f32,
        life_mu: f32,
        /// Hash of the first genome.
        genome_hash: String,
        /// Every genome of the world with its live cells, by genome number.
        genomes: Vec<GenomeSummary>,
        non_finite_count: u32,
        paused: bool,
        camera: CameraState,
        render_style: RenderStyleSnapshot,
        physics: PhysicsSnapshot,
    },
    Status {
        ok: bool,
        message: String,
    },
    /// Answer to `ClientMessage::ExportGenome`: the genome as it would be saved to a JSON file.
    Genome {
        slot: u32,
        genome: WorldGenome,
    },
    CellInspect {
        slot_id: u32,
        alive: bool,
        lineage_id: u32,
        pos: [f32; 2],
        vel: [f32; 2],
        polarity: [f32; 2],
        energy: f32,
        age: f32,
        affinity: [f32; 3],
        target_density: f32,
        hidden: Vec<f32>,
        /// Number of the genome the cell runs.
        genome: u32,
        /// The cell's persistent identity values.
        identity: Vec<f32>,
    },
}

impl ServerMessage {
    pub fn from_inspect(info: &CellInspectInfo) -> Self {
        Self::CellInspect {
            slot_id: info.slot_id,
            alive: info.alive,
            lineage_id: info.cell.lineage_id,
            pos: info.cell.pos,
            vel: info.cell.vel,
            polarity: info.cell.polarity,
            energy: info.cell.energy,
            age: info.cell.age,
            affinity: info.affinity,
            target_density: info.target_density,
            hidden: info.hidden.clone(),
            genome: sim_core::layout::cell_genome(info.cell.flags_color),
            identity: info.identity.clone(),
        }
    }
}

/// Client -> Server JSON messages on WebSocket Channel 1.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    FrameAck {
        seq: u32,
    },
    CameraSet {
        cx: f32,
        cy: f32,
        zoom: f32,
    },
    ViewportSet {
        width: Option<u16>,
        height: Option<u16>,
        target_fps: Option<u8>,
        quality: Option<u8>,
    },
    SimControl {
        paused: Option<bool>,
        target_steps_per_sec: Option<f32>,
        step_once: Option<bool>,
    },
    RenderStyle {
        mode: Option<RenderMode>,
        contours_enabled: Option<bool>,
        contour_opacity: Option<f32>,
        contour_freq: Option<f32>,
        bloom_strength: Option<f32>,
        exposure: Option<f32>,
        splat_radius_cells: Option<f32>,
        bokeh_gamma: Option<f32>,
        seam_strength: Option<f32>,
        macro_gain: Option<f32>,
        field_view: Option<FieldView>,
        field_opacity: Option<f32>,
        field_auto_range: Option<bool>,
        field_range: Option<f32>,
    },
    UpdatePhysics {
        sensor_frame: Option<SensorFrame>,
        motor_strength: Option<f32>,
        swirl_strength: Option<f32>,
        turnover_rate: Option<f32>,
        coarse_diff_passes: Option<u32>,
        chirality_scale: Option<f32>,
        lenia_strength: Option<f32>,
        oasis_power: Option<f32>,
        ambient_energy: Option<f32>,
        adhesion_strength: Option<f32>,
        identity_rate: Option<f32>,
        color_source: Option<ColorSource>,
    },
    RerollGenome {
        seed: Option<u64>,
        /// Genome number; every genome if absent.
        slot: Option<u32>,
    },
    MutateGenome {
        sigma: Option<f32>,
        frac: Option<f32>,
        /// Genome number; every genome if absent.
        slot: Option<u32>,
    },
    /// Asks for one genome as JSON; answered by `ServerMessage::Genome`.
    ExportGenome {
        slot: u32,
    },
    /// Overwrites one genome. Its cells run the new DNA from the next tick.
    ImportGenome {
        slot: u32,
        genome: WorldGenome,
    },
    /// Hands a patch of live cells over to one genome, so it has a colony to grow from.
    InjectGenome {
        slot: u32,
    },
    LoadJob {
        preset: Option<String>,
        seed: Option<u64>,
        checkpoint_id: Option<String>,
        config: Option<SimConfig>,
        #[serde(alias = "genome_bank_id")]
        genome_id: Option<String>,
        /// Optional hero upscale grid_size/target_pop when launching a discovered genome at 1M-3M.
        hero_grid_size: Option<u32>,
        hero_target_pop: Option<u32>,
        /// Neurons per cell of a `preset` world; defaults to the size the server was started with.
        rnn_hidden: Option<u32>,
        /// Genomes of the new world; defaults to the number the server was started with.
        num_genomes: Option<u32>,
    },
    BreedSpecimen {
        checkpoint_id: String,
        cx: f32,
        cy: f32,
        radius: f32,
        copies: Option<u32>,
        hero_grid_size: Option<u32>,
        hero_target_pop: Option<u32>,
        warmup_ticks: Option<u32>,
    },
    SaveCheckpoint {
        name: Option<String>,
    },
    InspectPixel {
        px: u32,
        py: u32,
    },
}
