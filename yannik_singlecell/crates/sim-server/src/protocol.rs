use std::path::Path;

use serde::{Deserialize, Serialize};
use sim_core::config::{CameraState, FieldView, FoodSpawn, RenderConfig, RenderMode, SensorFrame, SimConfig};
use sim_core::butterfly::{Intervention, InterventionRecord, Target};
use sim_core::experiment::{Keep, PopulationSample};
use sim_core::{CellInspectInfo, CheckpointMeta, read_checkpoint_meta};

/// 4-byte little-endian magic `"FLFR"` (`0x52464C46`).
pub const FRAME_MAGIC: u32 = u32::from_le_bytes(*b"FLFR");
pub const FRAME_HEADER_LEN: usize = 20;

/// What a streamed frame shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum FrameLayout {
    /// The world, or the original of an experiment.
    #[default]
    Main = 0,
    /// Only the altered world of an experiment.
    Fork = 1,
    /// Original on the left half, altered on the right, with the same camera.
    SideBySide = 2,
}

/// How a streamed frame is compressed. Each viewer picks one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum StreamCodec {
    /// One JPEG per frame; works everywhere.
    #[default]
    Jpeg = 0,
    /// One Annex B access unit per frame. Keyframes start with SPS and PPS.
    H264 = 1,
}

/// Header flag: the H.264 frame is a keyframe a decoder can start from.
pub const FRAME_FLAG_KEYFRAME: u8 = 1;

/// Encode the 20-byte binary header + payload:
/// `FLFR | tick u32 | seq u32 | width u16 | height u16 | layout u8 | codec u8 | flags u8 | 0u8`.
/// The last four bytes used to be `layout` as a u32, which reads the same for JPEG frames.
#[allow(clippy::too_many_arguments)]
pub fn pack_binary_frame(
    tick: u32,
    seq: u32,
    width: u16,
    height: u16,
    layout: FrameLayout,
    codec: StreamCodec,
    keyframe: bool,
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    out.extend_from_slice(&FRAME_MAGIC.to_le_bytes());
    out.extend_from_slice(&tick.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    // Only H.264 sets flags, so JPEG frames keep reading right in dashboards that predate them.
    let flags = if keyframe && codec == StreamCodec::H264 { FRAME_FLAG_KEYFRAME } else { 0 };
    out.extend_from_slice(&[layout as u8, codec as u8, flags, 0]);
    out.extend_from_slice(payload);
    out
}

/// Which worlds the live view of an experiment shows. Both keep running either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkView {
    #[default]
    Both,
    Original,
    Altered,
}

/// One of the two worlds of an experiment; `Main` outside experiments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum World {
    #[default]
    Main,
    Fork,
}

/// State of a running experiment, sent with every telemetry message.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentTelemetry {
    /// Changes with every new experiment and every replay, so clients know to refetch the history.
    pub id: u32,
    pub fork_tick: u32,
    pub elapsed: u32,
    pub main_pop: u32,
    pub fork_pop: u32,
    pub description: String,
    pub record: InterventionRecord,
    pub view: ForkView,
    pub max_cells: u32,
    /// Either world is full, so births compete world-wide for slots.
    pub capacity_warning: bool,
    /// Samples the server holds; fetch them with `fork_history`.
    pub history_len: u32,
}

/// Summary of an experiment saved with `fork_save`, for `GET /api/experiments`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentListEntry {
    pub id: String,
    pub preset_name: String,
    pub fork_tick: u32,
    pub elapsed: u32,
    pub description: String,
    pub saved_unix_ms: u64,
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
            id: "membrane".to_string(),
            label: "Membrane Vesicles (512², Clonal)".to_string(),
            config: SimConfig::membrane_vesicles_512(),
        },
        PresetEntry {
            id: "search".to_string(),
            label: "Search 60k (512², Uniform)".to_string(),
            config: SimConfig::search_default(),
        },
        PresetEntry {
            id: "clonal".to_string(),
            label: "Clonal Butterfly (512², Clonal)".to_string(),
            config: SimConfig::clonal_butterfly_512(),
        },
        PresetEntry {
            id: "adhesion_tissues".to_string(),
            label: "Adhesion Tissues (512², Clonal)".to_string(),
            config: SimConfig::adhesion_tissues_512(),
        },
        PresetEntry {
            id: "adhesion_colonies".to_string(),
            label: "Adhesion Colonies (512², Oases)".to_string(),
            config: SimConfig::adhesion_colonies_512(),
        },
        PresetEntry {
            id: "hero_1m".to_string(),
            label: "Hero 1M (1024², Uniform)".to_string(),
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
        "membrane" | "vesicles" | "membrane_vesicles_512" => SimConfig::membrane_vesicles_512(),
        "search" | "default" | "butterfly_search_512" => SimConfig::search_default(),
        "clonal" | "clonal_butterfly_512" => SimConfig::clonal_butterfly_512(),
        "adhesion" | "adhesion_tissues" | "adhesion_tissues_512" => SimConfig::adhesion_tissues_512(),
        "adhesion_colonies" | "adhesion_colonies_512" => SimConfig::adhesion_colonies_512(),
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

/// Command-line overrides for the size of the per-cell network.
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysicsSnapshot {
    pub sensor_frame: SensorFrame,
    pub motor_strength: f32,
    pub chirality_scale: f32,
    pub lenia_strength: f32,
    pub oasis_power: f32,
    pub food_particles: bool,
    pub food_spawn_rate: f32,
    pub food_background_rate: f32,
    pub food_energy: f32,
    pub replace_energy: bool,
    pub food_spawn: FoodSpawn,
    pub food_oasis_count: u32,
    pub food_oasis_radius: f32,
    pub food_oasis_speed: f32,
    pub food_oasis_lifetime: u32,
    pub predation: bool,
    pub predation_ratio: f32,
    pub predation_efficiency: f32,
    pub adhesion: bool,
    pub adhesion_strength: f32,
    pub adhesion_base: f32,
    pub adhesion_range: f32,
    pub adhesion_repulsion: f32,
    pub adhesion_polarity: f32,
    pub cost_adhesion: f32,
    pub contact_inhibition: f32,
    pub adhesion_complement: bool,
    pub ambient_energy: f32,
    pub mutations_per_genome: f32,
}

impl PhysicsSnapshot {
    /// Carries these live settings over to a freshly built config.
    pub fn apply_to(&self, c: &mut SimConfig) {
        c.sensor_frame = self.sensor_frame;
        c.motor_strength = self.motor_strength;
        c.chirality_scale = self.chirality_scale;
        c.lenia_strength = self.lenia_strength;
        c.oasis_power = self.oasis_power;
        c.food_particles = self.food_particles;
        c.food_spawn_rate = self.food_spawn_rate;
        c.food_background_rate = self.food_background_rate;
        c.food_energy = self.food_energy;
        c.replace_energy = self.replace_energy;
        c.food_spawn = self.food_spawn;
        c.food_oasis_count = self.food_oasis_count;
        c.food_oasis_radius = self.food_oasis_radius;
        c.food_oasis_speed = self.food_oasis_speed;
        c.food_oasis_lifetime = self.food_oasis_lifetime;
        c.predation = self.predation;
        c.predation_ratio = self.predation_ratio;
        c.predation_efficiency = self.predation_efficiency;
        // A preset that is about adhesion keeps it, whatever the last world had.
        c.adhesion |= self.adhesion;
        c.adhesion_strength = self.adhesion_strength;
        c.adhesion_base = self.adhesion_base;
        c.adhesion_range = self.adhesion_range;
        c.adhesion_repulsion = self.adhesion_repulsion;
        c.adhesion_polarity = self.adhesion_polarity;
        c.cost_adhesion = self.cost_adhesion;
        c.contact_inhibition = self.contact_inhibition;
        c.adhesion_complement = self.adhesion_complement;
        c.ambient_energy = self.ambient_energy;
        c.mutations_per_genome = self.mutations_per_genome;
    }
}

impl From<&SimConfig> for PhysicsSnapshot {
    fn from(c: &SimConfig) -> Self {
        Self {
            sensor_frame: c.sensor_frame,
            motor_strength: c.motor_strength,
            chirality_scale: c.chirality_scale,
            lenia_strength: c.lenia_strength,
            oasis_power: c.oasis_power,
            food_particles: c.food_particles,
            food_spawn_rate: c.food_spawn_rate,
            food_background_rate: c.food_background_rate,
            food_energy: c.food_energy,
            replace_energy: c.replace_energy,
            food_spawn: c.food_spawn,
            food_oasis_count: c.food_oasis_count,
            food_oasis_radius: c.food_oasis_radius,
            food_oasis_speed: c.food_oasis_speed,
            food_oasis_lifetime: c.food_oasis_lifetime,
            predation: c.predation,
            predation_ratio: c.predation_ratio,
            predation_efficiency: c.predation_efficiency,
            adhesion: c.adhesion,
            adhesion_strength: c.adhesion_strength,
            adhesion_base: c.adhesion_base,
            adhesion_range: c.adhesion_range,
            adhesion_repulsion: c.adhesion_repulsion,
            adhesion_polarity: c.adhesion_polarity,
            cost_adhesion: c.cost_adhesion,
            contact_inhibition: c.contact_inhibition,
            adhesion_complement: c.adhesion_complement,
            ambient_energy: c.ambient_energy,
            mutations_per_genome: c.mutations_per_genome,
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
        kills: u32,
        pellets_eaten: u32,
        deaths: u32,
        steps_per_sec: f32,
        target_steps_per_sec: f32,
        render_fps: f32,
        jpeg_quality: u8,
        stream_kbps: f32,
        /// This GPU can stream H.264 (`viewport_set` with `codec: "h264"`).
        h264_available: bool,
        /// Average bitrate of the H.264 encoder in kbit/s; 0 while none runs.
        h264_kbps: u32,
        field_gini: f32,
        mean_speed: f32,
        mean_energy: f32,
        non_finite_count: u32,
        paused: bool,
        rewind_tick: Option<u32>,
        camera: CameraState,
        render_style: RenderStyleSnapshot,
        physics: PhysicsSnapshot,
        experiment: Option<ExperimentTelemetry>,
    },
    Status {
        ok: bool,
        message: String,
    },
    CellInspect {
        slot_id: u32,
        cell_id: u32,
        /// Tick the cell was read at; interventions name it to reject stale selections.
        tick: u32,
        world: World,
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
    },
    /// Reply to `fork_preview`: what the intervention would change, or why it cannot.
    ForkPreview {
        ok: bool,
        record: Option<InterventionRecord>,
        description: String,
    },
    /// Reply to `fork_history`.
    ForkHistory {
        id: u32,
        fork_tick: u32,
        samples: Vec<PopulationSample>,
    },
}

impl ServerMessage {
    pub fn from_inspect(info: &CellInspectInfo, tick: u32, world: World) -> Self {
        Self::CellInspect {
            slot_id: info.slot_id,
            cell_id: info.cell_id,
            tick,
            world,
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
        /// 70–96. JPEG quality, and for H.264 the bitrate: 88 is about 45 Mbit/s at 1080p30,
        /// each 4 steps double it.
        quality: Option<u8>,
        /// For this viewer only. H.264 falls back to JPEG on GPUs without an encoder.
        #[serde(default)]
        codec: Option<StreamCodec>,
    },
    /// This viewer's H.264 decoder needs a keyframe (it failed, or was paused).
    StreamKeyframe,
    Rewind,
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
        chirality_scale: Option<f32>,
        lenia_strength: Option<f32>,
        oasis_power: Option<f32>,
        food_particles: Option<bool>,
        food_spawn_rate: Option<f32>,
        food_background_rate: Option<f32>,
        food_energy: Option<f32>,
        replace_energy: Option<bool>,
        food_spawn: Option<FoodSpawn>,
        food_oasis_count: Option<u32>,
        food_oasis_radius: Option<f32>,
        food_oasis_speed: Option<f32>,
        food_oasis_lifetime: Option<u32>,
        predation: Option<bool>,
        predation_ratio: Option<f32>,
        predation_efficiency: Option<f32>,
        adhesion: Option<bool>,
        adhesion_strength: Option<f32>,
        adhesion_base: Option<f32>,
        adhesion_range: Option<f32>,
        adhesion_repulsion: Option<f32>,
        adhesion_polarity: Option<f32>,
        cost_adhesion: Option<f32>,
        contact_inhibition: Option<f32>,
        adhesion_complement: Option<bool>,
        ambient_energy: Option<f32>,
        mutations_per_genome: Option<f32>,
    },
    LoadJob {
        preset: Option<String>,
        seed: Option<u64>,
        checkpoint_id: Option<String>,
        config: Option<SimConfig>,
        genome_bank_id: Option<String>,
        initial_state_hash: Option<String>,
        /// Neurons per cell of a `preset` world; defaults to the size the server was started with.
        rnn_hidden: Option<u32>,
        /// Physics of a `preset` world, so live tweaks survive a relaunch; preset values otherwise.
        physics: Option<PhysicsSnapshot>,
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
    /// Pixel of the streamed frame; in a side-by-side frame the half picks the world.
    InspectPixel {
        px: u32,
        py: u32,
    },
    /// Resolves an intervention on the paused world without changing anything.
    ForkPreview {
        target: Target,
        intervention: Intervention,
    },
    /// Splits the world: the original continues, a copy gets the intervention.
    ForkCreate {
        target: Target,
        intervention: Intervention,
    },
    /// Restarts both worlds from the fork with the same intervention.
    ForkReplay,
    /// Ends the experiment, keeping one world.
    ForkEnd {
        keep: Keep,
    },
    ForkView {
        view: ForkView,
    },
    ForkHistory,
    /// Saves the fork point and intervention under the checkpoints folder.
    ForkSave {
        name: Option<String>,
    },
    /// Opens a saved experiment at its fork point.
    ForkLoad {
        id: String,
    },
    /// Opens one finished random try at its fork point, paused.
    ForkOpenTry {
        run: String,
        index: u32,
    },
}

impl ClientMessage {
    /// Commands whose reply goes back to the client that sent them.
    pub fn needs_reply(&self) -> bool {
        matches!(
            self,
            Self::Rewind
                | Self::LoadJob { .. }
                | Self::BreedSpecimen { .. }
                | Self::SaveCheckpoint { .. }
                | Self::InspectPixel { .. }
                | Self::ForkPreview { .. }
                | Self::ForkCreate { .. }
                | Self::ForkReplay
                | Self::ForkEnd { .. }
                | Self::ForkHistory
                | Self::ForkSave { .. }
                | Self::ForkLoad { .. }
                | Self::ForkOpenTry { .. }
        )
    }
}

/// Keeps letters, digits, `-` and `_` of a user-given file name.
pub fn sanitize_name(name: &str) -> String {
    name.trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_header_layout() {
        let frame = pack_binary_frame(7, 9, 640, 360, FrameLayout::SideBySide, StreamCodec::H264, true, &[0xaa]);
        assert_eq!(frame.len(), FRAME_HEADER_LEN + 1);
        assert_eq!(&frame[0..4], b"FLFR");
        assert_eq!(u32::from_le_bytes(frame[4..8].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(frame[8..12].try_into().unwrap()), 9);
        assert_eq!(u16::from_le_bytes(frame[12..14].try_into().unwrap()), 640);
        assert_eq!(u16::from_le_bytes(frame[14..16].try_into().unwrap()), 360);
        assert_eq!(&frame[16..21], &[2, 1, FRAME_FLAG_KEYFRAME, 0, 0xaa]);
        // A JPEG frame reads as the old header, whose last field was the layout as a u32.
        let jpeg = pack_binary_frame(1, 1, 2, 2, FrameLayout::Fork, StreamCodec::Jpeg, true, &[]);
        assert_eq!(&jpeg[16..20], &[1, 0, 0, 0]);
    }
}
