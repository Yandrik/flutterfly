use std::path::Path;

use serde::{Deserialize, Serialize};
use sim_core::config::{
    CameraState, CellColor, FieldView, FoodSpawn, MaterialsConfig, RenderConfig, RenderMode,
    SensorFrame, SimConfig,
};
use sim_core::{CellInspectInfo, CheckpointMeta, CraftingTree, read_checkpoint_meta};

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
        "adhesion" | "adhesion_tissues" | "adhesion_tissues_512" => {
            SimConfig::adhesion_tissues_512()
        }
        "adhesion_colonies" | "adhesion_colonies_512" => SimConfig::adhesion_colonies_512(),
        "hero" | "hero_1m" | "hero_1m_1024" => SimConfig::hero_1m(),
        "dense" | "dense_2m" | "dense_hero_2m_1024" => SimConfig::dense_hero_2m(),
        "dense_3m" | "hero_3m" | "dense_hero_3m_1024" => SimConfig::dense_hero_3m(),
        path => SimConfig::from_json_str(&std::fs::read_to_string(path)?)?,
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
    /// Materials view settings (materials_plan.md 8.9).
    #[serde(default)]
    pub cell_color: CellColor,
    #[serde(default)]
    pub selected_material: Option<u32>,
    #[serde(default = "default_true")]
    pub show_items: bool,
    #[serde(default)]
    pub handover_flashes: bool,
}

fn default_true() -> bool {
    true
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
            cell_color: r.cell_color,
            selected_material: r.selected_material,
            show_items: r.show_items,
            handover_flashes: r.handover_flashes,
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
            ambient_energy: c.ambient_energy,
            mutations_per_genome: c.mutations_per_genome,
        }
    }
}

/// Material economy of the running world, per item id and per tick (materials_plan.md 4.4).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MaterialsTelemetry {
    /// Units held by live cells.
    pub held: Vec<f32>,
    /// Units lying on the ground.
    pub ground: Vec<f32>,
    /// Crafts since the world began.
    pub crafted: Vec<u32>,
    /// Live cells whose enzyme genes fit the lock (0 for minerals); from the last sampling tick.
    pub capable: Vec<u32>,
    /// Tick of the first craft, `None` while undiscovered (and for minerals).
    pub first_tick: Vec<Option<u32>>,
    pub crafts_per_tick: f32,
    pub handovers_per_tick: f32,
    /// Hand-overs whose giver and recipient share a lineage id.
    pub handovers_kin_per_tick: f32,
    /// Material bonus / (injected supply + bonus), from the EMAs.
    pub material_energy_share: f32,
    /// Supply factor `f` of the material offset (1 = no reduction).
    pub supply_factor: f32,
    /// Deepest tier crafted so far (0 = none).
    pub deepest_tier: u32,
    /// Materials crafted at least once.
    pub discovered: u32,
    /// Energy ledger of the last tick (materials_plan.md 8.10); engine TODO, absent until filled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger: Option<EnergyLedger>,
}

/// One tick of the `MaterialStats` ledger words, in energy units (`ledger_* / 1024`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EnergyLedger {
    // Inflows.
    pub field_injected: f32,
    pub pellets_spawned: f32,
    /// Material bonus paid out (`material_energy_fixed`).
    pub material_bonus: f32,
    // Transfers inside the world (shown, not summed as in- or outflow).
    pub uptake: f32,
    pub meals: f32,
    pub predation: f32,
    pub lysis: f32,
    // Outflows.
    pub cost_basal: f32,
    pub cost_enzyme: f32,
    pub cost_motor: f32,
    pub cost_emit: f32,
    pub cost_adhesion: f32,
    pub cost_divide: f32,
    pub cost_craft: f32,
    pub field_decay: f32,
    pub pellet_decay: f32,
}

/// Materials part of a cell inspection (materials_plan.md 8.10); absent in worlds without materials
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CellMaterialsInspect {
    /// The 4 inventory slots in order; `None` = empty (id 63).
    pub slots: Vec<Option<InventorySlot>>,
    /// The 32 enzyme bits of the genome (bit i = gene i).
    pub enzymes: u32,
    /// Exchange output of the last tick: > 0.25 accepting, < −0.25 offering (auto mode: the
    /// policy's choice as +1 / −1 / 0).
    pub exchange: f32,
    /// Slot that offering and burning act on (0..4).
    pub selected_slot: u32,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct InventorySlot {
    pub id: u32,
    /// Units (`amount / 4096`).
    pub amount: f32,
}

/// Materials view settings of `ClientMessage::RenderStyle` (flattened into it).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MaterialsViewUpdate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_color: Option<CellColor>,
    /// Absent = unchanged, `null` = clear the selection.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub selected_material: Option<Option<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_items: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handover_flashes: Option<bool>,
}

impl MaterialsViewUpdate {
    pub fn apply_to(&self, r: &mut RenderConfig) {
        if let Some(v) = self.cell_color {
            r.cell_color = v;
        }
        if let Some(v) = self.selected_material {
            r.selected_material = v.filter(|&id| id < 64);
        }
        if let Some(v) = self.show_items {
            r.show_items = v;
        }
        if let Some(v) = self.handover_flashes {
            r.handover_flashes = v;
        }
    }
}

/// A present field, even `null`, becomes `Some`.
fn present<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}

/// Live materials settings (`MaterialsConfig` fields marked live).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MaterialsLiveUpdate {
    pub mineral_spawn_rate: Option<f32>,
    pub deposit_count: Option<u32>,
    pub deposit_radius: Option<f32>,
    pub craft_cost_base: Option<f32>,
    pub energy_per_unit: Option<f32>,
    pub max_stack: Option<u32>,
    pub share_enabled: Option<bool>,
    pub material_offset: Option<f32>,
    pub offset_floor: Option<f32>,
    pub enzyme_mutation_rate: Option<f32>,
    pub enzyme_cost: Option<f32>,
}

impl MaterialsLiveUpdate {
    /// Sets the given fields, clamped to the ranges `MaterialsConfig::validate` accepts.
    pub fn apply_to(&self, m: &mut MaterialsConfig) {
        if let Some(v) = self.mineral_spawn_rate {
            m.mineral_spawn_rate = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.deposit_count {
            m.deposit_count = v.clamp(1, 8);
        }
        if let Some(v) = self.deposit_radius {
            m.deposit_radius = v.clamp(0.5, 50.0);
        }
        if let Some(v) = self.craft_cost_base {
            m.craft_cost_base = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.energy_per_unit {
            m.energy_per_unit = v.clamp(0.01, 10.0);
        }
        if let Some(v) = self.max_stack {
            m.max_stack = v.clamp(1, 16);
        }
        if let Some(v) = self.share_enabled {
            m.share_enabled = v;
        }
        if let Some(v) = self.material_offset {
            m.material_offset = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.offset_floor {
            m.offset_floor = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.enzyme_mutation_rate {
            m.enzyme_mutation_rate = v.clamp(0.0, 0.5);
        }
        if let Some(v) = self.enzyme_cost {
            m.enzyme_cost = v.clamp(0.0, 0.01);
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
        field_gini: f32,
        mean_speed: f32,
        mean_energy: f32,
        non_finite_count: u32,
        paused: bool,
        rewind_tick: Option<u32>,
        camera: CameraState,
        render_style: RenderStyleSnapshot,
        physics: PhysicsSnapshot,
        /// Materials settings of the running world.
        materials_config: MaterialsConfig,
        /// Material economy; absent without materials.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        materials: Option<MaterialsTelemetry>,
    },
    /// Crafting tree of the running world (`preview: false`; `tree: None` without materials), sent
    /// on connect, reset and checkpoint load, or the answer to `PreviewCraftingTree`
    /// (`preview: true`).
    CraftingTree {
        preview: bool,
        tree: Option<CraftingTree>,
    },
    Status {
        ok: bool,
        message: String,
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
        /// Inventory and enzyme genes; absent without materials (engine TODO, materials_plan.md 8.10).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        materials: Option<CellMaterialsInspect>,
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
            materials: info.materials.as_ref().map(|m| CellMaterialsInspect {
                slots: m
                    .slots
                    .iter()
                    .map(|&w| {
                        (w & 63 != sim_core::crafting::EMPTY_ITEM).then(|| InventorySlot {
                            id: w & 63,
                            amount: (w >> 8) as f32 / sim_core::crafting::SLOT_AMOUNT_SCALE,
                        })
                    })
                    .collect(),
                enzymes: m.enzymes,
                exchange: m.exchange,
                selected_slot: m.selected_slot,
            }),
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
        /// Cell colouring, selected material, items and flashes (materials_plan.md 8.9).
        #[serde(flatten)]
        materials_view: MaterialsViewUpdate,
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
        ambient_energy: Option<f32>,
        mutations_per_genome: Option<f32>,
    },
    /// Live materials settings; restart settings go through `LoadJob`.
    UpdateMaterials(MaterialsLiveUpdate),
    /// Tree that `materials` would generate, without touching the world. `seed` is the world seed
    /// used when `materials.recipe_seed` is `None` (default: the running world's).
    PreviewCraftingTree {
        materials: MaterialsConfig,
        seed: Option<u64>,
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
        /// Materials settings of a `preset` world; the preset's (off) otherwise.
        materials: Option<MaterialsConfig>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materials_view_parses() {
        let msg: ClientMessage = serde_json::from_str(
            r#"{"type":"render_style","field_view":"single_material","cell_color":"tier_held","selected_material":9}"#,
        )
        .unwrap();
        let ClientMessage::RenderStyle {
            field_view,
            materials_view,
            ..
        } = msg
        else {
            panic!()
        };
        assert_eq!(field_view, Some(FieldView::SingleMaterial));
        let mut r = RenderConfig::default();
        materials_view.apply_to(&mut r);
        assert_eq!(
            (r.cell_color, r.selected_material, r.show_items),
            (CellColor::TierHeld, Some(9), true)
        );

        let msg: ClientMessage =
            serde_json::from_str(r#"{"type":"render_style","selected_material":null}"#).unwrap();
        let ClientMessage::RenderStyle { materials_view, .. } = msg else {
            panic!()
        };
        materials_view.apply_to(&mut r);
        assert_eq!(r.selected_material, None);

        let msg: ClientMessage =
            serde_json::from_str(r#"{"type":"render_style","exposure":1.0}"#).unwrap();
        let ClientMessage::RenderStyle { materials_view, .. } = msg else {
            panic!()
        };
        materials_view.apply_to(&mut r);
        assert_eq!(r.cell_color, CellColor::TierHeld);

        // Snapshots from before the materials view still parse.
        let old =
            serde_json::to_value(RenderStyleSnapshot::from(&RenderConfig::default())).unwrap();
        let mut old = old.as_object().unwrap().clone();
        for key in [
            "cell_color",
            "selected_material",
            "show_items",
            "handover_flashes",
        ] {
            old.remove(key);
        }
        let snap: RenderStyleSnapshot = serde_json::from_value(old.into()).unwrap();
        assert!(snap.show_items && snap.cell_color == CellColor::State);
    }

    #[test]
    fn materials_messages_parse() {
        let msg: ClientMessage = serde_json::from_str(
            r#"{"type":"update_materials","mineral_spawn_rate":0.004,"share_enabled":false}"#,
        )
        .unwrap();
        let ClientMessage::UpdateMaterials(update) = msg else {
            panic!()
        };
        let mut m = MaterialsConfig::default();
        update.apply_to(&mut m);
        assert_eq!((m.mineral_spawn_rate, m.share_enabled), (0.004, false));

        let msg: ClientMessage = serde_json::from_str(
            r#"{"type":"preview_crafting_tree","materials":{"num_minerals":4,"recipe_seed":7},"seed":null}"#,
        )
        .unwrap();
        let ClientMessage::PreviewCraftingTree { materials, seed } = msg else {
            panic!()
        };
        assert_eq!(
            (materials.num_minerals, materials.recipe_seed, seed),
            (4, Some(7), None)
        );
        assert_eq!(materials.num_materials, 16);

        // Load jobs from dashboards without materials still parse.
        let msg: ClientMessage =
            serde_json::from_str(r#"{"type":"load_job","preset":"search"}"#).unwrap();
        assert!(matches!(
            msg,
            ClientMessage::LoadJob {
                materials: None,
                ..
            }
        ));

        let tree = CraftingTree::generate(7, &materials);
        let json = serde_json::to_value(ServerMessage::CraftingTree {
            preview: true,
            tree: Some(tree),
        })
        .unwrap();
        assert_eq!(json["type"], "crafting_tree");
        assert_eq!(json["tree"]["items"][0]["kind"], "mineral");
        assert_eq!(json["tree"]["summary"]["num_minerals"], 4);
        let json = serde_json::to_value(ServerMessage::CraftingTree {
            preview: false,
            tree: None,
        })
        .unwrap();
        assert!(json["tree"].is_null());
    }
}
