use serde::{Deserialize, Serialize};

use crate::rnn::RnnShape;

/// Cell initialization strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitMode {
    /// Uniform random soup across the entire torus (cells3/cells4 style abiotic emergence).
    Uniform,
    /// Sparse random founders (5k-10k) expanding into clonal colonies for rapid kin selection.
    Clonal,
    /// Seed founders from a saved elite genome bank / specimen list.
    GenomeBank,
}

impl InitMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Uniform => 0,
            Self::Clonal => 1,
            Self::GenomeBank => 2,
        }
    }
}

/// Spatial distribution of new pellets, independent of dissolved nutrient oases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoodSpawn {
    Uniform,
    Fixed,
    Moving,
    Relocating,
}

/// Spatial gradient frame presented to each cell's RNN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorFrame {
    /// Reflection-invariant (|grad c|, p . grad c) -- bilateral symmetry is the default attractor.
    Polarity,
    /// Raw Cartesian (dc/dx, dc/dy) -- unlocks anisotropic geometric/circuit/dripping regimes.
    Cartesian,
}

impl SensorFrame {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Polarity => 0,
            Self::Cartesian => 1,
        }
    }
}

/// Voronoi shading mode in `SimRenderer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderMode {
    StainedGlass,
    VoronoiDome,
    Brightfield,
    /// Stained glass coloured by the three adhesion values a cell shows (red, green, blue: 0.5 +
    /// 0.5 * value), whatever its lineage and energy.
    Adhesion,
    /// Stained glass coloured by how squeezed (red) or stretched by its bonds (blue) a cell is,
    /// recomputed from the positions of its Voronoi neighbours. Needs single cells (zoom >= 5);
    /// the overview shows cells grey.
    Stress,
}

impl RenderMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::StainedGlass => 0,
            Self::VoronoiDome => 1,
            Self::Brightfield => 2,
            Self::Adhesion => 3,
            Self::Stress => 4,
        }
    }
}

/// Complete serializable simulation preset & outer-loop parameter schema.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SimConfig {
    /// Human-readable preset identifier.
    pub preset_name: String,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Fine grid resolution G (world torus is [0, G) x [0, G), must be multiple of 8).
    pub grid_size: u32,
    /// Maximum fixed-slot cell capacity N_max.
    pub max_cells: u32,
    /// Target homeostatic population N_target for the GPU thermostat.
    pub target_pop: u32,
    /// Initial live cell count (for Clonal mode, usually 5_000..15_000; for Uniform, ~target_pop).
    pub initial_pop: u32,
    /// Cell diameter expressed in fine texels (default 1.0; scales physical radii).
    pub cell_diameter_texels: f32,
    /// Simulation timestep delta-t.
    pub dt: f32,

    pub init_mode: InitMode,
    pub sensor_frame: SensorFrame,

    // --- Per-cell network (changing either restarts the world) ---
    /// Hidden neurons per cell: a multiple of 8, from 8 to `MAX_RNN_HIDDEN`.
    pub rnn_hidden: u32,
    /// Hidden neurons each neuron listens to: a multiple of 4 up to `rnn_hidden` (fully connected),
    /// or 0 for the default: 32, or fully connected if the network is not larger than that.
    pub rnn_fan_in: u32,

    // --- Field diffusion & decay (3 persistent f32 grids: G, G/2, G/8) ---
    /// Per-tick 9-tap blur blend factor [0..1] for fine grid (E, D, P, M0..M2, D_corpse).
    pub diff_fine: f32,
    /// Per-tick 9-tap blur blend factor [0..1] for medium grid (D_med, M3..M5).
    pub diff_med: f32,
    /// Per-tick 9-tap blur blend factor [0..1] for coarse grid (M6..M7, P_coarse).
    pub diff_coarse: f32,
    /// Decay rate per tick for nutrient energy E.
    pub decay_energy: f32,
    /// Decay rate per tick for fine/med density fields.
    pub decay_density: f32,
    /// Decay rate per tick for momentum/polarity fields.
    pub decay_momentum: f32,
    /// Decay rate per tick for corpse field.
    pub decay_corpse: f32,
    /// Decay rates for the 8 morphogens M0..M7 (fine: 0..3, med: 3..6, coarse: 6..8).
    pub decay_morphogens: [f32; 8],

    // --- Nutrient oases & GPU thermostat ---
    /// Number of drifting/pulsing Gaussian nutrient oases (1..=8).
    pub num_oases: u32,
    /// Base oasis injection amplitude per tick.
    pub oasis_power: f32,
    /// Oasis Gaussian sigma in cell diameters.
    pub oasis_radius: f32,
    /// Oasis drift speed in cell diameters per tick.
    pub oasis_drift_speed: f32,
    /// Background ambient nutrient replenishment per tick (scaled by thermostat alongside oases).
    pub ambient_energy: f32,
    pub food_particles: bool,
    /// Spawn probability per empty texel per tick.
    pub food_spawn_rate: f32,
    /// Additional probability per empty texel per tick in oasis modes only.
    pub food_background_rate: f32,
    /// Energy of a newly spawned pellet, quantized to tenths.
    pub food_energy: f32,
    /// Disable the dissolved nutrient field, including recycled nutrients.
    pub replace_energy: bool,
    pub food_spawn: FoodSpawn,
    pub food_oasis_count: u32,
    /// Radius as a percentage of the world width.
    pub food_oasis_radius: f32,
    /// World texels per tick.
    pub food_oasis_speed: f32,
    /// Ticks between relocations of each oasis.
    pub food_oasis_lifetime: u32,
    pub predation: bool,
    pub predation_ratio: f32,
    pub predation_efficiency: f32,
    /// Thermostat exponent gamma: scale = clamp((N_target / N)^gamma, 0.02, 10.0).
    pub thermostat_gamma: f32,
    /// Thermostat EMA smoothing factor per tick.
    pub thermostat_ema_alpha: f32,

    // --- Energy accounting, chemistry & metabolism ---
    /// Maximum uptake rate U_max per tick.
    pub uptake_max: f32,
    /// Michaelis-Menten half-saturation constant K_m.
    pub uptake_km: f32,
    /// Maximum metabolic conversion efficiency eta_max.
    pub affinity_eta_max: f32,
    /// Affinity dot-product gain k.
    pub affinity_gain: f32,
    /// Cooperative quorum threshold on aligned morphogen signal `chem` in `gain * (chem - bias)`.
    pub affinity_bias: f32,
    /// Half-saturation constant K_q for morphogen quorum normalization `M / (|M| + quorum_km)`.
    /// Positive values starve lone stragglers in empty void while rewarding cooperative bodies.
    pub quorum_km: f32,
    /// Corpse toxicity weight in chemistry term.
    pub corpse_toxicity: f32,
    /// Basal metabolic cost per tick.
    pub cost_basal: f32,
    /// Age-dependent basal upkeep factor kappa_age (scales cost by 1 + kappa_age * age).
    pub cost_age_factor: f32,
    /// Motor effort cost multiplier c_move * ||F_motor||^2.
    pub cost_move: f32,
    /// Morphogen emission cost per unit emitted.
    pub cost_emit: f32,
    /// Starting energy of initial cells.
    pub initial_energy: f32,
    /// Minimum energy required to divide (plus division cost).
    pub divide_threshold: f32,
    /// Fixed mitosis metabolic overhead E_div burned on division.
    pub divide_cost: f32,
    /// Fraction of remaining/structural energy returned to E on cell death.
    pub lysis_energy_fraction: f32,
    /// Corpse deposit amount on cell death.
    pub lysis_corpse_amount: f32,
    /// Maximum energy cap per cell.
    pub max_cell_energy: f32,

    // --- Motion, polarity & Particle-Lenia density preference ---
    /// Velocity damping factor per tick (0..1; higher = more viscous).
    pub drag: f32,
    /// Maximum cell speed in cell diameters per tick.
    pub max_speed: f32,
    /// Motor force scale.
    pub motor_strength: f32,
    /// Chirality perpendicular turning scale (0.0 = exact reflection symmetry).
    pub chirality_scale: f32,
    /// Polarity relaxation rate toward local blurred momentum field.
    pub polarity_relax: f32,
    /// Difference-of-Gaussians weight w_dog in U = D_fine - w_dog * D_med.
    pub lenia_dog_weight: f32,
    /// Particle-Lenia density preference strength kappa_dens.
    pub lenia_strength: f32,
    /// Particle-Lenia Gaussian width sigma_dens.
    pub lenia_sigma: f32,
    /// Hard crowding threshold D_max above which extra repulsion kicks in.
    pub crowd_max: f32,
    /// Hard crowding repulsion strength.
    pub crowd_repulsion: f32,
    /// Morphogen emission amplitude scale.
    pub emit_strength: f32,

    // --- Contact adhesion (cells pull on the neighbours they touch; live, like the other physics) ---
    /// Run the contact pass: touching cells attract or repel by their adhesion values, which the
    /// network sets, and sense their contacts. It takes the place of the Lenia pull and of the
    /// crowding wall (`lenia_strength`, `crowd_max`, `crowd_repulsion`), which then move nothing.
    /// Off, the adhesion outputs and contact inputs are idle.
    pub adhesion: bool,
    /// Largest pull between two cells whose adhesion values match perfectly, in the units of the
    /// motor force (`motor_strength` is the most one motor term can push).
    pub adhesion_strength: f32,
    /// Stickiness every pair of touching cells has before their adhesion values are compared
    /// (-1..1). This is all that holds worlds from before adhesion together once Lenia is turned down.
    pub adhesion_base: f32,
    /// Distance in cell diameters at which two cells stop feeling each other (1.1..2).
    pub adhesion_range: f32,
    /// Contact stiffness: push per cell diameter of overlap, in the units of the motor force.
    pub adhesion_repulsion: f32,
    /// How much a cell's polarity output can shift its stickiness between its poles and its sides
    /// (0 = same all round).
    pub adhesion_polarity: f32,
    /// Energy per tick for full expression of one adhesion value.
    pub cost_adhesion: f32,
    /// How much being squeezed raises the energy a cell needs to divide: the threshold grows by
    /// this factor for every cell diameter that the neighbours overlap it in total (0 = not at all).
    pub contact_inhibition: f32,
    /// Opposites attract on the third adhesion value: cells that show opposite third values stick,
    /// cells that show the same ones part. The first two values still stick like to like. Kinds
    /// that differ there interleave instead of sorting apart.
    pub adhesion_complement: bool,

    // --- Evolution & mutation ---
    /// Expected number of weight mutations per division in the core network (0.2..1.0
    /// recommended); the contact and adhesion weights mutate at the same rate per weight.
    pub mutations_per_genome: f32,
    /// Quantized int8 mutation step amplitude (in i8 units, e.g. 6..20).
    pub mutation_step_i8: f32,
    /// Trait mutation sigma for affinity & target_density mu_i.
    pub trait_mutation_sigma: f32,
    /// Asymmetric epigenetic hidden-state noise sigma_asym on daughter cell.
    pub epigenetic_asym_sigma: f32,
    /// Initial random weight scale (fraction of full i8 range, e.g. 0.25).
    pub init_weight_std: f32,
    /// Probability of mutating lineage hue tag slightly on division (0 = strict clonal ID).
    pub lineage_drift_prob: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self::search_default()
    }
}

impl SimConfig {
    /// Default Search profile (~25% area fill on 512x512, homogeneous torus with wide obsidian void).
    pub fn search_default() -> Self {
        Self {
            preset_name: "butterfly_search_512".to_string(),
            seed: 42,
            grid_size: 512,
            max_cells: 100_000,
            target_pop: 60_000,
            initial_pop: 45_000,
            cell_diameter_texels: 1.0,
            dt: 1.0,

            init_mode: InitMode::Uniform,
            sensor_frame: SensorFrame::Polarity,

            rnn_hidden: 8,
            rnn_fan_in: 0,

            diff_fine: 0.90,
            diff_med: 0.88,
            diff_coarse: 0.90,
            decay_energy: 0.008,
            decay_density: 0.55,
            decay_momentum: 0.35,
            decay_corpse: 0.03,
            // Fine M0..M2 (range 3-6 dc), Med M3..M5 (range 12-26 dc), Coarse M6..M7 (range 50-80 dc)
            decay_morphogens: [0.06, 0.030, 0.014, 0.018, 0.008, 0.0038, 0.005, 0.002],

            num_oases: 0,
            oasis_power: 0.06,
            oasis_radius: 44.0,
            oasis_drift_speed: 0.10,
            ambient_energy: 0.006,
            food_particles: false,
            food_spawn_rate: 0.002,
            food_background_rate: 0.00002,
            food_energy: 1.5,
            replace_energy: false,
            food_spawn: FoodSpawn::Uniform,
            food_oasis_count: 4,
            food_oasis_radius: 12.0,
            food_oasis_speed: 0.1,
            food_oasis_lifetime: 1200,
            predation: false,
            predation_ratio: 1.5,
            predation_efficiency: 0.7,
            thermostat_gamma: 1.8,
            thermostat_ema_alpha: 0.06,

            uptake_max: 0.095,
            uptake_km: 0.30,
            affinity_eta_max: 1.40,
            affinity_gain: 2.8,
            affinity_bias: 0.08,
            quorum_km: 0.30,
            corpse_toxicity: 0.30,
            cost_basal: 0.011,
            cost_age_factor: 0.0004,
            cost_move: 0.015,
            cost_emit: 0.003,
            initial_energy: 1.6,
            divide_threshold: 2.35,
            divide_cost: 0.22,
            lysis_energy_fraction: 0.65,
            lysis_corpse_amount: 0.45,
            max_cell_energy: 5.0,

            drag: 0.75,
            max_speed: 0.55,
            motor_strength: 0.22,
            chirality_scale: 0.0, // Pure reflection-symmetric default for bilateral organisms
            polarity_relax: 0.03,
            lenia_dog_weight: 0.10,
            lenia_strength: 0.95,
            lenia_sigma: 0.50,
            crowd_max: 1.05,
            crowd_repulsion: 1.75,
            emit_strength: 0.32,

            adhesion: false,
            adhesion_strength: 0.30,
            adhesion_base: 0.25,
            adhesion_range: 1.5,
            adhesion_repulsion: 2.0,
            adhesion_polarity: 1.0,
            cost_adhesion: 0.0005,
            contact_inhibition: 2.0,
            adhesion_complement: false,

            mutations_per_genome: 0.55,
            mutation_step_i8: 12.0,
            trait_mutation_sigma: 0.06,
            epigenetic_asym_sigma: 0.08,
            init_weight_std: 0.28,
            lineage_drift_prob: 0.002,
        }
    }

    /// Clonal-founder preset tuned for fast multicellular membrane & swimming organism evolution.
    pub fn clonal_butterfly_512() -> Self {
        let mut cfg = Self::search_default();
        cfg.preset_name = "clonal_butterfly_512".to_string();
        cfg.init_mode = InitMode::Clonal;
        cfg.max_cells = 80_000;
        cfg.target_pop = 45_000;
        cfg.initial_pop = 10_000;
        cfg.uptake_max = 0.048;
        cfg.affinity_bias = 0.42;
        cfg.quorum_km = 0.55;
        cfg.lenia_strength = 1.00;
        cfg.drag = 0.72;
        cfg.polarity_relax = 0.04;
        cfg.motor_strength = 0.26;
        cfg.mutations_per_genome = 0.5;
        cfg
    }

    /// High-quorum membrane/vesicle preset on a homogeneous torus (crisp polygonal organisms in void).
    pub fn membrane_vesicles_512() -> Self {
        let mut cfg = Self::clonal_butterfly_512();
        cfg.preset_name = "membrane_vesicles_512".to_string();
        cfg.max_cells = 75_000;
        cfg.target_pop = 40_000;
        cfg.initial_pop = 10_000;
        cfg.diff_fine = 0.95;
        cfg.decay_energy = 0.006;
        cfg.uptake_max = 0.040;
        cfg.affinity_bias = 0.46;
        cfg.quorum_km = 0.65;
        cfg.drag = 0.78;
        cfg.polarity_relax = 0.02;
        cfg.motor_strength = 0.20;
        cfg.lenia_dog_weight = 0.0;
        cfg.lenia_strength = 1.05;
        cfg.lenia_sigma = 0.52;
        cfg.crowd_max = 1.05;
        cfg.crowd_repulsion = 1.85;
        cfg
    }

    /// Contact adhesion in place of Lenia on a crowded torus: tissues of different adhesion types
    /// hold territories with their own textures (stripes, dots, branching strands).
    pub fn adhesion_tissues_512() -> Self {
        let mut cfg = Self::clonal_butterfly_512();
        cfg.preset_name = "adhesion_tissues_512".to_string();
        cfg.adhesion = true;
        cfg.max_cells = 160_000;
        cfg.target_pop = 110_000;
        cfg.initial_pop = 20_000;
        cfg
    }

    /// Contact adhesion in place of Lenia around drifting oases: solid colonies with fronds.
    pub fn adhesion_colonies_512() -> Self {
        let mut cfg = Self::clonal_butterfly_512();
        cfg.preset_name = "adhesion_colonies_512".to_string();
        cfg.adhesion = true;
        cfg.num_oases = 6;
        cfg.oasis_power = 0.08;
        cfg.oasis_radius = 40.0;
        cfg.ambient_energy = 0.002;
        cfg
    }

    /// Hero 1M profile at 1024x1024 with ~44% area fill so organisms float cleanly in void.
    pub fn hero_1m() -> Self {
        let mut cfg = Self::search_default();
        cfg.preset_name = "hero_1m_1024".to_string();
        cfg.grid_size = 1024;
        cfg.max_cells = 1_200_000;
        cfg.target_pop = 1_000_000;
        cfg.initial_pop = 700_000;
        cfg.cell_diameter_texels = 0.68;
        cfg.oasis_radius = 64.0;
        cfg
    }

    /// Dense Hero 2M profile at 1024x1024.
    pub fn dense_hero_2m() -> Self {
        let mut cfg = Self::hero_1m();
        cfg.preset_name = "dense_hero_2m_1024".to_string();
        cfg.max_cells = 2_200_000;
        cfg.target_pop = 2_000_000;
        cfg.initial_pop = 1_500_000;
        cfg.cell_diameter_texels = 0.72;
        cfg
    }

    /// Dense Hero 3M mega-world profile at 1024x1024 (fits comfortably inside 24GB RTX 4090 & 32GB RX 7900).
    pub fn dense_hero_3m() -> Self {
        let mut cfg = Self::hero_1m();
        cfg.preset_name = "dense_hero_3m_1024".to_string();
        cfg.max_cells = 3_200_000;
        cfg.target_pop = 3_000_000;
        cfg.initial_pop = 2_200_000;
        cfg.cell_diameter_texels = 0.58;
        cfg
    }

    /// Validate structural constraints before creating GPU resources.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.grid_size >= 64 && self.grid_size % 8 == 0,
            "grid_size ({}) must be >= 64 and a multiple of 8",
            self.grid_size
        );
        anyhow::ensure!(
            self.max_cells >= 1024 && self.max_cells <= 4_194_304,
            "max_cells ({}) must be in [1024, 4_194_304]",
            self.max_cells
        );
        anyhow::ensure!(
            self.initial_pop <= self.max_cells,
            "initial_pop ({}) cannot exceed max_cells ({})",
            self.initial_pop,
            self.max_cells
        );
        anyhow::ensure!(
            self.num_oases <= 8,
            "num_oases ({}) must be <= 8",
            self.num_oases
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.food_spawn_rate)
                && (0.0..=1.0).contains(&self.food_background_rate)
                && (0.1..=5.0).contains(&self.food_energy)
                && (1..=8).contains(&self.food_oasis_count)
                && (2.0..=50.0).contains(&self.food_oasis_radius)
                && (0.0..=2.0).contains(&self.food_oasis_speed)
                && (1..=100_000).contains(&self.food_oasis_lifetime)
                && (1.01..=10.0).contains(&self.predation_ratio)
                && (0.0..=1.0).contains(&self.predation_efficiency),
            "invalid feeding parameters"
        );
        anyhow::ensure!(
            (0.0..=2.0).contains(&self.adhesion_strength)
                && (-1.0..=1.0).contains(&self.adhesion_base)
                && (1.1..=2.0).contains(&self.adhesion_range)
                && (0.1..=8.0).contains(&self.adhesion_repulsion)
                && (0.0..=1.0).contains(&self.adhesion_polarity)
                && (0.0..=0.1).contains(&self.cost_adhesion)
                && (0.0..=16.0).contains(&self.contact_inhibition),
            "invalid adhesion parameters"
        );
        if self.food_particles || self.predation || self.adhesion {
            anyhow::ensure!(
                self.cell_diameter_texels > 0.0 && self.cell_diameter_texels <= self.grid_size as f32 * 0.5,
                "feeding and adhesion require a positive cell diameter no larger than half the world"
            );
        }
        self.rnn_shape()?;
        Ok(())
    }

    /// Resolved network shape, or why the configured one is invalid.
    pub fn rnn_shape(&self) -> anyhow::Result<RnnShape> {
        RnnShape::new(self.rnn_hidden, self.rnn_fan_in)
    }
}

/// World field shown as a heatmap by `SimRenderer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldView {
    #[default]
    Off,
    /// Nutrient E.
    Energy,
    M0,
    M1,
    M2,
    M3,
    M4,
    M5,
    M6,
    M7,
    Density,
    Corpse,
}

impl FieldView {
    pub const ALL: [Self; 12] = [
        Self::Off,
        Self::Energy,
        Self::M0,
        Self::M1,
        Self::M2,
        Self::M3,
        Self::M4,
        Self::M5,
        Self::M6,
        Self::M7,
        Self::Density,
        Self::Corpse,
    ];

    /// 0 = off, otherwise 1 + the channel index in field_contours.wgsl.
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Energy => "Food",
            Self::M0 => "M0 (short range)",
            Self::M1 => "M1 (short range)",
            Self::M2 => "M2 (short range)",
            Self::M3 => "M3 (medium range)",
            Self::M4 => "M4 (medium range)",
            Self::M5 => "M5 (medium range)",
            Self::M6 => "M6 (long range)",
            Self::M7 => "M7 (long range)",
            Self::Density => "Cell density",
            Self::Corpse => "Corpses",
        }
    }
}

/// Interactive camera state over the toroidal world [0, G) x [0, G).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraState {
    /// Camera center X in world texel coordinates [0, G).
    pub cx: f32,
    /// Camera center Y in world texel coordinates [0, G).
    pub cy: f32,
    /// Zoom factor: 1.0 = full world height fits viewport, up to 200.0x close-up.
    pub zoom: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            cx: 256.0,
            cy: 256.0,
            zoom: 1.0,
        }
    }
}

impl CameraState {
    pub fn centered(grid_size: u32) -> Self {
        let half = grid_size as f32 * 0.5;
        Self {
            cx: half,
            cy: half,
            zoom: 1.0,
        }
    }

    pub fn wrap(&mut self, grid_size: u32) {
        let g = grid_size as f32;
        self.cx = self.cx.rem_euclid(g);
        self.cy = self.cy.rem_euclid(g);
        self.zoom = self.zoom.clamp(0.5, 250.0);
    }
}

/// Rendering style configuration shared by `sim-viewer` and `sim-server`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderConfig {
    pub mode: RenderMode,
    /// Voronoi splat radius in cell diameters (larger = richer rim bokeh).
    pub splat_radius_cells: f32,
    /// Radial brightness falloff exponent for Voronoi bokeh.
    pub bokeh_gamma: f32,
    /// 1px Voronoi seam darkness (0 = invisible, 1 = solid black seam).
    pub seam_strength: f32,
    /// Exposure multiplier for HDR tone mapping.
    pub exposure: f32,
    /// Separable bloom intensity (0 = disabled).
    pub bloom_strength: f32,
    /// Bloom bright-pass threshold.
    pub bloom_threshold: f32,
    /// Enable log-field isocontour overlay.
    pub contours_enabled: bool,
    /// Contour overlay opacity.
    pub contour_opacity: f32,
    /// Log-space frequency of contour rings.
    pub contour_freq: f32,
    /// Minimum field gradient threshold for plateau fade.
    pub contour_grad_min: f32,
    /// Maximum field gradient threshold for full contour alpha.
    pub contour_grad_max: f32,
    /// Four active contour channels encoded as channel index:
    /// 0=E, 1=M0(fine), 2=M1(fine), 3=M2(fine), 4=M3(med), 5=M4(med), 6=M5(med), 7=M6(coarse), 8=M7(coarse)
    pub contour_channels: [u32; 4],
    /// Macro LOD additive splat intensity for zoom < 4x.
    pub macro_gain: f32,
    /// Field shown as a heatmap over desaturated cells; hides the contours while it is on.
    pub field_view: FieldView,
    /// Heatmap opacity: 0 = cells only, 1 = field only.
    pub field_opacity: f32,
    /// Let `FieldAutoRange` keep `field_range` at the level of the shown field.
    pub field_auto_range: bool,
    /// Field magnitude at the end of the colour scale.
    pub field_range: f32,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            mode: RenderMode::StainedGlass,
            splat_radius_cells: 1.80,
            bokeh_gamma: 1.65,
            seam_strength: 0.85,
            exposure: 1.15,
            bloom_strength: 0.32,
            bloom_threshold: 0.72,
            contours_enabled: true,
            contour_opacity: 0.38,
            contour_freq: 1.85,
            contour_grad_min: 0.0025,
            contour_grad_max: 0.032,
            // Coarse M7 (outer olive), Coarse M6 (mid blue), Med M3 (cyan), Fine M0 (tight magenta)
            contour_channels: [8, 7, 4, 1],
            macro_gain: 0.95,
            field_view: FieldView::Off,
            field_opacity: 0.55,
            field_auto_range: true,
            field_range: 1.0,
        }
    }
}
