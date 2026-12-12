use serde::{Deserialize, Serialize};

use crate::rnn::RnnShape;

/// Cell initialization strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitMode {
    /// Uniform random soup across the entire torus (cells3/cells4 style abiotic emergence).
    Uniform,
    /// Sparse random founder pockets expanding into colonies.
    Clonal,
}

impl InitMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Uniform => 0,
            Self::Clonal => 1,
        }
    }
}

/// Spatial gradient frame presented to each cell's RNN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorFrame {
    /// Exact O(2) reflection-invariant `(|v|, p . v)` -- bilateral butterflies & mirror organisms.
    #[serde(alias = "polarity")]
    Bilateral,
    /// Full SO(2) body-frame `(p . v, p_perp . v)` -- chiral vortices, pinwheels & spirals.
    Polar,
    /// Raw world-frame Cartesian `(v.x, v.y)` -- anisotropic geometric circuits & dripping webs.
    Cartesian,
}

impl SensorFrame {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Bilateral => 0,
            Self::Polar => 1,
            Self::Cartesian => 2,
        }
    }
}

/// What a cell's live colour shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSource {
    /// The persistent identity vector: one stable colour per tissue.
    #[default]
    Identity,
    /// The first hidden neurons: what the cell is doing right now.
    Activity,
    /// Which genome the cell runs: one fixed colour per genome.
    Genome,
}

impl ColorSource {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Identity => 0,
            Self::Activity => 1,
            Self::Genome => 2,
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
}

impl RenderMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::StainedGlass => 0,
            Self::VoronoiDome => 1,
            Self::Brightfield => 2,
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
    /// Per-tick 5-tap separable blur blend factor [0..1] for coarse grid (M6..M7, P_coarse).
    pub diff_coarse: f32,
    /// Number of separable 5-tap coarse diffusion passes per tick (1..=8; default 2 for ~100-170 texel M6/M7 range).
    pub coarse_diff_passes: u32,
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
    /// Contour-following tangential swirl force scale (`swirl_D_med, swirl_M3/M6/M7`).
    pub swirl_strength: f32,
    /// Chirality perpendicular turning scale in `Bilateral` mode (`0.0` = exact O(2) symmetry).
    pub chirality_scale: f32,
    /// Polarity relaxation rate toward local blurred momentum field.
    pub polarity_relax: f32,
    /// Speed-weighted polarity alignment toward current velocity direction (guarded at `v = 0`).
    pub polarity_vel_align: f32,
    /// Active RNN turning torque rate (active in `Polar`/`Cartesian`, gated by chirality in `Bilateral`).
    pub polarity_turn_rate: f32,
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

    // --- Homeostatic turnover (zero-delay PI population controller) ---
    /// Stochastic birth/death turnover scale per tick (`0.0` disables homeostatic turnover and
    /// reverts to energy-threshold division / starvation death).
    pub turnover_rate: f32,
    /// Sharpness `beta` of the sigmoid birth/death split `sigma(+-beta * (g_i - life_mu))`.
    pub homeo_beta: f32,
    /// Proportional PI gain for `life_mu` (stability requires `0.5 * homeo_kp * homeo_beta < 0.95`).
    pub homeo_kp: f32,
    /// Integral PI gain for `life_mu_int` (tracks arbitrary genome growth-bias offsets).
    pub homeo_ki: f32,
    /// Local density contact-inhibition penalty subtracted from `g_i` when `d_fine > crowd_max`.
    pub crowd_birth_inhibit: f32,
    /// Soft nutrient coupling weight into `g_i` (0.0 decouples turnover from nutrient energy).
    pub energy_birth_weight: f32,

    // --- Developmental genome initialization & epigenetics ---
    /// Asymmetric epigenetic hidden-state noise sigma_asym on daughter cell.
    pub epigenetic_asym_sigma: f32,
    /// Base random weight scale for `WorldGenome::from_seed` (multiplied by 4.0).
    pub init_weight_std: f32,
    /// Recurrent weight gain multiplier for `WorldGenome::from_seed`.
    pub init_rec_gain: f32,
    /// Output weight gain multiplier for `WorldGenome::from_seed`.
    pub init_out_gain: f32,
    /// Fraction of weights zeroed on `WorldGenome::from_seed` (`0.0..0.95`).
    pub init_sparsity: f32,
    /// Minimum leak logit `b_leak` on `WorldGenome::from_seed` (slow developmental memory).
    pub init_leak_min: f32,
    /// Maximum leak logit `b_leak` on `WorldGenome::from_seed` (fast response).
    pub init_leak_max: f32,
    /// Probability of mutating lineage hue tag slightly on division (0 = strict clonal ID).
    pub lineage_drift_prob: f32,

    // --- Persistent cell identity & identity-aware adhesion ---
    /// Strength of the passive force along the gradient of `z^T A Z`: `z` the cell's leading
    /// identity values, `Z` the identity fields of its neighbours, `A` the genome's adhesion
    /// matrix. `0.0` disables adhesion.
    pub adhesion_strength: f32,
    /// How fast a cell's network can move its own identity (identity units per time unit).
    pub identity_rate: f32,
    /// Network write outputs weaker than this leave the identity untouched, so it stays put
    /// unless the cell is pushed firmly.
    pub identity_deadzone: f32,
    /// Random nudge added to a daughter's identity at birth (symmetry breaking only).
    pub identity_birth_sigma: f32,
    /// Spread of random identities given to the initial cells (`0.0` starts undifferentiated).
    pub identity_init_sigma: f32,
    /// How many identity values (from the first) the initial spread touches. The first
    /// `ADHESION_DIM` are the ones adhesion reads, so `1` founds two tissue types, `4` sixteen.
    pub identity_init_dims: u32,
    /// Scale of the genome's random identity-to-output gain and bias map.
    pub init_identity_gain: f32,
    /// Scale of the genome's random adhesion matrix.
    pub init_adhesion_std: f32,
    /// What a cell's live colour shows (homeostatic turnover worlds only).
    pub color_source: ColorSource,
    /// Genomes in the world (1..=16). Every cell runs one of them and passes it to its
    /// daughters. Uniform worlds start with a random genome per cell, clonal worlds with one
    /// genome per founder colony. Changing it restarts the world.
    pub num_genomes: u32,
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
            sensor_frame: SensorFrame::Bilateral,

            rnn_hidden: 16,
            rnn_fan_in: 0,

            diff_fine: 0.90,
            diff_med: 0.88,
            diff_coarse: 0.90,
            coarse_diff_passes: 2,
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
            swirl_strength: 0.45,
            chirality_scale: 0.0, // Pure reflection-symmetric default for bilateral organisms
            polarity_relax: 0.03,
            polarity_vel_align: 0.10,
            polarity_turn_rate: 0.15,
            lenia_dog_weight: 0.10,
            lenia_strength: 0.0,
            lenia_sigma: 0.50,
            crowd_max: 1.05,
            crowd_repulsion: 1.75,
            emit_strength: 0.32,

            turnover_rate: 0.012,
            homeo_beta: 2.5,
            homeo_kp: 0.40,
            homeo_ki: 0.05,
            crowd_birth_inhibit: 1.2,
            energy_birth_weight: 0.25,

            epigenetic_asym_sigma: 0.08,
            init_weight_std: 0.28,
            init_rec_gain: 1.0,
            init_out_gain: 1.0,
            init_sparsity: 0.0,
            init_leak_min: -1.2,
            init_leak_max: 1.2,
            lineage_drift_prob: 0.002,
            adhesion_strength: 0.0,
            identity_rate: 0.03,
            identity_deadzone: 0.4,
            identity_birth_sigma: 0.01,
            identity_init_sigma: 0.0,
            identity_init_dims: 4,
            init_identity_gain: 1.0,
            init_adhesion_std: 1.0,
            color_source: ColorSource::Identity,
            num_genomes: 1,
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

    /// Developmental Bilateral preset (512², exact O(2) symmetry, `dc = 0.68` matching Hero 1M).
    pub fn dev_bilateral_512() -> Self {
        let mut cfg = Self::search_default();
        cfg.preset_name = "dev_bilateral_512".to_string();
        cfg.seed = 10_053;
        cfg.sensor_frame = SensorFrame::Bilateral;
        cfg.init_mode = InitMode::Uniform;
        cfg.grid_size = 512;
        cfg.cell_diameter_texels = 0.68;
        cfg.max_cells = 180_000;
        cfg.target_pop = 160_000;
        cfg.initial_pop = 160_000;
        cfg.rnn_hidden = 16;
        cfg.turnover_rate = 0.015;
        cfg.homeo_beta = 2.5;
        cfg.homeo_kp = 0.40;
        cfg.homeo_ki = 0.05;
        cfg.crowd_birth_inhibit = 1.2;
        cfg.energy_birth_weight = 0.15;
        cfg.lenia_strength = 0.0;
        cfg.motor_strength = 0.28;
        cfg.swirl_strength = 0.45;
        cfg.chirality_scale = 0.0;
        cfg.polarity_relax = 0.04;
        cfg.polarity_vel_align = 0.10;
        cfg.polarity_turn_rate = 0.0;
        cfg.emit_strength = 0.42;
        cfg.coarse_diff_passes = 2;
        cfg.init_weight_std = 0.34;
        cfg.init_rec_gain = 1.25;
        cfg.init_out_gain = 1.15;
        cfg.init_sparsity = 0.20;
        cfg.adhesion_strength = 0.8;
        cfg
    }

    /// Developmental Polar preset (512², full SO(2) body frame for chiral vortices & pinwheels).
    pub fn dev_polar_512() -> Self {
        let mut cfg = Self::dev_bilateral_512();
        cfg.preset_name = "dev_polar_512".to_string();
        cfg.seed = 10_154;
        cfg.sensor_frame = SensorFrame::Polar;
        cfg.swirl_strength = 0.65;
        cfg.polarity_turn_rate = 0.22;
        cfg
    }

    /// Developmental Cartesian preset (512², world-frame gradients for geometric circuits & webs).
    pub fn dev_cartesian_512() -> Self {
        let mut cfg = Self::dev_bilateral_512();
        cfg.preset_name = "dev_cartesian_512".to_string();
        cfg.sensor_frame = SensorFrame::Cartesian;
        cfg.swirl_strength = 0.35;
        cfg.polarity_turn_rate = 0.15;
        cfg
    }

    /// Hero 1M profile at 1024x1024 (`dc = 0.68`, exact 4x spatial scale of `dev_*_512`).
    pub fn hero_1m() -> Self {
        let mut cfg = Self::dev_bilateral_512();
        cfg.preset_name = "hero_1m_1024".to_string();
        cfg.grid_size = 1024;
        cfg.max_cells = 1_120_000;
        cfg.target_pop = 1_000_000;
        cfg.initial_pop = 950_000;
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
            self.turnover_rate >= 0.0 && self.turnover_rate * self.dt <= 0.15,
            "turnover_rate * dt ({}) must be in [0, 0.15]",
            self.turnover_rate * self.dt
        );
        anyhow::ensure!(
            self.homeo_beta >= 0.0 && self.homeo_beta <= 10.0,
            "homeo_beta ({}) must be in [0, 10]",
            self.homeo_beta
        );
        anyhow::ensure!(
            self.homeo_kp >= 0.0 && self.homeo_ki >= 0.0,
            "homeo_kp ({}) and homeo_ki ({}) must be >= 0",
            self.homeo_kp,
            self.homeo_ki
        );
        anyhow::ensure!(
            0.5 * self.homeo_kp * self.homeo_beta < 0.95,
            "PI loop gain 0.5 * homeo_kp * homeo_beta ({}) must be < 0.95 for stability",
            0.5 * self.homeo_kp * self.homeo_beta
        );
        anyhow::ensure!(
            (1..=8).contains(&self.coarse_diff_passes),
            "coarse_diff_passes ({}) must be in [1, 8]",
            self.coarse_diff_passes
        );
        anyhow::ensure!(
            self.identity_rate >= 0.0 && (0.0..1.0).contains(&self.identity_deadzone),
            "identity_rate ({}) must be >= 0 and identity_deadzone ({}) in [0, 1)",
            self.identity_rate,
            self.identity_deadzone
        );
        anyhow::ensure!(
            self.identity_birth_sigma >= 0.0 && self.identity_init_sigma >= 0.0,
            "identity_birth_sigma ({}) and identity_init_sigma ({}) must be >= 0",
            self.identity_birth_sigma,
            self.identity_init_sigma
        );
        anyhow::ensure!(
            self.identity_init_dims <= crate::layout::IDENTITY_DIM,
            "identity_init_dims ({}) must be <= {}",
            self.identity_init_dims,
            crate::layout::IDENTITY_DIM
        );
        anyhow::ensure!(
            (1..=crate::layout::MAX_GENOMES).contains(&self.num_genomes),
            "num_genomes ({}) must be in 1..={}",
            self.num_genomes,
            crate::layout::MAX_GENOMES
        );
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
            splat_radius_cells: 1.25,
            bokeh_gamma: 1.45,
            seam_strength: 0.90,
            exposure: 1.15,
            bloom_strength: 0.24,
            bloom_threshold: 0.78,
            contours_enabled: true,
            contour_opacity: 0.28,
            contour_freq: 1.85,
            contour_grad_min: 0.0025,
            contour_grad_max: 0.032,
            // Coarse M7 (outer olive), Coarse M6 (mid blue), Med M3 (cyan), Fine M0 (tight magenta)
            contour_channels: [8, 7, 4, 1],
            macro_gain: 1.05,
            field_view: FieldView::Off,
            field_opacity: 0.55,
            field_auto_range: true,
            field_range: 1.0,
        }
    }
}
