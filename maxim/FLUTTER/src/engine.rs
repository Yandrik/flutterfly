//! Native wgpu compute host. Local manager owns lifecycle; snapshots are immutable commits.
#![recursion_limit = "256"]
mod analysis_wire;
#[cfg(test)]
mod seam_probe;
mod bank;
mod evaluation_map;
mod telemetry;
mod field_view;
mod video_feed;
mod native;
mod native_transport;
mod feeding;
const ALL_RUNTIME_FIELDS:u32=0x1ffff;
mod checkpoint;
use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::{
    collections::{HashMap, VecDeque},
    env, fs,
    path::PathBuf,
    sync::{mpsc, Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use std::{io::Write, net::TcpStream, time::Duration};
use wgpu::util::DeviceExt;

const H: usize = 64;
const O: usize = 18;
const I: usize = 51;
const P: usize = H * (I + H + 1) + O * (H + 1);
const F: usize = 16;
const WORKGROUP: u32 = 64;
const CELL_CANONICAL_BYTES: usize = 392;
const CELL_PREFIX_BYTES: usize = 48;
const CELL_TAIL_OFFSET: usize = 304;
const READBACK_RING_DEPTH: usize = 6;
const GPU_PROFILE_WARMUP_TICKS: u32 = 16;
const GPU_PROFILE_SAMPLE_TICKS: u32 = 32;
const MAX_CAPACITY: u32 = 1_000_000;
const GENOME_SHARDS: usize = 2;
const NATIVE_VIEWER_LEASE_MS: u128 = 5_000;
const NATIVE_VIEWER_REFRESH: Duration = Duration::from_millis(250);
const PHASES: [&str; 12] = [
    "clear",
    "diffuse",
    "blur_horizontal",
    "blur_vertical",
    "propose",
    "settle",
    "claim_birth",
    "spawn",
    "immigrate",
    "deposit",
    "finalize",
    "project_coarse",
];

struct NativeViewerLease {
    last_check: Option<Instant>,
    active: bool,
}

impl NativeViewerLease {
    fn new() -> Self { Self { last_check: None, active: false } }

    fn active(&mut self, out: &std::path::Path, run: &str) -> bool {
        if self.last_check.is_some_and(|last| last.elapsed() < NATIVE_VIEWER_REFRESH) { return self.active; }
        self.last_check = Some(Instant::now());
        let now_ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
        self.active = fs::read_to_string(out.join("native.viewer"))
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .is_some_and(|lease| {
                lease.get("run").and_then(serde_json::Value::as_str) == Some(run)
                    && lease.get("viewers").and_then(serde_json::Value::as_array)
                        .is_some_and(|viewers| viewers.iter().any(|viewer| {
                            viewer.get("updated_ms").and_then(serde_json::Value::as_u64)
                                .is_some_and(|updated| now_ms.saturating_sub(updated as u128) <= NATIVE_VIEWER_LEASE_MS)
                        }))
            });
        self.active
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Serialize)]
struct Params {
    grid: u32,
    cap: u32,
    tick: u32,
    seed: u32,
    supply: u32,
    basal: u32,
    move_cost: u32,
    crowd: u32,
    max_age: u32,
    mutation_rate: f32,
    mutation_step: f32,
    signal_decay: u32,
    resource_mode: u32,
    donation: u32,
    uptake: u32,
    signal_diff: u32,
    pressure: u32,
    affinity: u32,
    chemotaxis: u32,
    reach: u32,
    source_period: u32,
    source_radius: u32,
    reserve_diff: u32,
    reserve_decay: u32,
    morphogen_scale: u32,
    sensor_frame: u32,
    brain_period: u32,
    memory_percent: u32,
    birth_density: u32,
    controller_mode: u32,
    pulse_period: u32,
    signal_cost: u32,
    cic: u32,
    ambient: u32,
    immigration_period: u32,
    smooth_transport: u32,
    directional_signals: u32,
    niche_strength: u32,
    chemistry_strength: u32,
    age_cost: u32,
    division_cost: u32,
    trait_mutation: f32,
    polar_signals: u32,
    alignment_strength: u32,
    polar_turn: u32,
    polar_decay: u32,
    native_fields: u32,
    resource_decay: u32,
    source_count: u32,
    field_mask: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Cell {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    energy: u32,
    alive: u32,
    founder: u32,
    born: u32,
    generation: u32,
    age: u32,
    demand: u32,
    // Closed bank mode uses this mutually exclusive word for the inherited genome index.
    immigrants: u32,
    h: [f32; H],
    a: [f32; O],
    births: u32,
    deaths: u32,
    polarity_x: f32,
    polarity_y: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Texel {
    v: [i32; F],
}
const _: () = assert!(std::mem::size_of::<Cell>() == 392);
const _: () = assert!(P == 8594);
fn hash32(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn toroidal_index(grid: u32, x: i32, y: i32) -> usize {
    let g = grid as i32;
    (y.rem_euclid(g) as u32 * grid + x.rem_euclid(g) as u32) as usize
}
struct Rng(u32);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b9);
        ((hash32(self.0) >> 8) as f32) / 16777216.0
    }
    fn signed(&mut self, s: f32) -> f32 {
        (2.0 * self.unit() - 1.0) * s
    }
}
#[derive(Clone, Debug)]
struct Opt {
    food_particles: u32,
    predation: u32,
    food_spawn_permille: u32,
    food_energy: u32,
    food_decay: u32,
    food_efficiency_percent: u32,
    predation_ratio_percent: u32,
    predation_efficiency_percent: u32,
    resume: Option<PathBuf>,
    save: Option<PathBuf>,
    evaluation_map: Option<PathBuf>,
    experiment_mode: u32,
    emission_units: u32,
    emission_cost_divisor: u32,
    relative_sensing: u32,
    effort_metabolism: u32,
    initial_weight_percent: u32,
    initial_nutrient: i32,
    founder_memory_percent: u32,
    flow_relax_percent: u32,
    energy_gated_turnover: u32,
    division_threshold: u32,
    coarse_diffusion_divisor: u32,
    nutrient_diffusion_divisor: u32,
    developmental_controller: u32,
    identity_enabled: u32,
    developmental_lifecycle: u32,
    quorum_metabolism: u32,
    corpse_field: u32,
    bilateral_sensing: u32,
    resource_thermostat: u32,
    population_pi: u32,
    quorum_eta_percent: u32,
    cubic_sampling: u32,
    independent_steering: u32,
    neural_tanh: u32,
    turnover_rate: f32,
    turnover_target: u32,
    medium_lifetime: u32,
    long_lifetime: u32,
    medium_flow: u32,
    daughter_noise: i32,
    batch: u32,
    ungrouped_live: bool,
    legacy_submit: bool,
    final_only_files: bool,
    full_cell_layout: bool,
    compact_cell_layout: bool,
    gpu_profile: bool,
    profile_start_tick: u32,
    hash_genomes: bool,
    stream_port: u16,
    record_snapshots: bool,
    predation_lineage_diagnostics: bool,
    analysis_min_ms: u32,
    analysis_on_demand: bool,
    no_report_file: bool,
    live_telemetry: bool,
    video_every:u32,
    video_frames:u32,
    video_fields:u32,
    video_runtime_fields:u32,
    // Native GPU observation backend (checkpoints A/B). Presentation-only; never touches state.
    native_observation: bool,
    native_force: bool,
    native_width: u32,
    native_height: u32,
    native_fps: u32,
    native_color: u32,
    native_neural_gain: f32,
    native_quality: u8,
    native_supersample: bool,
    native_format: String,
    native_run_id: String,
    field_mask: u32,
    interactive_queue_ticks: u32,
    grid: u32,
    initial: u32,
    cap: u32,
    seed: u32,
    ticks: u32,
    every: u32,
    adapters: Vec<usize>,
    out: PathBuf,
    delta: f32,
    perturb: String,
    slot: usize,
    intervention_tick: u32,
    weight_index: usize,
    target_mode: u32,
    verify_weights: bool,
    legacy_live: bool,
    supply: u32,
    basal: u32,
    move_cost: u32,
    crowd: u32,
    max_age: u32,
    mutation_rate: f32,
    mutation_step: f32,
    signal_decay: u32,
    resource_mode: u32,
    donation: u32,
    uptake: u32,
    signal_diff: u32,
    pressure: u32,
    affinity: u32,
    chemotaxis: u32,
    reach: u32,
    source_period: u32,
    source_radius: u32,
    reserve_diff: u32,
    reserve_decay: u32,
    morphogen_scale: u32,
    sensor_frame: u32,
    brain_period: u32,
    memory_percent: u32,
    birth_density: u32,
    controller_mode: u32,
    pulse_period: u32,
    signal_cost: u32,
    cic: u32,
    ambient: u32,
    immigration_period: u32,
    smooth_transport: u32,
    directional_signals: u32,
    niche_strength: u32,
    chemistry_strength: u32,
    age_cost: u32,
    division_cost: u32,
    trait_mutation: f32,
    polar_signals: u32,
    alignment_strength: u32,
    polar_turn: u32,
    polar_decay: u32,
    native_fields: u32,
    mutation_budget: f32,
    hidden_size: usize,
    resource_decay: u32,
    founder_mode: u32,
    genome_groups: u32,
    cohort_percent: Vec<u32>,
    genome_seed: Option<u32>,
    spatial_seed: Option<u32>,
    bank_input: Option<std::path::PathBuf>,
    bank_output: Option<std::path::PathBuf>,
    source_count: u32,
}
impl Default for Opt {
    fn default() -> Self {
        Self {
            food_particles: 0, predation: 0, food_spawn_permille: 2, food_energy: 256, food_decay: 2, food_efficiency_percent: 80, predation_ratio_percent: 150, predation_efficiency_percent: 70,
            resume: None,
            save: None,
            evaluation_map: None,
            experiment_mode: 0,
            emission_units: 32,
            emission_cost_divisor: 8,
            relative_sensing: 0,
            effort_metabolism: 0,
            initial_weight_percent: 100,
            initial_nutrient: -1,
            founder_memory_percent: 0,
            flow_relax_percent: 0,
            energy_gated_turnover: 0,
            division_threshold: 4096,
            coarse_diffusion_divisor: 0,
            nutrient_diffusion_divisor: 16,
            developmental_controller: 0,
            identity_enabled: 1,
            developmental_lifecycle: 0,
            quorum_metabolism: 0,
            corpse_field: 0,
            bilateral_sensing: 0,
            resource_thermostat: 0,
            population_pi: 0,
            quorum_eta_percent: 100,
            cubic_sampling: 0,
            independent_steering: 0,
            neural_tanh: 0,
            turnover_rate: 0.0,
            turnover_target: 56,
            medium_lifetime: 0,
            long_lifetime: 0,
            medium_flow: 0,
            daughter_noise: -1,
            batch: 1,
            ungrouped_live: false,
            legacy_submit: false,
            final_only_files: false,
            full_cell_layout: false,
            compact_cell_layout: false,
            gpu_profile: false,
            profile_start_tick: GPU_PROFILE_WARMUP_TICKS,
            hash_genomes: false,
            stream_port: 0,
            record_snapshots: false,
            predation_lineage_diagnostics: false,
            analysis_min_ms: 0,
            analysis_on_demand: false,
            no_report_file: false,
            live_telemetry: false,
            video_every:0,
            video_frames:0,
            video_fields:0,
            video_runtime_fields:0,
            native_observation: false,
            native_force: false,
            native_width: 1080,
            native_height: 1080,
            native_fps: 120,
            native_color: 2,
            native_neural_gain: 10.0,
            native_quality: 95,
            native_supersample: false,
            native_format: "jpeg".into(),
            native_run_id: String::new(),
            field_mask: ALL_RUNTIME_FIELDS,
            interactive_queue_ticks: 4,
            grid: 64,
            initial: 256,
            cap: 3072,
            seed: 42,
            ticks: 2000,
            every: 20,
            adapters: vec![0, 0, 0],
            out: "out".into(),
            delta: 0.001,
            perturb: "position".into(),
            slot: 0,
            intervention_tick: 0,
            weight_index: 0,
            target_mode: 0,
            verify_weights: false,
            legacy_live: false,
            supply: 75,
            basal: 10,
            move_cost: 6,
            crowd: 2,
            max_age: 0,
            mutation_rate: 0.005,
            mutation_step: 0.12,
            signal_decay: 16,
            resource_mode: 2,
            donation: 1,
            uptake: 64,
            signal_diff: 8,
            pressure: 0,
            affinity: 0,
            chemotaxis: 0,
            reach: 3,
            source_period: 3000,
            source_radius: 7,
            reserve_diff: 32,
            reserve_decay: 128,
            morphogen_scale: 0,
            sensor_frame: 0,
            brain_period: 1,
            memory_percent: 100,
            birth_density: 0,
            controller_mode: 0,
            pulse_period: 0,
            signal_cost: 0,
            cic: 0,
            ambient: 0,
            immigration_period: 0,
            smooth_transport: 0,
            directional_signals: 0,
            niche_strength: 0,
            chemistry_strength: 0,
            age_cost: 0,
            division_cost: 0,
            trait_mutation: 0.06,
            polar_signals: 0,
            alignment_strength: 0,
            polar_turn: 15,
            polar_decay: 32,
            native_fields: 0,
            mutation_budget: -1.0,
            hidden_size: 64,
            resource_decay: 0,
            founder_mode: 0,
            genome_groups: 0,
            cohort_percent: Vec::new(),
            genome_seed: None,
            spatial_seed: None,
            bank_input: None,
            bank_output: None,
            source_count: 3,
        }
    }
}
impl Opt {
    fn live_field_control(&self)->bool {
        if self.video_every!=0 {return self.video_runtime_fields==1;}
        self.stream_port!=0 && self.experiment_mode==1 && !self.record_snapshots && self.save.is_none() && self.resume.is_none()
    }
    fn params(&self, tick: u32) -> Params {
        Params {
            grid: self.grid,
            cap: self.cap,
            tick,
            seed: self.seed,
            supply: self.supply,
            basal: self.basal,
            move_cost: self.move_cost,
            crowd: self.crowd,
            max_age: self.max_age,
            mutation_rate: if self.mutation_budget >= 0.0 {
                self.mutation_budget / self.parameters() as f32
            } else {
                self.mutation_rate
            },
            mutation_step: self.mutation_step,
            signal_decay: self.signal_decay,
            resource_mode: self.resource_mode,
            donation: self.donation,
            uptake: self.uptake,
            signal_diff: self.signal_diff,
            pressure: self.pressure,
            affinity: self.affinity,
            chemotaxis: self.chemotaxis,
            reach: self.reach,
            source_period: self.source_period,
            source_radius: self.source_radius,
            reserve_diff: self.reserve_diff,
            reserve_decay: self.reserve_decay,
            morphogen_scale: self.morphogen_scale,
            sensor_frame: self.sensor_frame,
            brain_period: self.brain_period,
            memory_percent: self.memory_percent,
            birth_density: self.birth_density,
            controller_mode: self.controller_mode,
            pulse_period: self.pulse_period,
            signal_cost: self.signal_cost,
            cic: self.cic,
            ambient: self.ambient,
            immigration_period: self.immigration_period,
            smooth_transport: self.smooth_transport,
            directional_signals: self.directional_signals,
            niche_strength: self.niche_strength,
            chemistry_strength: self.chemistry_strength,
            age_cost: self.age_cost,
            division_cost: self.division_cost,
            trait_mutation: self.trait_mutation,
            polar_signals: self.polar_signals,
            alignment_strength: self.alignment_strength,
            polar_turn: self.polar_turn,
            polar_decay: self.polar_decay,
            native_fields: self.native_fields,
            resource_decay: self.resource_decay,
            source_count: self.source_count,
            field_mask: self.field_mask,
        }
    }
    fn field_slots(&self) -> u64 {
        let g = self.grid as u64;
        g * g
            + if self.native_fields == 1 {
                (g / 2) * (g / 2) + (g / 8) * (g / 8)
            } else {
                0
            }
    }
    fn base_parameters(&self) -> usize {
        self.hidden_size * (I + self.hidden_size + 1) + O * (self.hidden_size + 1)
    }
    fn parameters(&self) -> usize {
        self.base_parameters() + if self.developmental_controller == 1 {
            17 * self.hidden_size + 24 * (self.hidden_size + 1) + 832
        } else { 0 }
    }
    // Canonical h[0..H] is recurrence, h[H..H+16] identity, h[H+16..H+20] emissions, h[H+20..H+24] contour motors.
    fn stored_hidden(&self) -> usize { self.hidden_size + 24 * self.developmental_controller as usize }
    fn live_stride(&self) -> usize { 80 + 16 * self.developmental_controller as usize }
    fn genome_stride(&self) -> usize {
        self.parameters() + 4
    }
    fn banked(&self) -> bool {
        self.genome_groups > 0 && self.controller_mode == 1
    }
    fn genome_slots(&self) -> u32 {
        if self.banked() {
            self.genome_groups
        } else {
            self.cap
        }
    }
    // A single B-only override is possible per experiment. Allocate matching
    // zero scratch on A/C only for this experiment so final comparisons include it.
    fn device_genomes(&self) -> u32 {
        self.genome_slots()
            + u32::from(self.banked() && self.perturb == "weight" && self.target_mode < 2)
    }
    fn cohort_sizes(&self) -> Vec<u32> {
        let k = self.genome_groups;
        if self.cohort_percent.is_empty() {
            return (0..k)
                .map(|i| self.initial / k + u32::from(i < self.initial % k))
                .collect();
        }
        let mut sizes: Vec<_> = self
            .cohort_percent
            .iter()
            .map(|v| self.initial * v / 100)
            .collect();
        let mut indices: Vec<_> = (0..sizes.len()).collect();
        indices.sort_by_key(|&i| std::cmp::Reverse(self.initial * self.cohort_percent[i] % 100));
        let remaining = self.initial - sizes.iter().sum::<u32>();
        for &i in &indices[..remaining as usize] {
            sizes[i] += 1;
        }
        sizes
    }
    fn lineage_founder_capacity(&self) -> Option<u32> {
        let initial = if self.banked() && !self.cohort_percent.is_empty() {
            self.initial.checked_mul(self.genome_groups)?
        } else if self.banked() || self.genome_groups == 0 {
            self.initial
        } else {
            self.genome_groups.min(self.initial)
        };
        let capacity = if self.immigration_period != 0 {
            if self.ticks == 0 {
                return None;
            }
            initial.max(self.cap.checked_add(self.ticks)?.checked_add(2)?)
        } else {
            initial
        };
        Some(capacity.max(1))
    }
    fn initial_lineage_founders(&self) -> std::collections::BTreeSet<u32> {
        let mut founders = std::collections::BTreeSet::new();
        if self.banked() && !self.cohort_percent.is_empty() {
            for (group, count) in self.cohort_sizes().into_iter().enumerate() {
                founders.extend((0..count).map(|rank| rank * self.genome_groups + group as u32));
            }
        } else if self.banked() || self.genome_groups == 0 {
            founders.extend(0..self.initial);
        } else {
            founders.extend(0..self.genome_groups.min(self.initial));
        }
        founders
    }
    fn compact_cells(&self) -> bool {
        !self.full_cell_layout
            && (self.hidden_size == 8 || (self.hidden_size == 16 && (self.compact_cell_layout || self.developmental_controller == 1)))
    }
    fn cell_stride(&self) -> usize {
        if self.compact_cells() {
            CELL_TAIL_OFFSET + CELL_CANONICAL_BYTES - CELL_TAIL_OFFSET - (64 - self.stored_hidden()) * 4
        } else {
            CELL_CANONICAL_BYTES
        }
    }
    // Word offsets into the configured GPU cell ABI, not the observation wire format.
    fn native_projection_offsets(&self) -> (u32, u32) {
        let identity = if self.developmental_controller != 0 { (12 + self.hidden_size) as u32 } else { 0 };
        let outputs = (self.cell_stride() / 4 - O - 4) as u32;
        (identity, outputs)
    }
    fn resolved_weight(&self) -> usize {
        if self.weight_index >= P - O {
            self.base_parameters() - O + self.weight_index - (P - O)
        } else {
            self.weight_index
        }
    }
    #[cfg(test)]
    fn shader(&self) -> String {
        self.shader_with_shards(u32::MAX)
    }
    fn shader_with_shards(&self, shard_floats: u32) -> String {
        let shader = include_str!("sim.wgsl")
            .replace("// ECOLOGY_FUNCTIONS", include_str!("ecology.wgsl"))
            .replace("const RUNTIME_FIELDS: u32 = 0u;", &format!("const RUNTIME_FIELDS: u32 = {}u;",self.live_field_control() as u32))
            .replace("const EMISSION_UNITS: u32 = 32u;", &format!("const EMISSION_UNITS: u32 = {}u;", self.emission_units))
            .replace("const EMISSION_COST_DIVISOR: u32 = 8u;", &format!("const EMISSION_COST_DIVISOR: u32 = {}u;", self.emission_cost_divisor))
            .replace("const RELATIVE_SENSING: u32 = 0u;", &format!("const RELATIVE_SENSING: u32 = {}u;", self.relative_sensing))
            .replace("const EFFORT_METABOLISM: u32 = 0u;", &format!("const EFFORT_METABOLISM: u32 = {}u;", self.effort_metabolism))
            .replace("const INITIAL_WEIGHT_PERCENT: u32 = 100u;", &format!("const INITIAL_WEIGHT_PERCENT: u32 = {}u;", self.initial_weight_percent))
            .replace("const FLOW_RELAX_PERCENT: u32 = 0u;", &format!("const FLOW_RELAX_PERCENT: u32 = {}u;", self.flow_relax_percent))
            .replace("const ENERGY_GATED_TURNOVER: u32 = 0u;", &format!("const ENERGY_GATED_TURNOVER: u32 = {}u;", self.energy_gated_turnover))
            .replace("const DIVISION_THRESHOLD: u32 = 4096u;", &format!("const DIVISION_THRESHOLD: u32 = {}u;", self.division_threshold))
            .replace("const COARSE_DIFFUSION_DIVISOR: u32 = 0u;", &format!("const COARSE_DIFFUSION_DIVISOR: u32 = {}u;", self.coarse_diffusion_divisor))
            .replace("const NUTRIENT_DIFFUSION_DIVISOR: u32 = 16u;", &format!("const NUTRIENT_DIFFUSION_DIVISOR: u32 = {}u;", self.nutrient_diffusion_divisor))
            .replace("const QUORUM_METABOLISM: u32 = 0u;", &format!("const QUORUM_METABOLISM: u32 = {}u;", self.quorum_metabolism))
            .replace("const CORPSE_FIELD: u32 = 0u;", &format!("const CORPSE_FIELD: u32 = {}u;", self.corpse_field))
            .replace("const BILATERAL_SENSING: u32 = 0u;", &format!("const BILATERAL_SENSING: u32 = {}u;", self.bilateral_sensing))
            .replace("const RESOURCE_THERMOSTAT: u32 = 0u;", &format!("const RESOURCE_THERMOSTAT: u32 = {}u;", self.resource_thermostat))
            .replace("const POPULATION_PI: u32 = 0u;", &format!("const POPULATION_PI: u32 = {}u;", self.population_pi))
            .replace("const QUORUM_ETA_PERCENT: u32 = 100u;", &format!("const QUORUM_ETA_PERCENT: u32 = {}u;", self.quorum_eta_percent))
            .replace("const DEV_LIFECYCLE: u32 = 0u;", &format!("const DEV_LIFECYCLE: u32 = {}u;", self.developmental_lifecycle))
            .replace("const DEV_CONTROLLER: u32 = 0u;", &format!("const DEV_CONTROLLER: u32 = {}u;", self.developmental_controller))
            .replace("const IDENTITY_ENABLED: u32 = 1u;", &format!("const IDENTITY_ENABLED: u32 = {}u;", self.identity_enabled))
            .replace("const CUBIC_SAMPLING: u32 = 0u;", &format!("const CUBIC_SAMPLING: u32 = {}u;", self.cubic_sampling))
            .replace("const INDEPENDENT_STEERING: u32 = 0u;", &format!("const INDEPENDENT_STEERING: u32 = {}u;", self.independent_steering))
            .replace("const NEURAL_TANH: u32 = 0u;", &format!("const NEURAL_TANH: u32 = {}u;", self.neural_tanh))
            .replace("const TURNOVER_RATE: f32 = 0.0;", &format!("const TURNOVER_RATE: f32 = {:.9};", self.turnover_rate))
            .replace("const TURNOVER_TARGET: u32 = 56u;", &format!("const TURNOVER_TARGET: u32 = {}u;", self.turnover_target))
            .replace("const MEDIUM_LIFETIME: u32 = 0u;", &format!("const MEDIUM_LIFETIME: u32 = {}u;", self.medium_lifetime))
            .replace("const LONG_LIFETIME: u32 = 0u;", &format!("const LONG_LIFETIME: u32 = {}u;", self.long_lifetime))
            .replace(
                "const BANK_SIZE: u32 = 0u;",
                &format!(
                    "const BANK_SIZE: u32 = {}u;",
                    if self.banked() { self.genome_groups } else { 0 }
                ),
            )
            .replace(
                "const MEDIUM_FLOW: u32 = 0u;",
                &format!("const MEDIUM_FLOW: u32 = {}u;", self.medium_flow),
            )
            .replace(
                "const DAUGHTER_NOISE: i32 = -1;",
                &format!("const DAUGHTER_NOISE: i32 = {};", self.daughter_noise),
            )
            .replace(
                "const H: u32 = 64u;",
                &format!("const H: u32 = {}u;", self.hidden_size),
            )
            .replace(
                "const P: u32 = 8594u;",
                &format!("const P: u32 = {}u;", self.parameters()),
            );
        let shader = if shard_floats == u32::MAX {
            shader.replace(
                "// GENOME_ACCESSORS",
                "fn weight_at(index:u32)->f32 { return weights0[index]; }\nfn weight_store(index:u32,value:f32) { weights0[index]=value; }",
            )
        } else {
            shader
                .replace("const WEIGHT_SHARD_FLOATS: u32 = 0u;", &format!("const WEIGHT_SHARD_FLOATS: u32 = {shard_floats}u;"))
                .replace(
                    "// GENOME_ACCESSORS",
                    "fn weight_at(index:u32)->f32 { if index<WEIGHT_SHARD_FLOATS {return weights0[index];} return weights1[index-WEIGHT_SHARD_FLOATS]; }\nfn weight_store(index:u32,value:f32) { if index<WEIGHT_SHARD_FLOATS {weights0[index]=value;} else {weights1[index-WEIGHT_SHARD_FLOATS]=value;} }",
                )
        };
        if self.compact_cells() {
            shader.replace("array<f32,64>", &format!("array<f32,{}>", self.stored_hidden()))
        } else {
            shader
        }
    }
    fn live_shader(&self) -> String {
        include_str!("live.wgsl")
            .replace("const LIVE_WORDS: u32 = 20u;", &format!("const LIVE_WORDS: u32 = {}u;", self.live_stride()/4))
            .replace("const ID_OFFSET: u32 = 12u;", &format!("const ID_OFFSET: u32 = {}u;", 12+self.hidden_size))
            .replace(
                "const CELL_STRIDE_WORDS: u32 = 98u;",
                &format!(
                    "const CELL_STRIDE_WORDS: u32 = {}u;",
                    self.cell_stride() / 4
                ),
            )
            .replace(
                "const CELL_ACTION_OFFSET: u32 = 93u;",
                &format!(
                    "const CELL_ACTION_OFFSET: u32 = {}u;",
                    self.cell_stride() / 4 - 5
                ),
            )
    }
}

fn pack_gpu_cells(cells: &[Cell], o: &Opt) -> Vec<u8> {
    if !o.compact_cells() {
        return bytemuck::cast_slice(cells).to_vec();
    }
    let hidden_bytes = o.stored_hidden() * 4;
    let mut packed = Vec::with_capacity(cells.len() * o.cell_stride());
    for cell in cells {
        let raw = bytemuck::bytes_of(cell);
        packed.extend_from_slice(&raw[..CELL_PREFIX_BYTES]);
        packed.extend_from_slice(&raw[CELL_PREFIX_BYTES..CELL_PREFIX_BYTES + hidden_bytes]);
        packed.extend_from_slice(&raw[CELL_TAIL_OFFSET..CELL_CANONICAL_BYTES]);
    }
    packed
}

fn unpack_gpu_cells(packed: &[u8], o: &Opt) -> Vec<u8> {
    if !o.compact_cells() {
        return packed.to_vec();
    }
    assert_eq!(packed.len() % o.cell_stride(), 0);
    let hidden_bytes = o.stored_hidden() * 4;
    let mut canonical = Vec::with_capacity(packed.len() / o.cell_stride() * CELL_CANONICAL_BYTES);
    for record in packed.chunks_exact(o.cell_stride()) {
        let mut cell = Cell::zeroed();
        let raw = bytemuck::bytes_of_mut(&mut cell);
        raw[..CELL_PREFIX_BYTES].copy_from_slice(&record[..CELL_PREFIX_BYTES]);
        raw[CELL_PREFIX_BYTES..CELL_PREFIX_BYTES + hidden_bytes]
            .copy_from_slice(&record[CELL_PREFIX_BYTES..CELL_PREFIX_BYTES + hidden_bytes]);
        raw[CELL_TAIL_OFFSET..CELL_CANONICAL_BYTES]
            .copy_from_slice(&record[CELL_PREFIX_BYTES + hidden_bytes..]);
        canonical.extend_from_slice(raw);
    }
    canonical
}
fn parse() -> Result<Opt, String> {
    let mut o = Opt::default();
    let mut args = env::args().skip(1);
    while let Some(k) = args.next() {
        if k == "--ungrouped-live" {
            o.ungrouped_live = true;
            continue;
        }
        if k == "--legacy-submit" {
            o.legacy_submit = true;
            continue;
        }
        if k == "--final-only-files" {
            o.final_only_files = true;
            continue;
        }
        if k == "--full-cell-layout" {
            o.full_cell_layout = true;
            continue;
        }
        if k == "--compact-cell-layout" {
            o.compact_cell_layout = true;
            continue;
        }
        if k == "--gpu-profile" {
            o.gpu_profile = true;
            continue;
        }
        if k == "--hash-genomes" {
            o.hash_genomes = true;
            continue;
        }
        if k == "--verify-weights" {
            o.verify_weights = true;
            continue;
        }
        if k == "--analysis-on-demand" {
            o.analysis_on_demand = true;
            continue;
        }
        if k == "--live-telemetry" {
            o.live_telemetry = true;
            continue;
        }
        if k == "--no-report-file" {
            o.no_report_file = true;
            continue;
        }
        if k == "--record-snapshots" {
            o.record_snapshots = true;
            continue;
        }
        if k == "--predation-lineage-diagnostics" {
            o.predation_lineage_diagnostics = true;
            continue;
        }
        if k == "--legacy-live-readback" {
            o.legacy_live = true;
            continue;
        }
        if k == "--native-observation" {
            o.native_observation = true;
            continue;
        }
        if k == "--native-force" {
            o.native_force = true;
            continue;
        }
        if k == "--native-supersample" {
            o.native_supersample = true;
            continue;
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {k}"))?;
        macro_rules! num {
            ($field:ident) => {
                o.$field = v.parse().map_err(|_| format!("invalid {k}: {v}"))?
            };
        }
        match k.as_str() {
            "--stream-port" => num!(stream_port),
            "--video-every" => num!(video_every),
            "--video-frames" => num!(video_frames),
            "--video-fields" => num!(video_fields),
            "--video-runtime-fields" => num!(video_runtime_fields),
            "--native-width" => num!(native_width),
            "--native-height" => num!(native_height),
            "--native-fps" => num!(native_fps),
            "--native-color" => num!(native_color),
            "--native-neural-gain" => num!(native_neural_gain),
            "--native-quality" => num!(native_quality),
            "--native-format" => o.native_format = v.clone(),
            "--native-run-id" => o.native_run_id = v.clone(),
            "--analysis-min-ms" => num!(analysis_min_ms),
            "--interactive-queue-ticks" => num!(interactive_queue_ticks),
            "--profile-start-tick" => num!(profile_start_tick),
            "--grid" => num!(grid),
            "--initial" => num!(initial),
            "--capacity" => num!(cap),
            "--seed" => num!(seed),
            "--ticks" => num!(ticks),
            "--every" => num!(every),
            "--delta" => num!(delta),
            "--slot" => num!(slot),
            "--intervention-tick" => num!(intervention_tick),
            "--weight-index" => num!(weight_index),
            "--target-mode" => num!(target_mode),
            "--adapters" => {
                o.adapters = v
                    .split(',')
                    .map(|s| s.parse().map_err(|_| format!("bad adapter: {s}")))
                    .collect::<Result<_, _>>()?
            }
            "--supply" => num!(supply),
            "--basal" => num!(basal),
            "--move-cost" => num!(move_cost),
            "--crowd" => num!(crowd),
            "--max-age" => num!(max_age),
            "--mutation-rate" => num!(mutation_rate),
            "--mutation-step" => num!(mutation_step),
            "--signal-decay" => num!(signal_decay),
            "--resource-mode" => num!(resource_mode),
            "--donation" => num!(donation),
            "--uptake" => num!(uptake),
            "--signal-diff" => num!(signal_diff),
            "--pressure" => num!(pressure),
            "--affinity" => num!(affinity),
            "--chemotaxis" => num!(chemotaxis),
            "--reach" => num!(reach),
            "--source-period" => num!(source_period),
            "--source-radius" => num!(source_radius),
            "--reserve-diff" => num!(reserve_diff),
            "--reserve-decay" => num!(reserve_decay),
            "--morphogen-scale" => num!(morphogen_scale),
            "--sensor-frame" => num!(sensor_frame),
            "--brain-period" => num!(brain_period),
            "--memory-percent" => num!(memory_percent),
            "--birth-density" => num!(birth_density),
            "--controller-mode" => num!(controller_mode),
            "--pulse-period" => num!(pulse_period),
            "--signal-cost" => num!(signal_cost),
            "--cic" => num!(cic),
            "--ambient" => num!(ambient),
            "--immigration-period" => num!(immigration_period),
            "--smooth-transport" => num!(smooth_transport),
            "--directional-signals" => num!(directional_signals),
            "--niche-strength" => num!(niche_strength),
            "--chemistry-strength" => num!(chemistry_strength),
            "--age-cost" => num!(age_cost),
            "--division-cost" => num!(division_cost),
            "--trait-mutation" => num!(trait_mutation),
            "--hidden-size" => num!(hidden_size),
            "--polar-signals" => num!(polar_signals),
            "--alignment-strength" => num!(alignment_strength),
            "--polar-turn" => num!(polar_turn),
            "--polar-decay" => num!(polar_decay),
            "--native-fields" => num!(native_fields),
            "--mutation-budget" => num!(mutation_budget),
            "--resource-decay" => num!(resource_decay),
            "--founder-mode" => num!(founder_mode),
            "--genome-seed" => o.genome_seed = Some(v.parse().map_err(|_| "invalid genome seed")?),
            "--spatial-seed" => {
                o.spatial_seed = Some(v.parse().map_err(|_| "invalid spatial seed")?)
            }
            "--bank-input" => o.bank_input = Some(v.into()),
            "--bank-output" => o.bank_output = Some(v.into()),
            "--cohort-percent" => {
                o.cohort_percent = v
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| "invalid proportions")?
            }
            "--genome-groups" => num!(genome_groups),
            "--source-count" => num!(source_count),
            "--experiment-mode" => num!(experiment_mode),
            "--emission-units" => num!(emission_units),
            "--emission-cost-divisor" => num!(emission_cost_divisor),
            "--relative-sensing" => num!(relative_sensing),
            "--effort-metabolism" => num!(effort_metabolism),
            "--initial-weight-percent" => num!(initial_weight_percent),
            "--initial-nutrient" => num!(initial_nutrient),
            "--founder-memory-percent" => num!(founder_memory_percent),
            "--flow-relax-percent" => num!(flow_relax_percent),
            "--energy-gated-turnover" => num!(energy_gated_turnover),
            "--food-particles" => num!(food_particles),
            "--predation" => num!(predation),
            "--food-spawn-permille" => num!(food_spawn_permille),
            "--food-energy" => num!(food_energy),
            "--food-decay" => num!(food_decay),
            "--food-efficiency-percent" => num!(food_efficiency_percent),
            "--predation-ratio-percent" => num!(predation_ratio_percent),
            "--predation-efficiency-percent" => num!(predation_efficiency_percent),

            "--division-threshold" => num!(division_threshold),
            "--coarse-diffusion-divisor" => num!(coarse_diffusion_divisor),
            "--nutrient-diffusion-divisor" => num!(nutrient_diffusion_divisor),
            "--developmental-controller" => num!(developmental_controller),
            "--identity-enabled" => num!(identity_enabled),
            "--developmental-lifecycle" => num!(developmental_lifecycle),
            "--quorum-metabolism" => num!(quorum_metabolism),
            "--corpse-field" => num!(corpse_field),
            "--bilateral-sensing" => num!(bilateral_sensing),
            "--resource-thermostat" => num!(resource_thermostat),
            "--population-pi" => num!(population_pi),
            "--quorum-eta-percent" => num!(quorum_eta_percent),

            "--cubic-sampling" => num!(cubic_sampling),
            "--independent-steering" => num!(independent_steering),
            "--neural-tanh" => num!(neural_tanh),
            "--turnover-rate" => num!(turnover_rate),
            "--turnover-target" => num!(turnover_target),
            "--medium-lifetime" => num!(medium_lifetime),
            "--long-lifetime" => num!(long_lifetime),

            "--resume" => o.resume = Some(v.into()),
            "--checkpoint" => o.save = Some(v.into()),
            "--evaluation-map" => o.evaluation_map = Some(v.into()),
            "--medium-flow" => num!(medium_flow),
            "--daughter-noise" => num!(daughter_noise),
            "--batch" => num!(batch),
            "--out" => o.out = v.into(),
            "--perturb" => o.perturb = v,
            _ => return Err(format!("unknown option: {k}")),
        }
    }
    if o.video_every!=0 || o.video_frames!=0 || o.video_fields!=0 || o.video_runtime_fields!=0 {
        if !(1..=256).contains(&o.video_every) || !(1..=36000).contains(&o.video_frames) || o.video_fields>131071 || o.video_runtime_fields>1 || o.stream_port==0 || o.record_snapshots || o.save.is_some() || !o.no_report_file || o.live_telemetry || o.gpu_profile || o.ticks!=0 || (o.video_runtime_fields==1 && o.experiment_mode!=1) {return Err("invalid video mode: stream, finite frame count, no ordinary recording or profiling, ticks=0".into());}
    }
    if o.native_observation {
        if !(1..=4096).contains(&o.native_width) || !(1..=4096).contains(&o.native_height)
            || !(1..=120).contains(&o.native_fps) || o.native_color>8
            || !(1.0..=20.0).contains(&o.native_neural_gain)
            || !(1..=100).contains(&o.native_quality) || o.video_every!=0
        {return Err("invalid native observation configuration".into());}
    }
    if !(1..=256).contains(&o.emission_units) || !(1..=256).contains(&o.emission_cost_divisor) || o.relative_sensing>1 || o.effort_metabolism>1 {return Err("invalid sensing/emission/effort settings".into());}
    if !(100..=400).contains(&o.initial_weight_percent) || !(-1..=4096).contains(&o.initial_nutrient)
        || o.founder_memory_percent>25 || o.flow_relax_percent>20 || o.energy_gated_turnover>1
        || !(1..=4096).contains(&o.division_threshold) || !(4..=128).contains(&o.nutrient_diffusion_divisor)
        || (o.coarse_diffusion_divisor!=0 && !(4..=128).contains(&o.coarse_diffusion_divisor)) {return Err("invalid ecology initialization/transport parameters".into());}
    if o.flow_relax_percent>0 && o.medium_flow!=2 {return Err("flow relaxation requires medium density + momentum".into());}
    if o.food_particles>1 || o.predation>1 || o.food_spawn_permille>1000 || !(1..=4096).contains(&o.food_energy) || !(1..=4096).contains(&o.food_decay) || o.food_efficiency_percent>100 || !(101..=1000).contains(&o.predation_ratio_percent) || o.predation_efficiency_percent>100 {return Err("invalid feeding configuration".into());}
    if o.predation_lineage_diagnostics {
        if o.predation == 0 || o.resume.is_some() || o.video_every != 0 {
            return Err("predation lineage diagnostics require predation enabled on a fresh non-video run".into());
        }
        let Some(founder_capacity) = o.lineage_founder_capacity() else {
            return Err("predation lineage diagnostics require finite ticks when immigration is enabled".into());
        };
        if founder_capacity > 1_000_000 {
            return Err("predation lineage diagnostics support at most 1,000,000 founder IDs per run".into());
        }
    }
    if feeding::enabled(&o) && include_str!("sim.wgsl").contains("// FLUTTER_KERNEL_CANDIDATE") {return Err("feeding is not yet qualified with experimental kernels".into());}
    if feeding::enabled(&o) && o.quorum_metabolism==1 && o.quorum_eta_percent>100 {return Err("feeding requires conservative quorum conversion (100%)".into());}
    if o.energy_gated_turnover==1 && o.developmental_lifecycle!=1 {return Err("energy-gated turnover requires developmental lifecycle".into());}
    if [o.quorum_metabolism,o.corpse_field,o.bilateral_sensing,o.resource_thermostat,o.population_pi].into_iter().any(|v| v>1) || !(100..=140).contains(&o.quorum_eta_percent) {return Err("invalid coupled ecology parameters".into());}
    if o.corpse_field==1 && o.donation!=0 {return Err("Corpse field occupies the reserve plane: disable energy exchange".into());}
    if o.bilateral_sensing==1 && (o.sensor_frame!=3 || o.polar_signals!=1 || o.directional_signals!=0) {return Err("Bilateral sensing requires polar gradient motor and isotropic emission".into());}
    if (o.resource_thermostat==1 || o.population_pi==1) && (o.native_fields!=1 || o.turnover_rate<=0.0) {return Err("Adaptive population feedback requires native fields and regulated turnover".into());}
    if o.medium_flow > 2
        || (o.medium_flow != 0 && (o.native_fields != 1 || o.sensor_frame != 3 || o.cic != 1))
    {
        return Err("medium flow requires native fields, gradient motor and CIC".into());
    }
    if o.experiment_mode>1 || (o.experiment_mode==1 && o.perturb!="none") { return Err("Observe mode requires no intervention; choose matched worlds to perturb".into()); }
    if o.experiment_mode==1 {o.adapters.truncate(1);}
    if o.identity_enabled>1 || o.developmental_lifecycle>1 || o.developmental_controller > 1 || (o.developmental_controller == 1 && o.hidden_size > 32) { return Err("developmental controller requires H8, H16 or H32".into()); }
    if o.cubic_sampling>1 || o.independent_steering>1 || o.neural_tanh>1 || !(0.0..=0.25).contains(&o.turnover_rate) || !(1..=95).contains(&o.turnover_target) || o.medium_lifetime>4096 || o.long_lifetime>4096 { return Err("invalid unified ecology parameters".into()); }
    if o.independent_steering==1 && (o.sensor_frame!=3 || o.polar_signals!=1 || o.affinity!=0 || o.chemotaxis!=0 || o.alignment_strength!=0 || o.directional_signals!=0) { return Err("independent steering requires polar gradients without legacy motor/port coupling".into()); }
    if o.turnover_rate>0.0 && o.immigration_period>0 { return Err("regulated turnover requires immigration off".into()); }
    if !(-1..=100).contains(&o.daughter_noise) {
        return Err("daughter noise must be -1..100".into());
    }
    if o.evaluation_map.as_ref().is_some_and(|p| p.exists()) {return Err("evaluation map already exists".into());}
    if o.save.as_ref().is_some_and(|p| p.exists()) {
        return Err("checkpoint already exists".into());
    }
    if !(1..=32).contains(&o.batch) {
        return Err("batch must be 1..32".into());
    }
    if o.full_cell_layout && o.compact_cell_layout {
        return Err("choose only one cell layout override".into());
    }
    if !(8..=1024).contains(&o.grid)
        || o.initial == 0
        || o.initial > o.cap
        || o.cap > MAX_CAPACITY
        || o.every == 0
        || o.ticks > 2147483647
        || o.slot >= o.initial as usize
        || !o.delta.is_finite()
        || o.delta == 0.0
        || !["position", "weight", "none"].contains(&o.perturb.as_str())
        || ![1, 3].contains(&o.adapters.len())
        || o.delta.abs() > 0.1
    {
        return Err(format!("invalid config: grid 8..1024, 0<initial<=capacity<={MAX_CAPACITY}, ticks 0=continuous, every >0, slot<initial, finite nonzero |delta|<=0.1, perturb position/weight/none, adapters list length 1 or 3"));
    }
    if o.supply > 400
        || !(1..=128).contains(&o.basal)
        || o.move_cost > 128
        || o.crowd > 64
        || o.max_age > 1_000_000
        || !o.mutation_rate.is_finite()
        || !(0.0..=0.25).contains(&o.mutation_rate)
        || !o.mutation_step.is_finite()
        || !(0.0..=1.0).contains(&o.mutation_step)
        || !(2..=256).contains(&o.signal_decay)
        || o.resource_mode > 2
        || o.donation > 1
        || !(1..=128).contains(&o.uptake)
        || !(4..=128).contains(&o.signal_diff)
        || o.pressure > 200
        || o.affinity > 200
        || o.chemotaxis > 200
        || !(1..=8).contains(&o.reach)
        || !(1..=1000000).contains(&o.source_period)
        || !(1..=128).contains(&o.source_radius)
        || !(4..=128).contains(&o.reserve_diff)
        || !(2..=1024).contains(&o.reserve_decay)
    {
        return Err("invalid ecological parameters; see manager presets or README".into());
    }
    if !(0..=3).contains(&o.morphogen_scale)
        || !(0..=3).contains(&o.sensor_frame)
        || !(1..=8).contains(&o.brain_period)
        || !(1..=100).contains(&o.memory_percent)
        || !(0..=32).contains(&o.birth_density)
        || !(0..=2).contains(&o.controller_mode)
        || !(0..=1000000).contains(&o.pulse_period)
        || !(0..=1).contains(&o.signal_cost)
    {
        return Err("invalid multiscale configuration".into());
    }
    if o.cic > 1
        || o.ambient > 32
        || o.immigration_period > 1_000_000
        || o.smooth_transport > 1
        || o.directional_signals > 1
    {
        return Err("invalid continuous-field settings".into());
    }
    if ![8, 16, 32, 64].contains(&o.hidden_size)
        || o.niche_strength > 200
        || o.chemistry_strength > 100
        || o.age_cost > 400
        || o.division_cost > 1024
        || !o.trait_mutation.is_finite()
        || !(0.0..=1.0).contains(&o.trait_mutation)
    {
        return Err("invalid neural ecology parameters".into());
    }
    if o.source_count > 48
        || o.resource_decay > 4096
        || o.resource_decay == 1
        || o.founder_mode > 1
        || o.genome_groups > 64
        || o.genome_groups > o.initial
        || (o.genome_groups != 0 && o.founder_mode != 0)
        || (o.sensor_frame == 3 && o.polar_signals == 0)
    {
        return Err(
            "invalid resource decay, founder/genome groups or polarity motor (requires vector field)".into(),
        );
    }
    if o.native_fields > 1 || (o.native_fields == 1 && o.grid % 8 != 0) {
        return Err("native fields require grid divisible by 8".into());
    }
    if o.polar_signals > 1
        || o.alignment_strength > 200
        || !(1..=100).contains(&o.polar_turn)
        || !(2..=1024).contains(&o.polar_decay)
        || !o.mutation_budget.is_finite()
        || !(o.mutation_budget == -1.0 || (0.0..=64.0).contains(&o.mutation_budget))
    {
        return Err("invalid polar ecology or mutation budget".into());
    }
    if o.banked() && o.immigration_period != 0 {
        return Err("frozen bank requires immigration off".into());
    }
    if !o.cohort_percent.is_empty()
        && (!o.banked()
            || o.cohort_percent.len() != o.genome_groups as usize
            || o.cohort_percent.iter().any(|&v| !(1..=100).contains(&v))
            || o.cohort_percent.iter().sum::<u32>() != 100
            || o.cohort_sizes().contains(&0))
    {
        return Err(
            "need positive frozen cohort percentages totaling 100 with at least one founder each"
                .into(),
        );
    }
    if (o.bank_input.is_some() || o.bank_output.is_some()) && !o.banked()
        || o.bank_input.is_some() && o.resume.is_some()
    {
        return Err("bank I/O requires grouped frozen genomes; cannot import over restore".into());
    }
    if o.target_mode >= 2
        && (!o.banked()
            || o.perturb != "weight"
            || (o.target_mode == 2 && o.slot >= o.genome_groups as usize))
    {
        return Err("use a position for individual changes or explicitly select frozen cohort/world weights".into());
    }
    if (o.ticks != 0 && o.intervention_tick > o.ticks)
        || o.weight_index >= P
        || o.resolved_weight() >= o.parameters()
        || o.target_mode > 3
    {
        return Err("invalid intervention schedule/index/target".into());
    }
    Ok(o)
}
fn density_footprint(o: &Opt, x: f32, y: f32) -> [(usize, i32); 4] {
    let gx = x.floor() as u32;
    let gy = y.floor() as u32;
    let idx = |dx: u32, dy: u32| toroidal_index(o.grid, (gx + dx) as i32, (gy + dy) as i32);
    if o.cic == 0 {
        return [
            (idx(0, 0), 1),
            (idx(0, 0), 0),
            (idx(0, 0), 0),
            (idx(0, 0), 0),
        ];
    }
    let qx = x - x.floor();
    let qy = y - y.floor();
    let a = ((1.0 - qx) * (1.0 - qy) * 256.0).clamp(0.0, 256.0) as i32;
    let b = (qx * (1.0 - qy) * 256.0).clamp(0.0, (256 - a) as f32) as i32;
    let c = ((1.0 - qx) * qy * 256.0).clamp(0.0, (256 - a - b) as f32) as i32;
    [
        (idx(0, 0), a),
        (idx(1, 0), b),
        (idx(0, 1), c),
        (idx(1, 1), 256 - a - b - c),
    ]
}
fn developmental_weight(h: usize, k: usize, r: u32, weight_percent: u32) -> f32 {
    let b = h * (I + h + 1) + O * (h + 1);
    let extra = b + 17*h;
    if k >= b && k < b+h { return -1.2 + 2.4 * (r >> 8) as f32 / 16777216.0; }
    let mut scale = if k < h*(I+h) { 0.28 }
        else if k < h*(I+h+1) { 0.14 }
        else if k < b-O { 0.28 }
        else if k < b { 0.14 }
        else if k < extra { 0.28 }
        else if k < extra + 24*(h+1) { if (k-extra)%(h+1)==h {0.14} else {0.28} }
        else { 0.35 };
    // The peer multiplies its configured core std by four; keep identity maps and leak separate.
    if k < b || (k >= extra && k < extra + 24*(h+1)) {
        scale *= weight_percent as f32 / 100.0;
    }
    (((r & 65535) + (r >> 16)) as f32 / 65535.0 - 1.0) * 2.4494897 * scale
}
fn initial_state(o: &Opt) -> (Vec<Cell>, Vec<f32>, Vec<Texel>) {
    let mut rng = Rng(o.seed);
    let mut c = vec![Cell::zeroed(); o.cap as usize];
    let mut w = vec![0.0; o.genome_slots() as usize * o.genome_stride()];
    let mut field = vec![Texel::zeroed(); o.field_slots() as usize];
    for (i, f) in field
        .iter_mut()
        .take((o.grid * o.grid) as usize)
        .enumerate()
    {
        let x = i as u32 % o.grid;
        let y = i as u32 / o.grid;
        let tile = (o.grid / 8).max(1);
        let key = hash32(x / tile + 131 * (y / tile) + o.seed);
        f.v[0] = if o.initial_nutrient >= 0 {
            o.initial_nutrient
        } else if o.resource_mode == 2 {
            32
        } else if o.resource_mode == 1 && key % 9 < 6 {
            32
        } else {
            256 + 128 * (key % 12) as i32
        };
    }
    // The first medium texel has unused lanes 0,4,5,15. They are committed
    // controller state, not field concentrations, only in adaptive runs.
    if o.resource_thermostat==1 || o.population_pi==1 {
        let goal = (o.cap as f32 * o.turnover_target as f32 / 100.0).max(1.0);
        let ratio = (65536.0*o.initial as f32/goal).round() as i32;
        let state = &mut field[(o.grid*o.grid) as usize].v;
        state[0] = ratio;
        state[15] = (65536.0*(1.0/(ratio as f32/65536.0).max(1.0/goal)).powf(1.8).clamp(0.02,10.0)).round() as i32;
    }
    let groups = o.genome_groups.min(o.initial) as usize;
    // A founder label is inherited on slot reuse. Its residue is the immutable bank index.
    let mut labels = Vec::new();
    if !o.cohort_percent.is_empty() {
        for (i, count) in o.cohort_sizes().into_iter().enumerate() {
            labels.extend((0..count).map(|rank| rank * o.genome_groups + i as u32));
        }
        labels.sort_by_key(|&v| hash32(v ^ o.spatial_seed.unwrap_or(o.seed)));
    }
    for j in 0..o.initial as usize {
        // Anchor positions and per-founder random streams to the old full architecture.
        rng.0 = o.spatial_seed.unwrap_or(o.seed).wrapping_add(
            (j as u32)
                .wrapping_mul((2 + H * (I + H + O)) as u32)
                .wrapping_mul(0x9e3779b9),
        );
        let x = rng.unit() * o.grid as f32;
        let y = rng.unit() * o.grid as f32;
        c[j] = Cell {
            x,
            y,
            energy: if o.developmental_controller==1 {
                let u=(hash32(o.spatial_seed.unwrap_or(o.seed)^hash32(j as u32)^0x91e5) >> 8) as f32 / 16777216.0;
                (1638.4*(0.8+0.4*u)) as u32
            } else {2048},
            alive: 1,
            founder: j as u32,
            ..Cell::zeroed()
        };
        if o.polar_signals == 1 {
            let angle = (hash32(o.seed ^ hash32(j as u32) ^ 0xa17c) >> 8) as f32
                * (std::f32::consts::TAU / 16777216.0);
            let (py, px) = angle.sin_cos();
            c[j].polarity_x = px;
            c[j].polarity_y = py;
        }
        // Independent, slot-keyed epigenetic noise: never perturb placement or genome RNG.
        if o.founder_memory_percent>0 {
            for k in 0..o.hidden_size {
                let a=hash32(o.spatial_seed.unwrap_or(o.seed)^hash32(j as u32)^hash32(0x71b00000u32+k as u32));
                let z=(((a&65535)+(a>>16)) as f32/65535.0-1.0)*2.4494897;
                c[j].h[k]=(z*o.founder_memory_percent as f32*0.01).clamp(-1.0,1.0);
            }
        }
        for (idx, units) in density_footprint(o, x, y) {
            field[idx].v[1] += units;
        }
        let genome_seed = o.genome_seed.unwrap_or(o.seed);
        rng.0 = rng
            .0
            .wrapping_sub(o.spatial_seed.unwrap_or(o.seed))
            .wrapping_add(genome_seed);
        // Evolving cohorts initialize representative genomes, then copy
        // them into private slots. RNG is re-anchored for each founding cell.
        // This preserves positions, headings, and the ordinary representative bits.
        if o.banked() {
            if !labels.is_empty() {
                c[j].founder = labels[j];
            }
            // Immigration is forbidden here. Reuse the inactive counter word as the bank index.
            c[j].immigrants = c[j].founder % o.genome_groups;
            if j >= groups {
                continue;
            }
        } else if groups > 0 {
            let group = j % groups;
            c[j].founder = group as u32;
            if j >= groups {
                let stride = o.genome_stride();
                w.copy_within(group * stride..(group + 1) * stride, j * stride);
                continue;
            }
        }
        let h = o.hidden_size;
        let b = j * o.genome_stride();
        if o.developmental_controller == 1 {
            // Peer-inspired triangular distribution, per-neuron leak and nonzero biases.
            // This is a new initialization stream, not the peer's PCG genome format.
            for k in 0..o.parameters() {
                let a = hash32(genome_seed ^ hash32((j as u32)^0x6a100000) ^ hash32((k as u32)^0xb9300000));
                w[b+k] = developmental_weight(h, k, a, o.initial_weight_percent);
            }
        } else {
            for k in 0..h * I {
                w[b + k] = rng.signed(1.0 / (I as f32).sqrt());
            }
            for k in h * I..h * (I + h) {
                w[b + k] = rng.signed(0.5 / (h as f32).sqrt());
            }
            let start = h * (I + h + 1);
            for k in start..start + O * h {
                w[b + k] = rng.signed(1.0 / (h as f32).sqrt());
            }
        }
        for k in 0..4 {
            w[b + o.parameters() + k] = 2.0
                * ((hash32(genome_seed ^ hash32(j as u32) ^ hash32(0x5e71 + k as u32)) >> 8)
                    as f32
                    / 16777216.0)
                - 1.0;
        }
    }
    // Historical clonal mode retains independent ancestral labels.
    if o.founder_mode == 1 && groups == 0 {
        let stride = o.genome_stride();
        for j in 1..o.initial as usize {
            w.copy_within(0..stride, j * stride);
        }
    }
    (c, w, field)
}
struct Gpu {
    // Arc so an observation backend can share the authoritative device and buffers without
    // duplicating simulation pipelines or requesting a second device.
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    density_commit: wgpu::ComputePipeline,
    feeding: Option<feeding::Pipelines>,
    live_layout: wgpu::BindGroupLayout,
    live_pipeline: wgpu::ComputePipeline,
    staging: Mutex<HashMap<(u64, ReadbackClass), StagingRing>>,
    timestamp_supported: bool,
    timestamp_queries: bool,
    weight_shard_floats: u32,
    weight_shard_bytes: u64,
    profile: Mutex<HashMap<&'static str, Vec<f64>>>,
    pending_profile: Mutex<Vec<PendingGpuProfile>>,
    name: String,
}
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ReadbackClass {
    Analytical,
    Live,
    Field,
    Other,
}
struct StagingRing {
    buffers: Vec<wgpu::Buffer>,
    busy: Vec<bool>,
    next: usize,
}
struct PendingReadback<'a> {
    gpu: &'a Gpu,
    size: u64,
    class: ReadbackClass,
    slot: usize,
    receiver: mpsc::Receiver<(Result<(), wgpu::BufferAsyncError>, Instant)>,
    ready_result: Option<(Result<(), wgpu::BufferAsyncError>, Instant)>,
    submission: wgpu::SubmissionIndex,
    started: Instant,
}
struct ReadbackResult {
    bytes: Vec<u8>,
    latency_ms: f64,
}
struct ProfileRange {
    phase: &'static str,
    start: u32,
    end: u32,
}
struct PendingGpuProfile {
    readback: wgpu::Buffer,
    _resolve: wgpu::Buffer,
    _queries: wgpu::QuerySet,
    bytes: u64,
    ranges: Vec<ProfileRange>,
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    submission: wgpu::SubmissionIndex,
}
impl PendingReadback<'_> {
    // Polling is nonblocking; retain the callback result for finish().
    fn ready(&mut self) -> bool {
        if self.ready_result.is_none() {
            self.gpu.device.poll(wgpu::Maintain::Poll);
            match self.receiver.try_recv() {
                Ok(result) => self.ready_result = Some(result),
                Err(mpsc::TryRecvError::Empty) => {},
                Err(mpsc::TryRecvError::Disconnected) => panic!("readback callback disconnected"),
            }
        }
        self.ready_result.is_some()
    }
    fn finish(self) -> ReadbackResult {
        let (bytes, latency_ms) = self.finish_with(|view| view.to_vec());
        ReadbackResult { bytes, latency_ms }
    }
    // Live packing can consume mapped bytes directly. Analytical/checkpoint callers
    // still take an owned copy when they need it after unmapping.
    fn finish_with<T>(self, consume: impl FnOnce(&[u8]) -> T) -> (T, f64) {
        let Self {
            gpu,
            size,
            class,
            slot,
            receiver,
            ready_result,
            submission,
            started,
        } = self;
        let (result, completed) = match ready_result {
            Some(result) => result,
            None => {
                gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
                receiver.recv().expect("map callback")
            }
        };
        result.expect("readback map");
        let mut pool = gpu.staging.lock().expect("readback pool lock");
        let ring = pool.get_mut(&(size, class)).expect("readback ring");
        let view = ring.buffers[slot].slice(..size).get_mapped_range();
        let result = consume(&view);
        drop(view);
        ring.buffers[slot].unmap();
        ring.busy[slot] = false;
        (result, completed.saturating_duration_since(started).as_secs_f64() * 1000.0)
    }
}
impl Gpu {
    fn new(adapter: &wgpu::Adapter, o: &Opt) -> Self {
        let limits = adapter.limits();
        let timestamp_supported = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let timestamp_queries = o.gpu_profile && timestamp_supported;
        let enable_timestamps = timestamp_supported && (o.gpu_profile || o.native_observation);
        let max_single =
            (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size) & !3;
        let genome_bytes = o.device_genomes() as u64 * o.genome_stride() as u64 * 4;
        let shard_bytes = max_single.min(u32::MAX as u64 - 3) & !3;
        let shard_floats = (shard_bytes / 4) as u32;
        let cell_bytes = o.cap as u64 * o.cell_stride() as u64;
        let field_bytes = o.field_slots() * 64;
        let accumulator_bytes = o.field_slots() * 80;
        let birth_bytes = (o.cap as u64 + 1) * 8;
        let live_bytes = o.cap as u64 * o.live_stride() as u64;
        let shard_count = genome_bytes.div_ceil(shard_bytes);
        assert!(
            shard_count <= GENOME_SHARDS as u64
                && [cell_bytes, field_bytes, accumulator_bytes, birth_bytes, live_bytes]
                    .into_iter()
                    .all(|size| size <= max_single),
            "GPU storage limits exceeded: genome needs {genome_bytes} bytes across {shard_count} shards (maximum {GENOME_SHARDS}); cell/field/reduction/birth/live buffers must each fit {max_single} bytes. Reduce capacity, grid, or recurrent width."
        );
        let weight_shard_floats = if shard_count == 1 {
            u32::MAX
        } else {
            shard_floats
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("FLUTTER"),
                required_features: if enable_timestamps {
                    wgpu::Features::TIMESTAMP_QUERY
                } else {
                    wgpu::Features::empty()
                },
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device");
        let entries: Vec<_> = (0..8)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("simulation ABI"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("simulation layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neural particle fields"),
            source: wgpu::ShaderSource::Wgsl(o.shader_with_shards(weight_shard_floats).into()),
        });
        let pipelines = PHASES
            .iter()
            .map(|&entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let density_commit = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("commit intervention density"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("commit_density"),
            compilation_options: Default::default(),
            cache: None,
        });
        let live_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("live packing layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let live_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("live packing"),
            bind_group_layouts: &[&live_layout],
            push_constant_ranges: &[],
        });
        let live_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live packing"),
            source: wgpu::ShaderSource::Wgsl(o.live_shader().into()),
        });
        let live_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pack live cells"),
            layout: Some(&live_pl),
            module: &live_shader,
            entry_point: Some("pack_live"),
            compilation_options: Default::default(),
            cache: None,
        });
        let feeding=feeding::enabled(o).then(||feeding::Pipelines::new(&device,o));
        Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            feeding,
            layout,
            pipelines,
            density_commit,
            live_layout,
            live_pipeline,
            staging: Mutex::new(HashMap::new()),
            timestamp_supported,
            timestamp_queries,
            weight_shard_floats,
            weight_shard_bytes: if shard_count == 1 {
                genome_bytes
            } else {
                shard_bytes
            },
            profile: Mutex::new(HashMap::new()),
            pending_profile: Mutex::new(Vec::new()),
            name: adapter.get_info().name,
        }
    }
    fn storage(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }
    fn zero_storage(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn read(&self, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
        self.read_at(src, 0, size)
    }
    fn read_at(&self, src: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
        self.read_many(&[(src, offset, size)], None)
    }
    // Single reusable staging allocation and one mapping for a group of copies.
    // The optional pack pass executes before the copies in the same command buffer.
    fn read_many(
        &self,
        srcs: &[(&wgpu::Buffer, u64, u64)],
        pack: Option<(&wgpu::BindGroup, u32)>,
    ) -> Vec<u8> {
        let packs: Vec<_> = pack.into_iter().collect();
        self.read_packed_group(srcs, &packs)
    }
    // Pack all worlds on this device before a single staging map/wait.
    fn read_packed_group(
        &self,
        srcs: &[(&wgpu::Buffer, u64, u64)],
        packs: &[(&wgpu::BindGroup, u32)],
    ) -> Vec<u8> {
        self.schedule_read_packed_group(srcs, packs, ReadbackClass::Other)
            .finish()
            .bytes
    }
    fn schedule_read_packed_group<'a>(
        &'a self,
        srcs: &[(&wgpu::Buffer, u64, u64)],
        packs: &[(&wgpu::BindGroup, u32)],
        class: ReadbackClass,
    ) -> PendingReadback<'a> {
        let size = srcs.iter().map(|(_, _, n)| *n).sum::<u64>();
        let mut pool = self.staging.lock().expect("readback pool lock");
        let ring = pool.entry((size, class)).or_insert_with(|| StagingRing {
            buffers: Vec::new(),
            busy: Vec::new(),
            next: 0,
        });
        let reusable = (0..ring.buffers.len())
            .map(|offset| (ring.next + offset) % ring.buffers.len().max(1))
            .find(|&index| !ring.busy[index]);
        let slot = if let Some(index) = reusable {
            index
        } else {
            assert!(ring.buffers.len() < READBACK_RING_DEPTH,
                "bounded readback ring exhausted; retire a pending readback before scheduling another");
            ring.buffers
                .push(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("bounded asynchronous readback ring"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            ring.busy.push(false);
            ring.buffers.len() - 1
        };
        ring.busy[slot] = true;
        ring.next = (slot + 1) % ring.buffers.len();
        let staging = &ring.buffers[slot];
        let mut enc = self.device.create_command_encoder(&Default::default());
        for &(bind, cap) in packs {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pack live"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.live_pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(cap.div_ceil(WORKGROUP), 1, 1);
        }
        let mut dest = 0;
        for &(src, offset, n) in srcs {
            enc.copy_buffer_to_buffer(src, offset, staging, dest, n);
            dest += n;
        }
        let started = Instant::now();
        let submission = self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send((result, Instant::now()));
        });
        drop(pool);
        PendingReadback {
            gpu: self,
            size,
            class,
            slot,
            receiver: rx,
            ready_result: None,
            submission,
            started,
        }
    }
    fn staging_allocated_bytes(&self) -> u64 {
        self.staging
            .lock()
            .expect("readback pool lock")
            .iter()
            .map(|(_, ring)| ring.buffers.iter().map(wgpu::Buffer::size).sum::<u64>())
            .sum()
    }
    fn record_profile(&self, ranges: &[ProfileRange], timestamps: &[u64]) {
        let period_ns = f64::from(self.queue.get_timestamp_period());
        let mut profile = self.profile.lock().expect("profile lock");
        for range in ranges {
            let start = timestamps[range.start as usize];
            let end = timestamps[range.end as usize];
            let elapsed = end.wrapping_sub(start) as f64 * period_ns / 1_000_000.0;
            profile.entry(range.phase).or_default().push(elapsed);
        }
    }
    fn queue_profile_readback(
        &self,
        queries: wgpu::QuerySet,
        resolve: wgpu::Buffer,
        readback: wgpu::Buffer,
        bytes: u64,
        ranges: Vec<ProfileRange>,
        submission: wgpu::SubmissionIndex,
    ) {
        let (tx, rx) = mpsc::channel();
        readback
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.pending_profile
            .lock()
            .expect("pending profile lock")
            .push(PendingGpuProfile {
                readback,
                _resolve: resolve,
                _queries: queries,
                bytes,
                ranges,
                receiver: rx,
                submission,
            });
    }
    fn finish_profile_readbacks(&self) {
        let pending =
            std::mem::take(&mut *self.pending_profile.lock().expect("pending profile lock"));
        for item in pending {
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(item.submission));
            item.receiver
                .recv()
                .expect("profile map callback")
                .expect("profile map");
            let view = item.readback.slice(..item.bytes).get_mapped_range();
            let timestamps = bytemuck::cast_slice::<u8, u64>(&view).to_vec();
            drop(view);
            item.readback.unmap();
            self.record_profile(&item.ranges, &timestamps);
        }
    }
    fn profile_json(&self, requested: bool, requested_start_tick: u32) -> serde_json::Value {
        let profile = self.profile.lock().expect("profile lock");
        let mut passes = serde_json::Map::new();
        for (&name, values) in profile.iter() {
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let p = |percent: usize| {
                sorted
                    .get((sorted.len() * percent).div_ceil(100).saturating_sub(1))
                    .copied()
            };
            let mean = sorted.iter().sum::<f64>() / sorted.len().max(1) as f64;
            passes.insert(
                name.to_owned(),
                serde_json::json!({
                    "samples":sorted.len(), "mean_ms":mean,
                    "p50_ms":p(50), "p95_ms":p(95), "p99_ms":p(99),
                }),
            );
        }
        serde_json::json!({
            "adapter":self.name,
            "requested":requested,
            "timestamp_query_supported":self.timestamp_supported,
            "enabled":self.timestamp_queries,
            "warmup_ticks":requested_start_tick,
            "requested_start_tick":requested_start_tick,
            "sample_ticks":GPU_PROFILE_SAMPLE_TICKS,
            "passes":passes,
        })
    }
}
struct World {
    gpu: Arc<Gpu>,
    bind: wgpu::BindGroup,
    cfg: wgpu::Buffer,
    cells: wgpu::Buffer,
    weights: [wgpu::Buffer; GENOME_SHARDS],
    field: wgpu::Buffer,
    _mid: wgpu::Buffer,
    _acc: wgpu::Buffer,
    _birth: wgpu::Buffer,
    feeding: Option<feeding::Feeding>,
    name: String,
    live: wgpu::Buffer,
    live_bind: wgpu::BindGroup,
}
struct PendingSnapshot<'a> {
    readback: PendingReadback<'a>,
}
impl World {
    fn new(gpu: Arc<Gpu>, o: &Opt, name: &str, c: &[Cell], w: &[f32], f: &[Texel]) -> Self {
        let cfg = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&o.params(0)),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let cell_upload = pack_gpu_cells(c, o);
        let cells = gpu.storage("cells", &cell_upload);
        let genome_bytes = bytemuck::cast_slice::<f32, u8>(w);
        let split = (gpu.weight_shard_bytes as usize).min(genome_bytes.len());
        let weights = [
            gpu.storage("private genomes shard 0", &genome_bytes[..split]),
            if split < genome_bytes.len() {
                gpu.storage("private genomes shard 1", &genome_bytes[split..])
            } else {
                gpu.storage("empty private genome shard", &[0, 0, 0, 0])
            },
        ];
        let field = gpu.storage("committed fields", bytemuck::cast_slice(f));
        let mid = gpu.zero_storage("diffusion intermediate", o.field_slots() * 64);
        let acc = gpu.zero_storage("integer reductions", o.field_slots() * 80);
        let birth = gpu.zero_storage("birth claims", (o.cap as u64 + 1) * 8);
        let buffers = [
            &cfg,
            &cells,
            &weights[0],
            &weights[1],
            &field,
            &mid,
            &acc,
            &birth,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &gpu.layout,
            entries: &entries,
        });
        let live = gpu.zero_storage("packed live cells", o.cap as u64 * o.live_stride() as u64);
        let live_bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack live bind"),
            layout: &gpu.live_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cells.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: live.as_entire_binding(),
                },
            ],
        });
        let feeding=feeding::Feeding::new(&gpu,o,&cfg,&cells,&mid,&acc);
        Self {
            gpu,
            bind,
            feeding,
            cfg,
            cells,
            weights,
            field,
            _mid: mid,
            _acc: acc,
            _birth: birth,
            name: name.into(),
            live,
            live_bind,
        }
    }
    fn encode_step(
        &self,
        o: &Opt,
        tick: u32,
        enc: &mut wgpu::CommandEncoder,
        query_set: Option<&wgpu::QuerySet>,
        query_cursor: &mut u32,
        ranges: &mut Vec<ProfileRange>,
    ) {
        for (i, pipeline) in self.gpu.pipelines.iter().enumerate() {
            if i==6 {if let Some(feed)=&self.feeding {feed.encode(&self.gpu,o,enc,query_set,query_cursor,ranges);}}
            if (i == 2 || i == 3)
                && (o.smooth_transport == 0 || o.morphogen_scale == 0 || o.native_fields == 1)
            {
                continue;
            }
            if i == 11 {
                continue;
            } // Display projection is needed only for analytical snapshots.
            if i == 8 && (o.immigration_period == 0 || (tick + 1) % o.immigration_period != 0) {
                continue;
            }
            let count = match i {
                0 => o.cap.max(o.field_slots() as u32),
                1 | 10 => o.field_slots() as u32,
                2 | 3 | 11 => o.grid * o.grid,
                8 => 1,
                _ => o.cap,
            };
            let timestamp_writes = query_set.map(|query_set| {
                let start = *query_cursor;
                *query_cursor += 2;
                ranges.push(ProfileRange {
                    phase: PHASES[i],
                    start,
                    end: start + 1,
                });
                wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(start),
                    end_of_pass_write_index: Some(start + 1),
                }
            });
            // Separate compute passes establish explicit phase boundaries.
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PHASES[i]),
                timestamp_writes,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);
        }
    }
    fn rebuild_density(&self, o: &Opt) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (pipe, count) in [
            (&self.gpu.pipelines[0], o.cap.max(o.grid * o.grid)),
            (&self.gpu.pipelines[9], o.cap),
            (&self.gpu.density_commit, o.grid * o.grid),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("intervention density"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);
        }
        self.gpu.queue.submit(Some(enc.finish()));
    }
    fn begin_snapshot(&self, o: &Opt, include_lineage_metrics: bool) -> PendingSnapshot<'_> {
        if o.native_fields == 1 {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            // Reuse diffusion scratch after finalize. Preserve legacy projected
            // snapshot bytes without touching committed native storage.
            enc.copy_buffer_to_buffer(&self.field, 0, &self._mid, 0, o.field_slots() * 64);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("coarse display projection"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.gpu.pipelines[11]);
                pass.set_bind_group(0, &self.bind, &[]);
                pass.dispatch_workgroups((o.grid * o.grid).div_ceil(WORKGROUP), 1, 1);
            }
            self.gpu.queue.submit(Some(enc.finish()));
        }
        let mut sources = vec![
            (&self.cells, 0, o.cap as u64 * o.cell_stride() as u64),
            (if o.native_fields == 1 { &self._mid } else { &self.field }, 0, o.field_slots() * 64),
        ];
        // Same submission and committed tick as cells and fields.
        if let Some(feed)=&self.feeding {
            sources.push((&feed.state,0,feed.state.size()));
            if include_lineage_metrics {if let Some(metrics)=&feed.lineage_metrics {sources.push((metrics,0,metrics.size()));}}
        }
        let readback = self.gpu.schedule_read_packed_group(&sources,&[],ReadbackClass::Analytical);
        PendingSnapshot { readback }
    }
    fn finish_snapshot(&self, o: &Opt, include_lineage_metrics: bool, pending: PendingSnapshot<'_>) -> (Snapshot, f64) {
        let ReadbackResult {
            bytes: mut cb,
            latency_ms,
        } = pending.readback.finish();
        let mut fb = cb.split_off(o.cap as usize * o.cell_stride());
        cb = unpack_gpu_cells(&cb, o);
        let field_byte_len=(o.field_slots()*64) as usize;
        let feeding_state_len=self.feeding.as_ref().map_or(0,|feed|feed.state.size() as usize);
        let metrics_len=if include_lineage_metrics{self.feeding.as_ref().and_then(|feed|feed.lineage_metrics.as_ref()).map_or(0,|buffer|buffer.size() as usize)}else{0};
        let metrics_bytes=if metrics_len>0{fb.split_off(field_byte_len+feeding_state_len)}else{Vec::new()};
        // Vec<u8> alignment is not guaranteed: use unaligned POD reads.
        let cells = cb
            .chunks_exact(CELL_CANONICAL_BYTES)
            .map(bytemuck::pod_read_unaligned::<Cell>);
        let field: Vec<Texel> = fb
            .chunks_exact(64)
            .take((o.grid * o.grid) as usize)
            .map(bytemuck::pod_read_unaligned)
            .collect();
        let mut points = Vec::new();
        let mut total_energy = 0u64;
        let mut age_sum = 0u64;
        let mut gen_sum = 0u64;
        let (mut births, mut deaths, mut immigrants) = (0u64, 0u64, 0u64);
        let mut generations = 0u32;
        let mut lineages = std::collections::BTreeSet::new();
        let mut lineage_live = std::collections::BTreeMap::<u32, LineageCurrent>::new();
        let mut density = vec![0u32; (o.grid * o.grid) as usize];
        for (id, c) in cells.enumerate() {
            births += c.births as u64;
            deaths += c.deaths as u64;
            if !o.banked() {
                immigrants += c.immigrants as u64;
            }
            if c.alive == 0 {
                continue;
            }
            assert!(
                c.x.is_finite()
                    && c.y.is_finite()
                    && c.vx.is_finite()
                    && c.vy.is_finite()
                    && c.polarity_x.is_finite()
                    && c.polarity_y.is_finite()
                    && c.h.iter().chain(&c.a).all(|v| v.is_finite()),
                "nonfinite cell {id}"
            );
            total_energy += c.energy as u64;
            age_sum += c.age as u64;
            gen_sum += c.generation as u64;
            generations = generations.max(c.generation);
            lineages.insert(c.founder);
            if include_lineage_metrics {
                let live=lineage_live.entry(c.founder).or_default();
                live.population+=1;
                live.energy+=c.energy as u64;
                live.generation_sum+=c.generation as u64;
                live.appetite_sum+=c.a[2] as f64;
                live.appetite_active+=u32::from(c.a[2]>0.0);
            }
            density[(c.y as u32 % o.grid * o.grid + c.x as u32 % o.grid) as usize] += 1;
            points.push(Point {
                x: c.x,
                y: c.y,
                vx: c.vx,
                vy: c.vy,
                energy: c.energy,
                founder: c.founder,
                genome_index: if o.banked() { c.immigrants } else { id as u32 },
                cohort: o.banked().then(|| c.founder % o.genome_groups),
                slot: id as u32,
                born: c.born,
                age: c.age,
                generation: c.generation,
                polarity: [c.polarity_x, c.polarity_y],
                actions: c.a.map(|v| (v * 1000.0).round() as i16),
                hidden: c.h.map(|v| (v * 1000.0).round() as i16),
            });
        }
        assert_eq!(
            field.iter().map(|f| i64::from(f.v[1])).sum::<i64>(),
            points.len() as i64 * (if o.cic == 1 { 256 } else { 1 }),
            "committed density mass mismatch"
        );
        let resources: Vec<u32> = field.iter().map(|f| f.v[0].max(0) as u32).collect();
        let field_energy = resources.iter().map(|&x| x as u64).sum();
        let reserve: Vec<u32> = field.iter().map(|f| f.v[15].max(0) as u32).collect();
        let reserve_mass = reserve.iter().map(|&x| x as u64).sum::<u64>();
        let (reserve_energy, corpse_units) = if o.corpse_field==1 {(0,reserve_mass)} else {(reserve_mass,0)};
        let signals: Vec<Vec<i32>> = (2..15)
            .map(|k| field.iter().map(|f| f.v[k]).collect())
            .collect();
        let mean_age = age_sum as f64 / points.len().max(1) as f64;
        let mean_generation = gen_sum as f64 / points.len().max(1) as f64;
        // Optional state is part of the canonical hash and A/C comparison.
        // The same readback appends the state after the field planes.
        let (mut food_energy,mut kills,mut grazes)=(0u64,0u64,0u64);
        if self.feeding.is_some() {
            let bytes=&fb[(o.field_slots()*64) as usize..];
            for (i,b) in bytes.chunks_exact(4).enumerate(){let v=u32::from_le_bytes(b.try_into().unwrap()) as u64;if i<(o.grid*o.grid) as usize{food_energy+=v;}else if (i-(o.grid*o.grid) as usize)%2==0{kills+=v;}else{grazes+=v;}}
        }
        let lineage_metrics=if include_lineage_metrics {
            let capacity=o.lineage_founder_capacity().expect("validated lineage founder capacity");
            debug_assert_eq!(metrics_bytes.len(),capacity as usize*6*4);
            let initial_founders=o.initial_lineage_founders();
            let mut output=Vec::new();
            for founder in 0..capacity {
                let offset=founder as usize*6;
                let counters:[u64;6]=std::array::from_fn(|metric|u32::from_le_bytes(metrics_bytes[(offset+metric)*4..(offset+metric+1)*4].try_into().unwrap()) as u64);
                let live=lineage_live.remove(&founder).unwrap_or_default();
                let initial=initial_founders.contains(&founder);
                if !initial && live.population==0 && counters.iter().all(|&value|value==0) {continue;}
                output.push(LineageMetric{
                    founder,
                    cohort:o.banked().then(||founder%o.genome_groups),
                    initial_founder:initial,
                    observed:initial || counters[5]!=0,
                    population:live.population,
                    energy:live.energy,
                    mean_generation:live.generation_sum as f64/live.population.max(1) as f64,
                    mean_appetite:live.appetite_sum/live.population.max(1) as f64,
                    appetite_active:live.appetite_active,
                    hunt_selections:counters[0],
                    hunter_kills:counters[1],
                    prey_losses:counters[2],
                    prey_energy_lost:counters[3],
                    energy_offered:counters[4],
                });
            }
            Some(output)
        } else {None};
        let mut hasher = Fnv::new();
        hasher.add(&cb);
        hasher.add(&fb);
        let snapshot = Snapshot {
            name: self.name.clone(),
            adapter: self.gpu.name.clone(),
            population: points.len(),
            total_energy,
            field_energy,
            food_energy, kills, grazes,
            generations,
            lineages: lineages.len(),
            lineage_metrics,
            births,
            deaths,
            immigrants,
            immigration_energy: immigrants * 2048,
            mean_age,
            mean_generation,
            state_hash: format!("{:016x}", hasher.0),
            points,
            density,
            resources,
            reserve,
            reserve_energy,
            corpse_units,
            reserve_kind: if o.corpse_field==1 {"corpse"} else {"energy"},
            signals,
            cell_bytes: cb,
            field_bytes: fb,
        };
        (snapshot, latency_ms)
    }
    fn read_cells_canonical(&self, o: &Opt) -> Vec<u8> {
        let packed = self
            .gpu
            .read(&self.cells, o.cap as u64 * o.cell_stride() as u64);
        unpack_gpu_cells(&packed, o)
    }

    fn write_cell(&self, o: &Opt, slot: usize, cell: &Cell) {
        let packed = pack_gpu_cells(std::slice::from_ref(cell), o);
        self.gpu
            .queue
            .write_buffer(&self.cells, slot as u64 * o.cell_stride() as u64, &packed);
    }

    fn allocated_bytes(&self) -> u64 {
        [
            &self.cfg,
            &self.cells,
            &self.weights[0],
            &self.weights[1],
            &self.field,
            &self._mid,
            &self._acc,
            &self._birth,
            &self.live,
        ]
        .iter()
        .map(|b| b.size())
        .sum::<u64>()+self.feeding.as_ref().map_or(0,feeding::Feeding::bytes)
    }
    fn read_genome_at(&self, offset: u64, size: u64) -> Vec<u8> {
        let mut result = Vec::with_capacity(size as usize);
        let mut cursor = offset;
        let end = offset + size;
        while cursor < end {
            let shard = (cursor / self.gpu.weight_shard_bytes) as usize;
            let within = cursor % self.gpu.weight_shard_bytes;
            let count = (end - cursor).min(self.gpu.weight_shard_bytes - within);
            result.extend(self.gpu.read_at(&self.weights[shard], within, count));
            cursor += count;
        }
        result
    }
    fn write_genome_at(&self, offset: u64, bytes: &[u8]) {
        let shard = (offset / self.gpu.weight_shard_bytes) as usize;
        let within = offset % self.gpu.weight_shard_bytes;
        assert!(within + bytes.len() as u64 <= self.weights[shard].size());
        self.gpu
            .queue
            .write_buffer(&self.weights[shard], within, bytes);
    }
}
fn snapshot_all(worlds: &[World], o: &Opt, include_lineage_metrics: bool) -> (Vec<Snapshot>, Vec<f64>) {
    let pending: Vec<_> = worlds.iter().map(|world| world.begin_snapshot(o,include_lineage_metrics)).collect();
    pending
        .into_iter()
        .zip(worlds)
        .map(|(pending, world)| world.finish_snapshot(o,include_lineage_metrics,pending))
        .unzip()
}
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
}
fn serialize_hidden<S: serde::Serializer>(v: &[i16; H], s: S) -> Result<S::Ok, S::Error> {
    v.as_slice().serialize(s)
}
#[derive(Serialize)]
struct Point {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    energy: u32,
    founder: u32,
    cohort: Option<u32>,
    genome_index: u32,
    slot: u32,
    born: u32,
    age: u32,
    generation: u32,
    polarity: [f32; 2],
    actions: [i16; O],
    #[serde(serialize_with = "serialize_hidden")]
    hidden: [i16; H],
}
#[derive(Serialize)]
struct Snapshot {
    name: String,
    adapter: String,
    population: usize,
    total_energy: u64,
    field_energy: u64,
    food_energy: u64,
    kills: u64,
    grazes: u64,
    generations: u32,
    lineages: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    lineage_metrics: Option<Vec<LineageMetric>>,
    births: u64,
    deaths: u64,
    immigrants: u64,
    immigration_energy: u64,
    mean_age: f64,
    mean_generation: f64,
    state_hash: String,
    points: Vec<Point>,
    density: Vec<u32>,
    resources: Vec<u32>,
    reserve: Vec<u32>,
    reserve_energy: u64,
    corpse_units: u64,
    reserve_kind: &'static str,
    signals: Vec<Vec<i32>>,
    #[serde(skip)]
    cell_bytes: Vec<u8>,
    #[serde(skip)]
    field_bytes: Vec<u8>,
}
#[derive(Default)]
struct LineageCurrent {
    population: u32,
    energy: u64,
    generation_sum: u64,
    appetite_sum: f64,
    appetite_active: u32,
}
#[derive(Serialize)]
struct LineageMetric {
    founder: u32,
    cohort: Option<u32>,
    initial_founder: bool,
    observed: bool,
    population: u32,
    energy: u64,
    mean_generation: f64,
    mean_appetite: f64,
    appetite_active: u32,
    hunt_selections: u64,
    hunter_kills: u64,
    prey_losses: u64,
    prey_energy_lost: u64,
    energy_offered: u64,
}
#[derive(Serialize)]
struct Intervention {
    scope: &'static str,
    bank_changes: Vec<(usize, f32, f32)>,
    kind: String,
    slot: usize,
    requested_delta: f32,
    before: f32,
    after: f32,
    before_bits: String,
    after_bits: String,
    scheduled_tick: u32,
    applied_tick: Option<u32>,
    weight_index: usize,
    resolved_weight_index: usize,
    target_born: Option<u32>,
    status: &'static str,
}
#[derive(Default, Serialize)]
struct Trace {
    pre_intervention_equal: Option<bool>,
    first_state: Option<u32>,
    first_neural: Option<u32>,
    first_motion: Option<u32>,
    first_field: Option<u32>,
    first_population: Option<u32>,
    first_founder: Option<u32>,
    target_alive_a: bool,
    target_alive_b: bool,
    matched_cells: usize,
    neural_difference_cells: usize,
    max_neural_delta: f32,
    ab_state_equal: Option<bool>,
    ab_genomes_equal_final: Option<bool>,
}
fn apply_intervention(o: &Opt, worlds: &[World], i: &mut Intervention, tick: u32) {
    if o.perturb == "none" {
        return;
    }
    let b = &worlds[1];
    if o.target_mode >= 2 {
        let entries = if o.target_mode == 2 {
            o.slot..o.slot + 1
        } else {
            0..o.genome_groups as usize
        };
        i.status = "rounded away";
        for index in entries {
            let offset = ((index * o.genome_stride() + o.resolved_weight()) * 4) as u64;
            let old = f32::from_le_bytes(b.read_genome_at(offset, 4).try_into().unwrap());
            let next = old + o.delta;
            if old != next {
                i.status = "applied";
            }
            b.write_genome_at(offset, &next.to_le_bytes());
            i.bank_changes.push((index, old, next));
        }
        (_, i.before, i.after) = i.bank_changes[0];
        i.before_bits = format!("{:08x}", i.before.to_bits());
        i.after_bits = format!("{:08x}", i.after.to_bits());
        i.applied_tick = Some(tick);
        return;
    }
    let raw = b.read_cells_canonical(o);
    let cells: Vec<Cell> = raw
        .chunks_exact(CELL_CANONICAL_BYTES)
        .map(bytemuck::pod_read_unaligned)
        .collect();
    let slot = if o.target_mode == 1 {
        cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.alive != 0)
            .max_by_key(|(j, c)| (c.energy, std::cmp::Reverse(*j)))
            .map(|(j, _)| j)
    } else {
        Some(o.slot)
    };
    let Some(slot) = slot else {
        i.status = "no living target";
        return;
    };
    let mut c = cells[slot];
    i.slot = slot;
    if c.alive == 0 || (o.target_mode == 0 && c.born != 0) {
        i.status = "founder no longer alive";
        return;
    }
    i.target_born = Some(c.born);
    let (before, after) = if o.perturb == "weight" {
        let index = if o.banked() {
            let bytes = o.genome_stride() as u64 * 4;
            let original = b.read_genome_at(bytes * c.immigrants as u64, bytes);
            b.write_genome_at(bytes * o.genome_groups as u64, &original);
            c.immigrants = o.genome_groups;
            b.write_cell(o, slot, &c);
            o.genome_groups as usize
        } else {
            slot
        };
        let offset = ((index * o.genome_stride() + o.resolved_weight()) * 4) as u64;
        let raw = b.read_genome_at(offset, 4);
        let old = f32::from_le_bytes(raw.try_into().unwrap());
        let next = old + o.delta;
        b.write_genome_at(offset, &next.to_le_bytes());
        (old, next)
    } else {
        let old = c.x;
        let next = (old + o.delta).rem_euclid(o.grid as f32);
        let next = if next >= o.grid as f32 { 0.0 } else { next };
        c.x = next;
        b.write_cell(o, slot, &c);
        if old.to_bits() != next.to_bits() {
            b.rebuild_density(o);
        }
        (old, next)
    };
    i.before = before;
    i.after = after;
    i.before_bits = format!("{:08x}", before.to_bits());
    i.after_bits = format!("{:08x}", after.to_bits());
    i.applied_tick = Some(tick);
    i.status = if before.to_bits() == after.to_bits() {
        "rounded away"
    } else {
        "applied"
    };
}
impl Trace {
    fn observe(&mut self, s: &[Snapshot], i: &Intervention, tick: u32) {
        if s.len() != 3 {
            return;
        }
        let a = &s[0];
        let b = &s[1];
        let equal = a.cell_bytes == b.cell_bytes && a.field_bytes == b.field_bytes;
        self.ab_state_equal = Some(equal);
        if i.status != "applied" {
            return;
        }
        let (mut matched, mut different, mut motion, mut max_delta) = (0, 0, false, 0.0f32);
        for (x, y) in a
            .cell_bytes
            .chunks_exact(CELL_CANONICAL_BYTES)
            .zip(b.cell_bytes.chunks_exact(CELL_CANONICAL_BYTES))
        {
            let x: Cell = bytemuck::pod_read_unaligned(x);
            let y: Cell = bytemuck::pod_read_unaligned(y);
            if x.alive == 0 || y.alive == 0 || x.born != y.born || x.founder != y.founder {
                continue;
            }
            matched += 1;
            let mut diff = false;
            for (u, v) in
                x.h.iter()
                    .chain(x.a.iter())
                    .zip(y.h.iter().chain(y.a.iter()))
            {
                diff |= u.to_bits() != v.to_bits();
                max_delta = max_delta.max((u - v).abs());
            }
            if diff {
                different += 1;
            }
            motion |= x.vx.to_bits() != y.vx.to_bits() || x.vy.to_bits() != y.vy.to_bits();
        }
        self.matched_cells = matched;
        self.neural_difference_cells = different;
        self.max_neural_delta = max_delta;
        let target = |s: &Snapshot| {
            s.points
                .iter()
                .any(|p| p.slot as usize == i.slot && Some(p.born) == i.target_born)
        };
        self.target_alive_a = target(a);
        self.target_alive_b = target(b);
        let hist = |s: &Snapshot| {
            let mut h = std::collections::BTreeMap::<u32, usize>::new();
            for p in &s.points {
                *h.entry(p.founder).or_default() += 1;
            }
            h
        };
        for (flag, dest) in [
            (!equal, &mut self.first_state),
            (different > 0, &mut self.first_neural),
            (motion, &mut self.first_motion),
            (a.field_bytes != b.field_bytes, &mut self.first_field),
            (
                a.population != b.population
                    || a.births != b.births
                    || a.deaths != b.deaths
                    || a.immigrants != b.immigrants,
                &mut self.first_population,
            ),
            (hist(a) != hist(b), &mut self.first_founder),
        ] {
            if flag && dest.is_none() {
                *dest = Some(tick);
            }
        }
    }
}
fn final_genomes(worlds: &[World], o: &Opt) -> (Option<bool>, Option<bool>, Option<String>) {
    let compare = o.verify_weights && worlds.len() == 3;
    if !compare && !o.hash_genomes {
        return (None, None, None);
    }
    let n = o.device_genomes() as u64 * o.genome_stride() as u64 * 4;
    let mut offset = 0;
    let mut ab = true;
    let mut ac = true;
    let mut hash = Fnv::new();
    while offset < n {
        let size = (n - offset).min(4 * 1024 * 1024);
        let a = worlds[0].read_genome_at(offset, size);
        if o.hash_genomes {
            hash.add(&a);
        }
        if compare {
            let b = worlds[1].read_genome_at(offset, size);
            ab &= a == b;
            drop(b);
            let c = worlds[2].read_genome_at(offset, size);
            ac &= a == c;
        }
        offset += size;
    }
    (
        compare.then_some(ac && (o.perturb != "none" || ab)),
        compare.then_some(ab),
        o.hash_genomes.then(|| format!("{:016x}", hash.0)),
    )
}
#[derive(Serialize)]
struct Frame<'a> {
    founding_bank_hashes: &'a [String],
    model: &'static str,
    tick: u32,
    grid: u32,
    seed: u32,
    elapsed_seconds: f64,
    wall_ticks_per_second: f64,
    control_matches_twin: Option<bool>,
    genomes_match_at_final: Option<bool>,
    final_genome_hash: Option<String>,
    density_distance: Option<f64>,
    resource_distance: Option<f64>,
    intervention: &'a Intervention,
    trace: &'a Trace,
    worlds: &'a [Snapshot],
}
fn distance(a: &[u32], b: &[u32]) -> f64 {
    let diff: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
    let total: u64 = a.iter().zip(b).map(|(&x, &y)| x as u64 + y as u64).sum();
    diff as f64 / total.max(1) as f64
}
fn percentiles(samples: &mut [f64]) -> [Option<f64>; 3] {
    samples.sort_by(f64::total_cmp);
    [50, 95, 99].map(|p| {
        samples
            .get((samples.len() * p).div_ceil(100).saturating_sub(1))
            .copied()
    })
}
// Coarse mass signature for headless discovery; normalized by the evaluator.
fn density_signature(a: &[u32], grid: u32) -> Vec<u32> {
    let mut b = vec![0u32; 64];
    for (i, &v) in a.iter().enumerate() {
        let x = i as u32 % grid;
        let y = i as u32 / grid;
        b[((y * 8 / grid) * 8 + x * 8 / grid) as usize] += v;
    }
    b
}
// Copies are ordered with dispatches. Repeated queue writes to one uniform
// before submit would give every step the same final tick.
fn submit_steps(worlds: &[World], group: &[usize], o: &Opt, start: u32, end: u32) {
    let gpu = &worlds[group[0]].gpu;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let stride = std::mem::size_of::<Params>() as u64;
    let profile_start = start.max(o.profile_start_tick);
    let profile_end = end.min(o.profile_start_tick.saturating_add(GPU_PROFILE_SAMPLE_TICKS));
    let profile_ticks = profile_end.saturating_sub(profile_start);
    let query_set = if o.gpu_profile && gpu.timestamp_queries && profile_ticks > 0 {
        Some(gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("per-pass GPU timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: profile_ticks * group.len() as u32 * (PHASES.len()+if feeding::enabled(o){feeding::PHASES.len()}else{0}) as u32 * 2,
        }))
    } else {
        None
    };
    let mut query_cursor = 0u32;
    let mut profile_ranges = Vec::new();
    let upload = (end - start > 1).then(|| {
        let params: Vec<_> = (start..end).map(|tick| o.params(tick)).collect();
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ordered step parameters"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::COPY_SRC,
            })
    });
    for tick in start..end {
        for &i in group {
            let w = &worlds[i];
            if let Some(src) = &upload {
                enc.copy_buffer_to_buffer(src, u64::from(tick - start) * stride, &w.cfg, 0, stride);
            } else {
                gpu.queue
                    .write_buffer(&w.cfg, 0, bytemuck::bytes_of(&o.params(tick)));
            }
            let capture = (profile_start..profile_end).contains(&tick);
            w.encode_step(
                o,
                tick,
                &mut enc,
                if capture { query_set.as_ref() } else { None },
                &mut query_cursor,
                &mut profile_ranges,
            );
        }
    }
    let profile_buffers = if let Some(queries) = query_set.filter(|_| query_cursor > 0) {
        let bytes = query_cursor as u64 * std::mem::size_of::<u64>() as u64;
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolved GPU timestamps"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU timestamp readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.resolve_query_set(&queries, 0..query_cursor, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
        Some((
            queries,
            resolve,
            readback,
            bytes,
            std::mem::take(&mut profile_ranges),
        ))
    } else {
        None
    };
    let submission = gpu.queue.submit(Some(enc.finish()));
    if let Some((queries, resolve, readback, bytes, ranges)) = profile_buffers {
        gpu.queue_profile_readback(queries, resolve, readback, bytes, ranges, submission);
    }
}

// Visualization is separate from authoritative analytics. No random draws or writes to the GPU.
// FLV2: magic, tick, grid, world count, then for each world count + 80-byte records.
// Only live cells are sent. Floats are transported by their IEEE-754 bits, not JSON.
fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn pack_identity(c: &Cell,h:usize)->[u32;4] {
    std::array::from_fn(|k| (0..4).fold(0u32,|word,lane| {
        let v = (c.h[h+4*k+lane].clamp(-1.0,1.0)*127.0) as i32;
        word | (((v as u32)&255) << (lane*8))
    }))
}
fn pack_legacy(c: &Cell) -> [u32; 20] {
    [
        c.alive,
        c.born,
        c.founder,
        c.x.to_bits(),
        c.y.to_bits(),
        c.vx.to_bits(),
        c.vy.to_bits(),
        c.energy,
        c.age,
        c.generation,
        c.a[17].to_bits(),
        0,
        c.h[0].to_bits(),
        c.h[1].to_bits(),
        c.h[2].to_bits(),
        c.h[3].to_bits(),
        c.h[4].to_bits(),
        c.h[5].to_bits(),
        c.h[6].to_bits(),
        c.h[7].to_bits(),

    ]
}
struct PendingLiveGroup<'a> {
    worlds: Vec<usize>,
    readback: PendingReadback<'a>,
}
struct PendingLiveFrame<'a> {
    tick: u32,
    started: Instant,
    groups: Vec<PendingLiveGroup<'a>>,
}
impl PendingLiveFrame<'_> {
    fn ready(&mut self) -> bool {
        // Evaluate every group, including independently executing GPUs.
        let mut ready = true;
        for group in &mut self.groups { ready &= group.readback.ready(); }
        ready
    }
}
fn begin_live_frame<'a>(worlds: &'a [World], o: &Opt, tick: u32) -> PendingLiveFrame<'a> {
    let started = Instant::now();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, world) in worlds.iter().enumerate() {
        if !o.legacy_live && !o.ungrouped_live {
            if let Some(group) = groups
                .iter_mut()
                .find(|group| Arc::ptr_eq(&worlds[group[0]].gpu, &world.gpu))
            {
                group.push(i);
                continue;
            }
        }
        groups.push(vec![i]);
    }
    let mut pending = Vec::with_capacity(groups.len());
    for group in groups {
        let gpu = &worlds[group[0]].gpu;
        let mut srcs = Vec::with_capacity(group.len());
        let mut packs = Vec::new();
        for &i in &group {
            let world = &worlds[i];
            if o.legacy_live {
                srcs.push((&world.cells, 0, o.cap as u64 * o.cell_stride() as u64));
            } else {
                srcs.push((&world.live, 0, o.cap as u64 * o.live_stride() as u64));
                packs.push((&world.live_bind, o.cap));
            }
        }
        let readback = gpu.schedule_read_packed_group(&srcs, &packs, ReadbackClass::Live);
        pending.push(PendingLiveGroup {
            worlds: group,
            readback,
        });
    }
    PendingLiveFrame {
        tick,
        started,
        groups: pending,
    }
}
fn finish_live_frame(
    pending: PendingLiveFrame<'_>,
    worlds: &[World],
    o: &Opt,
) -> (Vec<u8>, Vec<f64>) {
    let mut out = Vec::with_capacity(16 + worlds.len() * (4 + o.cap as usize * o.live_stride()));
    out.extend_from_slice(if o.developmental_controller==1 { b"FLV3" } else { b"FLV2" });
    push_u32(&mut out, pending.tick);
    push_u32(&mut out, o.grid);
    push_u32(&mut out, worlds.len() as u32);
    let mut sections: Vec<Vec<u8>> = (0..worlds.len()).map(|_| Vec::new()).collect();
    let mut latencies = Vec::with_capacity(pending.groups.len());
    for group in pending.groups {
        let PendingLiveGroup { worlds: indices, readback } = group;
        let stride = if o.legacy_live { o.cell_stride() } else { o.live_stride() };
        let world_size = o.cap as usize * stride;
        let (_, latency_ms) = readback.finish_with(|mapped| {
        for (&i, part) in indices.iter().zip(mapped.chunks_exact(world_size)) {
            // Single-world observation is the usual case: write directly into the
            // outgoing packet. Multi-world sections retain original world ordering.
            let section = if worlds.len() == 1 { &mut out } else { &mut sections[i] };
            let section_start = section.len();
            push_u32(section, 0);
            let mut count = 0u32;
            if o.legacy_live {
                let canonical = unpack_gpu_cells(part, o);
                for (id, bytes) in canonical.chunks_exact(CELL_CANONICAL_BYTES).enumerate() {
                    let cell = bytemuck::pod_read_unaligned::<Cell>(bytes);
                    if cell.alive == 0 {
                        continue;
                    }
                    let mut record = pack_legacy(&cell);
                    record[11] = id as u32;
                    count += 1;
                    for value in record { push_u32(section, value); }
                    if o.developmental_controller==1 {
                        for value in pack_identity(&cell,o.hidden_size) { push_u32(section,value); }
                    }
                }
            } else {
                for (id, bytes) in part.chunks_exact(o.live_stride()).enumerate() {
                    if bytes[..4] == [0,0,0,0] { continue; }
                    count += 1;
                    section.extend_from_slice(&bytes[..44]);
                    push_u32(section,id as u32);
                    section.extend_from_slice(&bytes[48..]);
                }
            }
            section[section_start..section_start + 4].copy_from_slice(&count.to_le_bytes());
        }
        });
        latencies.push(latency_ms);
    }
    for section in sections {
        out.extend_from_slice(&section);
    }
    (out, latencies)
}
fn live_frame(worlds: &[World], o: &Opt, tick: u32) -> Vec<u8> {
    finish_live_frame(begin_live_frame(worlds, o, tick), worlds, o).0
}
fn commit_live(out: &std::path::Path, frame: &[u8]) -> std::io::Result<()> {
    let temp = out.join("live.tmp");
    let dest = out.join("live.bin");
    fs::write(&temp, frame)?;
    // A transient sharing violation must not stop the scientific simulation.
    match fs::rename(&temp, &dest) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&temp);
            Err(e)
        }
    }
}
fn publish_pending_live(
    pending: PendingLiveFrame<'_>,
    worlds: &[World],
    o: &Opt,
    stream: &mut Option<TcpStream>,
    perf: &mut [f64; 4],
    counts: &mut [u64; 4],
    latency: &mut Vec<f64>,
    publish_age: &mut Vec<f64>,
    wire_bytes: &mut u64,
    disk_bytes: &mut u64,
) {
    let started = Instant::now();
    let scheduled = pending.started;
    let (frame, readback_latency) = finish_live_frame(pending, worlds, o);
    if stream.is_some() {
        publish(stream, 2, &frame).expect("publish live frame");
        *wire_bytes += frame.len() as u64 + 5;
    } else {
        let _ = commit_live(&o.out, &frame);
        *disk_bytes += frame.len() as u64;
    }
    let elapsed_ms = readback_latency.into_iter();
    if latency.len() < 4096 {
        latency.extend(elapsed_ms.take(4096 - latency.len()));
    }
    if publish_age.len() < 4096 { publish_age.push(scheduled.elapsed().as_secs_f64() * 1000.0); }
    perf[2] += started.elapsed().as_secs_f64();
    counts[2] += 1;
}
// One bounded local stream. The receiver retains only the latest packet of each type.
// Blocking writes deliberately apply backpressure rather than allocating unbounded queues.
fn publish(stream: &mut Option<TcpStream>, kind: u8, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(s) = stream {
        let n = u32::try_from(bytes.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "frame too large"))?;
        let mut header = [0u8; 5];
        header[0] = kind;
        header[1..].copy_from_slice(&n.to_le_bytes());
        s.write_all(&header)?;
        s.write_all(bytes)?;
    }
    Ok(())
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeContoursControl {
    enabled: bool,
    channels: [u32; 4],
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeControl {
    run: String,
    sequence: u64,
    camera: Option<[f32; 3]>,
    color_mode: Option<u32>,
    neural_gain: Option<f32>,
    contours_fixed: Option<bool>,
    optics: Option<[f32; 3]>,
    optical_style: Option<String>,
    edge_mode: Option<u32>,
    core_scale: Option<f32>,
    halo_radius: Option<f32>,
    edge_fade: Option<f32>,
    max_border_radius: Option<f32>,
    contours: Option<Vec<NativeContoursControl>>,
    fps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    format: Option<String>,
    quality: Option<u8>,
}

/// Atomically claimed, run-scoped presentation settings. Coalescing camera and style changes
/// keeps the channel bounded; acknowledgements name the applied sequence.
// Latest-only camera snapshots need prompt pickup; the mailbox stays bounded at one file.
const NATIVE_CONTROL_POLL_INTERVAL_MS: u64 = 8;
fn native_commands(
    renderers: &mut [native::NativeRenderer],
    out: &std::path::Path,
    grid: u32,
    run: &str,
    applied_sequence: &mut u64,
    fps: &mut u32,
    width: &mut u32,
    height: &mut u32,
    format: &mut native::FrameFormat,
    quality: &mut u8,
) {
    let control_path = out.join("native.control");
    let claimed_path = out.join("native.control.claimed");
    if claimed_path.exists() { let _ = fs::remove_file(&claimed_path); }
    if fs::rename(&control_path, &claimed_path).is_ok() {
        let response = fs::read_to_string(&claimed_path)
            .map_err(|e| format!("cannot read presentation control: {e}"))
            .and_then(|text| serde_json::from_str::<NativeControl>(&text)
                .map_err(|e| format!("invalid presentation control: {e}")))
            .and_then(|control| {
                if control.run != run { return Err("run changed".into()); }
                if control.sequence <= *applied_sequence { return Err("stale control sequence".into()); }

                let camera = control.camera;
                if camera.is_some_and(|v| !v.iter().all(|x| x.is_finite()) || !(0.5..=250.0).contains(&v[2])) {
                    return Err("invalid camera settings".into());
                }
                let mode = control.color_mode;
                if mode.is_some_and(|v| v > 8) { return Err("invalid color mode".into()); }
                let neural_gain = control.neural_gain;
                if neural_gain.is_some_and(|v| !v.is_finite() || !(1.0..=20.0).contains(&v)) {
                    return Err("invalid neural color saturation".into());
                }
                let contours_fixed = control.contours_fixed;
                let optics = control.optics;
                if optics.is_some_and(|v| !v.iter().all(|x| x.is_finite()) || !(0.0..=1.0).contains(&v[0])
                    || !(0.05..=8.0).contains(&v[1]) || !(0.0..=4.0).contains(&v[2])) {
                    return Err("invalid optics settings".into());
                }
                let flutter_optics = match control.optical_style.as_deref() {
                    None => None,
                    Some("flutter") => Some(true),
                    Some("peer") => Some(false),
                    _ => return Err("invalid optical style".into()),
                };
                if control.edge_mode.is_some_and(|v| v > 3)
                    || control.core_scale.is_some_and(|v| !(0.5..=2.0).contains(&v))
                    || control.halo_radius.is_some_and(|v| !(0.2..=2.0).contains(&v))
                    || control.edge_fade.is_some_and(|v| !(0.0..=1.0).contains(&v))
                    || control.max_border_radius.is_some_and(|v| !(0.5..=8.0).contains(&v)) {
                    return Err("invalid FLUTTER optics".into());
                }
                if control.contours.as_ref().is_some_and(|v| v.len() != renderers.len()
                    || v.iter().any(|entry| entry.channels.iter().any(|&ch| ch > 16))) {
                    return Err("invalid contour channel".into());
                }
                let next_fps = control.fps.unwrap_or(*fps);
                if !(1..=120).contains(&next_fps) { return Err("invalid presentation FPS".into()); }
                let next_width = control.width.unwrap_or(*width);
                let next_height = control.height.unwrap_or(*height);
                if !(1..=4096).contains(&next_width) || !(1..=4096).contains(&next_height)
                    || u64::from(next_width) * u64::from(next_height) * 4 > 128 * 1024 * 1024 {
                    return Err("native resolution exceeds supported frame limits".into());
                }
                let next_quality = control.quality.unwrap_or(*quality);
                if !(1..=100).contains(&next_quality) { return Err("invalid JPEG quality".into()); }
                let next_format = control.format.as_deref().map(native::FrameFormat::parse).transpose()?.unwrap_or(*format);
                if next_format == native::FrameFormat::Offscreen { return Err("offscreen is benchmark-only".into()); }

                if (next_width, next_height) != (*width, *height) {
                    let old = (*width, *height);
                    for index in 0..renderers.len() {
                        if let Err(error) = renderers[index].resize(next_width, next_height) {
                            for renderer in &mut renderers[..index] { let _ = renderer.resize(old.0, old.1); }
                            return Err(error);
                        }
                    }
                    *width = next_width;
                    *height = next_height;
                }
                for (index, renderer) in renderers.iter_mut().enumerate() {
                    if let Some([cx, cy, zoom]) = camera {
                        let c = renderer.camera_mut();
                        *c = native::NativeCamera { cx, cy, zoom };
                        c.wrap(grid);
                    }
                    let style = renderer.style_mut();
                    if let Some(value) = flutter_optics { style.flutter_optics = value; }
                    if let Some(value) = control.edge_mode { style.edge_mode = value; }
                    if let Some(value) = control.core_scale { style.core_scale = value; }
                    if let Some(value) = control.halo_radius { style.halo_radius = value; }
                    if let Some(value) = control.edge_fade { style.edge_fade = value; }
                    if let Some(value) = control.max_border_radius { style.max_border_radius = value; }
                    if let Some(value) = mode { style.color_mode = value; }
                    if let Some(value) = neural_gain { style.neural_gain = value; }
                    if let Some(value) = contours_fixed { style.contours_fixed = value; }
                    if let Some([seam, exposure, bloom]) = optics {
                        style.seam_strength = seam;
                        style.exposure = exposure;
                        style.bloom_strength = bloom;
                    }
                    if let Some(value) = control.contours.as_ref().and_then(|values| values.get(index)) {
                        style.contours = value.enabled;
                        style.contour_channels = value.channels;
                    }
                    renderer.set_format(next_format, next_quality);
                }
                *fps = next_fps;
                *format = next_format;
                *quality = next_quality;
                *applied_sequence = control.sequence;
                Ok(control.sequence)
            });
        let (sequence, ok, error) = match response {
            Ok(sequence) => (sequence, true, serde_json::Value::Null),
            Err(error) => (0, false, serde_json::Value::String(error)),
        };
        if let Ok(text) = fs::read_to_string(&claimed_path) {
            let request = serde_json::from_str::<serde_json::Value>(&text).ok();
            let ack = serde_json::json!({"run": request.as_ref().and_then(|v| v.get("run")),
                "sequence": if sequence != 0 { serde_json::json!(sequence) } else { request.as_ref().and_then(|v| v.get("sequence")).cloned().unwrap_or(serde_json::Value::Null) },
                "ok": ok, "error": error});
            let ack_path = out.join("native.control.ack");
            let ack_tmp = out.join("native.control.ack.tmp");
            if fs::write(&ack_tmp, serde_json::to_vec(&ack).unwrap_or_default()).is_ok() {
                let _ = fs::remove_file(&ack_path);
                let _ = fs::rename(ack_tmp, ack_path);
            }
        }
        let _ = fs::remove_file(&claimed_path);
    }
    if let Ok(text) = fs::read_to_string(out.join("native.pick")) {
        let v: Vec<u32> = text.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() == 5 && (v[1] as usize) < renderers.len() {
            let picked = renderers[v[1] as usize].pick(v[2], v[3], v[4]);
            let answer = match picked {
                Ok(p) => serde_json::json!({"request_id":v[0],"slot":p.slot,"born":p.born,
                    "founder":p.founder,"generation":p.generation,"sequence":p.frame_sequence,"tick":p.frame_tick}),
                Err(error) => serde_json::json!({"request_id":v[0],"error":error}),
            };
            let ack_tmp = out.join("native.pick.ack.tmp");
            if fs::write(&ack_tmp, serde_json::to_vec(&answer).unwrap_or_default()).is_ok() {
                let _ = fs::remove_file(out.join("native.pick.ack"));
                let _ = fs::rename(ack_tmp, out.join("native.pick.ack"));
            }
        }
        let _ = fs::remove_file(out.join("native.pick"));
    }
}

fn view_settings(out: &std::path::Path) -> (u32, u32) {
    let Ok(text) = fs::read_to_string(out.join("view.settings")) else {
        return (0, 0);
    };
    let mut parts = text.split_whitespace();
    let hz = parts
        .next()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
        .min(30);
    let rate = parts
        .next()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
        .min(1000);
    (hz, rate)
}

pub fn run_cli() {
    let instance = wgpu::Instance::default();
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    if env::args().any(|x| x == "--list-adapters") {
        for (i, a) in adapters.iter().enumerate() {
            println!("{i}: {:?}", a.get_info());
        }
        return;
    }
    if env::args().any(|x| x == "--limits") {
        for (index, a) in adapters.iter().enumerate() {
            let l = a.limits();
            println!(
                "{index} {:?} binding={} buffer={} storage_buffers={} timestamps={}",
                a.get_info(),
                l.max_storage_buffer_binding_size,
                l.max_buffer_size,
                l.max_storage_buffers_per_shader_stage,
                a.features().contains(wgpu::Features::TIMESTAMP_QUERY)
            );
        }
        return;
    }
    if env::args().any(|x| x == "--help") {
        println!("flutter-wgpu --list-adapters | --limits | [--batch 1..32] [--checkpoint FILE] [--evaluation-map FILE] [--resume FILE] [--medium-flow 0..2] [--daughter-noise -1..100] [--genome-groups 0..64] [--cohort-percent 10,20,30,40 --genome-seed N --spatial-seed N --bank-input JSON --bank-output JSON] --adapters 0,0,0 --grid 64 --initial 256 --capacity 3072 --seed 42 --ticks 2000 --every 20 --out out --perturb position|weight|none --slot 0 --delta 0.001 [--intervention-tick 0 --weight-index 0 --target-mode 0..3] [--verify-weights] [--supply 75 --basal 10 --move-cost 6 --crowd 2 --max-age 0 --mutation-rate 0.005 --mutation-step 0.12 --signal-decay 16 --resource-mode 2 --donation 1 --uptake 64 --signal-diff 8 --pressure 0 --affinity 0 --chemotaxis 0 --reach 3 --source-period 3000 --source-radius 7 --reserve-diff 32 --reserve-decay 128 --morphogen-scale 0 --sensor-frame 0 --brain-period 1 --memory-percent 100 --birth-density 0 --controller-mode 0 --pulse-period 0 --signal-cost 0 --cic 0 --ambient 0 --immigration-period 0 --smooth-transport 0 --directional-signals 0 --hidden-size 64 --niche-strength 0 --chemistry-strength 0 --age-cost 0 --division-cost 0 --trait-mutation 0.06 --polar-signals 0 --alignment-strength 0 --polar-turn 15 --polar-decay 32 --native-fields 0 --mutation-budget -1] [--quorum-metabolism 0|1 --quorum-eta-percent 100..140 --corpse-field 0|1 --bilateral-sensing 0|1 --resource-thermostat 0|1 --population-pi 0|1] [--initial-weight-percent 100..400 --initial-nutrient -1..4096 --founder-memory-percent 0..25 --flow-relax-percent 0..20 --energy-gated-turnover 0|1 --division-threshold 1..4096 --coarse-diffusion-divisor 0|4..128 --nutrient-diffusion-divisor 4..128 --emission-units 1..256 --emission-cost-divisor 1..256 --relative-sensing 0|1 --effort-metabolism 0|1] [--food-particles 0|1 --predation 0|1 --food-spawn-permille 0..1000 --food-energy 1..4096 --food-decay 1..4096 --food-efficiency-percent 0..100 --predation-ratio-percent 101..1000 --predation-efficiency-percent 0..100] [--predation-lineage-diagnostics] [--legacy-live-readback] [--full-cell-layout] [--compact-cell-layout] [--gpu-profile] [--legacy-submit] [--ungrouped-live] [--hash-genomes] [--final-only-files] [--stream-port PORT --analysis-min-ms N --analysis-on-demand --live-telemetry --no-report-file --record-snapshots] [--native-observation --native-width N --native-height N --native-fps N --native-color 0..5 --native-format rgba|jpeg --native-quality 1..100 --native-supersample --native-force]");
        return;
    }
    let o = parse().unwrap_or_else(|e| panic!("{e}"));
    assert!(
        o.adapters.iter().all(|&i| i < adapters.len()),
        "adapter missing; run --list-adapters"
    );
    fs::create_dir_all(&o.out).unwrap();
    let mut stream = if o.stream_port == 0 {
        None
    } else {
        let mut s = TcpStream::connect(("127.0.0.1", o.stream_port)).expect("manager frame stream");
        s.set_nodelay(true).unwrap();
        s.set_write_timeout(Some(Duration::from_secs(if o.video_every!=0 {300}else{10}))).unwrap();
        let token = env::var("FLUTTER_STREAM_TOKEN").expect("stream token");
        s.write_all(token.as_bytes()).unwrap();
        Some(s)
    };
    let write_files = o.stream_port == 0 || o.record_snapshots;
    let mut analysis_bytes = 0u64;
    let mut analysis_binary_bytes = 0u64;
    let mut wire_bytes = 0u64;
    let mut disk_bytes = 0u64;
    let mut last_analysis: Option<Instant> = None;
    // One device per distinct adapter; repeated indices share a device, but not world buffers.
    let mut devices: HashMap<usize, Arc<Gpu>> = HashMap::new();
    for &index in &o.adapters {
        devices
            .entry(index)
            .or_insert_with(|| Arc::new(Gpu::new(&adapters[index], &o)));
    }
    let adapter = format!("{:?}", adapters[o.adapters[0]].get_info());
    let (start_tick, c, mut w, f, feed_state) = if let Some(path) = &o.resume {
        assert!(
            o.adapters.iter().all(|a| *a == o.adapters[0]),
            "restore requires one adapter"
        );
        checkpoint::load(path, &o, &adapter, &devices[&o.adapters[0]]).expect("restore world A")
    } else {
        let (c, w, f) = initial_state(&o);
        (0, c, w, f, Vec::new())
    };
    if o.banked() {
        bank::initialize(&o, &mut w).expect("frozen genome bank");
    }
    w.resize(o.device_genomes() as usize * o.genome_stride(), 0.);
    let bank_hashes: Vec<_> = if o.banked() {
        w.chunks_exact(o.genome_stride())
            .take(o.genome_groups as usize)
            .map(bank::fingerprint)
            .collect()
    } else {
        Vec::new()
    };
    let mut worlds = Vec::new();
    let mut intervention = Intervention {
        scope: match o.target_mode {
            2 => "cohort",
            3 => "world",
            _ => "individual",
        },
        bank_changes: vec![],
        kind: o.perturb.clone(),
        slot: o.slot,
        requested_delta: o.delta,
        before: 0.0,
        after: 0.0,
        before_bits: "00000000".into(),
        after_bits: "00000000".into(),
        scheduled_tick: o.intervention_tick,
        applied_tick: None,
        weight_index: o.weight_index,
        resolved_weight_index: o.resolved_weight(),
        target_born: None,
        status: if o.perturb == "none" {
            "no-op"
        } else {
            "scheduled"
        },
    };
    for (i, &index) in o.adapters.iter().enumerate() {
        worlds.push(World::new(
            devices[&index].clone(),
            &o,
            ["A — control", "B — perturbation", "C — no-op twin"][i],
            &c,
            &w,
            &f,
        ));
    }
    if !feed_state.is_empty(){for world in &worlds{world.gpu.queue.write_buffer(&world.feeding.as_ref().expect("feeding restore").state,0,bytemuck::cast_slice(&feed_state));}}
    drop(feed_state);
    drop(c);
    drop(w);
    drop(f);
    // Native observation is a sibling of the existing per-cell path: it consumes the same
    // authoritative `live` GPU projection and never writes simulation buffers.
    let native_requested = o.native_observation;
    let mut native_format = native::FrameFormat::parse(&o.native_format)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut native_fps = o.native_fps;
    let mut native_width = o.native_width;
    let mut native_height = o.native_height;
    let mut native_quality = o.native_quality;
    let mut native_control_sequence = 0u64;
    let mut native: Vec<native::NativeRenderer> = Vec::new();
    let mut native_failure = None;
    if native_requested {
        let style = native::RenderStyle {
            color_mode: o.native_color,
            neural_gain: o.native_neural_gain,
            supersample: o.native_supersample,
            reference_population: o.initial,
            ..Default::default()
        };
        let (identity_offset, action_offset) = o.native_projection_offsets();
        for world in &worlds {
            match native::NativeRenderer::new(
                Arc::clone(&world.gpu.device),
                Arc::clone(&world.gpu.queue),
                o.cap,
                o.grid,
                identity_offset,
                o.cell_stride() as u32 / 4,
                action_offset,
                o.native_fields != 0,
                o.polar_signals != 0,
                o.cic != 0,
                o.native_width,
                o.native_height,
                style,
                native_format,
                o.native_quality,
            ) {
                Ok(renderer) => native.push(renderer),
                Err(error) => { native_failure = Some(error); break; }
            }
        }
    }
    let native_mode = native_requested && native.len() == worlds.len();
    if !native_mode && native_requested {
        eprintln!("Native renderer initialization failed; using the legacy observation renderer: {}",
            native_failure.as_deref().unwrap_or("incomplete renderer set"));
        native.clear();
    }
    let backend_tmp = o.out.join("native.backend.tmp");
    let backend = if !native_mode { "legacy".to_string() }
        else if native.iter().any(|r| r.uses_indirect()) {
            format!("native:{}",native.iter().map(|r| if r.uses_indirect() {"indirect"} else {"direct"}).collect::<Vec<_>>().join(","))
        } else { "native".to_string() };
    if fs::write(&backend_tmp, backend).is_ok() {
        let _ = fs::rename(backend_tmp, o.out.join("native.backend"));
    }
    let mut native_cadence = vec![native_transport::Cadence::default(); native.len()];
    let mut native_viewer_lease = NativeViewerLease::new();
    let mut native_publisher = if native_mode && stream.is_some() && o.video_every==0 { native_transport::Publisher::connect() } else { None };
    let mut native_bytes = 0u64;
    let mut native_frames = 0u64;
    let mut native_published = 0u64;
    let telemetry: Vec<_> = if o.live_telemetry && stream.is_some() { worlds.iter().map(|w| telemetry::Reduction::new(w,&o)).collect() } else { Vec::new() };
    let mut last_telemetry: Option<Instant> = None;
    let mut telemetry_bytes=0u64;
    let mut telemetry_samples=0u64;
    let mut telemetry_seconds=0.0f64;
    let mut trace = Trace::default();
    // Group only worlds that share a device. Each world has private uniform and storage buffers.
    // Per-world compute pass order remains identical, with the same tick written before submission.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, world) in worlds.iter().enumerate() {
        if let Some(g) = groups
            .iter_mut()
            .find(|g| !o.legacy_submit && Arc::ptr_eq(&worlds[g[0]].gpu, &world.gpu))
        {
            g.push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    let mut submission_count = 0u64;
    let mut analysis_cpu = 0.0f64;
    let start = Instant::now();
    let mut paused_time = std::time::Duration::ZERO;
    let mut all_match = true;
    let mut visual = view_settings(&o.out);
    let mut step_opt=o.clone();
    let mut field_mask_request=0u32;
    let mut field_view=field_view::Stream::default();
    let mut field_stream_bytes=0u64;
    let mut checked = Instant::now();
    let mut last_live: Option<Instant> = None;
    let mut latency = Vec::new();
    let mut live_publish_age = Vec::new();
    let mut live_skipped = 0u64;
    let mut max_pending_live = 0usize;
    let mut analysis_stream_bytes = 0u64;
    let analysis_request = o.out.join("analysis.request");
    let mut requested_analysis = false;
    let mut manual_analysis_count = 0u64;
    let interactive_queue_ticks = o.interactive_queue_ticks.clamp(1, 32);
    let mut analytical_latency = Vec::new();
    let mut pending_live = VecDeque::new();
    let mut live_schedule_seconds = 0.0f64;
    let mut perf = [0.0f64; 4];
    let mut counts = [0u64; 4];
    // A finite u32 safety horizon avoids slot IDs, counters and tick arithmetic wrapping.
    let video=o.video_every!=0;
    let horizon = if video { video_feed::horizon(start_tick,o.video_every,o.video_frames).expect("video tick horizon") } else if o.ticks == 0 { 2_147_483_647 } else { o.ticks };
    let mut final_tick = 0;
    let pause = o.out.join("pause.request");
    let stop = o.out.join("stop.request");
    let mut stop_requested = stop.exists();
    let mut pausing = pause.exists();
    let mut submitted = start_tick;
    let mut applied_field_mask=ALL_RUNTIME_FIELDS;
    let mut native_control_checked = Instant::now();
    let mut field_events=Vec::<(u32,u32)>::new();
    let mut dropped_field_events=0u32;
    for tick in start_tick..=horizon {
        final_tick = tick;
        let tick_start = Instant::now();
        let native_viewer_active = native_mode && native_viewer_lease.active(&o.out, &o.native_run_id);
        let control_poll=tick==start_tick || checked.elapsed().as_millis()>=50;
        if !native.is_empty() && (tick == start_tick || native_control_checked.elapsed() >= Duration::from_millis(NATIVE_CONTROL_POLL_INTERVAL_MS)) {
            native_commands(&mut native, &o.out, o.grid, &o.native_run_id,
                &mut native_control_sequence, &mut native_fps, &mut native_width,
                &mut native_height, &mut native_format, &mut native_quality);
            native_control_checked = Instant::now();
        }
        if control_poll {
            visual = view_settings(&o.out);
            if stream.is_some(){
                field_mask_request=field_view::request_mask(&o.out,"fields.view",0,0x1ffff);
                if o.live_field_control(){step_opt.field_mask=field_view::simulation_mask(&o);}
            }
            stop_requested = stop.exists();
            pausing = pause.exists();
            // Coalesced, explicit detailed snapshot request from the local manager.
            if o.stream_port != 0 && fs::remove_file(&analysis_request).is_ok() { requested_analysis = true; }
            checked = Instant::now();
        }
        let ending = tick == horizon || stop_requested;
        // Never cross an observation, intervention, control or queue drain.
        // Interactive and rate-limited runs keep single-step responsiveness.
        let early_sample = tick
            .checked_sub(o.intervention_tick)
            .is_some_and(|dt| o.perturb != "none" && [0, 1, 2, 4, 8, 16, 32, 64].contains(&dt));
        if tick > submitted {
            if tick - submitted < o.batch
                && !ending
                && !pausing
                && !early_sample
                && tick % o.every != 0
                && tick % 32 != 0
                && visual == (0, 0)
                && !o.legacy_submit
                && o.stream_port == 0
            {
                continue;
            }
            let t = Instant::now();
            for group in &groups {
                submit_steps(&worlds, group, &step_opt, submitted, tick);
                submission_count += 1;
            }
            perf[0] += t.elapsed().as_secs_f64();
            counts[0] += u64::from(tick - submitted);
            if step_opt.field_mask!=applied_field_mask {
                // The first step in this submission changes the intervention mask.
                if field_events.len()<1024 {field_events.push((submitted+1,step_opt.field_mask));}else{dropped_field_events=dropped_field_events.saturating_add(1);}
            }
            submitted = tick;
            applied_field_mask=step_opt.field_mask;
        }
        if tick == o.intervention_tick && o.perturb != "none" && worlds.len() == 3 {
            let (pre_snapshots, _) = snapshot_all(&worlds, &o, false);
            let a = &pre_snapshots[0];
            let b = &pre_snapshots[1];
            let c = &pre_snapshots[2];
            let equal = a.cell_bytes == b.cell_bytes
                && a.cell_bytes == c.cell_bytes
                && a.field_bytes == b.field_bytes
                && a.field_bytes == c.field_bytes;
            trace.pre_intervention_equal = Some(equal);
            if equal && o.verify_weights {
                let mut check = o.clone();
                check.perturb = "none".into();
                assert_eq!(
                    final_genomes(&worlds, &check).0,
                    Some(true),
                    "genomes differ before intervention"
                );
            }
            if !equal {
                all_match = false;
                intervention.status = "pre-intervention mismatch";
                eprintln!("PRE-INTERVENTION MISMATCH at tick {tick}");
            } else {
                apply_intervention(&o, &worlds, &mut intervention, tick);
            }
        }
        if !video && control_poll && stream.is_some(){video_feed::checkpoint_request(&o,&worlds,tick,&adapter,applied_field_mask);}
        if video && video_feed::due(start_tick,tick,o.video_every){
            video_feed::send(&worlds,&o,tick,&mut field_view,&mut stream).expect("ordered video frame");
        }
        let early = early_sample;
        // Keep all scientific/headless and matched-world samples. Single-world live
        // observation can omit periodic detailed snapshots without changing ticks.
        let on_demand = o.analysis_on_demand && stream.is_some() && !write_files && worlds.len() == 1;
        let routine = tick == start_tick
            || !on_demand && tick % o.every == 0
                && last_analysis.map_or(true, |t| {
                    t.elapsed() >= Duration::from_millis(o.analysis_min_ms as u64)
                });
        // Native observation suppresses unsolicited detailed samples, not explicit recording.
        // Explicit analysis requests and terminal/pause-boundary snapshots remain available.
        if !video && (requested_analysis || (native_mode && (ending || pausing || (write_files && (routine || early))))
            || (!native_mode && (routine || ending || early || pausing))) {
            if requested_analysis { manual_analysis_count += 1; requested_analysis = false; }
            let profile_start = Instant::now();
            let (snapshots, readback_ms) = snapshot_all(&worlds, &o, o.predation_lineage_diagnostics && ending);
            if analytical_latency.len() < 4096 {
                analytical_latency.extend(readback_ms.into_iter().take(4096 - analytical_latency.len()));
            }
            perf[1] += profile_start.elapsed().as_secs_f64();
            counts[1] += 1;
            for snapshot in &snapshots {
                assert_eq!(
                    o.initial as u64 + snapshot.births + snapshot.immigrants,
                    snapshot.population as u64 + snapshot.deaths,
                    "population accounting mismatch"
                );
            } // Small validation runs check that GPU projection agrees byte-for-byte with authoritative state.
            if o.verify_weights && o.cap <= 1024 && (tick == 0 || ending) {
                // Check the entire FLV2 wire, including device grouping and world order.
                let mut grouped = o.clone();
                grouped.legacy_live = false;
                grouped.ungrouped_live = false;
                let mut reference = o.clone();
                reference.legacy_live = true;
                reference.ungrouped_live = true;
                assert_eq!(
                    live_frame(&worlds, &grouped, tick),
                    live_frame(&worlds, &reference, tick),
                    "grouped live wire mismatch at tick {tick}"
                );
                for (w, snapshot) in worlds.iter().zip(&snapshots) {
                    let packed = w.gpu.read_many(
                        &[(&w.live, 0, o.cap as u64 * o.live_stride() as u64)],
                        Some((&w.live_bind, o.cap)),
                    );
                    for (raw, compact) in snapshot
                        .cell_bytes
                        .chunks_exact(CELL_CANONICAL_BYTES)
                        .zip(packed.chunks_exact(o.live_stride()))
                    {
                        let expected = pack_legacy(&bytemuck::pod_read_unaligned::<Cell>(raw));
                        let actual: [u32; 20] = bytemuck::pod_read_unaligned(&compact[..80]);
                        if o.developmental_controller==1 {
                            let expected_id=pack_identity(&bytemuck::pod_read_unaligned::<Cell>(raw),o.hidden_size);
                            let actual_id:[u32;4]=bytemuck::pod_read_unaligned(&compact[80..]);
                            assert_eq!(actual_id,expected_id,"identity projection mismatch");
                        }
                        assert_eq!(actual, expected, "live projection mismatch at tick {tick}");
                    }
                }
            }
            let twin = (snapshots.len() == 3).then(|| {
                snapshots[0].cell_bytes == snapshots[2].cell_bytes
                    && snapshots[0].field_bytes == snapshots[2].field_bytes
            });
            if twin == Some(false) {
                all_match = false;
                eprintln!("CONTROL DIVERGED at tick {tick}");
            }
            if snapshots.len() == 3
                && (o.perturb == "none" || tick < o.intervention_tick)
                && (snapshots[0].cell_bytes != snapshots[1].cell_bytes
                    || snapshots[0].field_bytes != snapshots[1].field_bytes)
            {
                all_match = false;
                eprintln!("NO-OP B DIVERGED at tick {tick}");
            }
            trace.observe(&snapshots, &intervention, tick);
            let (genomes, ab_genomes, genome_hash) = if ending {
                final_genomes(&worlds, &o)
            } else {
                (None, None, None)
            };
            trace.ab_genomes_equal_final = ab_genomes;
            if genomes == Some(false) {
                all_match = false;
            }
            let secs = start.elapsed().saturating_sub(paused_time).as_secs_f64();
            let frame = Frame {
                founding_bank_hashes: &bank_hashes,
                model: if o.developmental_controller==1 || o.developmental_lifecycle==1 {
                    "NPF-WGPU-24-development"
                } else if o.banked() {
                    "NPF-WGPU-15-bank"
                } else if o.medium_flow != 0 {
                    "NPF-WGPU-14-flow"
                } else if o.daughter_noise < 0 {
                    "NPF-WGPU-14"
                } else {
                    "NPF-WGPU-14-memory"
                },
                tick,
                grid: o.grid,
                seed: o.seed,
                elapsed_seconds: secs,
                wall_ticks_per_second: (tick - start_tick) as f64 / secs.max(1e-9),
                control_matches_twin: twin,
                genomes_match_at_final: genomes,
                final_genome_hash: genome_hash,
                density_distance: (snapshots.len() == 3)
                    .then(|| distance(&snapshots[0].density, &snapshots[1].density)),
                resource_distance: (snapshots.len() == 3)
                    .then(|| distance(&snapshots[0].resources, &snapshots[1].resources)),
                intervention: &intervention,
                trace: &trace,
                worlds: &snapshots,
            };
            let analysis_start = Instant::now();
            let save_frame = write_files && (!o.final_only_files || ending);
            if stream.is_some() {
                let bytes = analysis_wire::encode(&frame);
                analysis_binary_bytes += bytes.len() as u64;
                publish(&mut stream, 1, &bytes).expect("publish analytical frame");
                wire_bytes += bytes.len() as u64 + 5;
                analysis_stream_bytes += bytes.len() as u64 + 5;
                if !telemetry.is_empty() {
                    let totals:Vec<_>=snapshots.iter().map(telemetry::Totals::from_snapshot).collect();

                    let packet=serde_json::to_vec(&serde_json::json!({"tick":tick,"active_seconds":start.elapsed().saturating_sub(paused_time).as_secs_f64(),"worlds":totals,"field_mask":applied_field_mask})).unwrap();
                    publish(&mut stream,3,&packet).expect("publish telemetry");
                    telemetry_bytes+=packet.len() as u64+5; wire_bytes+=packet.len() as u64+5; telemetry_samples+=1; last_telemetry=Some(Instant::now());
                }
            }
            // JSON files remain the scientific export / offline compatibility format.
            if save_frame {
                let bytes = serde_json::to_vec(&frame).unwrap();
                analysis_bytes += bytes.len() as u64;
                {
                    disk_bytes += bytes.len() as u64;
                    let temp = o.out.join("latest.tmp");
                    fs::write(&temp, &bytes).unwrap(); // Windows readers/antivirus can briefly hold a destination handle. Retry
                                                       // replacement without deleting the last committed snapshot.
                    let dest = o.out.join("latest.json");
                    let mut tries = 0;
                    loop {
                        match fs::rename(&temp, &dest) {
                            Ok(()) => break,
                            Err(e)
                                if cfg!(windows)
                                    && tries < 40
                                    && (e.kind() == std::io::ErrorKind::PermissionDenied
                                        || matches!(e.raw_os_error(), Some(32 | 33))) =>
                            {
                                tries += 1;
                                std::thread::sleep(std::time::Duration::from_millis(25));
                            }
                            Err(e) => panic!("snapshot commit failed: {e}"),
                        }
                    }
                }
            }
            last_analysis = Some(Instant::now());
            if write_files || (ending && !o.no_report_file) {
                let mut summary = serde_json::json!({"tick":tick,"intervention":&intervention,"trace":&trace,"population":snapshots.iter().map(|s|s.population).collect::<Vec<_>>(),"generation":snapshots.iter().map(|s|s.generations).collect::<Vec<_>>(),"mean_generation":snapshots.iter().map(|s|s.mean_generation).collect::<Vec<_>>(),"mean_age":snapshots.iter().map(|s|s.mean_age).collect::<Vec<_>>(),"births":snapshots.iter().map(|s|s.births).collect::<Vec<_>>(),"deaths":snapshots.iter().map(|s|s.deaths).collect::<Vec<_>>(),"immigrants":snapshots.iter().map(|s|s.immigrants).collect::<Vec<_>>(),"immigration_energy":snapshots.iter().map(|s|s.immigration_energy).collect::<Vec<_>>(),"lineages":snapshots.iter().map(|s|s.lineages).collect::<Vec<_>>(),"total_energy":snapshots.iter().map(|s|s.total_energy).collect::<Vec<_>>(),"field_energy":snapshots.iter().map(|s|s.field_energy).collect::<Vec<_>>(),"food_energy":snapshots.iter().map(|s|s.food_energy).collect::<Vec<_>>(),"kills":snapshots.iter().map(|s|s.kills).collect::<Vec<_>>(),"grazes":snapshots.iter().map(|s|s.grazes).collect::<Vec<_>>(),"reserve_energy":snapshots.iter().map(|s|s.reserve_energy).collect::<Vec<_>>(),"corpse_units":snapshots.iter().map(|s|s.corpse_units).collect::<Vec<_>>(),"density_signature":snapshots.iter().map(|s|density_signature(&s.density,o.grid)).collect::<Vec<_>>(),"hashes":snapshots.iter().map(|s|&s.state_hash).collect::<Vec<_>>(),"control_matches_twin":twin,"genomes_match_at_final":genomes,"density_distance":frame.density_distance,"resource_distance":frame.resource_distance,"wall_ticks_per_second":frame.wall_ticks_per_second});
                // Compact headless sample for offline morphology. No additional GPU readback.
                if snapshots.len() == 1 {
                    summary["morphology_points"] = serde_json::json!(snapshots[0]
                        .points
                        .iter()
                        .map(|p| (p.slot, p.born, p.x, p.y, p.vx, p.vy, p.founder))
                        .collect::<Vec<_>>());
                }
                println!("{summary}");
            }
            analysis_cpu += analysis_start.elapsed().as_secs_f64();
        }
        // Low-frequency, read-only totals do not serialize individual cells or fields.
        if !telemetry.is_empty() && last_telemetry.map_or(true,|t|t.elapsed()>=Duration::from_secs(1)) {
            let started=Instant::now();
            let totals:Vec<_>=telemetry.iter().zip(&worlds).map(|(r,w)|r.sample(w)).collect();

            let packet=serde_json::to_vec(&serde_json::json!({"tick":tick,"active_seconds":start.elapsed().saturating_sub(paused_time).as_secs_f64(),"worlds":totals,"field_mask":applied_field_mask})).unwrap();
            publish(&mut stream,3,&packet).expect("publish telemetry");
            telemetry_bytes+=packet.len() as u64+5; wire_bytes+=packet.len() as u64+5; telemetry_samples+=1;
            telemetry_seconds+=started.elapsed().as_secs_f64();last_telemetry=Some(Instant::now());
        }
        // Retire completed samples immediately instead of waiting for two newer samples.
        // FIFO order preserves the original sample ordering, including grouped devices.
        while pending_live.front_mut().is_some_and(|p: &mut PendingLiveFrame<'_>| p.ready()) {
            publish_pending_live(pending_live.pop_front().unwrap(), &worlds, &o, &mut stream,
                &mut perf, &mut counts, &mut latency, &mut live_publish_age, &mut wire_bytes, &mut disk_bytes);
        }
        if !video && visual.0 > 0 && !native_mode
            && (tick == start_tick || ending || pausing
                || last_live.map_or(true, |t| t.elapsed().as_secs_f64() >= 1.0 / visual.0 as f64))
        {
            // Never drop a terminal or pause-boundary observation. Ordinary live samples
            // may be skipped when both staging entries are occupied; physics never skips.
            if pending_live.len() >= 2 && (ending || pausing) {
                publish_pending_live(pending_live.pop_front().unwrap(), &worlds, &o, &mut stream,
                    &mut perf, &mut counts, &mut latency, &mut live_publish_age, &mut wire_bytes, &mut disk_bytes);
            }
            if pending_live.len() < 2 {
                let scheduled = Instant::now();
                pending_live.push_back(begin_live_frame(&worlds, &o, tick));
                live_schedule_seconds += scheduled.elapsed().as_secs_f64();
                max_pending_live = max_pending_live.max(pending_live.len());
            } else { live_skipped += 1; }
            last_live = Some(Instant::now());
        }
        // Native presentation path: no per-cell readback, no browser reconstruction. The GPU
        // renders directly from the authoritative cell state into an offscreen target and
        // only the finished image is staged. Independent camera/FPS changes never touch a tick.
        if !native.is_empty() && !video {
            // Retire completions before checking the next frame's admission gate.
            for (i, r) in native.iter_mut().enumerate() {
                if let Some(frame) = r.poll_frame() {
                    let (bytes,count)=native_transport::publish(&mut stream,native_publisher.as_ref(),frame,i);
                    native_bytes += bytes; native_published += count;
                }
            }
            let wanted = o.native_force || (native_viewer_active && visual.0 > 0) || ending || pausing;
            // Independent per-world admission: a full staging ring in one world must
            // neither consume its next deadline nor stall another world's renderer.
            let forced = tick == start_tick || ending || pausing;
            for (i,r) in native.iter_mut().enumerate() {
                let now=Instant::now();
                if wanted && (forced || native_cadence[i].due(now,native_fps)) && r.can_begin_frame() {
                    if r.begin_frame(&worlds[i].cells,&worlds[i].field,tick,submitted).is_some() {
                        native_frames+=1;
                        native_cadence[i].mark(now,native_fps,native_control_sequence,tick,forced);
                    }
                }
            }
        }
        if !video && stream.is_some() && (!native_mode || field_mask_request != 0) {
            let bytes=field_view.service(&worlds,&o,&mut stream,tick,if visual.0>0 || native_mode {field_mask_request}else{0},ending||pausing);
            field_stream_bytes+=bytes; wire_bytes+=bytes;
        }
        if pausing && pause.exists() && !ending {
            while let Some(pending) = pending_live.pop_front() {
                publish_pending_live(
                    pending,
                    &worlds,
                    &o,
                    &mut stream,
                    &mut perf,
                    &mut counts,
                    &mut latency,
                    &mut live_publish_age,
                    &mut wire_bytes,
                    &mut disk_bytes,
                );
            }
            for gpu in devices.values() {
                gpu.device.poll(wgpu::Maintain::Wait);
            }
            let ack = o.out.join("paused.ack");
            fs::write(&ack, tick.to_string()).unwrap();
            let pause_start = Instant::now();
            let mut paused_checked = Instant::now();
            let mut paused_control_checked = Instant::now();
            for cadence in &mut native_cadence { cadence.invalidate_control(); }
            let mut paused_native_visible = false;
            while pause.exists() && !o.out.join("stop.request").exists() {
                if !native.is_empty() && paused_control_checked.elapsed() >= Duration::from_millis(NATIVE_CONTROL_POLL_INTERVAL_MS) {
                    native_commands(&mut native, &o.out, o.grid, &o.native_run_id,
                        &mut native_control_sequence, &mut native_fps, &mut native_width,
                        &mut native_height, &mut native_format, &mut native_quality);
                    paused_control_checked = Instant::now();
                }
                if paused_checked.elapsed() >= Duration::from_millis(50) {
                    visual = view_settings(&o.out);
                    if stream.is_some(){
                        if !video {video_feed::checkpoint_request(&o,&worlds,tick,&adapter,applied_field_mask);}
                        let mask=field_view::request_mask(&o.out,"fields.view",0,0x1ffff);
                        let bytes=field_view.service(&worlds,&o,&mut stream,tick,if visual.0>0 || native_mode {mask}else{0},false);
                        field_stream_bytes+=bytes;wire_bytes+=bytes;
                    }
                    paused_checked = Instant::now();
                }
                for (i, renderer) in native.iter_mut().enumerate() {
                    if let Some(frame) = renderer.poll_frame() {
                        let (bytes,count)=native_transport::publish(&mut stream,native_publisher.as_ref(),frame,i);
                        native_bytes += bytes; native_published += count;
                    }
                }
                let visible = !native.is_empty() && !video && (o.native_force
                    || (visual.0 > 0 && native_viewer_lease.active(&o.out, &o.native_run_id)));
                if visible && !paused_native_visible {
                    for cadence in &mut native_cadence { cadence.invalidate_control(); }
                }
                paused_native_visible=visible;
                // Changed camera/style and the recovery heartbeat are independent of TPS.
                if visible {
                    for (i,renderer) in native.iter_mut().enumerate() {
                        let now=Instant::now();let cadence=&mut native_cadence[i];
                        if (cadence.dirty(native_control_sequence) || cadence.heartbeat(now))
                            && cadence.due(now,native_fps) && renderer.can_begin_frame() {
                            if renderer.begin_frame(&worlds[i].cells,&worlds[i].field,tick,submitted).is_some() {
                                native_frames+=1;cadence.mark(now,native_fps,native_control_sequence,tick,true);
                            }
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if o.live_field_control(){step_opt.field_mask=field_view::simulation_mask(&o);}
            paused_time += pause_start.elapsed();
            let _ = fs::remove_file(ack);
            visual = view_settings(&o.out);
            pausing = false;
            stop_requested = stop.exists();
        }
        // Headless batching retains its old 32-tick drain; live view bounds queue depth
        // to a much smaller window. Submission/pass order is unchanged.
        let drain_ticks = if visual.0 > 0 { interactive_queue_ticks } else { 32 };
        if tick % drain_ticks == 0 {
            let t = Instant::now();
            for gpu in devices.values() {
                gpu.device.poll(wgpu::Maintain::Wait);
            }
            perf[3] += t.elapsed().as_secs_f64();
            counts[3] += 1;
            // A drain also completes preceding map callbacks. Publish before any
            // rate-limit sleep rather than holding a ready frame another tick.
            if !video {
                for (i, renderer) in native.iter_mut().enumerate() {
                    if !renderer.has_pending() { continue; }
                    if let Some(frame) = renderer.poll_frame() {
                        let (bytes,count)=native_transport::publish(&mut stream,native_publisher.as_ref(),frame,i);
                        native_bytes += bytes; native_published += count;
                    }
                }
            }
            while pending_live.front_mut().is_some_and(|p: &mut PendingLiveFrame<'_>| p.ready()) {
                publish_pending_live(pending_live.pop_front().unwrap(), &worlds, &o, &mut stream,
                    &mut perf, &mut counts, &mut latency, &mut live_publish_age, &mut wire_bytes, &mut disk_bytes);
            }
        }
        if ending {
            break;
        }
        if visual.1 > 0 {
            let period = std::time::Duration::from_secs_f64(1.0 / visual.1 as f64);
            let deadline = tick_start + period;
            if native.is_empty() || video || !(o.native_force || (native_viewer_active && visual.0 > 0)) {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            } else {
                // Rate limiting is a simulation policy, not a presentation stall.
                // Retire maps and admit a newly committed tick or changed camera/style
                // when a presentation deadline lands between simulation ticks.
                // No extra physics, duplicate unchanged images,
                // concurrent buffer mutation, unbounded queue, or full-world pixel snapshot.
                while Instant::now() < deadline {
                    if native_control_checked.elapsed() >= Duration::from_millis(NATIVE_CONTROL_POLL_INTERVAL_MS) {
                        native_commands(&mut native, &o.out, o.grid, &o.native_run_id,
                            &mut native_control_sequence, &mut native_fps, &mut native_width,
                            &mut native_height, &mut native_format, &mut native_quality);
                        native_control_checked = Instant::now();
                    }
                    for (i, renderer) in native.iter_mut().enumerate() {
                        if let Some(frame) = renderer.poll_frame() {
                            let (bytes,count)=native_transport::publish(&mut stream,native_publisher.as_ref(),frame,i);
                            native_bytes += bytes; native_published += count;
                        }
                    }
                    for (i,renderer) in native.iter_mut().enumerate() {
                        let now=Instant::now();let cadence=&mut native_cadence[i];
                        if cadence.changed(native_control_sequence,tick) && cadence.due(now,native_fps) && renderer.can_begin_frame() {
                            if renderer.begin_frame(&worlds[i].cells,&worlds[i].field,tick,submitted).is_some() {
                                native_frames+=1;cadence.mark(now,native_fps,native_control_sequence,tick,false);
                            }
                        }
                    }
                    let quantum = if native.iter().any(|renderer| renderer.has_pending()) { 2 } else { 5 };
                    let now = Instant::now();
                    let mut wait = deadline.saturating_duration_since(now).min(Duration::from_millis(quantum));
                    for cadence in &native_cadence {
                        if cadence.changed(native_control_sequence,tick) {
                            let left = cadence.remaining(now,native_fps);
                            // A due but full ring waits for map retirement. Avoid busy polling.
                            if !left.is_zero() { wait = wait.min(left); }
                        }
                    }
                    std::thread::sleep(wait);
                }
            }
        }
    }
    while let Some(pending) = pending_live.pop_front() {
        publish_pending_live(
            pending,
            &worlds,
            &o,
            &mut stream,
            &mut perf,
            &mut counts,
            &mut latency,
            &mut live_publish_age,
            &mut wire_bytes,
            &mut disk_bytes,
        );
    }
    let bytes=field_view.finish(&mut stream);field_stream_bytes+=bytes;wire_bytes+=bytes;
    for gpu in devices.values() {
        gpu.finish_profile_readbacks();
        gpu.device.poll(wgpu::Maintain::Wait);
    }
    // Retire in-flight native frames at terminal boundaries without extending the tick horizon.
    for _ in 0..32 {
        let mut any = false;
        for (i, r) in native.iter_mut().enumerate() {
            // A saturated staging ring may have rejected the terminal frame. Retry
            // against the unchanged final state after earlier maps retire.
            if !video && native_cadence[i].tick != Some(final_tick) && r.can_begin_frame() {
                if r.begin_frame(&worlds[i].cells,&worlds[i].field,final_tick,submitted).is_some() {
                    native_frames+=1;
                    native_cadence[i].mark(Instant::now(),native_fps,native_control_sequence,final_tick,true);
                }
            }
            any |= r.has_pending() || (!video && native_cadence[i].tick != Some(final_tick));
            if let Some(frame) = r.poll_frame() {
                let (bytes,count)=native_transport::publish(&mut stream,native_publisher.as_ref(),frame,i);
                native_bytes += bytes; native_published += count;
            }
        }
        if !any { break; }
        std::thread::sleep(Duration::from_millis(4));
    }
    let mut native_transfer_drops=0u64;
    if let Some(mut publisher)=native_publisher.take(){let stats=publisher.finish();native_bytes+=stats.bytes;native_published+=stats.frames;native_transfer_drops=stats.dropped;}
    if let Some(path) = &o.save {
        checkpoint::save(path, &o, &worlds[0], final_tick, &adapter).expect("save world A");
    }
    if let Some(path)=&o.evaluation_map {evaluation_map::save(path,&worlds[0],&o,final_tick).expect("save GPU evaluation map");}
    // Pure exploration does not need to assemble or write a diagnostic report.
    if o.no_report_file {
        if !all_match { std::process::exit(2); }
        return;
    }
    let live_ms = percentiles(&mut latency);
    let analytics_ms = percentiles(&mut analytical_latency);
    let publish_age_ms = percentiles(&mut live_publish_age);
    let wall_seconds = start.elapsed().saturating_sub(paused_time).as_secs_f64();
    let gpu_buffer_bytes = worlds.iter().map(World::allocated_bytes).sum::<u64>()+telemetry.iter().map(telemetry::Reduction::bytes).sum::<u64>()+field_view.bytes();
    let gpu_staging_bytes = devices
        .values()
        .map(|gpu| gpu.staging_allocated_bytes())
        .sum::<u64>();
    let gpu_profiles: Vec<_> = devices
        .iter()
        .map(|(&adapter_index, gpu)| {
            serde_json::json!({"adapter_index":adapter_index,
            "genome_shards_per_world":if gpu.weight_shard_floats==u32::MAX {1} else {GENOME_SHARDS},
            "genome_shard_bytes":gpu.weight_shard_bytes,
            "genome_shader_shard_floats":gpu.weight_shard_floats,
            "profile":gpu.profile_json(o.gpu_profile, o.profile_start_tick)})
        })
        .collect();
    let report = serde_json::json!({
        "requested_batch":o.batch,"ticks":final_tick,"configured_ticks":o.ticks,
        "worlds":worlds.len(),"capacity":o.cap,"wall_seconds":wall_seconds,
        "wall_ticks_per_second":(final_tick-start_tick) as f64 / wall_seconds.max(1e-9),
        "cpu_wall_stage_seconds":{"submit":perf[0],"analytics_read_and_decode":perf[1],
            "live_map_pack_and_publish":perf[2],"live_schedule":live_schedule_seconds,
            "queue_backpressure":perf[3]},
        "counts":counts,"telemetry_samples":telemetry_samples,"telemetry_stream_bytes":telemetry_bytes,"telemetry_wall_seconds":telemetry_seconds,"field_stream_bytes":field_stream_bytes,"field_mask_events":field_events,"field_mask_events_dropped":dropped_field_events,
        "live_readback_latency_ms_p50_p95_p99":live_ms,
        "live_ms_first_4096_p50_p95_p99":live_ms,
        "analytical_readback_latency_ms_p50_p95_p99":analytics_ms,
        "live_readback_groups_per_sample":if o.legacy_live||o.ungrouped_live{worlds.len()}else{devices.len()},
        "live_bytes_per_slot":o.live_stride(),
        "live_readback_source_bytes_per_slot":if o.legacy_live{o.cell_stride()}else{o.live_stride()},
        "gpu_cell_record_bytes_per_slot":o.cell_stride(),
        "gpu_cell_layout":if o.compact_cells(){format!("compact-H{}",o.hidden_size)}else{"full-H64".to_owned()},
        "device_genome_entries":o.device_genomes(),"genome_entries":o.genome_slots(),"cohort_sizes":o.cohort_sizes(),"frozen_bank":o.banked(),
        "canonical_genome_bytes_per_world":o.genome_slots() as u64*o.genome_stride() as u64*4,
        "checkpoint_cell_record_bytes_per_slot":CELL_CANONICAL_BYTES,
        "gpu_buffer_bytes":gpu_buffer_bytes,
        "gpu_staging_bytes_allocated":gpu_staging_bytes,
        "gpu_profile":gpu_profiles,
        "live_wire_format":if o.developmental_controller==1 {"FLV3"}else{"FLV2"},"analysis_json_bytes":analysis_bytes,"analysis_binary_bytes":analysis_binary_bytes,"analysis_wire_format":"FLA1",
        "stream_bytes":wire_bytes,"frame_file_bytes_attempted":disk_bytes,
        "analysis_min_ms":o.analysis_min_ms,"analysis_on_demand":o.analysis_on_demand && stream.is_some() && !write_files && worlds.len()==1,"record_snapshots":write_files,
        "final_only_files":o.final_only_files,"tick_submissions":submission_count,
        "analysis_encode_publish_seconds":analysis_cpu,
        "observation_report_version":2,"interactive_queue_ticks":interactive_queue_ticks,
        "live_publish_age_ms_p50_p95_p99":publish_age_ms,"live_skipped_busy":live_skipped,
        "live_max_pending":max_pending_live,"manual_analysis_count":manual_analysis_count,
        "analysis_stream_bytes":analysis_stream_bytes,"live_stream_bytes":wire_bytes.saturating_sub(analysis_stream_bytes),
        "live_samples_per_second":counts[2] as f64 / wall_seconds.max(1e-9),
        "analysis_samples_per_second":counts[1] as f64 / wall_seconds.max(1e-9),
        "native_observation":native_mode,"native_resolution":[o.native_width,o.native_height],
        "native_fps_target":o.native_fps,"native_format":o.native_format.clone(),
        "native_color_mode":o.native_color,"native_supersample":o.native_supersample,
        "native_frames_attempted":native_frames,"native_stream_bytes":native_bytes,
        "native_frames_published":native_published,"native_transfer_drops":native_transfer_drops,
        "native_delivered_fps":native_published as f64 / wall_seconds.max(1e-9),
        "notes":"V2 readback latency ends at host map callback (includes queue wait and polling cadence). Publish age includes retirement, pack and transport. V1 latency included delayed retirement; not directly comparable. GPU buffer totals exclude driver memory. CPU intervals include waits; kernel times require --gpu-profile."
    });
    let _ = fs::write(
        o.out.join("performance.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    );
    if !all_match {
        std::process::exit(2);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mutation_budget_matches_width() {
        for hidden_size in [8, 16, 32, 64] {
            let o = Opt {
                hidden_size,
                mutation_budget: 0.8364,
                ..Opt::default()
            };
            assert!((o.params(0).mutation_rate * o.parameters() as f32 - 0.8364).abs() < 1e-6);
        }
    }
    #[test]
    fn clonal_initialization_preserves_positions_and_labels() {
        let a = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            founder_mode: 0,
            ..Opt::default()
        };
        let b = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            founder_mode: 1,
            ..Opt::default()
        };
        let (ca, wa, fa) = initial_state(&a);
        let (cb, wb, fb) = initial_state(&b);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&ca),
            bytemuck::cast_slice::<_, u8>(&cb)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&fa),
            bytemuck::cast_slice::<_, u8>(&fb)
        );
        let n = a.genome_stride();
        for j in 0..8 {
            assert_eq!(&wb[j * n..(j + 1) * n], &wa[..n]);
        }
    }
    #[test]
    fn grouped_genomes_balanced_and_independent_state() {
        for h in [8, 16, 32, 64] {
            let base = Opt {
                initial: 13,
                cap: 16,
                grid: 16,
                hidden_size: h,
                ..Opt::default()
            };
            let (old, original, fields) = initial_state(&base);
            let stride = base.genome_stride();
            for requested in [1, 2, 3, 4, 8, 16, 64] {
                let o = Opt {
                    genome_groups: requested,
                    ..base.clone()
                };
                let (cells, weights, actual_fields) = initial_state(&o);
                let n = requested.min(base.initial) as usize;
                let mut counts = vec![0; n];
                for j in 0..base.initial as usize {
                    let group = j % n;
                    assert_eq!(cells[j].founder, group as u32);
                    counts[group] += 1;
                    assert_eq!(
                        &weights[j * stride..(j + 1) * stride],
                        &original[group * stride..(group + 1) * stride]
                    );
                    let mut reconstructed = cells[j];
                    reconstructed.founder = old[j].founder;
                    assert_eq!(
                        bytemuck::bytes_of(&reconstructed),
                        bytemuck::bytes_of(&old[j])
                    );
                }
                assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(&actual_fields),
                    bytemuck::cast_slice::<_, u8>(&fields)
                );
                assert_eq!(
                    &weights[base.initial as usize * stride..],
                    &original[base.initial as usize * stride..]
                );
                let (_, repeat, _) = initial_state(&o);
                assert_eq!(weights, repeat);
                for group in 1..n {
                    assert_ne!(
                        &weights[..stride],
                        &weights[group * stride..(group + 1) * stride]
                    );
                }
            }
        }
    }
    #[test]
    fn frozen_bank_is_bounded_and_seed_streams_independent() {
        let o = Opt {
            initial: 157,
            cap: 1000,
            hidden_size: 8,
            genome_groups: 4,
            controller_mode: 1,
            cohort_percent: vec![10, 20, 30, 40],
            ..Opt::default()
        };
        let (cells, bank, _) = initial_state(&o);
        assert_eq!(bank.len(), 4 * o.genome_stride());
        let mut counts = [0; 4];
        for c in &cells[..157] {
            counts[c.immigrants as usize] += 1;
            assert_eq!(c.immigrants, c.founder % 4);
        }
        assert_eq!(counts, [16, 31, 47, 63]);
        let (other, w, _) = initial_state(&Opt {
            genome_seed: Some(99),
            ..o.clone()
        });
        assert_ne!(bank, w);
        assert_eq!(cells[0].x, other[0].x);
        let (other, w, _) = initial_state(&Opt {
            spatial_seed: Some(99),
            ..o.clone()
        });
        assert_eq!(bank, w);
        assert_ne!(cells[0].x, other[0].x);
    }
    #[test]
    fn initial_polarity_is_unit_and_seeded() {
        let o = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            polar_signals: 1,
            ..Opt::default()
        };
        let (a, _, _) = initial_state(&o);
        let (b, _, _) = initial_state(&o);
        for (x, y) in a.iter().take(8).zip(&b) {
            assert!((x.polarity_x * x.polarity_x + x.polarity_y * x.polarity_y - 1.0).abs() < 1e-5);
            assert_eq!(x.polarity_x.to_bits(), y.polarity_x.to_bits());
        }
    }
    #[test]
    fn native_grid_layout() {
        let o = Opt {
            grid: 64,
            native_fields: 1,
            initial: 4,
            cap: 8,
            ..Opt::default()
        };
        let (_, _, f) = initial_state(&o);
        assert_eq!(f.len(), 4096 + 1024 + 64);
        assert!(f[4096..].iter().all(|x| x.v == [0; F]));
    }
    #[test]
    fn layout() {
        assert_eq!(std::mem::size_of::<Cell>(), 392);
        assert_eq!(std::mem::size_of::<Texel>(), 64);
        assert_eq!(P, 8594);
        assert_eq!(std::mem::size_of::<Params>(), 200);
    }
    #[test]
    fn cic_density_mass() {
        let o = Opt {
            grid: 16,
            initial: 32,
            cap: 64,
            cic: 1,
            ..Opt::default()
        };
        let (_, _, f) = initial_state(&o);
        assert_eq!(f.iter().map(|x| x.v[1]).sum::<i32>(), 32 * 256);
        assert_eq!(
            density_footprint(&o, 15.5, 15.5),
            [(255, 64), (240, 64), (15, 64), (0, 64)]
        );
    }
    #[test]
    fn same_seed() {
        let o = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            ..Opt::default()
        };
        let (a, b, c) = initial_state(&o);
        let (d, e, f) = initial_state(&o);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&a),
            bytemuck::cast_slice::<_, u8>(&d)
        );
        assert_eq!(b, e);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&c),
            bytemuck::cast_slice::<_, u8>(&f)
        );
    }
    #[test]
    fn shader_parses_and_validates() {
        for medium_flow in 0..=2 {
            for hidden_size in [8, 16, 32, 64] {
                let o = Opt {
                    medium_flow,
                    hidden_size,
                    ..Opt::default()
                };
                for shader in [o.shader(), o.shader_with_shards(1024)] {
                    let module = naga::front::wgsl::parse_str(&shader).expect("WGSL parse");
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .expect("WGSL validation");
                }
                assert_eq!(o.genome_stride(), o.parameters() + 4);
            }
        }
    }
    #[test]
    fn unified_shader_parses_and_validates() {
        for hidden_size in [8,16,32,64] {
            let o=Opt { hidden_size, cubic_sampling:1, independent_steering:1, neural_tanh:1,
                turnover_rate:0.02, medium_lifetime:96, long_lifetime:256, sensor_frame:3,
                polar_signals:1, controller_mode:1, genome_groups:4, ..Opt::default() };
            for shader in [o.shader(),o.shader_with_shards(1024)] {
                let m=naga::front::wgsl::parse_str(&shader).expect("unified WGSL parse");
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("unified WGSL validate");
            }
        }
    }
    #[test]
    fn peer033_initialization_and_shader() {
        for hidden_size in [8,16,32] {
            let o=Opt{grid:24,initial:16,cap:32,hidden_size,developmental_controller:1,
                developmental_lifecycle:1,cubic_sampling:1,independent_steering:1,neural_tanh:1,
                native_fields:1,sensor_frame:3,polar_signals:1,cic:1,medium_flow:2,
                flow_relax_percent:3,initial_weight_percent:400,initial_nutrient:1024,
                founder_memory_percent:15,relative_sensing:1,effort_metabolism:1,
                quorum_metabolism:1,corpse_field:1,donation:0,resource_thermostat:1,
                population_pi:1,turnover_rate:0.012,energy_gated_turnover:1,
                controller_mode:1,genome_groups:1,..Opt::default()};
            let old=Opt{initial_weight_percent:100,initial_nutrient:-1,founder_memory_percent:0,..o.clone()};
            let (cells,weights,fields)=initial_state(&o);
            let (before,old_weights,_)=initial_state(&old);
            assert_eq!(weights[0],old_weights[0]*4.0);
            assert_eq!(weights[o.base_parameters()],old_weights[o.base_parameters()]);
            for i in 0..o.initial as usize {
                assert_eq!((cells[i].x,cells[i].y),(before[i].x,before[i].y));
                assert!(cells[i].h[..hidden_size].iter().all(|v|v.abs()<=1.0));
            }
            assert!(cells[0].h[..hidden_size].iter().any(|v|*v!=0.0));
            assert!(fields[..(o.grid*o.grid) as usize].iter().all(|f|f.v[0]==1024));
            for shader in [o.shader(),o.shader_with_shards(1024)] {
                let m=naga::front::wgsl::parse_str(&shader).expect("v0.33 WGSL parse");
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("v0.33 WGSL validate");
            }
        }
    }
    #[test]
    fn developmental_shader_layouts_validate() {
        for hidden_size in [8,16,32] {
            for identity_enabled in [0,1] {
                let o=Opt{hidden_size,identity_enabled,developmental_controller:1,developmental_lifecycle:1,
                    cubic_sampling:1,independent_steering:1,neural_tanh:1,turnover_rate:0.012,
                    sensor_frame:3,polar_signals:1,controller_mode:1,genome_groups:4,..Opt::default()};
                assert_eq!(o.parameters(),o.base_parameters()+17*hidden_size+24*(hidden_size+1)+832);
                assert_eq!(o.live_stride(),96);
                for shader in [o.shader(),o.shader_with_shards(1024),o.live_shader()] {
                    let m=naga::front::wgsl::parse_str(&shader).expect("development WGSL parse");
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("development WGSL validate");
                }
            }
        }
    }
    #[test]
    fn live_pack_layout() {
        let mut c = Cell::zeroed();
        c.alive = 1;
        c.born = 7;
        c.founder = 11;
        c.x = 3.5;
        c.y = 9.0;
        c.vx = -0.1;
        c.vy = 0.2;
        c.energy = 1024;
        c.age = 4;
        c.generation = 3;
        c.a[17] = -0.25;
        let raw: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&c));
        let a = pack_legacy(&c);
        assert_eq!(
            a,
            [
                raw[5], raw[7], raw[6], raw[0], raw[1], raw[2], raw[3], raw[4], raw[9], raw[8],
                raw[93], 0, raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19]
            ]
        );
    }
    #[test]
    fn native_projection_source_layouts() {
        // Cover each supported hidden width, compact/full ABI, and identity layout.
        for hidden_size in [8, 16, 32, 64] {
            for developmental_controller in [0, 1] {
                if hidden_size == 64 && developmental_controller != 0 { continue; }
                for full_cell_layout in [false, true] {
                    let o = Opt { hidden_size, developmental_controller, full_cell_layout,
                        compact_cell_layout: true, ..Opt::default() };
                    let (identity, outputs) = o.native_projection_offsets();
                    let mut c = Cell::zeroed();
                    c.x = 3.5; c.y = 9.0; c.alive = 1; c.born = 23;
                    c.founder = 7; c.energy = 2048; c.generation = 3; c.age = 4;
                    c.a[17] = -0.25;
                    for (i, x) in c.h.iter_mut().enumerate() { *x = i as f32 / 64.0; }
                    let packed = pack_gpu_cells(&[c, c], &o);
                    let stride = o.cell_stride() / 4;
                    let raw: Vec<u32> = packed.chunks_exact(4).map(|x| u32::from_ne_bytes(x.try_into().unwrap())).collect();
                    for slot in 0..2 {
                        let w = &raw[slot * stride..(slot+1)*stride];
                        assert_eq!([w[5], w[7], w[6], w[0], w[1], w[2], w[3], w[4], w[9], w[8]],
                            [1, 23, 7, c.x.to_bits(), c.y.to_bits(), c.vx.to_bits(), c.vy.to_bits(), 2048, 4, 3]);
                        assert_eq!(w[outputs as usize + 17], c.a[17].to_bits());
                        for k in 0..8 { assert_eq!(w[12+k], c.h[k].to_bits()); }
                        if developmental_controller != 0 {
                            for k in 0..16 { assert_eq!(w[identity as usize+k], c.h[hidden_size+k].to_bits()); }
                        } else { assert_eq!(identity, 0); }
                    }
                }
            }
        }
    }
    #[test]
    fn live_shader_validates() {
        let m = naga::front::wgsl::parse_str(include_str!("live.wgsl")).expect("live WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("live WGSL validation");
        for hidden_size in [8, 16, 32, 64] {
            let o = Opt {
                hidden_size,
                ..Opt::default()
            };
            let m =
                naga::front::wgsl::parse_str(&o.live_shader()).expect("configured live WGSL parse");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .expect("configured live WGSL validation");
        }
    }
    #[test]
    fn compact_cell_layout_round_trips_canonical_state() {
        for (hidden_size, developmental_controller) in [(8, 0), (16, 0), (8, 1), (16, 1)] {
            let o = Opt {
                hidden_size,
                developmental_controller,
                compact_cell_layout: hidden_size == 16,
                initial: 2,
                cap: 3,
                ..Opt::default()
            };
            let mut cells = vec![Cell::zeroed(); 3];
            cells[0].alive = 1;
            cells[0].born = 19;
            cells[0].founder = 7;
            cells[0].energy = 1234;
            cells[0].a[17] = -0.375;
            // Developmental layouts also retain 16 identity and 8 action lanes.
            let stored_hidden = hidden_size + 24 * developmental_controller as usize;
            assert_eq!(o.stored_hidden(), stored_hidden);
            for i in 0..stored_hidden {
                cells[0].h[i] = i as f32 * 0.125 - 0.5;
            }
            let packed = pack_gpu_cells(&cells, &o);
            assert_eq!(o.cell_stride(), 136 + stored_hidden * 4);
            assert_eq!(packed.len(), o.cap as usize * o.cell_stride());
            let unpacked = unpack_gpu_cells(&packed, &o);
            assert_eq!(unpacked.len(), cells.len() * CELL_CANONICAL_BYTES);
            for (index, raw) in unpacked.chunks_exact(CELL_CANONICAL_BYTES).enumerate() {
                let actual = bytemuck::pod_read_unaligned::<Cell>(raw);
                let mut expected = cells[index];
                expected.h[stored_hidden..].fill(0.0);
                assert_eq!(bytemuck::bytes_of(&actual), bytemuck::bytes_of(&expected));
            }
            let shader = o.shader();
            // The generator emits the stored state width, not the recurrence constant H.
            assert!(shader.contains(&format!("h: array<f32,{}>", stored_hidden)));
            assert!(shader.contains(&format!("var nh: array<f32,{}>", stored_hidden)));
            assert_eq!(o.cell_stride() / 4, 34 + stored_hidden);
            let live_shader = o.live_shader();
            assert!(live_shader.contains(&format!("const CELL_STRIDE_WORDS: u32 = {}u;", 34 + stored_hidden)));
            assert!(live_shader.contains(&format!("const CELL_ACTION_OFFSET: u32 = {}u;", 29 + stored_hidden)));
            assert!(live_shader.contains(&format!("const ID_OFFSET: u32 = {}u;", 12 + hidden_size)));
        }
    }
    #[test]
    fn toroidal_index_all_supported_widths() {
        for grid in 8..=1024 {
            let g = grid as i32;
            let edge = [-2, -1, 0, 1, g / 2, g - 2, g - 1, g, g + 1];
            for &x in &edge {
                for &y in &edge {
                    let actual = toroidal_index(grid as u32, x, y);
                    assert!(actual < grid * grid);
                    assert_eq!(actual, toroidal_index(grid as u32, x + g, y - g));
                }
            }
        }
    }
    #[test]
    fn compact_initialization() {
        let a = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            hidden_size: 64,
            ..Opt::default()
        };
        let b = Opt {
            initial: 8,
            cap: 16,
            grid: 16,
            hidden_size: 16,
            weight_index: 8576,
            ..Opt::default()
        };
        let (ca, wa, fa) = initial_state(&a);
        let (cb, wb, fb) = initial_state(&b);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&ca),
            bytemuck::cast_slice::<_, u8>(&cb)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&fa),
            bytemuck::cast_slice::<_, u8>(&fb)
        );
        assert_eq!(wa.len(), 16 * 8598);
        assert_eq!(wb.len(), 16 * 1398);
        assert_eq!(b.resolved_weight(), 1376);
    }
    #[test]
    fn neural_parameter_layout() {
        assert_eq!(H * (I + H + 1) + O * H, 8576);
        assert_eq!(8576 + O - 1, P - 1);
    }
    #[test]
    fn trace_defaults() {
        let t = Trace::default();
        assert!(t.first_neural.is_none());
        assert!(t.ab_state_equal.is_none());
    }
    #[test]
    fn metric() {
        assert_eq!(distance(&[1, 0], &[0, 1]), 1.0);
        assert_eq!(distance(&[0, 0], &[0, 0]), 0.0);
    }
}
