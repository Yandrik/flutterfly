use bytemuck::{Pod, Zeroable};

use crate::config::{CameraState, RenderConfig, SimConfig};

// ============================================================================
// Core Architectural Constants (must match WGSL shaders bit-for-bit)
// ============================================================================

/// Network inputs: 32 senses, the cell's own `IDENTITY_DIM` identity values, and 8 values about
/// the identity of its neighbourhood.
pub const RNN_INPUTS: u32 = 56;
/// Network outputs: `BEHAVIOR_OUTPUTS` actuators followed by `IDENTITY_DIM` identity writes.
pub const RNN_OUTPUTS: u32 = BEHAVIOR_OUTPUTS + IDENTITY_DIM;
/// Outputs that act on the world. The cell's identity scales and shifts each of them.
pub const BEHAVIOR_OUTPUTS: u32 = 24;
/// Network output that drives growth (division versus apoptosis).
pub const GROWTH_OUTPUT: u32 = 23;
/// Hidden activations stored inside `Cell`, which is also the smallest network. Larger networks
/// keep the rest in a separate buffer; see `rnn::RnnShape` for the sizes that follow from it.
pub const CELL_HIDDEN: u32 = 8;

/// Persistent per-cell identity values in [-1, 1]: copied to daughters, changed only slowly by
/// the cell's own network. Stored as snorm16 pairs, `IDENTITY_WORDS` words per cell.
pub const IDENTITY_DIM: u32 = 16;
pub const IDENTITY_WORDS: u32 = IDENTITY_DIM / 2;
/// Leading identity values that cells deposit into the identity fields and adhere by.
pub const ADHESION_DIM: u32 = 4;

/// Fixed-point integer scaling factor for deterministic atomicAdd scatter.
pub const FIXED_SCALE: f32 = 1024.0;

/// Alive bit inside `Cell::flags_color` (bit 24; bits 0..23 hold packed RGB8, 25..28 the genome).
pub const ALIVE_BIT: u32 = 0x0100_0000;

/// Most genomes one world can hold. Each cell names its genome in `Cell::flags_color`.
pub const MAX_GENOMES: u32 = 16;
/// Position and mask of the genome number inside `Cell::flags_color` (bits 25..28).
pub const GENOME_SHIFT: u32 = 25;
pub const GENOME_MASK: u32 = (MAX_GENOMES - 1) << GENOME_SHIFT;

/// Genome number of a cell, from its `flags_color`.
pub fn cell_genome(flags_color: u32) -> u32 {
    (flags_color & GENOME_MASK) >> GENOME_SHIFT
}

/// Accumulator buffer plane counts (SoA plane layout inside i32 atomic buffers).
pub const FINE_ACCUM_PLANES: u32 = 13;
pub const MED_ACCUM_PLANES: u32 = 4;
pub const COARSE_ACCUM_PLANES: u32 = 4;

// Fine accumulator plane indices
pub const PLANE_FINE_DEMAND: u32 = 0;
pub const PLANE_FINE_DENS: u32 = 1;
pub const PLANE_FINE_MOM_X: u32 = 2;
pub const PLANE_FINE_MOM_Y: u32 = 3;
pub const PLANE_FINE_M0: u32 = 4;
pub const PLANE_FINE_M1: u32 = 5;
pub const PLANE_FINE_M2: u32 = 6;
pub const PLANE_FINE_E_LYSIS: u32 = 7;
pub const PLANE_FINE_D_CORPSE: u32 = 8;
/// First of `ADHESION_DIM` planes of identity-weighted density (rebuilt every tick).
pub const PLANE_FINE_ID0: u32 = 9;

// Medium accumulator plane indices
pub const PLANE_MED_DENS: u32 = 0;
pub const PLANE_MED_M3: u32 = 1;
pub const PLANE_MED_M4: u32 = 2;
pub const PLANE_MED_M5: u32 = 3;

// Coarse accumulator plane indices
pub const PLANE_COARSE_M6: u32 = 0;
pub const PLANE_COARSE_M7: u32 = 1;
pub const PLANE_COARSE_MOM_X: u32 = 2;
pub const PLANE_COARSE_MOM_Y: u32 = 3;

/// Prefix-sum workgroup sizing (256 threads x 2 elements = 512 elements per block).
/// Safe for both wave32 (NVIDIA) and wave64 (AMD RDNA 3).
pub const SCAN_THREADS: u32 = 256;
pub const SCAN_BLOCK_SIZE: u32 = 512;

/// 64-byte fixed-slot cell dynamic state (exact 1 cache line, zero shader-f16).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Cell {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub polarity: [f32; 2],
    pub energy: f32,
    pub age: f32,
    /// First 8 signed snorm16 hidden activations h_t packed via pack2x16snorm.
    pub hidden_packed: [u32; 4],
    /// [0]: (affinity.x, affinity.y), [1]: (affinity.z, target_density_mu) via pack2x16snorm.
    pub traits_packed: [u32; 2],
    pub lineage_id: u32,
    /// Bits 0..23 = RGB8 live color, bit 24 = ALIVE_BIT, bits 25..31 = reserved/activity.
    pub flags_color: u32,
}

const _: () = assert!(std::mem::size_of::<Cell>() == 64);

/// GPU-resident statistics, thermostat state, and indirect dispatch args.
/// Updated strictly on GPU (zero async readback in the deterministic physics loop).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SimStats {
    /// Exact live count after lifecycle pass.
    pub live_count: u32,
    /// Total free slots available before births on current tick.
    pub free_count: u32,
    /// Total cells requesting division on current tick.
    pub birth_requests: u32,
    /// Accepted births = min(free_count, birth_requests).
    pub births_accepted: u32,
    /// Cumulative deaths on current tick (atomic counter).
    pub deaths_this_tick: u32,
    /// Non-finite (NaN/Inf) guard trigger counter (must remain 0).
    pub non_finite_count: u32,
    /// Fixed-point sum of speeds (scaled by 1024) for mean speed telemetry.
    pub speed_sum_fixed: u32,
    /// Fixed-point sum of cell energies (scaled by 256) for conservation telemetry.
    pub energy_sum_fixed: u32,
    /// GPU-resident smoothed EMA of live population.
    pub pop_ema: f32,
    /// GPU-resident effective oasis power after thermostat scaling.
    pub oasis_power_eff: f32,
    /// GPU-resident effective ambient energy after thermostat scaling.
    pub ambient_energy_eff: f32,
    /// GPU-resident homeostatic growth threshold `life_mu` (updated with zero delay in scan).
    pub life_mu: f32,
    /// GPU-resident integral accumulator for `life_mu`.
    pub life_mu_int: f32,
    /// Padding to 16-byte alignment.
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<SimStats>() == 64);

impl SimStats {
    /// Divisions that failed this tick because every slot was taken.
    pub fn births_refused(&self) -> u32 {
        self.birth_requests - self.births_accepted
    }
}

/// Indirect compute dispatch arguments `{ x, y, z }` written by `lifecycle_scan.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<DispatchIndirectArgs>() == 16);

/// Uniform buffer passed to all compute shaders (16-byte aligned WGSL layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SimUniforms {
    // vec4 #0: dimensions
    pub grid_size: u32,
    pub med_size: u32,
    pub coarse_size: u32,
    pub max_cells: u32,

    // vec4 #1: coarse passes & tick
    pub coarse_diff_passes: u32,
    pub tick: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,

    // vec4 #2: modes & counts
    pub target_pop: u32,
    pub sensor_frame: u32,
    pub num_oases: u32,
    pub birth_rotation: u32,

    // vec4 #3: scale & diffusion
    pub cell_diameter_texels: f32,
    pub dt: f32,
    pub diff_fine: f32,
    pub diff_med: f32,

    // vec4 #4: diffusion & decays
    pub diff_coarse: f32,
    pub decay_energy: f32,
    pub decay_density: f32,
    pub decay_momentum: f32,

    // vec4 #5: decays morphogens 0..3
    pub decay_m0: f32,
    pub decay_m1: f32,
    pub decay_m2: f32,
    pub decay_corpse: f32,

    // vec4 #6: decays morphogens 3..6
    pub decay_m3: f32,
    pub decay_m4: f32,
    pub decay_m5: f32,
    pub decay_m6: f32,

    // vec4 #7: decay m7 + oases
    pub decay_m7: f32,
    pub oasis_power: f32,
    pub oasis_radius: f32,
    pub oasis_drift_speed: f32,

    // vec4 #8: ambient & thermostat
    pub ambient_energy: f32,
    pub thermostat_gamma: f32,
    pub thermostat_ema_alpha: f32,
    pub uptake_max: f32,

    // vec4 #9: uptake & chemistry
    pub uptake_km: f32,
    pub affinity_eta_max: f32,
    pub affinity_gain: f32,
    pub affinity_bias: f32,

    // vec4 #10: costs
    pub corpse_toxicity: f32,
    pub cost_basal: f32,
    pub cost_age_factor: f32,
    pub cost_move: f32,

    // vec4 #11: emit & division
    pub cost_emit: f32,
    pub divide_threshold: f32,
    pub divide_cost: f32,
    pub lysis_energy_fraction: f32,

    // vec4 #12: lysis & motion
    pub lysis_corpse_amount: f32,
    pub max_cell_energy: f32,
    pub drag: f32,
    pub max_speed: f32,

    // vec4 #13: motor & polarity
    pub motor_strength: f32,
    pub chirality_scale: f32,
    pub polarity_relax: f32,
    pub lenia_dog_weight: f32,

    // vec4 #14: Particle-Lenia & crowding
    pub lenia_strength: f32,
    pub lenia_sigma: f32,
    pub crowd_max: f32,
    pub crowd_repulsion: f32,

    // vec4 #15: emit & homeostatic turnover
    pub emit_strength: f32,
    pub turnover_rate: f32,
    pub homeo_beta: f32,
    pub homeo_kp: f32,

    // vec4 #16: epigenetics & scan sizes
    pub epigenetic_asym_sigma: f32,
    pub lineage_drift_prob: f32,
    pub num_scan_blocks: u32,
    pub num_super_blocks: u32,

    // vec4 #17: quorum & homeostatic tuning
    pub quorum_km: f32,
    pub homeo_ki: f32,
    pub crowd_birth_inhibit: f32,
    pub energy_birth_weight: f32,

    // vec4 #18: swirl & polarity dynamics
    pub swirl_strength: f32,
    pub polarity_vel_align: f32,
    pub polarity_turn_rate: f32,
    pub adhesion_strength: f32,

    // vec4 #19: identity dynamics & colouring
    pub identity_rate: f32,
    pub identity_deadzone: f32,
    pub identity_birth_sigma: f32,
    pub color_source: u32,
}

const _: () = assert!(std::mem::size_of::<SimUniforms>() == 20 * 16);

impl SimUniforms {
    pub fn from_config(cfg: &SimConfig, tick: u32) -> Self {
        let seed_lo = cfg.seed as u32;
        let seed_hi = (cfg.seed >> 32) as u32;
        let rot = pcg4d([seed_lo, seed_hi, tick, 0x9E37_79B9])[0] % cfg.max_cells.max(1);
        let num_scan_blocks = cfg.max_cells.div_ceil(SCAN_BLOCK_SIZE);
        let num_super_blocks = num_scan_blocks.div_ceil(SCAN_BLOCK_SIZE);

        Self {
            grid_size: cfg.grid_size,
            med_size: cfg.grid_size / 2,
            coarse_size: cfg.grid_size / 8,
            max_cells: cfg.max_cells,

            coarse_diff_passes: cfg.coarse_diff_passes,
            tick,
            seed_lo,
            seed_hi,

            target_pop: cfg.target_pop,
            sensor_frame: cfg.sensor_frame.as_u32(),
            num_oases: cfg.num_oases,
            birth_rotation: rot,

            cell_diameter_texels: cfg.cell_diameter_texels,
            dt: cfg.dt,
            diff_fine: cfg.diff_fine,
            diff_med: cfg.diff_med,

            diff_coarse: cfg.diff_coarse,
            decay_energy: cfg.decay_energy,
            decay_density: cfg.decay_density,
            decay_momentum: cfg.decay_momentum,

            decay_m0: cfg.decay_morphogens[0],
            decay_m1: cfg.decay_morphogens[1],
            decay_m2: cfg.decay_morphogens[2],
            decay_corpse: cfg.decay_corpse,

            decay_m3: cfg.decay_morphogens[3],
            decay_m4: cfg.decay_morphogens[4],
            decay_m5: cfg.decay_morphogens[5],
            decay_m6: cfg.decay_morphogens[6],

            decay_m7: cfg.decay_morphogens[7],
            oasis_power: cfg.oasis_power,
            oasis_radius: cfg.oasis_radius,
            oasis_drift_speed: cfg.oasis_drift_speed,

            ambient_energy: cfg.ambient_energy,
            thermostat_gamma: cfg.thermostat_gamma,
            thermostat_ema_alpha: cfg.thermostat_ema_alpha,
            uptake_max: cfg.uptake_max,

            uptake_km: cfg.uptake_km,
            affinity_eta_max: cfg.affinity_eta_max,
            affinity_gain: cfg.affinity_gain,
            affinity_bias: cfg.affinity_bias,

            corpse_toxicity: cfg.corpse_toxicity,
            cost_basal: cfg.cost_basal,
            cost_age_factor: cfg.cost_age_factor,
            cost_move: cfg.cost_move,

            cost_emit: cfg.cost_emit,
            divide_threshold: cfg.divide_threshold,
            divide_cost: cfg.divide_cost,
            lysis_energy_fraction: cfg.lysis_energy_fraction,

            lysis_corpse_amount: cfg.lysis_corpse_amount,
            max_cell_energy: cfg.max_cell_energy,
            drag: cfg.drag,
            max_speed: cfg.max_speed,

            motor_strength: cfg.motor_strength,
            chirality_scale: cfg.chirality_scale,
            polarity_relax: cfg.polarity_relax,
            lenia_dog_weight: cfg.lenia_dog_weight,

            lenia_strength: cfg.lenia_strength,
            lenia_sigma: cfg.lenia_sigma,
            crowd_max: cfg.crowd_max,
            crowd_repulsion: cfg.crowd_repulsion,

            emit_strength: cfg.emit_strength,
            turnover_rate: cfg.turnover_rate,
            homeo_beta: cfg.homeo_beta,
            homeo_kp: cfg.homeo_kp,

            epigenetic_asym_sigma: cfg.epigenetic_asym_sigma,
            lineage_drift_prob: cfg.lineage_drift_prob,
            num_scan_blocks,
            num_super_blocks,

            quorum_km: cfg.quorum_km,
            homeo_ki: cfg.homeo_ki,
            crowd_birth_inhibit: cfg.crowd_birth_inhibit,
            energy_birth_weight: cfg.energy_birth_weight,

            swirl_strength: cfg.swirl_strength,
            polarity_vel_align: cfg.polarity_vel_align,
            polarity_turn_rate: cfg.polarity_turn_rate,
            adhesion_strength: cfg.adhesion_strength,

            identity_rate: cfg.identity_rate,
            identity_deadzone: cfg.identity_deadzone,
            identity_birth_sigma: cfg.identity_birth_sigma,
            color_source: cfg.color_source.as_u32(),
        }
    }
}

/// Uniform buffer passed to all render shaders (16-byte aligned WGSL layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RenderUniforms {
    // vec4 #0: camera
    pub cam_cx: f32,
    pub cam_cy: f32,
    pub zoom: f32,
    pub world_size: f32,

    // vec4 #1: viewport
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub cell_diameter_texels: f32,
    pub splat_radius_cells: f32,

    // vec4 #2: shading params
    pub bokeh_gamma: f32,
    pub seam_strength: f32,
    pub exposure: f32,
    pub bloom_strength: f32,

    // vec4 #3: bloom & macro
    pub bloom_threshold: f32,
    pub macro_gain: f32,
    pub voronoi_blend: f32,
    pub macro_blend: f32,

    // vec4 #4: contours
    pub contour_opacity: f32,
    pub contour_freq: f32,
    pub contour_grad_min: f32,
    pub contour_grad_max: f32,

    // vec4 #5: contour channels
    pub contour_ch0: u32,
    pub contour_ch1: u32,
    pub contour_ch2: u32,
    pub contour_ch3: u32,

    // vec4 #6: modes & grid sizes
    pub render_mode: u32,
    pub contours_enabled: u32,
    pub grid_size: u32,
    pub max_cells: u32,
}

const _: () = assert!(std::mem::size_of::<RenderUniforms>() == 7 * 16);

impl RenderUniforms {
    pub fn from_state(
        cfg: &SimConfig,
        cam: &CameraState,
        render: &RenderConfig,
        viewport_w: u32,
        viewport_h: u32,
    ) -> Self {
        // Seamless zoom LOD crossfade between 3.0x and 6.0x.
        let t = ((cam.zoom - 3.0) / 3.0).clamp(0.0, 1.0);
        let voronoi_blend = t * t * (3.0 - 2.0 * t);
        let macro_blend = 1.0 - voronoi_blend;

        Self {
            cam_cx: cam.cx,
            cam_cy: cam.cy,
            zoom: cam.zoom,
            world_size: cfg.grid_size as f32,

            viewport_w: viewport_w.max(1) as f32,
            viewport_h: viewport_h.max(1) as f32,
            cell_diameter_texels: cfg.cell_diameter_texels,
            splat_radius_cells: render.splat_radius_cells,

            bokeh_gamma: render.bokeh_gamma,
            seam_strength: render.seam_strength,
            exposure: render.exposure,
            bloom_strength: render.bloom_strength,

            bloom_threshold: render.bloom_threshold,
            macro_gain: render.macro_gain,
            voronoi_blend,
            macro_blend,

            contour_opacity: render.contour_opacity,
            contour_freq: render.contour_freq,
            contour_grad_min: render.contour_grad_min,
            contour_grad_max: render.contour_grad_max,

            contour_ch0: render.contour_channels[0],
            contour_ch1: render.contour_channels[1],
            contour_ch2: render.contour_channels[2],
            contour_ch3: render.contour_channels[3],

            render_mode: render.mode.as_u32(),
            contours_enabled: u32::from(render.contours_enabled),
            grid_size: cfg.grid_size,
            max_cells: cfg.max_cells,
        }
    }
}

/// Pure 32-bit PCG4D hash (matches WGSL `pcg4d` bit-for-bit).
#[inline]
pub fn pcg4d(mut v: [u32; 4]) -> [u32; 4] {
    for x in &mut v {
        *x = x.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[3]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    v[3] = v[3].wrapping_add(v[1].wrapping_mul(v[2]));
    for x in &mut v {
        *x ^= *x >> 16;
    }
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[3]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    v[3] = v[3].wrapping_add(v[1].wrapping_mul(v[2]));
    v
}

/// Random identity for a cell that is placed in `slot` at `tick` instead of being born there.
///
/// Ids key the randomness of a cell's divisions and are inherited (hashed) from parent to daughter
/// on the GPU. Ids of different cells may collide, which is harmless: the two only share their
/// mutation rolls if they also divide in the same tick.
pub fn fresh_cell_id(tick: u32, slot: u32) -> u32 {
    pcg4d([slot, tick, 0x00CE_111D, 0])[0]
}

/// Pack two f32 values in [-1, 1] into a u32 matching WGSL `pack2x16snorm`.
#[inline]
pub fn pack2x16snorm(a: f32, b: f32) -> u32 {
    let qa = (a.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let qb = (b.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    qa | (qb << 16)
}

/// Unpack a u32 matching WGSL `unpack2x16snorm`.
#[inline]
pub fn unpack2x16snorm(v: u32) -> [f32; 2] {
    let a = ((v & 0xFFFF) as u16 as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
    let b = (((v >> 16) & 0xFFFF) as u16 as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
    [a, b]
}

/// Pack 4 signed i8 weights into a u32 matching WGSL `unpack4x8snorm`.
#[inline]
pub fn pack4xi8(w: [i8; 4]) -> u32 {
    (w[0] as u8 as u32)
        | ((w[1] as u8 as u32) << 8)
        | ((w[2] as u8 as u32) << 16)
        | ((w[3] as u8 as u32) << 24)
}

/// Pack RGB floats [0, 1] + alive flag into `Cell::flags_color`.
#[inline]
pub fn pack_flags_color(r: f32, g: f32, b: f32, alive: bool) -> u32 {
    let rb = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    rb | (gb << 8) | (bb << 16) | if alive { ALIVE_BIT } else { 0 }
}

/// Convert HSV in [0, 1]^3 to RGB in [0, 1]^3.
#[inline]
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h6 % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h6 as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}
