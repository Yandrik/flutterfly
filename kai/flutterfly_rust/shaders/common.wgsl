// ============================================================
// FLUTTER — shared constants, types and helpers for all compute
// passes. main.rs prepends this file to sim.wgsl before
// compilation (WGSL has no include mechanism).
//
// NPF-1 (see FLUTTER_Correction_and_Implementation_Plan_v0.2):
//   * continuous sub-texel positions on a toroidal domain
//   * per-agent recurrent neural controller, weights never shared
//   * all ecological coupling through spatial fields (E, D, S)
//   * energy-limited division with inherited mutation
//
// P0 preset: F=8 field channels ([0]=E energy, [1]=D density,
// [2..7]=6 signed signals), H=32 hidden units, I=27 inputs,
// O=10 outputs, P=2250 weights per cell.
// ============================================================

const F: u32 = 8u;                // field channels: 0=E, 1=D, 2..7=S
const IN: u32 = 3u * F + 3u;      // 27 inputs
const HID: u32 = 32u;             // recurrent hidden size
const OUT: u32 = 10u;             // 2 move, 1 uptake, 1 divide, 6 emit
const BRAIN: u32 = IN * HID + HID + HID * HID + HID * OUT + OUT; // 2250

const WEIGHT_MAX: f32 = 2.0;      // mutation clip bound

// ---- cell_specifications_final.md constants ----
const NT: u32 = 5u;               // number of traits
const CELL_R: f32 = 1.0;          // cell radius in texels (binding/kill contact)
const SPILL_FACTOR: f32 = 2.0;    // spill radius = SPILL_FACTOR * CELL_R
const KILL_TICKS: u32 = 20u;      // continuous-contact ticks to complete a kill
const REPRO_COOLDOWN: u32 = 50u;  // min ticks between divisions
const BIND_MIN: f32 = 0.5;        // connecting expression needed to bind
const MAX_BIND_PARTNERS: u32 = 4u;
const CONTACT_R: f32 = 2.5;       // bind/kill contact radius (texels).
                                  // Slightly > 2*CELL_R so small position
                                  // jitter cannot oscillate a pair in and
                                  // out of contact and tear clusters apart.
const NEIGHBOR_R: f32 = 4.0;      // cohesion steering radius
const NEIGHBOR_K: f32 = 0.04;     // cohesion pull per neighbor (of v_max)
const BIND_R: f32 = 2.0;          // bind spring rest length (texels)
const BIND_K: f32 = 0.10;         // bind spring stiffness (1/tick)
const BIND_DRAG: f32 = 0.5;       // fraction of spring force applied

// Deterministic bind-slot scan: returns the slot s (0..3) that holds the
// given partner, or 0xFFFFFFFF when not bound to it. Naga forbids runtime
// indexing into the Cell bind fields, so the lookup is unrolled.
fn bind_slot_of(c: Cell, p: u32) -> u32 {
    if c.bind0 == p { return 0u; }
    if c.bind1 == p { return 1u; }
    if c.bind2 == p { return 2u; }
    if c.bind3 == p { return 3u; }
    return 0xFFFFFFFFu;
}

// Deterministic free-slot search on a cell: first slot == 0xFFFFFFFF, else
// 0xFFFFFFFF means "full". Unrolled for the same naga reason.
fn first_free_bind_slot(c: Cell) -> u32 {
    if c.bind0 == 0xFFFFFFFFu { return 0u; }
    if c.bind1 == 0xFFFFFFFFu { return 1u; }
    if c.bind2 == 0xFFFFFFFFu { return 2u; }
    if c.bind3 == 0xFFFFFFFFu { return 3u; }
    return 0xFFFFFFFFu;
}

// Weight offsets inside a cell's flat BRAIN-float block.
const B_WI: u32 = 0u;                      // W_in  [HID x IN]
const B_BH: u32 = B_WI + IN * HID;         // b_h   [HID]
const B_WR: u32 = B_BH + HID;              // W_rec [HID x HID]
const B_WO: u32 = B_WR + HID * HID;        // W_out [OUT x HID]
const B_BO: u32 = B_WO + OUT * HID;        // b_out [OUT]

// Cell record: 288 bytes, 32-byte aligned.
// 28 scalars (112 bytes) + 32 hidden floats (128 bytes) + 5 traits (20)
// + 4 bind partner slots (16) + 16 pad = 288 bytes, so every record
// starts at a 32-byte boundary (Vulkan storage-buffer requirement).
// Rust CELL_SIZE must match.
// Stable IDs are (id_hi, id_lo) u64 pairs, never slot-derived.
struct Cell {
    id_lo: u32,
    id_hi: u32,
    parent_lo: u32,       // parent stable ID (0 = founder)
    parent_hi: u32,
    gen: u32,             // generation (telemetry)
    birth_ordinal: u32,   // per-parent birth index (ID input + telemetry)
    x: f32, y: f32,       // continuous position in texel units, [0,G)
    vx: f32, vy: f32,     // committed velocity (integrated at commit)
    energy: f32,          // internal ATP pool
    age: u32,             // ticks alive (telemetry only)
    hue: f32,             // lineage color (inherited, drifts w/ mutations)
    alive: u32,           // 1 = living
    dead_flag: u32,       // marked for removal this tick
    child_slot: u32,      // admitted child slot, 0xFFFFFFFF = none
    // ---- cell_specifications_final.md state ----
    traits: array<f32, NT>,   // 5 heritable trait values in [0,1]
    bind0: u32, bind1: u32, bind2: u32, bind3: u32, // partner slots, 0xFFFFFFFF = none
    attack_target: u32,       // slot being killed, 0xFFFFFFFF = none
    attack_progress: u32,     // continuous-contact ticks accumulated
    repro_cooldown: u32,      // ticks until next division allowed
    _c_pad: f32,
    h: array<f32, HID>,   // recurrent hidden state
    _pad: array<f32, 16>, // keeps the record 288 bytes / 32-byte aligned
};

// Controller action record (written by think, read by act/uptake/births).
// The eligibility block is computed by think from the cell's traits and
// enforced by act/binds/kills — the RNN output cannot bypass it.
struct ActionRec {
    mvx: f32,
    mvy: f32,
    uptake: f32,     // [-1,1] -> demand = u_max*(uptake+1)/2
    divide: f32,     // [-1,1]
    sig0: f32, sig1: f32, sig2: f32, sig3: f32, sig4: f32, sig5: f32,
    _pad: f32,
    // ---- spec-layer eligibility (computed in think) ----
    can_bind: u32,       // connecting expression >= BIND_MIN
    can_kill: u32,       // ATP >= kill_atp_min
    can_repro: u32,      // cooldown done + CellEnergy >= threshold
    in_contact: u32,     // nearest cell within contact radius
    near_slot: u32,      // nearest living cell slot, 0xFFFFFFFF = none
    near_d: f32,         // toroidal distance to nearest cell
    repro_threshold: f32,// division threshold for this cell
    cohx: f32,           // cohesion steering x (computed in think, applied
    cohy: f32,           //   in act) — pulls cells toward local neighbors
    bind_partner: u32,   // best bind candidate slot (0xFFFFFFFF = none):
                         //   nearest eligible, eligible & contacting, in
                         //   range partner — not necessarily the nearest cell
};

// Energy ledger counters (fixed-point 1/256 energy units where noted).
// Counters 0..8 are the original layout; 9.. are appended by the
// cell_specifications_final layer. live_count stays at offset 36 bytes
// (counter 9) so the existing Rust live-count readback is unaffected.
struct Ledger {
    births: atomic<u32>,
    deaths: atomic<u32>,
    rejected_births: atomic<u32>,
    external_inflow_fp: atomic<u32>,
    basal_paid_fp: atomic<u32>,
    motion_paid_fp: atomic<u32>,
    emission_paid_fp: atomic<u32>,
    birth_cost_paid_fp: atomic<u32>,
    mutations_applied: atomic<u32>,
    live_count: atomic<u32>, // offset 36 bytes — Rust reads this
    // ---- spec-layer counters ----
    kills: atomic<u32>,
    kill_attempts: atomic<u32>,
    binds: atomic<u32>,
    spills_fp: atomic<u32>,       // ATP spilled on deaths (1/256 units)
    trait_mutations: atomic<u32>, // trait-value mutations applied at births
    upkeep_paid_fp: atomic<u32>,  // ATP paid for trait upkeep
};

struct Params {
    grid_size: u32,       // G (toroidal domain [0,G)^2)
    max_cells: u32,       // capacity
    tick: u32,
    initial_count: u32,   // founder count (seed pass only)
    seed: u32,            // world seed (RNG domain key)
    _hdr_pad: u32,        // keeps f32 fields on 4-byte alignment
    founder_energy: f32,
    founder_field_energy: f32,
    v_max: f32,           // max texels/tick
    u_max: f32,           // max uptake per tick
    e_cell_max: f32,      // cell energy cap
    e_max: f32,           // field energy cap per texel
    inflow: f32,          // mean external energy per texel per tick
    basal: f32,           // basal metabolism per tick
    motion_cost: f32,     // extra cost at full speed
    emit_rate: f32,       // max signal emission L1 budget per tick
    diffuse_e: f32,       // E diffusion coefficient (0..0.25)
    diffuse_s: f32,       // S diffusion coefficient
    signal_decay: f32,    // multiplicative signal decay
    d_smooth: f32,        // density smoothing blend (0..1)
    s_max: f32,           // sensor normalization bound for signals
    birth_energy: f32,    // energy needed to divide (after costs)
    birth_cost: f32,      // energy paid as birth cost
    mut_expected: f32,    // expected changed weights per birth
    mut_mag: f32,         // mutation noise magnitude (uniform +/-)
    // ---- intervention (applied at a committed boundary) ----
    iv_tick: u32,         // apply when tick == iv_tick (0 = none)
    iv_id_lo: u32,        // stable ID low word
    iv_id_hi: u32,        // stable ID high word
    iv_op: u32,           // 0 none, 1 = energy delta, 2 = position delta
    iv_lo: f32,           // energy delta (op 1)
    iv_dx: f32,           // position delta x (op 2)
    iv_dy: f32,           // position delta y (op 2)
    e_norm: f32,          // sensor normalization bound for E channel
    // ---- cell_specifications_final.md parameters ----
    t_init: f32,          // initial trait value (0.5)
    t_mut: f32,           // per-trait mutation magnitude (0.04 absolute)
    start_atp: f32,       // ATP every cell/founder starts with (20)
    e_prod_max: f32,      // max ATP/tick produced per unit trait (71)
    upkeep_repro: f32,    // ATP/tick upkeep per unit reproduction trait (20)
    upkeep_struct: f32,   // ATP/tick upkeep per unit structural trait (10)
    upkeep_move: f32,     // ATP/tick upkeep per unit movement trait (10)
    upkeep_overtake: f32, // ATP/tick upkeep per unit overtaking trait (30)
    kill_atp_min: f32,    // ATP needed to initiate a kill (100)
    kill_cost: f32,       // base ATP cost of a kill (100)
    divide_base: f32,     // base CellEnergy division threshold (400)
    divide_repro_cut: f32, // threshold reduction per unit repro trait (100)
    divide_parent_cost: f32, // ATP the parent pays to divide (350)
    divide_child_atp: f32,   // ATP the newborn starts with (20)
    field_regen: f32,     // background energy regen per texel per tick (0.1)
    base_speed: f32,      // base movement speed expression (1.0)
    base_resil: f32,      // base resilience expression (1.0)
    base_overtake: f32,   // base overtaking expression (0.5)
};

// ---------------- deterministic counter-based hash ----------------
// 32-bit splitmix-style hash (no u64 — SHADER_INT64 is not enabled).
fn hash32(a: u32, b: u32, c: u32, d: u32, e: u32) -> u32 {
    var k = a;
    k = k ^ (b * 0x9E3779B1u);
    k = k ^ (c * 0x85EBCA77u);
    k = k ^ (d * 0xC2B2AE3Du);
    k = k ^ (e * 0x27D4EB2Fu);
    k = k ^ (k >> 16u);
    k = k * 0x7FEB352Du;
    k = k ^ (k >> 15u);
    k = k * 0x846CA68Bu;
    k = k ^ (k >> 13u);
    k = k * 0x46520571u;
    k = k ^ (k >> 16u);
    return k;
}

// hash64 -> u32 (alias for hash32, kept for call-site compatibility).
fn hash64(a: u32, b: u32, c: u32, d: u32, e: u32) -> u32 {
    return hash32(a, b, c, d, e);
}

// uniform float in [0,1) from top 24 bits of a u32
fn rand01(s: u32) -> f32 {
    return f32(s >> 8u) * 5.9604644775390625e-8; // 1/2^24, exact in f32
}

// uniform float in [-1,1)
fn rand_sym(s: u32) -> f32 {
    return rand01(s) * 2.0 - 1.0;
}

fn uniform_f(s: u32, lo: f32, hi: f32) -> f32 {
    return lo + rand01(s) * (hi - lo);
}

// ---------------- toroidal helpers ----------------
fn wrap_i(v: i32, n: u32) -> i32 {
    let nn = i32(n);
    return ((v % nn) + nn) % nn;
}

fn texel_index_of(fx: f32, fy: f32) -> u32 {
    let n = params.grid_size;
    let xi = u32(wrap_i(i32(floor(fx)), n));
    let yi = u32(wrap_i(i32(floor(fy)), n));
    return yi * n + xi;
}

// ---------------- bilinear field sampling ----------------
// Samples from the module-level field_a storage buffer (no pointer params —
// naga forbids passing storage pointers into functions).
fn sample_field(c: u32, fx: f32, fy: f32, n: u32) -> f32 {
    let x0i = i32(floor(fx));
    let y0i = i32(floor(fy));
    let tx = fx - f32(x0i);
    let ty = fy - f32(y0i);
    let i0 = u32(wrap_i(x0i, n));
    let i1 = u32(wrap_i(x0i + 1, n));
    let j0 = u32(wrap_i(y0i, n));
    let j1 = u32(wrap_i(y0i + 1, n));
    let a = field_a[(j0 * n + i0) * F + c];
    let b = field_a[(j0 * n + i1) * F + c];
    let cc = field_a[(j1 * n + i0) * F + c];
    let d = field_a[(j1 * n + i1) * F + c];
    return mix(mix(a, b, tx), mix(cc, d, tx), ty);
}

// ---------------- neural controller ----------------
// Elman RNN: h' = tanh(W_in*obs + W_rec*h + b_h); a = tanh(W_out*h' + b_o)
// Deterministic rational tanh approximation (same math on all backends).
fn tanh_d(x: f32) -> f32 {
    let x2 = x * x;
    let r = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
          / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)));
    return clamp(r, -1.0, 1.0);
}

// Inlined in sim.wgsl's think pass — naga forbids passing storage pointers
// into functions, so the controller body lives at the call site.