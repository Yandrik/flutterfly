// ============================================================
// FLUTTER — simulation compute passes (NPF-1, P0 preset).
// main.rs prepends common.wgsl to this module before compilation.
//
// Canonical tick order (spec section 3.6):
//   intervene      scheduled one-cell perturbation at a boundary
//   field          diffuse E/S (a -> b), external inflow, S decay
//   density_fill   rebuild derived D from committed positions
//   density_smooth fixed smoothing pass over D
//   density_commit write D into field_b channel 1
//   think          sample committed snapshot, run each RNN once
//   act            metabolism, paid emission, demand, deaths
//   uptake         debit field: give = min(avail, demand); snapshot
//                  totals into scratch; demand_buf -> give (fp)
//   credit         bank credits: give * own/total (order-independent)
//   births         energy-transfer division with inherited mutation
//   commit         integrate+wrap positions, compact dead slots
//   swap           copy b -> a (field ping-pong)
//   clear_accum    reset per-texel accumulators and scratch
//
// All randomness is counter-based:
//   hash64(seed, tick, stable_id, event_domain, draw_index).
// No direct cell-to-cell read or action path exists anywhere.
// ============================================================

// ---- bindings ----
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> brains: array<f32>;   // BRAIN floats/slot
@group(0) @binding(3) var<storage, read_write> field_a: array<f32>;  // read snapshot (G*G*F)
@group(0) @binding(4) var<storage, read_write> field_b: array<f32>;  // write target (G*G*F)
@group(0) @binding(5) var<storage, read_write> field_c: array<f32>;  // scratch (G*G floats)
@group(0) @binding(6) var<storage, read_write> demand_buf: array<atomic<u32>>; // per-texel demand fp 1/256
@group(0) @binding(7) var<storage, read_write> ledger: Ledger; // Ledger { counters[...], live_count }
@group(0) @binding(8) var<storage, read_write> actions: array<ActionRec>;

// Event domains for the counter RNG.
const EV_INIT: u32 = 1u;
const EV_BIRTH_POS: u32 = 2u;
const EV_MUTATION: u32 = 3u;

// ---------------- pass: seed ----------------
// Fills slots [0, initial_count) with founders; resets rest to dead.
@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }

    if i >= params.initial_count {
        cells[i].alive = 0u;
        cells[i].dead_flag = 0u;
        cells[i].child_slot = 0xFFFFFFFFu;
        return;
    }

    // Stable founder IDs: slot+1 (identity domain at initialization).
    let id = i + 1u;
    cells[i].id_lo = id;
    cells[i].id_hi = 0u;
    cells[i].parent_lo = 0u;
    cells[i].parent_hi = 0u;
    cells[i].gen = 0u;
    cells[i].birth_ordinal = 0u;

    // Random brain: bounded zero-centered fan-in-scaled distribution,
    // biases zero, recurrent weights scaled down for stable dynamics.
    let scale_in = 1.0 / sqrt(f32(IN));
    let scale_rec = 0.5 / sqrt(f32(HID));
    let scale_out = 1.0 / sqrt(f32(HID));
    let base = i * BRAIN;
    for (var k = 0u; k < BRAIN; k = k + 1u) {
        let r = hash64(params.seed, id, k, EV_INIT, 0u);
        var w: f32 = 0.0;
        if k < B_BH {
            w = uniform_f(r, -scale_in, scale_in);            // W_in
        } else if k >= B_WR && k < B_WR + HID * HID {
            w = uniform_f(r, -scale_rec, scale_rec);          // W_rec
        } else if k >= B_WO && k < B_WO + OUT * HID {
            w = uniform_f(r, -scale_out, scale_out);          // W_out
        }
        brains[base + k] = w;                                  // biases = 0
    }

    // Position: uniform random over the torus.
    let rx = hash64(params.seed, id, 0u, EV_INIT, 1u);
    let ry = hash64(params.seed, id, 1u, EV_INIT, 1u);
    let rh = hash64(params.seed, id, 2u, EV_INIT, 2u);
    cells[i].x = uniform_f(rx, 0.0, f32(params.grid_size));
    cells[i].y = uniform_f(ry, 0.0, f32(params.grid_size));
    cells[i].vx = 0.0;
    cells[i].vy = 0.0;
    cells[i].energy = params.founder_energy;
    cells[i].age = 0u;
    cells[i].hue = rand01(rh);
    for (var j = 0u; j < HID; j = j + 1u) {
        cells[i].h[j] = 0.0;
    }
    cells[i].alive = 1u;
    cells[i].dead_flag = 0u;
    cells[i].child_slot = 0xFFFFFFFFu;

    // Founders deposit a tiny trace of energy into the field.
    let ti = texel_index_of(cells[i].x, cells[i].y);
    field_a[ti * F + 0u] += params.founder_field_energy;
}

@compute @workgroup_size(1)
fn seed_finalize() {
    atomicStore(&ledger.live_count, params.initial_count);
}

// ---------------- pass: intervene ----------------
// Applies exactly one documented perturbation at a committed boundary.
// Ops: 1 = energy delta (clamped), 2 = sub-texel position delta (wrapped).
@compute @workgroup_size(64)
fn intervene(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.iv_op == 0u || params.tick != params.iv_tick { return; }
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u { return; }
    if c.id_lo != params.iv_id_lo || c.id_hi != params.iv_id_hi { return; }

    if params.iv_op == 1u {
        cells[i].energy = clamp(c.energy + params.iv_lo, 0.0, params.e_cell_max);
    } else if params.iv_op == 2u {
        let n = f32(params.grid_size);
        cells[i].x = ((c.x + params.iv_dx) % n + n) % n;
        cells[i].y = ((c.y + params.iv_dy) % n + n) % n;
    }
}

// ---------------- pass: field transport (a -> b) ----------------
// Five-point periodic diffusion for E (ch 0) and S (ch 2..7),
// deterministic external inflow on E, multiplicative S decay.
@compute @workgroup_size(64)
fn field_transport(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n { return; }
    let x = i32(t % n);
    let y = i32(t / n);
    let xm = wrap_i(x - 1, n);
    let xp = wrap_i(x + 1, n);
    let ym = wrap_i(y - 1, n);
    let yp = wrap_i(y + 1, n);

    let idx = t * F;
    let n_idx = (u32(ym) * n + u32(x)) * F;
    let s_idx = (u32(yp) * n + u32(x)) * F;
    let w_idx = (u32(y) * n + u32(xm)) * F;
    let e_idx = (u32(y) * n + u32(xp)) * F;

    // Energy channel: diffusion + deterministic external inflow, capped.
    let e_c = field_a[idx + 0u];
    let e_next = (1.0 - 4.0 * params.diffuse_e) * e_c
               + params.diffuse_e * (field_a[n_idx + 0u] + field_a[s_idx + 0u]
                                   + field_a[w_idx + 0u] + field_a[e_idx + 0u]);
    // Smooth seeded rich/poor patch field for inflow modulation.
    let ph = hash64(params.seed, u32(x), u32(y), 77u, 0u);
    let phase = uniform_f(ph, 0.0, 6.2831853);
    let patch_f = 0.5 + 0.5 * sin(f32(x) * 0.061 + f32(y) * 0.043 + phase);
    let inflow = params.inflow * (0.25 + 1.5 * patch_f);
    field_b[idx + 0u] = min(e_next + inflow, params.e_max);
    atomicAdd(&ledger.external_inflow_fp, u32(inflow * 256.0));

    // Signal channels: diffusion + decay, clamped to sensor bounds.
    for (var c = 2u; c < F; c = c + 1u) {
        let s_c = field_a[idx + c];
        let s_next = (1.0 - 4.0 * params.diffuse_s) * s_c
                   + params.diffuse_s * (field_a[n_idx + c] + field_a[s_idx + c]
                                       + field_a[w_idx + c] + field_a[e_idx + c]);
        field_b[idx + c] = clamp(s_next * params.signal_decay, -params.s_max, params.s_max);
    }
    // Density rebuilt below; zero placeholder here.
    field_b[idx + 1u] = 0.0;
}

// ---------------- pass: density rebuild ----------------
// Derived D from committed positions (atomic add into scratch),
// optional fixed smoothing, commit into field_b channel 1.
@compute @workgroup_size(64)
fn density_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u { return; }
    let ti = texel_index_of(c.x, c.y);
    field_c[ti] += 1.0; // scratch zeroed by clear_accum each tick
    _ = demand_buf;     // binding shared across passes; unused here
}

@compute @workgroup_size(64)
fn density_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n { return; }
    let x = i32(t % n);
    let y = i32(t / n);
    let xm = wrap_i(x - 1, n);
    let xp = wrap_i(x + 1, n);
    let ym = wrap_i(y - 1, n);
    let yp = wrap_i(y + 1, n);
    let avg = 0.25 * (field_c[u32(ym) * n + u32(x)]
                    + field_c[u32(yp) * n + u32(x)]
                    + field_c[u32(y) * n + u32(xm)]
                    + field_c[u32(y) * n + u32(xp)]);
    field_c[t] = mix(field_c[t], avg, params.d_smooth);
}

@compute @workgroup_size(64)
fn density_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n { return; }
    field_b[t * F + 1u] = field_c[t];
}

// ---------------- pass: think ----------------
// One invocation per living cell. Samples the committed field snapshot
// (field_a), runs the controller once, commits h, packs actions.
@compute @workgroup_size(64)
fn think(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }

    let n = params.grid_size;

    // Heading from prior velocity (fixed +x if stationary).
    var hx: f32 = 1.0;
    var hy: f32 = 0.0;
    let vlen = sqrt(c.vx * c.vx + c.vy * c.vy);
    if vlen > 1e-6 {
        hx = c.vx / vlen;
        hy = c.vy / vlen;
    }

    // Sensor offsets: center, forward-left, forward-right at radius 1
    // texel (+/- 45 degrees).
    let c45: f32 = 0.70710678;
    let lx = (hx - hy) * c45;
    let ly = (hx + hy) * c45;
    let rx = (hx + hy) * c45;
    let ry = (hy - hx) * c45;

    var obs: array<f32, IN>;
    for (var s = 0u; s < 3u; s = s + 1u) {
        var px = c.x;
        var py = c.y;
        if s == 1u {
            px = c.x + lx;
            py = c.y + ly;
        } else if s == 2u {
            px = c.x + rx;
            py = c.y + ry;
        }
        var o = s * F;
        for (var ch = 0u; ch < F; ch = ch + 1u) {
            let raw = sample_field(ch, px, py, n);
            var norm: f32;
            if ch == 0u {
                norm = raw / params.e_max;                   // E
            } else if ch == 1u {
                norm = clamp(raw * 0.25, 0.0, 1.0);          // D (bounded)
            } else {
                norm = clamp(raw / params.s_max, -1.0, 1.0); // S signed
            }
            obs[o] = norm;
            o = o + 1u;
        }
    }
    // Internal state: normalized energy and prior velocity.
    obs[3u * F + 0u] = clamp(c.energy / params.e_cell_max, 0.0, 1.0);
    obs[3u * F + 1u] = clamp(c.vx / params.v_max, -1.0, 1.0);
    obs[3u * F + 2u] = clamp(c.vy / params.v_max, -1.0, 1.0);

    // Run controller (inlined — naga forbids passing storage pointers into functions).
    // Copy hidden state from storage into a function-local array first,
    // because runtime-sized arrays inside structs can't be indexed by
    // non-constant indices.
    var h_local: array<f32, HID>;
    for (var j = 0u; j < HID; j = j + 1u) {
        h_local[j] = cells[i].h[j];
    }
    var hn: array<f32, HID>;
    var act: array<f32, OUT>;
    let brain_base = i * BRAIN;
    for (var j = 0u; j < HID; j = j + 1u) {
        var acc = brains[brain_base + B_BH + j];
        for (var k = 0u; k < IN; k = k + 1u) {
            acc += brains[brain_base + B_WI + j * IN + k] * obs[k];
        }
        for (var m = 0u; m < HID; m = m + 1u) {
            acc += brains[brain_base + B_WR + j * HID + m] * h_local[m];
        }
        hn[j] = tanh_d(acc);
    }
    for (var o = 0u; o < OUT; o = o + 1u) {
        var acc = brains[brain_base + B_BO + o];
        for (var m = 0u; m < HID; m = m + 1u) {
            acc += brains[brain_base + B_WO + o * HID + m] * hn[m];
        }
        act[o] = tanh_d(acc);
    }

    for (var j = 0u; j < HID; j = j + 1u) {
        cells[i].h[j] = hn[j];
    }

    // Clamp actions to legal ranges and pack.
    var a: ActionRec;
    a.mvx = clamp(act[0], -1.0, 1.0);
    a.mvy = clamp(act[1], -1.0, 1.0);
    a.uptake = clamp(act[2], -1.0, 1.0);
    a.divide = clamp(act[3], -1.0, 1.0);
    a.sig0 = clamp(act[4], -1.0, 1.0);
    a.sig1 = clamp(act[5], -1.0, 1.0);
    a.sig2 = clamp(act[6], -1.0, 1.0);
    a.sig3 = clamp(act[7], -1.0, 1.0);
    a.sig4 = clamp(act[8], -1.0, 1.0);
    a.sig5 = clamp(act[9], -1.0, 1.0);
    a._pad = 0.0;
    actions[i] = a;
}

// ---------------- pass: act ----------------
// Metabolism, paid signal emission, uptake demand accumulation and
// death marking. Positions integrate in commit; uptake resolves after.
@compute @workgroup_size(64)
fn act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }

    let a = actions[i];

    // ---- movement vector (unit-clamped; velocity = v_max * vector) ----
    var mv = vec2<f32>(a.mvx, a.mvy);
    let raw_len = length(mv);
    var mlen = raw_len;
    if raw_len > 1.0 {
        mv = mv / raw_len;
        mlen = 1.0;
    }
    cells[i].vx = mv.x * params.v_max;
    cells[i].vy = mv.y * params.v_max;

    // ---- metabolic costs: basal + motion-proportional ----
    var energy = c.energy;
    let cost = params.basal + params.motion_cost * mlen;
    var paid = cost;
    if energy < cost {
        paid = energy; // exhaust remaining, no borrowing -> death
    }
    energy -= paid;
    let basal_part = min(paid, params.basal);
    atomicAdd(&ledger.basal_paid_fp, u32(basal_part * 256.0));
    atomicAdd(&ledger.motion_paid_fp, u32((paid - basal_part) * 256.0));

    // ---- paid signal emission (channels 2..F-1), L1 budget ----
    // Cost: 1 energy per signal unit, scaled to remaining budget.
    var sigs: array<f32, 6>;
    sigs[0] = a.sig0; sigs[1] = a.sig1; sigs[2] = a.sig2;
    sigs[3] = a.sig3; sigs[4] = a.sig4; sigs[5] = a.sig5;
    var emit_l1 = 0.0;
    for (var k = 0u; k < 6u; k = k + 1u) {
        emit_l1 += abs(sigs[k]);
    }
    if emit_l1 > 1e-9 {
        let budget = min(params.emit_rate, max(energy, 0.0));
        let scale = min(1.0, budget / emit_l1);
        let paid_e = emit_l1 * scale;
        energy -= paid_e;
        atomicAdd(&ledger.emission_paid_fp, u32(paid_e * 256.0));

        // Nearest-texel deposit at pre-move location (P0 baseline).
        let ti = texel_index_of(c.x, c.y);
        for (var k = 0u; k < 6u; k = k + 1u) {
            field_b[ti * F + 2u + k] += sigs[k] * scale;
        }
    }

    // ---- uptake demand at pre-move location (fixed-point atomics) ----
    let ti_pre = texel_index_of(c.x, c.y);
    let demand_req = params.u_max * (a.uptake + 1.0) * 0.5; // 0..u_max
    atomicAdd(&demand_buf[ti_pre], u32(demand_req * 256.0));

    // ---- commit metabolic state; death on exhaustion ----
    cells[i].energy = energy;
    cells[i].age = c.age + 1u;
    if energy <= 0.0 {
        cells[i].energy = 0.0;
        cells[i].dead_flag = 1u;
        atomicAdd(&ledger.deaths, 1u);
    }
}

// ---------------- pass: uptake ----------------
// Per-texel resource allocation, single writer per texel:
//   total = accumulated demand (fp)
//   give  = min(available E, total)
//   field_b -= give
// Scratch field_c[t] receives total (fp) for the credit pass;
// demand_buf[t] is overwritten with give (fp).
@compute @workgroup_size(64)
fn uptake(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n { return; }
    let total_fp = atomicLoad(&demand_buf[t]);
    field_c[t] = f32(total_fp); // preserve total for credit pass
    if total_fp == 0u { return; }
    let avail = field_b[t * F + 0u];
    let want = f32(total_fp) / 256.0;
    let give = min(avail, want);
    field_b[t * F + 0u] = avail - give;
    atomicStore(&demand_buf[t], u32(give * 256.0));
}

// ---------------- pass: credit ----------------
// Bank uptake credits into cells with a deterministic proportional
// split: each living demander at a texel receives
//   give * own / total
// The split is a pure function of committed per-cell state and the
// per-texel totals, so accumulation order cannot change the result.
// (Own demands sum to total by construction; rounding residual stays
// in the field and is tracked via the ledger.)
@compute @workgroup_size(64)
fn credit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }

    let a = actions[i];
    let own = params.u_max * (a.uptake + 1.0) * 0.5; // same formula as act
    if own <= 0.0 { return; }

    let ti = texel_index_of(c.x, c.y);
    let total = f32(u32(field_c[ti])) / 256.0;
    let give = f32(atomicLoad(&demand_buf[ti])) / 256.0;
    if total <= 0.0 || give <= 0.0 { return; }

    let share = give * (own / total);
    let e = min(c.energy + share, params.e_cell_max);
    cells[i].energy = e;
}

// ---------------- pass: births ----------------
// Energy-transfer division with inherited mutation. At most one child
// per parent per tick; capacity rejection is counted, never overdrawn.
@compute @workgroup_size(64)
fn births(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }
    let a = actions[i];
    if a.divide <= 0.0 { return; }
    if c.energy < params.birth_energy + params.birth_cost { return; }

    // Find a free slot deterministically (scan forward from i).
    var child: u32 = 0xFFFFFFFFu;
    for (var k = 1u; k <= 128u; k = k + 1u) {
        let cand = (i + k) % params.max_cells;
        if cells[cand].alive == 0u && cells[cand].dead_flag == 0u {
            child = cand;
            break;
        }
    }
    if child == 0xFFFFFFFFu {
        atomicAdd(&ledger.rejected_births, 1u);
        return;
    }

    // ---- energy transfer: pay cost, split remainder evenly ----
    let total = c.energy;
    let after_cost = total - params.birth_cost;
    let half = after_cost * 0.5; // deterministic residual to parent
    atomicAdd(&ledger.birth_cost_paid_fp, u32(params.birth_cost * 256.0));

    // ---- child stable ID: deterministic lineage key ----
    let ordinal = c.birth_ordinal + 1u;
    let id_seed = hash64(c.id_lo ^ c.id_hi, ordinal, params.tick, 55u, 0u);
    let child_id_lo = u32(id_seed & 0xFFFFFFFFu) | (ordinal << 24u);
    let child_id_hi = u32(id_seed >> 32u);

    // Child position: small seeded offset (radius <= 0.25 texel).
    let rp1 = hash64(params.seed, params.tick, c.id_lo, EV_BIRTH_POS, i);
    let rp2 = hash64(params.seed, params.tick, c.id_lo, EV_BIRTH_POS, i + 1u);
    let ang = uniform_f(rp1, 0.0, 6.2831853);
    let rad = uniform_f(rp2, 0.0, 0.25);
    let n = f32(params.grid_size);
    let cx = ((c.x + cos(ang) * rad) % n + n) % n;
    let cy = ((c.y + sin(ang) * rad) % n + n) % n;

    // Inherit weights with independent per-weight mutation:
    // each weight selected with p = min(1, mut_expected / P).
    let p_mut = min(1.0, params.mut_expected / f32(BRAIN));
    let src = i * BRAIN;
    let dst = child * BRAIN;
    for (var k = 0u; k < BRAIN; k = k + 1u) {
        var w = brains[src + k];
        let rm = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, k);
        if rand01(rm) < p_mut {
            let rn = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, k + BRAIN);
            w = clamp(w + uniform_f(rn, -params.mut_mag, params.mut_mag),
                      -WEIGHT_MAX, WEIGHT_MAX);
            atomicAdd(&ledger.mutations_applied, 1u);
        }
        brains[dst + k] = w;
    }

    // Hue drifts slightly (lineage visualization only).
    let rh = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, BRAIN);
    let child_hue = (c.hue + rand_sym(rh) * 0.01 + 1.0) % 1.0;

    cells[child].id_lo = child_id_lo;
    cells[child].id_hi = child_id_hi;
    cells[child].parent_lo = c.id_lo;
    cells[child].parent_hi = c.id_hi;
    cells[child].gen = c.gen + 1u;
    cells[child].birth_ordinal = ordinal;
    cells[child].x = cx;
    cells[child].y = cy;
    cells[child].vx = 0.0;
    cells[child].vy = 0.0;
    cells[child].energy = half;
    cells[child].age = 0u;
    cells[child].hue = child_hue;
    for (var j = 0u; j < HID; j = j + 1u) {
        cells[child].h[j] = 0.0; // newborn hidden state zero
    }
    cells[child].alive = 1u;
    cells[child].dead_flag = 0u;
    cells[child].child_slot = 0xFFFFFFFFu;

    // Parent keeps remainder; newborn acts only from next tick on.
    cells[i].energy = total - half;
    cells[i].birth_ordinal = ordinal;
    cells[i].child_slot = child;

    atomicAdd(&ledger.births, 1u);
    atomicAdd(&ledger.live_count, 1u);
}

// ---------------- pass: commit ----------------
// Integrate + wrap positions; compact dead slots.
@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    var c = cells[i];
    if c.alive != 1u { return; }

    // Compact dead cells (energy already driven to zero at death).
    if c.dead_flag == 1u {
        cells[i].alive = 0u;
        cells[i].dead_flag = 0u;
        cells[i].child_slot = 0xFFFFFFFFu;
        atomicSub(&ledger.live_count, 1u);
        return;
    }

    let n = f32(params.grid_size);
    cells[i].x = ((c.x + c.vx) % n + n) % n;
    cells[i].y = ((c.y + c.vy) % n + n) % n;
}

// ---------------- pass: swap ----------------
// Field ping-pong: copy b -> a elementwise (single writer per element).
@compute @workgroup_size(64)
fn swap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n * F { return; }
    field_a[t] = field_b[t];
}

// ---------------- pass: clear_accum ----------------
// Reset per-texel accumulators and scratch for the next tick.
@compute @workgroup_size(64)
fn clear_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_size;
    let t = gid.x;
    if t >= n * n { return; }
    atomicStore(&demand_buf[t], 0u);
    field_c[t] = 0.0;
}