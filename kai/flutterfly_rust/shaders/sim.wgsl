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
    let scale_out = 2.0 / sqrt(f32(HID));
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
    cells[i].energy = params.start_atp;
    cells[i].age = 0u;
    cells[i].hue = rand01(rh);
    for (var j = 0u; j < HID; j = j + 1u) {
        cells[i].h[j] = 0.0;
    }
    // Spec layer: generalist founders, all traits at t_init.
    // (unrolled: naga forbids variable indexing into array struct fields)
    cells[i].traits[0] = params.t_init;
    cells[i].traits[1] = params.t_init;
    cells[i].traits[2] = params.t_init;
    cells[i].traits[3] = params.t_init;
    cells[i].traits[4] = params.t_init;
    cells[i].bind0 = 0xFFFFFFFFu;
    cells[i].bind1 = 0xFFFFFFFFu;
    cells[i].bind2 = 0xFFFFFFFFu;
    cells[i].bind3 = 0xFFFFFFFFu;
    cells[i].attack_target = 0xFFFFFFFFu;
    cells[i].attack_progress = 0u;
    cells[i].repro_cooldown = 0u;
    cells[i]._c_pad = 0.0;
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

    // Energy channel: diffusion + deterministic external inflow + the
    // spec's background-energy regeneration, capped.
    let e_c = field_a[idx + 0u];
    let e_next = (1.0 - 4.0 * params.diffuse_e) * e_c
               + params.diffuse_e * (field_a[n_idx + 0u] + field_a[s_idx + 0u]
                                   + field_a[w_idx + 0u] + field_a[e_idx + 0u]);
    // Smooth seeded rich/poor patch field for inflow modulation.
    let ph = hash64(params.seed, u32(x), u32(y), 77u, 0u);
    let phase = uniform_f(ph, 0.0, 6.2831853);
    let patch_f = 0.5 + 0.5 * sin(f32(x) * 0.061 + f32(y) * 0.043 + phase);
    let inflow = params.inflow * (0.25 + 1.5 * patch_f);
    field_b[idx + 0u] = min(e_next + inflow + params.field_regen * 0.01, params.e_max);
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
                // Normalize E against a realistic bound (typical field
                // values are ~0.05..0.5, not the e_max cap) so the sensor
                // sees meaningful contrast instead of near-zero input.
                norm = clamp(raw / params.e_norm, 0.0, 1.0); // E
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

    // ---- spec layer: expression helpers + bind/kill/repro eligibility ----
    // Trait-indexed expressions (cell_specifications_final.md §4):
    //   energy production = 2 * traits[0]
    //   reproduction rate = 1 + 2*(traits[1] - traits[4])
    //   movement speed    = 1 + traits[3] - traits[1] - 2*traits[2]
    //   connecting        = 2*traits[2] - traits[4]
    //   resilience        = 1 - traits[0] - traits[1] - traits[3] + traits[2]
    //   overtaking        = 0.5 + 2*traits[4] - traits[2]
    let e_prod = 2.0 * c.traits[0];
    let repro_rate = 1.0 + 2.0 * (c.traits[1] - c.traits[4]);
    let mov_speed = max(0.1, params.base_speed + c.traits[3] - c.traits[1] - 2.0 * c.traits[2]);
    let connect = 2.0 * c.traits[2] - c.traits[4];
    let resil = max(0.1, params.base_resil - c.traits[0] - c.traits[1] - c.traits[3] + c.traits[2]);
    let overtake = max(0.0, params.base_overtake + 2.0 * c.traits[4] - c.traits[2]);

    // Nearest living cell (for bind / kill targeting). Scan a bounded
    // window forward from i for determinism and O(1)-ish cost.
    // The same scan accumulates a cohesion steering vector: living cells
    // are weakly pulled toward their local neighbors (within NEIGHBOR_R).
    // This is what makes structural cells actually clump together so
    // they can meet, touch, and form walls — without it the RNN-driven
    // cells disperse uniformly and bind pairs never accumulate.
    var near_slot = 0xFFFFFFFFu;
    var near_d2 = 1e30;
    var coh_x = 0.0;
    var coh_y = 0.0;
    var coh_n = 0.0;
    // Best bind candidate: the nearest ELIGIBLE (connect >= BIND_MIN),
    // in-contact cell that is not already a full bind partner. Without
    // this the binds pass would only ever consider the single nearest
    // cell, which is often an ineligible high-overtake predator.
    var bind_slot = 0xFFFFFFFFu;
    var bind_d2 = 1e30;
    for (var k = 1u; k <= 256u; k = k + 1u) {
        let cand = (i + k) % params.max_cells;
        if cand == i { continue; }
        let o = cells[cand];
        if o.alive != 1u || o.dead_flag == 1u { continue; }
        var dx = o.x - c.x;
        var dy = o.y - c.y;
        let n2 = f32(params.grid_size);
        if dx > n2 * 0.5 { dx -= n2; } else if dx < -n2 * 0.5 { dx += n2; }
        if dy > n2 * 0.5 { dy -= n2; } else if dy < -n2 * 0.5 { dy += n2; }
        let d2 = dx * dx + dy * dy;
        if d2 < near_d2 {
            near_d2 = d2;
            near_slot = cand;
        }
        // Bind candidate tracking (eligibility checked against the
        // partner's own traits; full-partner check via bind_slot_of).
        if d2 <= CONTACT_R * CONTACT_R {
            let oc = 2.0 * o.traits[2] - o.traits[4];
            if oc >= BIND_MIN && bind_slot_of(o, i) == 0xFFFFFFFFu {
                if d2 < bind_d2 {
                    bind_d2 = d2;
                    bind_slot = cand;
                }
            }
        }
        // Cohesion: pull toward neighbors within NEIGHBOR_R. Bound
        // partners pull harder (structural cells stay together).
        if d2 < NEIGHBOR_R * NEIGHBOR_R && d2 > 1e-6 {
            let d = sqrt(d2);
            var w = 1.0;
            if bind_slot_of(c, cand) != 0xFFFFFFFFu { w = 3.0; }
            coh_x += (dx / d) * w;
            coh_y += (dy / d) * w;
            coh_n = coh_n + 1.0;
        }
    }
    let near_d = sqrt(near_d2);
    let in_contact = near_d <= CONTACT_R; // bind/kill contact radius
    // Normalize the cohesion vector; cap at NEIGHBOR_K per neighbor.
    var cohx = 0.0;
    var cohy = 0.0;
    if coh_n > 0.0 {
        let cl = sqrt(coh_x * coh_x + coh_y * coh_y);
        if cl > 1e-6 {
            cohx = coh_x / cl * min(1.0, coh_n * NEIGHBOR_K);
            cohy = coh_y / cl * min(1.0, coh_n * NEIGHBOR_K);
        }
    }

    // Eligibility flags the act pass enforces (RNN cannot bypass).
    // CellEnergy for the division gate is the cell's actual ATP pool
    // (same scale as divide_base/divide_repro_cut after ATP_SCALE).
    let can_bind = connect >= BIND_MIN;
    let can_kill = c.energy >= params.kill_atp_min;
    let repro_threshold = params.divide_base - params.divide_repro_cut * c.traits[1];
    let cell_energy = c.energy; // ATP pool is the CellEnergy proxy
    let can_repro = c.repro_cooldown == 0u && cell_energy >= repro_threshold;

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
    // (a.cohx / a.cohy are filled in below after the neighbor scan.)
    // Spec-layer eligibility (enforced downstream; RNN cannot bypass).
    a.can_bind = select(0u, 1u, can_bind);
    a.can_kill = select(0u, 1u, can_kill);
    a.can_repro = select(0u, 1u, can_repro);
    a.in_contact = select(0u, 1u, in_contact);
    a.near_slot = near_slot;
    a.near_d = near_d;
    a.repro_threshold = repro_threshold;
    // Cohesion steering (applied on top of the RNN velocity in act).
    a.cohx = cohx;
    a.cohy = cohy;
    a.bind_partner = bind_slot;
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
    // The RNN's desired direction is blended with a cohesion steering
    // vector computed in think (pull toward local neighbors, stronger
    // for bound partners). This is what lets structural cells actually
    // clump into walls instead of dispersing uniformly.
    var mv = vec2<f32>(a.mvx, a.mvy);
    mv = mv + vec2<f32>(a.cohx, a.cohy);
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

    // ---- spec layer: ATP economy (cell_specifications_final.md) ----
    // Energy production trait converts field E into ATP (uptake demand
    // is scaled by the trait in the credit pass); trait upkeep is paid
    // here; movement speed scales the motion cost.
    let e_prod = 2.0 * c.traits[0];
    let mov_speed = max(0.1, params.base_speed + c.traits[3] - c.traits[1] - 2.0 * c.traits[2]);
    // Structural symbiosis: bound cells share the local energy field,
    // so a bound cell with high structural trait harvests more (the
    // connect expression 2*t2 - t4 scales the bonus). This is the
    // fitness payoff that makes the structural trait worth evolving —
    // without it, binding only costs ATP and no lineage specializes.
    var n_bind = 0u;
    if c.bind0 != 0xFFFFFFFFu { n_bind = n_bind + 1u; }
    if c.bind1 != 0xFFFFFFFFu { n_bind = n_bind + 1u; }
    if c.bind2 != 0xFFFFFFFFu { n_bind = n_bind + 1u; }
    if c.bind3 != 0xFFFFFFFFu { n_bind = n_bind + 1u; }
    let connect_expr = max(0.0, 2.0 * c.traits[2] - c.traits[4]);
    let struct_bonus = (params.e_prod_max * 0.5) * connect_expr
                     * (f32(n_bind) / f32(MAX_BIND_PARTNERS));
    let upkeep = params.upkeep_repro * c.traits[1]
               + params.upkeep_struct * c.traits[2]
               + params.upkeep_move * c.traits[3]
               + params.upkeep_overtake * c.traits[4];
    // Scale the base metabolic cost by the movement expression so the
    // trait trade-offs (slower/faster) have metabolic consequences.
    let spec_cost = upkeep + params.motion_cost * mlen * mov_speed;
    var spec_paid = spec_cost;
    if energy < spec_paid {
        spec_paid = energy;
    }
    energy -= spec_paid;
    atomicAdd(&ledger.upkeep_paid_fp, u32(spec_paid * 256.0));
    // Energy production: draw from the local field texel and convert it
    // to ATP. The trait caps the conversion rate; production is bounded
    // by available ATP headroom so the spec economy stays on the same
    // scale as the field energy (see ATP_SCALE in main.rs).
    let prod_rate = params.e_prod_max * e_prod + struct_bonus; // ATP/tick cap
    let headroom = max(params.e_cell_max - energy, 0.0);
    let gained = min(prod_rate, headroom);
    let field_at = field_b[ti_pre * F + 0u];
    let draw = min(field_at, gained * 0.01);         // field units consumed
    field_b[ti_pre * F + 0u] = field_at - draw;
    energy += draw * 100.0;                          // converted ATP
    _ = mov_speed;

    // Reproduction cooldown ticks down.
    var cd = c.repro_cooldown;
    if cd > 0u {
        cd = cd - 1u;
    }
    cells[i].repro_cooldown = cd;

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
    // Spec layer: RNN reproduce action gated by trait-based eligibility.
    if a.can_repro == 0u { return; }
    if c.energy < params.divide_parent_cost + params.divide_child_atp { return; }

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

    // ---- spec energy transfer: parent pays 350, newborn gets 20 ----
    let total = c.energy;
    let after_cost = total - params.divide_parent_cost;
    let child_atp = params.divide_child_atp;
    let parent_keeps = after_cost - child_atp; // deterministic residual
    atomicAdd(&ledger.birth_cost_paid_fp, u32(params.divide_parent_cost * 256.0));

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

    // ---- spec layer: inherit traits with +/- t_mut mutation ----
    // (unrolled with constant indices: naga forbids variable indexing
    //  into a struct's runtime-sized array field)
    {
        let rt = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, 200u);
        let tmut = uniform_f(rt, -params.t_mut, params.t_mut);
        cells[child].traits[0] = clamp(c.traits[0] + tmut, 0.0, 1.0);
        atomicAdd(&ledger.trait_mutations, 1u);
    }
    {
        let rt = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, 201u);
        let tmut = uniform_f(rt, -params.t_mut, params.t_mut);
        cells[child].traits[1] = clamp(c.traits[1] + tmut, 0.0, 1.0);
        atomicAdd(&ledger.trait_mutations, 1u);
    }
    {
        let rt = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, 202u);
        let tmut = uniform_f(rt, -params.t_mut, params.t_mut);
        cells[child].traits[2] = clamp(c.traits[2] + tmut, 0.0, 1.0);
        atomicAdd(&ledger.trait_mutations, 1u);
    }
    {
        let rt = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, 203u);
        let tmut = uniform_f(rt, -params.t_mut, params.t_mut);
        cells[child].traits[3] = clamp(c.traits[3] + tmut, 0.0, 1.0);
        atomicAdd(&ledger.trait_mutations, 1u);
    }
    {
        let rt = hash64(params.seed, params.tick, c.id_lo, EV_MUTATION, 204u);
        let tmut = uniform_f(rt, -params.t_mut, params.t_mut);
        cells[child].traits[4] = clamp(c.traits[4] + tmut, 0.0, 1.0);
        atomicAdd(&ledger.trait_mutations, 1u);
    }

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
    cells[child].energy = child_atp;
    cells[child].age = 0u;
    cells[child].hue = child_hue;
    for (var j = 0u; j < HID; j = j + 1u) {
        cells[child].h[j] = 0.0; // newborn hidden state zero
    }
    cells[child].bind0 = 0xFFFFFFFFu;
    cells[child].bind1 = 0xFFFFFFFFu;
    cells[child].bind2 = 0xFFFFFFFFu;
    cells[child].bind3 = 0xFFFFFFFFu;
    cells[child].attack_target = 0xFFFFFFFFu;
    cells[child].attack_progress = 0u;
    cells[child].repro_cooldown = REPRO_COOLDOWN;
    cells[child]._c_pad = 0.0;
    cells[child].alive = 1u;
    cells[child].dead_flag = 0u;
    cells[child].child_slot = 0xFFFFFFFFu;

    // Parent pays the division cost and enters cooldown; newborn acts
    // only from next tick on.
    cells[i].energy = parent_keeps;
    cells[i].birth_ordinal = ordinal;
    cells[i].child_slot = child;
    cells[i].repro_cooldown = REPRO_COOLDOWN;

    atomicAdd(&ledger.births, 1u);
    atomicAdd(&ledger.live_count, 1u);
}

// ---------------- pass: binds ----------------
// Spec layer: RNN bind action gated by the connecting expression.
// Symmetric: both partners must allow binding and be in contact.
// A bind pair shares velocity (average of desired velocities), which
// is what makes walls / confined spaces possible.
@compute @workgroup_size(64)
fn binds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }
    let a = actions[i];
    // Bind intent = RNN signal output 0 (sig0 > 0), gated by the
    // connecting expression eligibility and physical contact.
    if a.can_bind == 0u { return; }
    if a.sig0 <= 0.0 { return; }
    // bind_partner: nearest eligible, in-contact, non-full candidate
    // found by the think pass (not necessarily the raw nearest cell,
    // which is often an ineligible predator).
    let partner = a.bind_partner;
    if partner == 0xFFFFFFFFu { return; }
    let p = cells[partner];
    if p.alive != 1u || p.dead_flag == 1u { return; }
    let pa = actions[partner];
    // Both must have bind eligibility; the partner does not need to
    // target us back (first mover wins the slot), but must be eligible.
    if pa.can_bind == 0u { return; }
    // Deterministic tie-break: only the lower slot id initiates, so a
    // pair cannot both grab slots in the same tick.
    if i > partner { return; }

    // Already bound? Then just share velocity.
    var already = 0u;
    for (var s = 0u; s < MAX_BIND_PARTNERS; s = s + 1u) {
        var slot = c.bind0;
        if s == 1u { slot = c.bind1; }
        if s == 2u { slot = c.bind2; }
        if s == 3u { slot = c.bind3; }
        if slot == partner { already = 1u; }
    }
    if already == 0u {
        // Add to the first free slot on both sides.
        var free_i = 0xFFFFFFFFu;
        var free_p = 0xFFFFFFFFu;
        for (var s = 0u; s < MAX_BIND_PARTNERS; s = s + 1u) {
            var si = c.bind0;
            if s == 1u { si = c.bind1; }
            if s == 2u { si = c.bind2; }
            if s == 3u { si = c.bind3; }
            var sp = p.bind0;
            if s == 1u { sp = p.bind1; }
            if s == 2u { sp = p.bind2; }
            if s == 3u { sp = p.bind3; }
            if si == 0xFFFFFFFFu && free_i == 0xFFFFFFFFu { free_i = s; }
            if sp == 0xFFFFFFFFu && free_p == 0xFFFFFFFFu { free_p = s; }
        }
        if free_i == 0xFFFFFFFFu || free_p == 0xFFFFFFFFu { return; }
        if free_i == 0u { cells[i].bind0 = partner; }
        if free_i == 1u { cells[i].bind1 = partner; }
        if free_i == 2u { cells[i].bind2 = partner; }
        if free_i == 3u { cells[i].bind3 = partner; }
        if free_p == 0u { cells[partner].bind0 = i; }
        if free_p == 1u { cells[partner].bind1 = i; }
        if free_p == 2u { cells[partner].bind2 = i; }
        if free_p == 3u { cells[partner].bind3 = i; }
        atomicAdd(&ledger.binds, 1u);
    }

    // Shared velocity: average of both desired velocities.
    let mv_i = vec2<f32>(a.mvx, a.mvy);
    let mv_p = vec2<f32>(pa.mvx, pa.mvy);
    let avg = (mv_i + mv_p) * 0.5;
    let alen = length(avg);
    var dir = avg;
    if alen > 1e-6 {
        dir = avg / alen;
    }
    cells[i].vx = dir.x * params.v_max;
    cells[i].vy = dir.y * params.v_max;
    cells[partner].vx = dir.x * params.v_max;
    cells[partner].vy = dir.y * params.v_max;
}

// ---------------- pass: bind_springs ----------------
// Spec layer (§5): bound partners behave like a soft spring at rest
// length BIND_R. Without this, bind pairs still drift apart (their RNNs
// steer independently each tick) and clusters never stabilize into
// walls. The spring pulls stretched pairs together and pushes compressed
// pairs apart, and is applied AFTER binds so it wins over the shared
// velocity write. Only one side (the lower slot) applies the force, so
// the correction is deterministic and symmetric-by-construction.
@compute @workgroup_size(64)
fn bind_springs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }
    let n = f32(params.grid_size);
    var fx = 0.0;
    var fy = 0.0;
    var any = 0u;

    // Unrolled over the four bind slots (naga forbids runtime indexing).
    for (var s = 0u; s < MAX_BIND_PARTNERS; s = s + 1u) {
        var p = c.bind0;
        if s == 1u { p = c.bind1; }
        if s == 2u { p = c.bind2; }
        if s == 3u { p = c.bind3; }
        if p == 0xFFFFFFFFu { continue; }
        if p <= i { continue; } // only the lower slot pulls (deterministic)
        let o = cells[p];
        if o.alive != 1u || o.dead_flag == 1u { continue; }
        var dx = o.x - c.x;
        var dy = o.y - c.y;
        if dx > n * 0.5 { dx -= n; } else if dx < -n * 0.5 { dx += n; }
        if dy > n * 0.5 { dy -= n; } else if dy < -n * 0.5 { dy += n; }
        let d = sqrt(dx * dx + dy * dy);
        if d < 1e-6 { continue; }
        let stretch = d - BIND_R;
        let f = BIND_K * stretch; // >0 pulls together, <0 pushes apart
        fx += (dx / d) * f;
        fy += (dy / d) * f;
        any = 1u;
    }
    if any == 0u { return; }
    // Damped correction: the spring velocity is added on top of the
    // shared velocity and then damped, so pairs oscillate less.
    cells[i].vx += fx * BIND_DRAG;
    cells[i].vy += fy * BIND_DRAG;
}

// ---------------- pass: kills ----------------
// Spec layer: 20-tick continuous-contact kill contest. The attacker's
// RNN kill action starts/continues an attack; eligibility (ATP > 100)
// is enforced in think. On completion, overtaking vs resilience decides
// the winner; the loser dies and spills its ATP.
@compute @workgroup_size(64)
fn kills(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u || c.dead_flag == 1u { return; }
    let a = actions[i];

    // ---- attack state machine ----
    var atk_tgt = c.attack_target;
    var progress = c.attack_progress;

    if atk_tgt == 0xFFFFFFFFu {
        // Not attacking: start one if the RNN wants to and eligible.
        if a.can_kill == 0u || a.in_contact == 0u { return; }
        // RNN kill intent: reuse the uptake action sign as a proxy gate
        // (positive uptake = aggressive/foraging posture).
        if a.uptake <= 0.0 { return; }
        let t = a.near_slot;
        if t == 0xFFFFFFFFu { return; }
        let tc = cells[t];
        if tc.alive != 1u || tc.dead_flag == 1u { return; }
        // Pay the kill cost up front (reduced by overtaking expression).
        let overtake = max(0.0, params.base_overtake + 2.0 * c.traits[4] - c.traits[2]);
        let cost = params.kill_cost * (1.0 - 0.5 * overtake);
        if c.energy < cost { return; }
        cells[i].energy = c.energy - cost;
        atk_tgt = t;
        progress = 1u;
        atomicAdd(&ledger.kill_attempts, 1u);
    } else {
        // Continue an existing attack: requires contact and atk_tgt alive.
        let tc = cells[atk_tgt];
        if tc.alive != 1u || tc.dead_flag == 1u {
            cells[i].attack_target = 0xFFFFFFFFu;
            cells[i].attack_progress = 0u;
            return;
        }
        if a.in_contact == 0u || a.near_slot != atk_tgt {
            // Lost contact: reset progress (no partial credit).
            cells[i].attack_target = 0xFFFFFFFFu;
            cells[i].attack_progress = 0u;
            return;
        }
        progress = progress + 1u;
    }

    cells[i].attack_target = atk_tgt;
    cells[i].attack_progress = progress;
    if progress < KILL_TICKS { return; }

    // ---- resolve: overtaking (ATP-weighted) vs resilience (ATP-weighted) ----
    // ATP weighting uses the spec scale (kill_atp_min = 100 * ATP_SCALE),
    // so a cell at the kill threshold contributes ~1.0x, above it more.
    let atk_w = min(2.0, c.energy / params.kill_atp_min);
    let atk_power = (max(0.0, params.base_overtake + 2.0 * c.traits[4] - c.traits[2]))
                  * atk_w;
    let tc = cells[atk_tgt];
    let def_w = min(2.0, tc.energy / params.kill_atp_min);
    let def_power = (max(0.1, params.base_resil - tc.traits[0] - tc.traits[1] - tc.traits[3] + tc.traits[2]))
                  * def_w;
    if atk_power < def_power {
        // Attacker loses: reset, no death (defender wins the contest).
        cells[i].attack_target = 0xFFFFFFFFu;
        cells[i].attack_progress = 0u;
        return;
    }

    // ---- victim dies: spill ATP, clear bindings ----
    let spilled = tc.energy;
    cells[atk_tgt].energy = 0.0;
    cells[atk_tgt].dead_flag = 1u;
    cells[atk_tgt].attack_target = 0xFFFFFFFFu;
    atomicAdd(&ledger.deaths, 1u);
    atomicAdd(&ledger.kills, 1u);
    atomicAdd(&ledger.spills_fp, u32(spilled * 256.0));

    // Spill: distribute over radius SPILL_FACTOR * CELL_R, proximity-based.
    // share = ATP * (1 - d / radius_max), normalized by the sum of weights
    // over cells in range (single pass: accumulate weights, then apply).
    let spill_r = SPILL_FACTOR * CELL_R;
    let n = f32(params.grid_size);
    var wsum = 0.0;
    // First pass: total weight (for normalization).
    for (var k = 0u; k < params.max_cells; k = k + 1u) {
        if k == atk_tgt { continue; }
        let o = cells[k];
        if o.alive != 1u || o.dead_flag == 1u { continue; }
        var dx = o.x - tc.x;
        var dy = o.y - tc.y;
        if dx > n * 0.5 { dx -= n; } else if dx < -n * 0.5 { dx += n; }
        if dy > n * 0.5 { dy -= n; } else if dy < -n * 0.5 { dy += n; }
        let d = sqrt(dx * dx + dy * dy);
        if d > spill_r { continue; }
        wsum += 1.0 - d / spill_r;
    }
    // Second pass: apply normalized proximity shares.
    if wsum > 1e-6 {
        for (var k = 0u; k < params.max_cells; k = k + 1u) {
            if k == atk_tgt { continue; }
            let o = cells[k];
            if o.alive != 1u || o.dead_flag == 1u { continue; }
            var dx = o.x - tc.x;
            var dy = o.y - tc.y;
            if dx > n * 0.5 { dx -= n; } else if dx < -n * 0.5 { dx += n; }
            if dy > n * 0.5 { dy -= n; } else if dy < -n * 0.5 { dy += n; }
            let d = sqrt(dx * dx + dy * dy);
            if d > spill_r { continue; }
            let share = spilled * (1.0 - d / spill_r) / wsum;
            cells[k].energy = min(o.energy + share, params.e_cell_max * 100.0);
        }
    }

    // Clear all bindings involving the victim (opens walls).
    cells[atk_tgt].bind0 = 0xFFFFFFFFu;
    cells[atk_tgt].bind1 = 0xFFFFFFFFu;
    cells[atk_tgt].bind2 = 0xFFFFFFFFu;
    cells[atk_tgt].bind3 = 0xFFFFFFFFu;
    for (var k = 0u; k < params.max_cells; k = k + 1u) {
        if k == atk_tgt { continue; }
        let o = cells[k];
        if o.alive != 1u { continue; }
        if o.bind0 == atk_tgt { cells[k].bind0 = 0xFFFFFFFFu; }
        if o.bind1 == atk_tgt { cells[k].bind1 = 0xFFFFFFFFu; }
        if o.bind2 == atk_tgt { cells[k].bind2 = 0xFFFFFFFFu; }
        if o.bind3 == atk_tgt { cells[k].bind3 = 0xFFFFFFFFu; }
    }

    // Attacker finishes the attack.
    cells[i].attack_target = 0xFFFFFFFFu;
    cells[i].attack_progress = 0u;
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
        cells[i].bind0 = 0xFFFFFFFFu;
        cells[i].bind1 = 0xFFFFFFFFu;
        cells[i].bind2 = 0xFFFFFFFFu;
        cells[i].bind3 = 0xFFFFFFFFu;
        cells[i].attack_target = 0xFFFFFFFFu;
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

// ---------------- pass: read_cells ----------------
// Debug/inspection API support: compact up to `params.initial_count`
// living cells into a flat staging buffer for CPU readback.
// Record (32 bytes): x, y, vx, vy, energy, speed, id_lo, id_hi.
// Written into the ledger's spare region? No — into a dedicated
// staging buffer bound at group(0) @binding(1) of a separate bind
// group (see main.rs "readback" bind group layout).
struct ReadRec {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    energy: f32,
    speed: f32,
    id_lo: u32,
    id_hi: u32,
    // ---- spec-layer telemetry ----
    traits: array<f32, NT>, // 5 trait values (for frontend inspection)
    n_bind: u32,            // number of active bindings
    attacking: u32,         // 1 = currently running a kill attack
};

@group(1) @binding(0) var<storage, read_write> out_recs: array<ReadRec>;
@group(1) @binding(1) var<storage, read_write> out_count: atomic<u32>;

@compute @workgroup_size(64)
fn read_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.max_cells { return; }
    let c = cells[i];
    if c.alive != 1u { return; }
    let slot = atomicAdd(&out_count, 1u);
    if slot >= params.initial_count { return; } // buffer full; stop
    out_recs[slot].x = c.x;
    out_recs[slot].y = c.y;
    out_recs[slot].vx = c.vx;
    out_recs[slot].vy = c.vy;
    out_recs[slot].energy = c.energy;
    out_recs[slot].speed = sqrt(c.vx * c.vx + c.vy * c.vy);
    out_recs[slot].id_lo = c.id_lo;
    out_recs[slot].id_hi = c.id_hi;
    // (unrolled: naga forbids variable indexing into array struct fields)
    out_recs[slot].traits[0] = c.traits[0];
    out_recs[slot].traits[1] = c.traits[1];
    out_recs[slot].traits[2] = c.traits[2];
    out_recs[slot].traits[3] = c.traits[3];
    out_recs[slot].traits[4] = c.traits[4];
    var nb = 0u;
    if c.bind0 != 0xFFFFFFFFu { nb = nb + 1u; }
    if c.bind1 != 0xFFFFFFFFu { nb = nb + 1u; }
    if c.bind2 != 0xFFFFFFFFu { nb = nb + 1u; }
    if c.bind3 != 0xFFFFFFFFu { nb = nb + 1u; }
    out_recs[slot].n_bind = nb;
    out_recs[slot].attacking = select(0u, 1u, c.attack_target != 0xFFFFFFFFu);
}

// ---------------- pass: read_field ----------------
// Downsamples the committed E field (channel 0 of field_a) into a
// coarse texture for the frontend heatmap. Output is field_n x field_n
// floats in a dedicated buffer (binding 2 of group 1); each output
// texel averages a (grid/field_n) texel block.
//
// Binding group(1): [0] out_recs, [1] out_count, [2] out_field.
// grid_n and field_n are packed into out_count as (grid_n | field_n<<16)
// by main.rs before dispatch (atomic u32 read as plain bits here).

@group(1) @binding(2) var<storage, read_write> out_field: array<f32>;

@compute @workgroup_size(64)
fn read_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let packed = atomicLoad(&out_count);
    let gn = packed & 0xFFFFu;
    let fn_ = (packed >> 16u) & 0xFFFFu;
    if fn_ == 0u { return; }

    let t = gid.x;
    if t >= fn_ * fn_ { return; }
    let ox = t % fn_;
    let oy = t / fn_;

    // Integer block size; handle non-divisible grids by clamping.
    let bs = max(1u, gn / fn_);
    let x0 = ox * bs;
    let y0 = oy * bs;

    var sum = 0.0;
    var cnt = 0.0;
    for (var dy = 0u; dy < bs; dy = dy + 1u) {
        let yy = min(y0 + dy, gn - 1u);
        for (var dx = 0u; dx < bs; dx = dx + 1u) {
            let xx = min(x0 + dx, gn - 1u);
            sum += field_a[(yy * gn + xx) * F + 0u];
            cnt += 1.0;
        }
    }
    out_field[t] = sum / max(cnt, 1.0);
}