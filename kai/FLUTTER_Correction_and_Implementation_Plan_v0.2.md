# FLUTTER v0.2 — Neural particle ecosystems
## Corrective specification and implementation handoff

**Date:** 2026-12-11 | **Status:** proposed technical baseline for implementation-owner approval  
**Team:** Strange Attractors (working name) | **Theme:** Butterfly Effect  
**Companion evidence:** `FLUTTER_Research_Dossier_v0.2.md`  
**Supersedes:** conflicting simulation, scaling and test requirements in `FLUTTER_Work_Package_v0.1`.

## 0. Direction to the implementation owner and their agents

This is a correction and initial engineering plan, not a request to discard a working repository or a claim that any code has been modified. Implementation belongs to another teammate. The existing codebase has not been inspected. Start with a brief gap audit of the current branch, preserve useful interfaces and tests, and agree the minimal migration with the owner. Use this document as the proposed specification once approved; report deviations explicitly rather than silently substituting v0.1 behavior. The research dossier explains which facts are public evidence versus original design choices.

**Product:** a digital microscope for a continuous, neural artificial-life ecosystem that can be forked into matched counterfactual worlds. The desired demonstration is that one small state change can alter the emergence or persistence of spatial structures and ecological histories, not merely cause arbitrary dots to move apart.

**Must remain true:** every live cell has an independent heritable neural controller; cells occupy continuous positions; all ecological coupling passes through fields; selection is through energy-dependent persistence and division with mutation; no engineered organism templates, explicit predator/prey rules, direct pairwise forces, gradient training or global fitness rewards. These constraints follow the public architectural description. Everything more specific below is a proposed FLUTTER design, not recovered creator equations.

**Do not block on** matching 3M cells, 20k parameters, reproducing fish exactly, building an advanced renderer or running 1,000 trials. Make the smallest honest neural ecology and prove the experimental control first.

## 1. Corrective delta from v0.1

| Existing requirement | v0.2 correction | Migration action |
|---|---|---|
| Discrete 2D occupancy, one agent per site | Continuous 2D particle positions over a grid of fields; multiple particles per region | Replace occupancy/move arbitration; retain toroidal coordinates, seed/config plumbing and tests where appropriate |
| Eight integer behavioral traits | Independently mutable recurrent controller weights | Replace trait genome/trait scoring; preserve stable IDs and lineage history |
| Handwritten nutrient attraction, movement and emission decisions | Local field observations drive bounded RNN actions | Keep only primitive physics and resource constraints in engine |
| Planned explicit adhesion, predation, cooperation | No such mechanics in baseline | Remove from roadmap; evaluate any analogous behavior as emergent |
| Two fixed fields | Spendable energy, derived density and signed communication channels | Generalize field buffers and add field sampling, uptake and deposition |
| Integer-only lattice decisions | Continuous positions with a deterministic numeric representation; explicit numerical policy for controllers and accumulations | Retain reproducible execution intent, change numeric implementation |
| Exact site occupancy difference | Binned density, energy and chemical state differences plus trajectory/morphology metrics | Preserve UI comparison and matched-tick protocol; update semantics |
| 100k–1M cells with cheap per-cell state | Neural parameters and field traffic dominate; reduce population until measured | Revise performance estimates, not necessarily visual density |
| Three GPUs, one independent world per device | Retain | Keep A/control, B/perturbation, C/no-op twin until validation |

Retain the existing orchestration, frontend shell, checkpoint interfaces, deterministic RNG intent, seed sweeps, experiment logging and fallback recording where compatible. Version all incompatible state and config schemas; do not try to deserialize v0.1 checkpoints as v0.2 worlds.

## 2. Scope and definition of done

- **P0 (must ship):** single neural world with genuine energy-limited reproduction and mutation; continuous movement and field-only interaction; deterministic matched fork/replay; control A and twin C remain identical, one minimal change to B; three live or matched-tick views, divergence heatmap, population/energy/lineage plots; one real recorded reproducible experiment if live outcomes are subtle.
- **P1:** richer signals/sensors and a demonstrably persistent moving or organized structure if found; behavior coloring; zoom/select/inspect; measured scaling to 100k cells/world if feasible; longer experiment sweeps.
- **P2:** ~20k weights/controller, higher populations, alternative interventions, batched paired futures, quantitative morphology analysis. No promise of multicellular organisms or a particular morphology.

A stable modest-scale system with auditable branching beats a high-density but uncontrolled demo. A plain diffusion demo without neural inheritance is a development fixture, not the final product.

## 3. Proposed reference model (NPF-1)

All rules in this section are our starting choices. Tune parameters in versioned presets based on experiments, not during a matched comparison. Maintain a small readable CPU reference implementation; optimize the GPU version against fixtures. P0 must not have any direct cell-to-cell read or action path.

### 3.1 State and geometry

- Toroidal square continuous domain `[0,L)²`, initially `L=G` in field texel units. Field grid `G×G`, initially G=256; periodic boundaries. Start with 10k randomly placed founders (smoke tests 128–1024 agents at G=64–128). Allow co-location; field-mediated resource competition provides local coupling. No collision or adhesion rules.
- Each agent: stable ID, founder/parent ID, birth ordinal, generation, position x/y, prior velocity x/y, internal energy, age (telemetry), recurrent hidden vector h, independently mutable parameter vector W, active flag. Stable identity must not depend on array slot or GPU thread. Store max capacity and active count separately.
- Field channels: `E` nonnegative consumable resource; `D` derived particle density; `S[0..F-3]` signed signals. F=8 initially (6 signals), F=32 later (30 signals). D is reconstructed from particle positions, never an energy resource. Signals cannot be eaten. E and S are persistent; D is derived. All channels are part of the observation ABI.
- Founders: weights randomized using a fixed seeded distribution, h=0, energy=2 reference units; debit founder energy from an explicitly logged external initialization budget. Random spawning after initialization is OFF by default, configurable only with explicit energy input and deterministic schedule. This is a simplification; creator mentioned random spawning but exact policy is unknown.

### 3.2 Field update and local observation

Use a stable periodic five-point diffusion stencil for E and S:

```text
next = (1 - 4*d) * center + d * (north + south + east + west)
0 <= d <= 0.25
```

Proposed `d_E=0.08`, `d_S=0.16`; signal decay `S *= 0.98` after diffusion. Track rounding error and E clipping/overflow, rather than silently discarding it. E has deterministic external inflow from a fixed seeded resource map (start with smooth rich/poor patches; e.g. mean 0.001 energy/texel/tick and cap at E_max=4); log actual accepted inflow and rejected external proposals separately. Initial E=0.5 energy/texel. These values are exploration defaults, not calibrated equilibria. Rebuild density by deterministic deposition, normalize/clamp to the sensor range; D may use a fixed smoothing pass, not persistent dynamics. Every resource/signal quantity must have units and bounds in config.

Reference sensor ABI: bilinearly sample all F channels at three offsets relative to the prior direction: center, forward-left and forward-right (±45°, radius 1 texel; if prior velocity is zero use fixed +x heading). Append normalized internal energy, prior vx and vy. This yields `I=3F+3` inputs. Use documented normalizations (`E/E_max`, bounded `D`, clipped signed `S/S_max`, energy/E_cell_max, velocity/v_max); never include the absolute global position, lineage ID, global population or timeline ID as learned inputs. Position and interpolation weights may be quantized for repeatability; the model remains continuous-space in the sense of sub-texel positions, not site occupancy.

### 3.3 Neural controller (fixed topology first)

A minimal Elman-style recurrent controller is sufficient. One topology shared by every agent; **parameters are not shared**. No backpropagation, optimizer, loss function, pretrained weights or global behavioral reward.

```text
h_next = tanh(W_in * observation + W_rec * h + b_h)
a      = tanh(W_out * h_next + b_out)
```

Output ABI: `a[0:2]` motion vector, `a[2]` intake demand, `a[3]` division request, remaining `F-2` components signed signal emission requests. `O=F+2`. Clamp actions to legal ranges. Parameter count is `P=I*H + H*H + H + H*O + O`.

| Tier | F | I | H | O | Exact P |
|---|---:|---:|---:|---:|---:|
| P0 small | 8 | 27 | 32 | 10 | 2,250 |
| P1 rich | 32 | 99 | 48 | 34 | 8,770 |
| P2 near 20k | 32 | 99 | 88 | 34 | 19,570 |

Initialize weights with a bounded, zero-centered fan-in-scaled random distribution (e.g. uniform ±1/sqrt(fan-in)); biases zero; optionally scale recurrent weights down for stable initial dynamics. Record initialization policy. Do not encode known foraging or flocking strategies into W. Use a defined deterministic tanh approximation or reproducible fixed math for the strict mode, and choose weight/accumulation precision after benchmarking. FP16 storage with FP32 accumulators is a candidate, not a proven deterministic backend. Freeze math mode and exact implementation for the experiment.

### 3.4 Motion, uptake, metabolism and communication

All decisions use the same committed observation snapshot. Implement bounded movement from `a[0:2]` (clip vector norm ≤1, velocity = v_max times vector, initial v_max=0.25 texels/tick). Wrap positions periodically. No direct interaction forces. A more complex inertial model can be a later versioned change.

To minimize reference complexity, perform intake and emission at the agent's **pre-move** field location; move at commit. Sense with bilinear interpolation; first implement nearest-texel intake/deposit, then bilinear scatter as a separately tested P1 improvement. Discretization of resource exchange does not discretize particle positions. Demand = `u_max * (a[2]+1)/2`, limited by energy capacity; start `u_max=0.04` per tick, cell energy cap 8. Aggregate demands for each texel and proportionally allocate no more than available E. Use stable-ID deterministic ordering for residual rounding and explicit caps. Credit exactly the amount debited to cells.

Metabolic costs: start basal `0.003` per tick plus `0.004 * norm(velocity)/v_max`. If resources are insufficient to pay, exhaust remaining E and mark death; do not borrow energy. Signed emission requests are bounded (initial `0.01` total L1 emission units per tick), cost internal energy (start 1 energy unit per signal unit), scale requests to remaining energy budget. Field signal saturation/decay cannot create consumable E. Log paid emission as an energy sink. Costs and emission units are versioned model parameters; adjust after pilot runs.

The intent is for movement, resource use and signaling strategies to become inherited through W rather than traits coded by the developer. Positive and negative signals have no preassigned meanings; their meaning may evolve through the feedback loop. No explicit lifespan death in baseline; age is observed, not a death criterion.

### 3.5 Birth, mutation and death

- Division candidate when `a[3]>0` and energy ≥4.0 after costs. Pay birth cost 0.1, split remainder evenly between parent and child (deterministic residual to parent). Admit at most one child per parent per tick. If capacity full, reject without charge or mutation and count the rejection. Stable-ID admission for limited slots; monitor capacity saturation as a confound.
- Child starts at a small seeded random offset from parent (radius ≤0.25 texel), wrapped; inherits weights as a copy and h=0, velocity=0, age=0. No newborn acts until the next tick. Parent keeps its weights. Birth must be an energy transfer, not a source.
- Proposed independent mutation: each inherited weight selected with probability `min(1, 4/P)` (four expected changed parameters per birth); add bounded zero-centered noise (e.g. uniform ±0.05) and clip weights to [-2,2]. Quantize if required by numeric format. Record actual changed-weight count. Sweep mutation magnitude and expected count, not every parameter simultaneously. Use semantic counter RNG (below) and no global fitness score.
- Exhausted cells die. Any residual energy at removal (e.g. a future explicit intervention) is recycled into E with a configured fraction and cap, remainder tracked as dissipation. No external respawn unless configured and logged.

Energy invariant per step (sum of field E plus living cell E; no energy assigned to D/S):

```text
U_after - U_before = external_energy_added - basal_and_motion_paid
                   - emission_paid - birth_cost_paid - unrecycled_death_energy
                   - internal_overflow_loss + numerical_residual
```

Count actual accepted inflow, not rejected external offers. Transfers between field and cell or between parent and child cancel. For fixed-point arithmetic require exact ledger reconciliation including explicitly accounted rounding; for floats document and enforce a predeclared error tolerance, monitor cumulative drift and reject NaN/Inf. Use separately recorded conservation tests with inflow, costs and other sinks disabled. The environment is an open energy system; do not claim total energy is constant while sources/sinks are active.

### 3.6 Canonical tick contract

1. Apply scheduled interventions at the committed boundary, record exact before/after and new hash.
2. Transport persistent field channels, apply external sources and signal decay; rebuild density from existing agents.
3. Observe shared snapshot; evaluate every live controller once (P0), producing hidden state and action proposals.
4. Collect and resolve energy uptake demands per texel deterministically; debit field, credit agents.
5. Apply movement/metabolic costs and bounded paid signal emissions. Aggregate deposits deterministically.
6. Mark deaths and recycle permitted residuals; resolve births among survivors, assign IDs, copy/mutate parameters.
7. Commit movement, updated fields, hidden state, births/deaths and counters; newly born cells appear only in next-step observations. Compute derived render density from committed positions when publishing snapshots.
8. Publish matching-tick telemetry/frames, sample hashes, checkpoint if scheduled. No renderer or observer may modify ecological state.

Do not mix old/new field states within a tick. If optimization changes controller cadence, update the model version and test comparisons only within the same cadence; do not claim equivalence to per-tick inference.

## 4. Deterministic experiment contract

### Three-world protocol

1. Run one world to a selected committed tick T0; clone *complete* state into A, B, C. Compare canonical hashes before applying any changes.
2. A remains control. C remains an unmodified twin on a separate GPU throughout the first demo (and during validation). B receives exactly one logged microscopic intervention. Only after a no-op control is validated may C be used for a distinct intervention in a separate experiment.
3. Prefer one cell's energy ± one representable state quantum, or a sub-texel positional displacement that actually changes sensing. For neural perturbation, change one selected weight to its adjacent finite representable value (FP16/FP32 `nextafter` equivalent), record raw before/after bits and actual delta. Reject no-op, non-finite or out-of-bounds changes. Do not secretly change a seed, entire random stream or physics parameter.
4. Compare identical logical ticks, not equal wall time. Restore checkpoint and replay the same command; verify hashes and output metrics through the demo horizon. Show the intervention's actual scale versus the world/parameter count. Null outcomes are valid.

### Reproducibility requirements

- Counter-based RNG (e.g. Philox or an explicitly specified stateless integer hash) addressed by `(seed,tick,stable_id,event_type,draw_index)`, never world ID, thread, launch order or slot. Use separate event domains for initialization, birth position, mutation and any random spawning. Allocate IDs from deterministic parent ID + successful birth ordinal, check collisions; do not assign based on nondeterministic atomic append order. Preserve birth counters in state.
- Core determinism risk: unordered floating-point scatter/atomics, divergent reduction order, FMA/math-mode differences, compaction order and random addressing. Use fixed-point integer accounting for energy/signals/position where practical (sub-texel precision), stable grouping by texel and ID, fixed residual rounding, deterministic birth admission. Select a representable format and prove bounds/overflow safety. Controller weights/hidden state may use float if same-build same-device-model replay is demonstrated. Disable fast-math initially; do not promise cross-architecture bit parity. A small CPU reference may use a declared numeric tolerance for FP math, while identical GPU worlds must hash exactly under the same strict preset.
- Checkpoints include schema/model version, build/config hashes, tick, seed/RNG scheme, complete active agent records, W, h, positions, E, fields, ID counters, pending command state and any stateful schedule. Derived density can be reconstructed only if exactly specified. Canonical hashing serializes fixed endian fields and stable-ID-sorted live state, excluding padding, inactive scratch, storage slots, wall clock, device ID and timeline label. Include everything that can influence future dynamics. Chunk hashes may reduce transfer load; full canonical checkpoints at selected intervals. Hashing itself should not change state.
- Freeze seed/preset/build for each pair. Compare A/C at each tick in small tests and at declared intervals (e.g. 100 ticks) for 10k-tick qualification. If A/C diverge, diagnose before interpreting B. If cross-device determinism cannot be achieved in time, use same-device sequential replay with clearly labeled prerecorded matched comparisons; do not present hardware noise as a butterfly effect.

## 5. Hardware execution and scaling

Target: EPYC 7F32, 64 GB host RAM, 3 × Radeon AI PRO R9700 (32 GB/card, 640 GB/s/card rated; see dossier). Use independent GPU workers; C++/HIP and CMake are recommended for production, but preserve the existing implementation language if it can satisfy tests and throughput. A vectorized CPU or ROCm PyTorch prototype is acceptable for testing hypotheses; individual networks require batched independent matvecs, not one common model and not one Python loop per cell.

### Scaling candidates (FP16 stored weights; decimal GB)

| Tier | G | F/H | Initial cells/world | Parameter count/world | Weight storage/card | Full field double buffer | Ideal weight-stream ceiling |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Smoke | 128 | 8/32 | 1,000 | 2.25M | 0.0045 GB | 1.05 MB | 142,222/s |
| P0 | 256 | 8/32 | 10,000 | 22.5M | 0.045 GB | 4.19 MB | 14,222/s |
| P1 | 1024 | 32/48 | 100,000 | 877M | 1.754 GB | 268.4 MB | 365/s |
| P2 | 1024 | 32/88 | 400,000 | 7.828B | 15.656 GB | 268.4 MB | 40.9/s |

Ceilings are `640e9 / bytes_per_full_weight_read`, not tick predictions. At small scale launch overhead/compute can dominate and the weight-only ceiling may be meaningless if data stays cached. At larger scale field passes and mutation also consume bandwidth. Weights alone across three P2 worlds would be 46.968 GB before capacity slack. Use population **capacity**, not starting population, when budgeting. Example: 1.5× P2 capacity needs ~23.484 GB of FP16 weights/card, leaving little room within a proposed 24 GB usage budget. Do not double-buffer full W blindly; write child weights into admitted free slots after all reads complete. FP32 storage doubles these numbers. Reserve ≥25% VRAM initially and account for sort scratch, activations, field buffers and renderer. Increase capacity only after profiling. P2 density differs from P1 at the same grid size; for comparable ecology increase physical domain/field resolution approximately with sqrt(population) or compare separately as different density presets.

### GPU strategy

- One process/device; GPU-resident arrays (SoA state, aligned contiguous weight blocks or tiled layout chosen by benchmark), no host round-trip per tick. CPU coordinates command boundaries, telemetry and bounded checkpoint streaming. No multi-GPU sharding/P2P needed for P0.
- Benchmark dense independent RNN matvec using ROCm-supported batched kernels versus fused HIP kernels (fixed topology, tiled/coalesced reads, one group per agent where appropriate). Measure actual weight bandwidth and precision. Avoid millions of kernel launches. Field diffusion stencil, sensor sampling, grouped resource accounting and births are separate profile stages initially. Preserve deterministic grouping and reduce memory traffic; do not replace with unordered floating-point atomics in strict mode.
- On host, never keep all full snapshots in RAM. Stream/checksum checkpoint chunks to disk with bounded in-flight buffers, measure peak RAM and disk space. Restore serially or by bounded chunks. Device output reduced position/density textures, selected cell records and aggregate statistics only. Async readback and bounded queues; dropping display frames is allowed, simulation ticks/events are not.
- Preflight: verify supported Linux/ROCm pair for R9700, `rocminfo`, `amd-smi`, `hipcc --version`, device count, per-device allocation and smoke kernel, simultaneous load, PCIe topology/link widths, cooling, power and free disk space. Record exact versions and device mapping. Do not assume installed setup.

Benchmark one then three GPUs; log active count, allocated capacity, topology/F/P, ticks/s, full controller evaluations/s, agent updates/s, median/p95 tick time, phase timings, peak VRAM and RAM, thermals, checkpoint latency and UI mode. A useful initial target is 30+ ticks/s/world with live UI in P0 (9k ticks in five minutes), with faster headless sweeps; target 10 Hz telemetry/render snapshots and fluid client zoom. These are acceptance *targets*, not measured results. Choose demo scale by observed generations, stability and visual outcome; reduce N/H/G before compromising control.

## 6. Observability, metrics a"https://superblock69420mcserver.duckdns.org/meander/nd visual deliverable

### Required UI

Dark microscope view of three matched worlds; synced camera/zoom and playback; clear A/B/C roles, seed, tick, population, intervention marker and exact delta; pause, resume, step, restore, select cell and fork at a committed boundary. Color modes: stable founder lineage, energy, velocity/direction, neural action signature; consistent mapping across worlds, no random colors per frame. Render true committed positions with optional glow/trails, plus raw/density mode and field overlays. No artist-drawn organisms or hidden scripted events. Display divergence heatmap at matching ticks. Add a scrub-able recorded long run if live ecological changes need more time.

### Metrics (explicit and reproducible)

- Rasterize density `D_A`/`D_B` into the same fixed comparison grid K×K, using identical binning. Define `density_distance = sum(abs(D_A-D_B)) / max(epsilon, sum(D_A+D_B))` in [0,1]; zero if both empty. Use analogous energy-field distance. Quantized per-bin difference mask gives `B(t)=count(bins with state differing beyond declared thresholds)/(K*K)`; freeze thresholds/grid before experiments and report them. Distinguish continuous numerical divergence, spatial propagation and macroscopic ecological change. A heatmap is not proof of a full causal chain.
- Population, total cell energy, field energy, births/deaths per window, founder-lineage shares and Shannon entropy, mutation count, rejected births and ledger residual. Optional matched-ID displacement and genetic distance among shared lineages. Founder labels are not automatically biological species.
- P1 morphology diagnostics: connected components of density above a fixed threshold (periodic connectivity), size, elongation, lifetime, centroid motion and local velocity alignment. Link clusters over time with overlap/centroid criteria. Compare to a shuffled or non-heritable/no-signaling baseline in separate labeled ablations. A cluster is not necessarily an organism; require persistent coordinated movement or reproducible organization before claiming organism-like behavior, and stronger evidence for multicellular reproduction.
- Report sample sizes, fixed horizon, all outcomes (including extinction in both worlds and no visible divergence). Sweep e.g. ≥10 matched seeds/perturbations if time. Select a visually compelling **real** run for demo and disclose selection. Do not claim formal positive Lyapunov exponent or mathematical chaos from one divergent trace.

## 7. Implementation work packages (owners to be assigned by team)

Sequence is dependency-driven; hours are illustrative from the start of a 48-hour event, not a deadline imposed on the current implementer. If event duration differs, replan. One person is implementing; others can own research, experiments, UI support and presentation without writing into the same files concurrently.

| WP | Priority / suggested window | Output / acceptance | Dependency |
|---|---|---|---|
| WP0 — Audit & environment | P0 / H0–4 | Inspect existing code; write delta, pin versions, HIP smoke all three cards; select numeric mode, config/schema and backend; report license decisions | Owner access |
| WP1a — Reference field and state | P0 / H0–10 | Tiny CPU engine with continuous positions, transport, sampling, deterministic energy allocation, ledger and fixed fixtures | WP0 design |
| WP1b — Neural ecology | P0 / H4–16 | RNN ABI, random initialization, neural actions, birth/death, inherited mutation, first headless ecology; tests prove no hidden trait/fitness rules | WP1a |
| WP2 — GPU and fork | P0 / H8–24 | HIP backend or validated existing backend, stable ordering, checkpoint/hash, no-op A/C and intervention replay; single GPU first, three independent workers second | WP0/1 |
| WP3 — Observatory | P0 / H4–30 | Mock API then real matching-tick frames, selection, perturbation, overlay, metrics and replay; all visuals state-derived | Schema WP0; WP2 integration |
| WP4 — Performance | P1 / H18–38 | Profile kernels, select tier and cadence; memory/thermal/headless vs UI results; no changes to strict semantics without version bump | WP1/2 |
| WP5 — Experiment research | P0/P1 / H16–40 | Preset sweep, sustained ecology, seed logs, paired experiments, controls/ablations, recorded demo; target video analysis if supplied | WP1/2 |
| WP6 — Integration/pitch | P0 / H32–48 | One-command run or documented commands, reproducible artifacts, 5-minute live demo plus recording, clear limitations | P0 outputs |

Milestones: H4 agreed migration/ABI; H16 working neural world; H24 validated branch; H32 UI integrated; H40 frozen reproducible demo preset; H48 submission. Cut ensemble runs, very large topology, rich morphology diagnostics and extra channels first. If behind, keep small neural model and honest recorded replay. Do not revert silently to handcrafted traits.

### First implementation-owner checklist

- [ ] Confirm what has already been built, repo/branch and current dependencies; inventory reusable modules and blocking assumptions.
- [ ] Agree NPF-1 or document a better independent field/controller design meeting the non-negotiables. Pin parameter/state schema and numeric mode.
- [ ] Create tiny deterministic test world and ledger fixtures before GPU optimization.
- [ ] Add real neural controllers and per-cell inheritance; demonstrate actual changed parameters, birth/death, bounded movement and field feedback.
- [ ] Port/profile on one R9700, then prove no-op twin across devices. Integrate the existing UI API or version it.
- [ ] Run preset/seed sweeps without external fitness optimization inside the simulation. Tune global physics as explicit experiment configurations; preserve negative results.
- [ ] Freeze a real checkpoint and intervention; record hashes/metrics and replay; only then scale up or add polish.

## 8. Interface and run contract (proposed, adapt to existing stack)

Freeze early; never fabricate implemented CLI commands. Suggested names below are target interfaces, not currently verified commands.

```text
config: schema_version, model_version, seed, G, L, F, H,
        initial_count, max_count, init_distribution, numeric_mode,
        field_transport, energy_budget, action_limits, birth_mutation,
        controller_cadence, tick_limit, telemetry_interval, checkpoint_interval
commands: init, pause, resume, step(n), checkpoint, restore,
          fork(checkpoint_id), perturb(tick, stable_id, state_path, operation)
command result: accepted/rejected, command_id, effective_tick,
                before/after bits, reason, checkpoint/build/config ID
snapshot: world_id, tick, hash?, active_count, capacity, energy totals,
          ledger residual, births/deaths, lineage summary, render_epoch_id,
          texture metadata, benchmark counters
binary payload: committed point or texture data + matching tick/epoch
```

Use versioned config (JSON/TOML/YAML), immutable snapshots and binary frames with bounded queues. Reject incompatible schemas and stale interventions. Fork and perturb commands must be acknowledged at exact simulation boundaries and idempotent on retry. World IDs label routing, never RNG. Viewer is read-only except explicit logged controls. Design CLI or orchestration script for `smoke`, `run`, `fork`, `replay`, `bench`, `sweep`, `export`; document actual names once implemented.

## 9. Acceptance matrix

| Test | Pass condition |
|---|---|
| V01 field & geometry | Periodic boundaries/sub-texel movement and interpolation fixtures; multiple agents at same region; field-only coupling in code audit; no negative E or invalid signal state |
| V02 neural autonomy | Distinct W, deterministic forward-pass fixture, h updates, bounded actions, no handwritten behavior scoring; mutation copies parent weights and changes only child as configured |
| V03 energy ledger | Scarce-resource contention never overdraws E; source/sink accounting; birth split, death and saturation fixtures; finite state and documented error bound |
| V04 replay | Same checkpoint/build/config/command log produces identical canonical GPU hash sequence; restored run matches uninterrupted run |
| V05 no-op control | A and C identical at declared checkpoints for ≥10k ticks, on separate R9700s; tiny test compares every tick. If fail, same-device sequential fallback labeled and no false claim |
| V06 perturbation | B differs by exactly one documented representable state edit at T0; A/C untouched; raw before/after verified; matched-tick metrics and heatmaps |
| V07 delivery | Three workers stable for ≥5 min or documented sequential fallback; no unbounded queues/RAM, actual throughput measured, no NaN or capacity-induced artifact ignored |
| V08 science | Real paired seed runs, predefined metric/horizon, null outcomes recorded; one reproducible presentation example; any morphology claim supported by state-derived measurements/footage |
| V09 UI | Camera/timeline sync; select real cell, exact intervention receipt, raw renderer toggle, checkpoint replay; no invented data outside clearly labeled mock fixtures |

## 10. Five-minute pitch and release package

Start with a synchronized digital microscope: A/B/C identical, one selected cell among many, show the actual perturbation scale. Compare the growing local difference and ecology-level metrics; show a recorded longer real branch if needed. Rewind and replay; show unmodified twin remains identical. Explain that the three GPUs run independent counterfactual worlds, not a larger shared LLM. If a coordinated structure emerges, demonstrate it with raw state and measured persistence. If not, show genuine divergence and state that emergence remains an experimental goal. End with optional ensemble results or null results. Core claim: tiny differences can alter histories under the same rules; not that every change creates catastrophe.

Release bundle: code and provenance, actual build/run instructions, environment manifest, pinned preset(s), checkpoint(s) with hashes, intervention log, metrics/benchmark CSV, real screenshots/video, known limitations, license/attribution notes. Include this plan and the research dossier in team documentation. Do not incorporate FrankenLife materials absent a clear license determination; see dossier.

## 11. Open decisions and known blockers

- Actual target video has not been inspected. Obtain a legitimate local copy or timestamped screenshots to establish morphology/visual benchmark; no claim of exact reproduction before then.
- Original controller architecture, field equations, update cadence, precision, parameter values and GPU timings remain undisclosed. NPF-1 is an independent proposed model. Alternative primitives must be reviewed and versioned.
- No existing working branch, implementation language, team size, deadline, OS/ROCm versions, runtime benchmark, power/cooling or disk configuration were provided. 48-hour schedule and role placeholders are assumptions. This is a handoff, not executed engineering work.
- Choose numerical mode, fixed-point scales/overflow limits, strict GPU reduction approach and mutation quantization in WP0. Verify that tiny edits survive actual representations.
- Decide physical presets and visual goals from pilot sweeps. No assurance of sustained ecosystem, coordinated morphologies or macro-divergence under suggested defaults.
- Verify hackathon rules on prior work, public references and code reuse. Keep creator attribution and independent implementation distinction visible.
