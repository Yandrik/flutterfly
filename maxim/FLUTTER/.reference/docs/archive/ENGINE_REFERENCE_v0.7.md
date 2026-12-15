# FLUTTER v0.7 — Discovery Lab

Strange Attractors / Butterfly Effect hackathon. Independent research prototype inspired by publicly described continuous neural-particle field ecosystems. Not Fraser Price's source code or a faithful reconstruction of unpublished equations. See `START-HERE.md` for launch instructions.

## v0.7 changes

Read `RESEARCH_RESET_v0.7.md` for the source audit, revised goals and staged roadmap. The 16-channel, 8,594-weight controller remains the baseline. New optional multiscale nonlocal signal transport, independent tier lifetimes, fixed-world sensor frame, leaky recurrence, staggered inference, pulse sources, birth crowding gate, strict paid signaling and inheritance ablations are available in 18 presets. Existing presets default to legacy behavior; numerical equality across versions has not been demonstrated.

`Discover-FLUTTER.cmd` runs an independent headless world configuration search after the engine is built. It uses a lightweight physical metric archive, not the reference project's exact visual search. `atlas.html` is a local static result browser; the main observatory can import a trial `config.json` for a fresh matched run. No checkpoint state is saved. Stop other GPU-heavy simulations before a search. See START-HERE for commands.

UI: buffered monotonic playback, actual field contours, optional WebGL2 nearest-cell splats, config import and contextual descriptions. The visual cells are not physical membranes. See TEST_STATUS for limitations.

## v0.6 changes (historical)

The simulation shader and ecology are byte-identical to v0.5. Visualization now has two independent streams:

- **Analysis:** the original full committed `latest.json` at the configured tick interval, preserving traces, cell inspection, lineage/morphology metrics and report exports.
- **Live:** a compact `live.json` position/state sample, attempted up to 20 times per wall-clock second. Each living-cell row contains slot, birth tick, founder, x/y, vx/vy, energy, age, generation and reserve action. The host still reads full GPU cell buffers to create the compact samples; GPU-side packing/asynchronous readback is future work. Live frames omit neural arrays and field tensors. The viewer polls the lightweight endpoint every 50 ms, skips unchanged samples using a version tag, and ignores frames from older runs.
- WebGL2 point-sprite rendering with Canvas 2D fallback. Render requests use `requestAnimationFrame`; displayed positions interpolate only between matching identities (slot, birth tick, founder), use shortest toroidal displacement, and skip interpolation over large tick gaps. No extrapolation or false motion for new/reused identities. Optional trails visualize the interpolated displacement between adjacent samples, not a full historical path.
- Live position tick and committed analysis tick are labeled separately. Background fields, outlines, inspector and charts refer to committed analysis. Changing the snapshot interval affects analysis, not the live sampling target.
- Speed can be changed during a run: maximum throughput with live samples, caps of 120/60/30 ticks/s, or compute-only (no lightweight readbacks). Caps are upper bounds and include simulation work, not a promise of achieved speed. The mode does not change the tick equations, RNG, or intervention schedule.
- Preset descriptions include expected observations and changed settings; each numeric ecology/intervention parameter has a focusable help button. Fullscreen, smooth-motion and motion-trail controls are available.

## v0.5 changes

The underlying v0.4 WGSL ecology and neural topology are intentionally unchanged. This release improves the experimental protocol: delayed, parameter-selectable interventions; pause/resume; raw-state diagnostics; report ZIPs; configuration guidance; and responsive metric charts. Compare same-seed runs before changing the ecology.

- `--intervention-tick`: apply after this many completed ticks, including 0. `--target-mode 0`: specified founding slot, skipped if the original individual has died. `--target-mode 1`: highest-energy living individual at intervention, ties by lowest slot. `--weight-index`: exact parameter index, 0–8593. Output biases are indices 8576–8593. No intervention if pre-intervention A/B/C cell/field state mismatches. Select no-op for a full control run.
- A and C never receive the intervention. First observed differences are accumulated in the engine at each committed snapshot and at offsets 0, 1, 2, 4, 8, 16, 32 and 64 ticks after the scheduled intervention. Raw neural comparisons pair living cells by slot, birth tick and founder; they compare all recurrent and output values bitwise. Matched counts can shrink after different births. Differences are not necessarily functionally meaningful. First-observed timestamps are not exact propagation times between samples. A/B state equality excludes genome weights; full genomes are compared at final tick. Founder-count differences are not the same as founder-share divergence.
- Pause requests are acknowledged only at a committed tick with GPU work complete. Resume continues the same in-memory state; Stop is not a checkpoint. Frozen view is a rendering-only control. Elapsed throughput excludes acknowledged pause time. A report ZIP includes the run config, logs and latest committed JSON; download after completion or while paused for the most consistent bundle.
- The new presets change only the intervention configuration. Existing Moving energy uses the original first weight and +0.001 magnitude. Delayed intervention uses the movement-X output bias at tick 2000 in the highest-energy living cell; Sensitivity check uses that bias at tick 0 with +0.05. This is deliberately not guaranteed to cause visible divergence.

## Neural architecture (retained from v0.4)

| | v0.3 | v0.4 |
|---|---:|---:|
| Field channels | 8 | 16 |
| Sensory inputs | 27 | 51 |
| Recurrent neurons | 16 | 64 |
| Outputs | 10 | 18 |
| Heritable parameters/cell | 874 | 8,594 |
| Cell state bytes | 160 | 384 |
| Environment | static | static or moving Gaussian sources |
| Energy transfer | optional deposit | independent signed reserve exchange |

The architecture is a fixed simple RNN with bounded activation `x/(1+abs(x))`. Each cell owns 51×64 input weights, 64×64 recurrent weights, 64 hidden biases, 64×18 output weights and 18 output biases. Three sensor positions each sample 16 fields; internal energy and 2 velocity components are the remaining inputs. Mutation defaults to 0.005 probability per parameter with a uniform perturbation of ±0.06, approximately 43 mutated parameters per birth in expectation. No gradient training or predefined organism templates.

## Field contract

- Channel 0: nonnegative external energy, locally consumed under integer proportional allocation.
- Channel 1: derived cell counts, rebuilt each tick. Read-only to neural outputs.
- Channels 2–14: 13 signed chemical signals, with diffusion, decay and energy expenditure on emission.
- Channel 15: nonnegative stored energy reserve, with independent diffusion/decay and local proportional withdrawal. No external source for this pool.
- Outputs 0–1 control velocity, 2 external uptake request, 3 division, 4–16 chemical emissions, 17 reserve exchange (negative deposit; positive withdrawal). The reserve must be enabled in configuration. Optional v0.3 forces use outputs 7/8 in addition to signal emissions, and default to zero.

In moving mode, three seed-keyed source centers move continuously between random keyframes on a toroidal world with smoothstep interpolation. Each injects a quantized Gaussian at field texels with configured width and shift period. The forcing depends only on tick and shared seed, never population or timeline. Source supply is bounded by the field capacity. Static modes retain patch/island supply but are **not** exact v0.3 baselines because the networks, field dimensions and energy mechanics differ.

At each tick, GPU passes clear integer accumulators, diffuse fields, evaluate RNNs and accumulate demand, settle energy/movement/emission, claim births, spawn with inherited mutations, deposit population density and commit fields. Integer proportional floor grants cannot exceed the previously available pool. Reserve deposits become available next tick. Energy is dissipated by basal metabolism, movement, emission fees, signal/energy reserve decay and clipping. Division splits internal energy. Optional forced lifespan recycles remaining energy. There is no claim of a complete globally instrumented energy budget. Low reserve values below the integer decay divisor may persist until transported/consumed.

## Experiment protocol

Three universes start from the same seed. B alone receives a selected weight or position perturbation at a scheduled tick; by default this is tick 0. A and C are no-op twins; no-op experiment also compares B. Same-device exact cell/field comparisons run at every committed snapshot; final full-genome check is enabled by the manager. Cross-device equality is tested, not guaranteed. Population accounting is checked at every snapshot. Snapshot equality does not prove uninterrupted equality between snapshots.

Compare Moving energy, Static control, No exchange and Energy commons with matching seeds. Inspect population turnover and whether it stagnates at capacity. Tune supply and basal cost if cells become extinct or all slots stay full. Morphology analysis is observational only: connected high-density bins and membership-overlap tracking, with a simple uniform spatial null. It does not establish functional multicellularity, and visual smoothing is not a physical membrane.

## Scaling

FP32 weights alone: 34,376 bytes per allocated slot. Core buffer estimate per universe: `capacity × (34376 + 384 + 8) + grid² × (64 + 64 + 80)` bytes. Default 3,072 slots uses ~105.6 MB of weights per universe (~316.8 MB across three). 8,192 slots uses ~281.6 MB of weights per world; this may exceed individual storage-buffer binding limits, regardless of total VRAM. Native wgpu checks adapter limits before buffer creation. No sharding, FP16, random immigration, live arbitrary cell forking, durable checkpoint/resume or 32-channel/19,570-parameter mode in this release. Start small and profile on the RTX 4070 SUPER before scaling across the R9700s. GPU throughput, survival and emergence are not predicted by memory calculations.

## Project layout

- `src/main.rs`, `src/sim.wgsl`: native Rust/wgpu engine (Vulkan/DX12 where supported).
- `tools/launch.py`: localhost-only manager using Python standard library; owns start/restart/stop and run folders.
- `web/index.html`: standalone manager UI; `web/morphology.js` is the separate testable morphology module (also embedded in the viewer).
- `tests/`: arithmetic, ABI, force, lifecycle, morphology and optional browser mock checks.
- `Start-FLUTTER.cmd`, `Start-FLUTTER.ps1`: Windows onboarding and launch.

## Open work

Actual new GPU validation, performance profiling, multi-seed survival/morphology experiments, richer or heterogeneous field transport, larger/optional controller tiers, sharded weights, random immigration with explicit energy accounting, full checkpoint/resume, arbitrary-tick branching. The latter three are not implemented in v0.4. Keep the v0.3 archive separately for exact historical comparisons.
