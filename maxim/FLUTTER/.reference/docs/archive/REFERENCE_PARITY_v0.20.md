# FLUTTER 0.20 — shared reference and cohesion diagnosis

## Scope and provenance

Inputs: FLUTTER_Windows_v0.19_Genome_Cohorts.zip and yannik(1).zip. The latter contains **two engines**: `yannik/` has `WorldGenome` shared FP32 weights and developmental turnover; `yannik_singlecell/` has private packed genomes with genetic mutation. Use `yannik/` for the single-genome comparison. Neither peer engine is modified or redistributed in this FLUTTER package. The new defaults are UI/manager configuration changes; Rust, WGSL, Cargo and checkpoint sources are unchanged from v0.19. Native hardware validation of v0.19's genome initialization is still required if not already performed locally. Historical benchmarks keep their original configurations.

The native source of truth is `yannik/crates/sim-core/src/config.rs` (`search_default` followed by overrides in `clonal_butterfly_512`). The Windows and shell launchers default to `clonal`; direct `sim-server serve` has a different default (`dev_bilateral`). We cannot infer which preset, seed, network override, or saved genome your teammate used for a particular impressive recording. Ask for their exact config **and genome JSON/checkpoint**, not just the seed. `world genome` is not the same as `init_mode=clonal` (spatial founder pockets).

## Three downloadable native reference files

- `web/reference/peer-512.json`: all 73 configuration fields of the original shared-genome clonal preset; seed 42.
- `web/reference/peer-128.json`: same configuration except world width, initial/target/capacity counts scaled by 1/16, and name. Target 2,813 is rounded from 2,812.5. Same absolute cell diameters and physical interaction lengths. This changes the relative size of long-range gradients and stochastic founder sampling; it is not a dynamically similar miniature.
- `web/reference/peer-128-fixed-ambient.json`: local comparison with resource thermostat exponent 0 and ambient_energy=6/1024. Zero oases in all three. The developmental PI birth/death controller remains on; this does not disable all global feedback. Injection is nominally matched to FLUTTER's 6 integer units under the chosen unit convention, not initial resources, diffusion, uptake, decay or realized nutrient density.

Use the exact native files with the original peer `yannik/` source. Example, from the shared `flutterfly` repository root, after merging/copying this release into maxim/FLUTTER:

```powershell
$env:FLUTTERFLY_PRESET = (Resolve-Path '.\maxim\FLUTTER\web\reference\peer-128.json').Path
$env:FLUTTERFLY_GPUS = '0'
$env:FLUTTERFLY_BIND = '127.0.0.1:8080'
Set-Location .\yannik
.\start_flutterfly.cmd --seed 42
```

This uses the peer's own startup script, Node/pnpm and Rust build. Stop FLUTTER on that GPU before starting the peer. Open the peer dashboard at http://127.0.0.1:8080. Substitute the 512 or fixed-ambient filename as desired. Clear the environment override when finished if you want the peer's usual startup behavior. The native reference commands and actual peer GPU execution have not been tested here.

## Source-level differences (not interchangeable parameters)

| Component | Peer native clonal | FLUTTER mapped reference |
|---|---|---|
| Grid / initial / capacity | 128 / 625 / 5000 (scaled), 512 / 10000 / 80000 (native) | Same counts at the corresponding world examples |
| Target live count | 2813 / 45000 | None: capacity is an allocation ceiling |
| Controller | 32 inputs, 16 hidden, 24 outputs, per-neuron learned leak, shared FP32 | 51 inputs, 16 hidden, 18 outputs, common leak, private FP32 |
| Genome and variation | shared world genome, outer-loop mutation | unique per cell by default; frozen cohort copies in single-genome reference |
| Initial positions | 12-cell clonal pockets | uniform founders; not identical initial conditions |
| Initial hidden | independent triangular perturbation scale 0.15 | zero at founding |
| Energy injection | ambient 0.006, zero oases; EMA thermostat gamma 1.8 clamps scale to 0.02..10 | supply 0, ambient 6 fixed integer units; no thermostat |
| Initial nutrient | rolling field around 1.0 | resource_mode 2 starts at 32 integer units (~0.03125 under mapping) |
| Initial cell energy | 1.6 base, clonal boost 1.25, individual variation | 2048 units fixed (~2.0 under mapping) |
| Decay / transport | 0.008 proportional energy decay; 9-tap blend .90 | ceil integer loss at divisor 125, 4-neighbor flux; not identical |
| Uptake | .048 max, Km .30, independent demand | 49 max units, neural output scales request; no Km equivalence |
| Chemistry | quorum-normalized compatible chemical signal can shut off assimilation; toxins; eta_max 1.4 | bounded conversion loss; fixed inherited affinities; at strength 65, efficiency at least .48 |
| Metabolism | .011 basal, .015 motor squared, age coefficient .0004 | 11 basal, move coefficient 15 for L1 velocity; age fee off in mapped profile (not equivalent) |
| Reproduction | stochastic homeostatic birth/death split with PI feedback, not gated by starvation in active turnover mode; division cost bypassed in that mode | energy >=4096+cost, neural threshold, hashed vacant slots; division cost 225 |
| Density | zero-lag fine + blurred regional density; U=max(0,Dmed-.15*clamp(wdog)*Dfine); peer clonal wdog=.1 | fine minus .72*medium; inherited optimum and extra pressure; direct alignment disabled in mapped Reference |
| Motor | independent thrust, chemotaxis, contour-following, torque, emission outputs; speed limit .55 | shared motor/emission outputs; speed cap .5; polar heading driven by velocity |
| Death | lysis nutrient return and corpse/toxicity field | starvation selection, different recycling; no corpse field |
| Daughter | inherited hidden state with asymmetric noise .08 | opt-in daughter noise 8 (% uniform amplitude), not the same distribution |

Sources: `yannik/crates/sim-core/src/genome.rs` (WorldGenome::from_seed, mutation), `engine.rs` (initial_cells, initial_fine_a), `config.rs` (default, clonal), `shaders/cell_sense_rnn.wgsl` (update_cell: sensing, motor, metabolism, turnover, color), `shaders/lifecycle_apply.wgsl` (division), `shaders/lifecycle_scan.wgsl` (PI controller), `shaders/field_resolve.wgsl` (prepare_fine/med, thermostat). FLUTTER: `src/main.rs` initial_state, `src/sim.wgsl` density_potential, niche_force, metabolic_efficiency, propose, settle, claim_birth, spawn, diffuse.

### Why the results could differ even with one genome

1. Homeostatic turnover allows cells with different local growth-state activations to live/divide even if energy is low. In FLUTTER, a genotype with an unfavorable division bias or uptake output can starve or remain unable to divide across the entire world. No exact counterpart in the current config schema. The peer also runs the resource thermostat: at starting ratio 4.5, gamma 1.8 clips to 10, so .006 base supply can become .06. Matching the base value alone does not match the resource regime.
2. Developmental peer traits are dynamic, not simply display. The same `traits_packed` values decoded for chemical affinity and preferred density earlier in update_cell are overwritten with low-pass hidden chroma, chroma magnitude, and growth state in turnover mode. This couples epigenetic state to metabolism and density response. It may be an intentional or incidental feedback loop; isolate it in a controlled experiment instead of assuming it is benign or solely visual.
3. Peer neural initialization has independent leak logits, nonzero biases and stronger weight distributions; FLUTTER starts biases and hidden state at zero and uses softsign. FLUTTER's density potential is different in sign/scale and uses a restoring force centered on it; it could stabilize amorphous masses. The peer uses region density with steric crowding threshold and dedicated tangential outputs. These are strong candidates, not causal proof.
4. A single founder color hides within-genome specialization. Peer native color is a projection of the first eight recurrent states, smoothed in each cell, with growth/activity brightness. FLUTTER's peer optical color is a cached projection of the first eight hidden values in the latest analytical snapshot; no fake differentiation for unseen cells (gray). It does not implement the peer's dynamic trait feedback, per-tick chroma EMA or brightness. Raw points and standard founder colors remain authoritative independent views. Archive thumbnails stay founder-based.

## Isolate FLUTTER's additional cohesion mechanisms

From a fresh FLUTTER folder:

```powershell
.\Start-FLUTTER.cmd -Task Study -Study Reference -Seeds '42,43,101' -Ticks 30000 -Every 200
```

The six arms use identical seed, geometry, initial genome, mutation off, immigration off, no intervention, and nominal resource settings: reference single genome, no preferred-density force, no pressure, no extra cohesion, direct alignment enabled, no inherited daughter memory. Run all on same adapter per seed. The no-extra-cohesion arm disables only custom passive forces and direct alignment, not field sensing, gradient-driven motor, chemistry, diffusion or neural emissions. Physical adhesion was never implemented in this model. A null result does not prove those mechanisms are irrelevant. Inspect neighbor retention including death, moving cavities, shape persistence, empty fraction, and actual trajectories; do not classify optical seams as membranes. Report failure/extinction and population differences as outcomes, not discarded data.

## Next local-agent work — coherent developmental reference

Do not approximate individual peer features repeatedly. First build/run both original engines and archive exact config/genome/checkpoint and profiles, including the actual successful peer candidate. Establish an optional **Developmental reference** physics implementation within FLUTTER, or a clean peer-engine backend adapter before refactoring it. Preserve the existing model and A/C no-op/fork tests. Match peer seed/genome initialization, network shape, input order, leak dynamics, output order, smooth B-spline sampling, density/steric fields, kinetics, homeostatic birth/death, lysis, initial spatial pockets and thermostat. If a clean backend adapter can use the peer engine's actual state, it is preferable for strict parity; keep simulation and renderer independent. The native shared genome is a read-only broadcast buffer and can be extended later to multiple independent genomes with explicit cohort assignment; individual interventions need a private override or distinct intervention scope, never accidentally change every cell. Keep our UI, exact checkpoints, Universe continuation and founder/biological renderer. Do not silently import a new global feedback mechanism into the original Butterfly Effect model. For the experimental port, measure effects with and without global population regulation and test the dynamic chroma-to-metabolism feedback separately. For exact fidelity use peer rules first; then evaluate a ledger-conserving variant separately, because eta >1 can amplify absorbed energy. Measure energy ledger, nonfinite guards, snapshot and rendering costs, exact same-engine determinism, and compare both rendered *and raw* morphology under identical native configs. Prioritize actual baseline reproducibility over adding bonds or forcing morphology.

## Validation and limitations

No Rust or WGSL changed in this release. Portable references, matched config/ablation validation, Chromium configuration and master-switch smoke test passed. Canvas peer-optics pixel test passed (two distinct sites, dark seam, transparent void); hardware WebGL2 path unverified. No new GPU simulation, cross-engine replay, measured cohesion improvement or exact cross-engine physics equivalence claimed. Original peer native configuration fields were extracted from the supplied source and checked against its 73-field struct; native launch is not executed here. Checkpoint binary/engine sources unchanged; keep original search script for older resumable Universe archives (search manifest fingerprint changed).
