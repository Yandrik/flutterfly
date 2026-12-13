# v0.22.1 UI hotfix and developmental diagnosis

## Scope
This is a seed-interface hotfix, not a new physics release. The v0.22 Rust, WGSL, Cargo manifest, lockfile, physics configuration values, checkpoints and search algorithms are unchanged. The UI/manager identifies itself as v0.22.1; the engine retains its v0.22 version. Native GPU validation of v0.22 remains outstanding. Do not interpret the hotfix as improving morphology.

## Seed semantics
- World seed (`seed`): default for genome and placement, and directly controls initial polarity, resource placement/forcing and stochastic lifecycle draws. It is editable in the main command bar even with world details closed. Randomize changes only this seed.
- Genome seed (`genome_seed`): optional override for initial weights and four founding ecological genes. Blank inherits world seed. Does not override placement or later stochastic lifecycle draws.
- Placement seed (`spatial_seed`): optional override for founding positions and custom cohort ordering. Initial polarity still uses world seed. Blank inherits world seed.
- Profile shuffle seed (`environmentSeed` in UI): only controls the deterministic sequence of configuration-profile shuffles; not sent to engine, not a resource generator. Changing the value resets shuffle history but does not change run configuration until Shuffle. For ambient-only templates (supply=0) there is no moving source landscape to vary.
- Universe search seed: search proposal sequence, not a physical seed.

Main command bar reports effective pending seeds; run status reports the active world/genome/placement seeds. Stop and start a fresh run for pending changes. Selecting a full template still replaces settings including seeds; choose template before changing seed. Checkpoint restoration restores saved state, not the pending seeds. No independent resource-only seed was added, to avoid an unvalidated engine change.

## Why homogeneous development is plausible, not yet proved
Source comparison against the supplied peer checkout, not a selected screenshot or run. Exact citations are paths and named functions.

| Mechanism | FLUTTER v0.22 | Yannik developmental | Implication |
|---|---|---|---|
| Recurrent initialization | `src/main.rs:initial_state` uses zero biases, input uniform +/-1/sqrt(I), recurrent +/-0.5/sqrt(H), output +/-1/sqrt(H). Founding recurrent state starts zero. | `yannik/crates/sim-core/src/genome.rs:Genome::from_seed` uses triangular random weights, nonzero hidden/output biases, configurable recurrent/output gain and neuron-specific leak biases. | FLUTTER may contract toward a common state under common inputs; compare state variance and response, don't infer from weight magnitude alone. |
| Memory | `src/sim.wgsl:propose` (neural loop) uses one `memory_percent` (35 for unified templates). Daughter receives inherited hidden state with noise. | `cell_sense_rnn.wgsl:think` uses learned per-neuron logistic leak; `lifecycle_apply.wgsl` inherits hidden and identity with noise. | Multiple timescales and stable differentiated states are missing. |
| Developmental identity | No separate cell identity state or identity-conditioned gain/bias in controller. | `cell_sense_rnn.wgsl:identity_tuned`, `update_cell`: 16 slow identity components, outputs 24..39 drive identity through a deadzone; identity modifies behavior outputs via shared gain/bias maps. Identity is inherited with noise. | Same DNA can support different persistent response functions. This is a high-priority field-independent intracellular state mechanism; not a programmed role. |
| Field signaling | `src/sim.wgsl:settle` skips scalar secretion outputs 7..10 when independent steering is enabled to avoid coupling. Only a subset of sensed signals is actively secreted. | `cell_sense_rnn.wgsl:update_cell` has independent secretion, gradient and contour steering and medium density. | Reduced feedback dimensionality in FLUTTER; need a genuinely independent output budget and density sensing. |
| Regulation | `turnover_birth_probability` uses instantaneous population feedback and no peer crowd inhibition/integral control; `settle` allows energy-zero survival until regulated death. | `cell_sense_rnn.wgsl:update_cell`, config: crowd inhibition and population feedback with proportional/integral terms. | Different local survival and renewal; test rather than retuning blindly. |
| Cohesion | No new adhesion; primary templates set niche preference to zero. | `config.rs:search_default` adhesion_strength=0; later identity-aware preset sets 0.8. Identity composition field can produce adhesion via `z^T A comp`. | Do not enable adhesion to fake parity. First test identity without adhesion, then report peer dependence separately. |

## Proposed next controlled work
1. Same `seed` and `spatial_seed`, sweep `genome_seed` only using Universe genome-only mode. Record hidden-state variance, neural activity, occupancy, neighbor retention and motion persistence; preserve failures. Confirm bank hashes differ while initial position hashes agree.
2. Compare peer and FLUTTER controller outputs for fixed synthetic field/energy inputs. Add separate ablations for bias/gain initialization, neuron-specific leaks, slow identity state and independently allocated secretion/steering. No shape/adhesion objectives. Preserve legacy controller compatibility or explicitly version it.
3. Run native GPU matched initial-state ablations and replay checks on the target hardware; compare state trajectories and raw metrics, not color diversity alone. Need a controller with sufficient capacity for differentiation; no claim that any one change guarantees emergence.
4. Review turnover and density/resource feedback after identifying the controller limitations. Missing `sources/` remains an evidence gap for Fraser.

## Validation
Dedicated real Chromium test `tests/seed_browser_checks.py` passed: visible arbitrary numeric input, randomization, shuffle isolation, override resolution, actual mock start payload and Python manager CLI arguments. The older `tests/ui_checkpoint_checks.py` stops at its initial archived-preset assertion on both the original v0.22 ZIP and this hotfix; it is not a new regression, and that broad test is not counted as passed. Engine byte identities are recorded in `docs/evidence/v0221/`. No native GPU test performed.
