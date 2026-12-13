# v0.33 — Developmental realignment

## Evidence and scope

The two supplied peer reviews are reproduced verbatim in `evidence/v033/peer_*_review.md`. They are static code audits, not benchmarks. We inspected the latest supplied `flutterfly(3).zip` source, especially peer `yannik/crates/sim-core/src/{config.rs,genome.rs,engine.rs,rnn.rs}` and both implementations' shader paths. The developmental default uses regulated turnover, frozen shared weights and zero identity adhesion; its genome generator multiplies configured 0.28 scale by four, and initial recurrent state includes noise. The singlecell variant has a different controller/weight encoding and optional feeding/predation. Neither is directly genome-compatible. The reference runner is a thin native peer runner, not a CPU implementation. Both peer engines perform multiple ordered compute dispatches: a single command submission or compute-pass encoder is not a single fused shader. Do not interpret the reports' timing claims as measurements.

## Implemented regime changes

| Mechanism | Previous development | New Development |
|---|---|---|
| Founder core/extended action weights | 0.28 nominal scale | 4× scale (1.12 nominal); separate identity mappings and leak retained |
| Founder recurrent noise | zero | triangular hashed noise, 15% scale, bounded to [-1,1] |
| Initial nutrient stock | legacy resource-dependent (32 in moving mode) | 1024 raw units per fine texel |
| Quorum, corpse, bilateral, thermostat, PI | off | on (coupled template) |
| Medium flow | density memory | density and momentum; polarity relaxes 3% toward nonzero flow |
| Coarse diffusion | max(8, signal_diff) | divisor 5 |
| Nutrient diffusion | divisor 16 | divisor 8 |
| Signal emission | 32 raw units | 164 raw units |
| Emission cost divisor | 8 | 164 |
| Sensing | original projected gradient | relative gradient, bounded isotropically |
| Movement fee | absolute velocity sum | squared commanded effort |
| Age maintenance | 0 | coefficient 400 (integer rounding/cap retained) |
| Survival | regulated turnover | regulated turnover (intentional peer-development analogue) |

Relative gradient encoding is adapted to FLUTTER's channel and scale ABI; not a direct import of the peer 56-input controller. Shared momentum changes polarity, not an attractive force between particles. No identity adhesion, prescribed groups or shapes. Nutrient and coarse integer diffusion transfer quotients conserve signed sums before decay and clamping; this is not the peer float texture diffusion, and the magnitude of the change is not a claim of 4–7× diffusion. Secretion strength **and** cost are independently configurable. Default 140% peak quorum conversion deliberately permits energy amplification and must not be interpreted as conservation. The old coupled control remains available.

Energy selection disables turnover, PI and thermostat, enables hard starvation, requires positive division output and enough energy (2181 + 225 raw units), and uses a 100% conversion cap. Evolution adds private independent founders, budget 0.6 and trait mutation 0.06; it uses 2× founder core weight scale rather than 4× because existing mutation clamps weights to [-2,2]. Frozen development and evolutionary selection answer different questions. The Allow evolution button enables mutation, not automatic starvation selection; use the Evolution preset for the latter. An experimental energy-gated regulated-turnover preset retains population feedback but enforces hard starvation/minimum birth energy. No claims of stability or naturalistic behavior until multi-seed native tests.

## Performance and representation

Removed redundant generic neural initialization before writing the developmental genome. H16 has 16×(51+16+18) = 1360 discarded random draws per generated genome in the previous path. Each founder RNG is reset independently, and developmental weights and traits are hashed, so the removal is intended to preserve the historical values. No runtime speed measurement. Added headless benchmark modes for 4/8/16 ticks per submission using the existing scheduler. Compare same-engine `relative_to_unbatched_headless` and median submission count. Sampled trace equality is required, optional checkpoint checks verify raw committed state; a faster number alone is not proof of equivalence. Prior isolated stripe-fast and clone-pool remain available; 24 candidate transformations still generate. No precision reduction, new renderer, birth allocator, or engine split. The new flow/metabolism path adds work; measure net throughput against same model, not different ecologies.

## Compatibility and controls

New schema values default to legacy behavior for old imports and bare CLI. Historical Development and Evolution recipes remain archived; Coupled v0.32 remains a primary preset. Reference category profiles/reset intentionally retain mapped historical values rather than overwriting old reproduction recipes. Startup is new Development. Founder weight and recurrent initialization are explicit genome controls, excluded from global randomization. Other new eligible numeric settings follow curated ranges; model switches remain protected. The 12 controls are in the single manager schema, Rust CLI and shader specialization. No new persistent logging. Checkpoint source fingerprints change, so keep the previous creating executable. Old configuration compatibility is not old checkpoint compatibility. Canonical exact old-ecology trajectory equality remains to be tested on hardware.

## Native acceptance and study

From the unpacked FLUTTER directory on Windows:

```powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo test --locked --release
cargo test --locked --release native_periodic_seam -- --ignored --nocapture
cargo test --locked --release native_telemetry_matches_snapshot -- --ignored --nocapture
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Ticks 2000 -Every 200 -Repeat 3 -BenchmarkModes "headless,batch4,batch8,batch16,profile"
py -3 tools/study.py --peer033 --seeds 42,43,101 --ticks 10000 --every 200
```

The 15-arm study runs matched seeds and reports outcomes, including failures/extinction. Exact arm setups are also under `evidence/v033/ablations/`. Compare old default, old Coupled, new full regime, one-factor rollbacks, gated turnover, frozen energy selection and private evolution. Use G128 first, then G256/512 at matched population density. Inspect actual population viability, field and energy distributions, persistent groups and differentiation over time. Do not compare screenshots alone.

## Outstanding differences

No food pellets or predation (singlecell additions), neighborhood identity fields or sorting, stable-ID RNG, scan-based winner allocation, float field textures, native rendering or general mutable copy-on-write genomes. No reference genome interchange. Existing boundary/energy telemetry and observational classifications retained. Future work: isolate true starvation and secretion trade-offs, improve precision/transport via controlled alternative solver, native rendering, GPU-resident worklists and food interaction systems.

## Verification limits

Native Rust/Cargo and hardware GPU execution unavailable in this environment. A new Rust unit test checks strong initialization, founder placement, memory bounds and Naga validation at H8/H16/H32, but has not run. Portable algebra, preset and CLI, study, 200 search configurations, 1625 randomizations, candidate generation and Chromium developmental/observatory tests completed. The broad portable suite reached the exhaustive environment profile cross-product test and timed out; remaining focused tests were run separately. No full-suite or native validation claim. Browser tests use mock manager and do not establish native transport/runtime stability. The new GPU kernel source and actual developmental behavior require the acceptance tests above.
