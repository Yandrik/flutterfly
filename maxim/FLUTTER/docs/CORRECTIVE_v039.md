# FLUTTER 0.39: Corrective review

Baseline: FLUTTER v0.38 Trophic Consolidation. This release intentionally does not introduce new ecological systems or modify default presets. The source archive is not the user's dirty local Git checkout. No Git index, branch or remote has been changed.

## Confirmed defects and changes

1. The randomizer previously used one protection policy for global and category-local actions. Population & inheritance consequently locked its ordinary inheritance and mutation settings. Category-local actions now sample eligible controls directly instead of selecting historical profile bundles. Global actions preserve genome configuration, inheritance, mutation, seeds and architecture. The original reset behavior is retained; Undo restores the previous configuration exactly.
2. Previously many inactive settings were skipped entirely. Eligible stored numeric parameters now vary even when they have no immediate effect, including landscape source geometry and timing, feeding parameters, and mutation parameters under frozen inheritance. Per-field policy badges distinguish stored, active and excluded values. Dependencies are resolved before dependent values. Food and predation enable flags remain explicit experimental opt-ins. The legacy fresh-offspring mode and structural/debug settings are excluded. Incompatible custom cohort/intervention choices and conservative energy conversion are protected. Switching to private storage is limited by an estimated 512 MB genome-buffer exploration budget, not a measured adapter limit. Normal draws can repeat values; they need not change every field in a single click.
3. Feeding previously admitted cells already at the energy cap to the candidate search. Such cells can no longer win hunts or pellets. A prey or pellet yielding zero usable integer energy is also excluded from consumption. Ordinary pellet decay remains active. Existing ordering and energy conversion are retained for eligible interactions. A cell can still receive multiple meals in a tick and lose excess energy at the cap; the new check uses the committed pre-feeding energy, not a racing intermediate value.
4. Feeding-aware native observation tests were missing. The native telemetry test now includes food, predation, corpse, bank/private and dead-slot counters beyond 32-bit totals; the field test covers food projections at native and reduced resolutions; the feeding test covers full-energy cells, tiny resources and periodic conflicts. These new tests are supplied but not executed here.

## Deliberately unchanged

The main simulation shader, ecology shader, Rust main, configuration presets, renderer, video exporter, manager pause logic and cleanup procedure are unchanged. The targeted HTTP field-control test passed, including the paused control path. No reason to modify it. No hardware evidence justifies another contour shader change. Existing per-slot feeding event counters are not sufficient for per-life hunter labels; that integration remains unfinished, as do native rendering and live spatial compound metabolism. No new GPU speedup is claimed.

## Checks completed

- 5,508 generated configurations passed Python/CLI validation, including category scope, custom cohorts, global genome protection and edge draws. Across repeated draws, 69 fields varied: landscape 11, metabolism 23, population 12, genomes 3, fields 20. This is coverage across configurations, not a promise that every field is active or varies on every draw.
- Actual Chromium category-button test passed, including both normal inheritance modes, mutation settings, exact Undo, static landscape stored values and global protection.
- 5 feeding reference tests, including 500 randomized integer energy ledgers, passed.
- Performance tooling (7), ecology033 (5), binary analysis (3), checkpoint (4), field-view JS fixtures and disposable Git cleanup tests passed.
- Targeted real HTTP-manager runtime field controls test passed.
- JavaScript syntax checks passed.

See `docs/evidence/v039/` for logs and source differences. The full historical regression suite was not rerun. Cargo/rustc and hardware GPU execution are unavailable in this environment. Native compilation, shader acceptance, GPU feeding correctness, actual contour visibility on the user's GPU and throughput remain unverified. Portable checks are not a substitute for these.

## Native acceptance

From the FLUTTER project directory:

```powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo test --locked --release
cargo test --locked --release native_feeding -- --ignored --nocapture
cargo test --locked --release native_telemetry_matches_snapshot -- --ignored --nocapture
cargo test --locked --release native_food_projection_matches_state -- --ignored --nocapture
```

Use the existing `tests/native_feeding.py` for end-to-end replay, canonical payloads and A/C comparison. Strict checkpoint provenance includes feeding source, so retain the creating build for older checkpoints, even when feeding is disabled. Compare canonical payloads, not entire checkpoint files, when validating disabled-system equality across builds.
