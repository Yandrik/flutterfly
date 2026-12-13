# Signal Observatory v0.34

## Changes

- Each canvas has an independent collapsible Signals panel. All 13 signal channels can be shown/hidden, including during fullscreen. All/None selects the visibility mask. Sample explicitly requests detailed data. The display is based on the last analytical sample, not the live simulation tick. Signal visibility never changes physical secretion, transport or sensing. The previous contour modes remain available in the main field dropdown. Masks are optional appearance metadata in named setups, not engine settings.
- The contour renderer caches world-coordinate Path2D geometry until a new snapshot or visibility change. Camera movement reuses geometry and culls nonvisible periodic tiles. This avoids repeated contour reconstruction; it is not a measured FPS speedup. Showing all channels at high resolution can still be expensive.
- UI labels and recurring status text are shorter. Help uses click-to-toggle information buttons or collapsed sections; option display punctuation is normalized without changing configuration identifiers. The reserve display uses a corpse concentration label when appropriate.
- Reset uses the current Development or Energy selection baseline for eligible values, instead of silently restoring historical Reference values. It retains protected architecture, seeds, ecological switches and inheritance. Explicit genome reset may reset the allocation. Historical profiles remain available. Ordinary randomization no longer raises a conservative conversion cap above 100%.
- No production native source changes, no physics presets changed, no new GPU kernels or claimed GPU speedup. The latest peer archive available remains flutterfly(3).zip. The remaining major gaps (native renderer, actual feeding, advanced genome layout) are not claimed solved.
- Added the offline metabolism feasibility experiment and research design in `METABOLISM_RESEARCH_v034.md`. No live metabolic pathway is activated by this release.

## Verification

Evidence: `evidence/v034/`.

- 1,638 cross-layer randomization and reset configurations passed.
- 670,392 contour coordinates agree against the old algorithm (tolerance 1e-12).
- Four metabolism tests passed, including 300 randomized cases at 120 steps each, committed-stock timing and proportional grants.
- Six Chromium workflows passed: signals/fullscreen/help, development, observatory, performance, named setups and seeds. The aggregate command timed out during the separate environment browser workflow. Analysis-wire browser test was not reached. No exhaustive suite pass is claimed.
- Native Rust/WGSL compilation and GPU execution remain unavailable in this environment. Native acceptance from v0.33 remains necessary. The strict native checkpoint inputs are unchanged, but continuation has not been newly tested. Manager changes may affect pinned Universe search archives; retain the creating build for those archives.

Run `python tests/metabolism_lab_checks.py`, `node tests/signal_geometry_checks.js`, `python tests/randomization_checks.py`, and `python tests/signals_browser_checks.py` for targeted checks. Native baseline command: `cargo test --locked --release`.
