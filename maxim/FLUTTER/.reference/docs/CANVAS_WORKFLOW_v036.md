# v0.36 Canvas Workflow

## Scope

Based on the supplied v0.35 ZIP, not a peer engine or a new biological regime. No Rust, simulation WGSL, Cargo manifest, configuration schema, ecology preset or binary wire format changes. The Python manager accepts `view_mode` as an observation-only start option and writes the existing `view.settings` control file. Native pacing already reads that file and clamps its rate to 1000. Starting a manager run without an explicit view mode now selects 120 ticks/s, while native/headless commands remain unchanged. The requested rate is a cap, not guaranteed measured throughput.

## User controls

- Main two-row group: template, import/export, setup name, start/restart, reroll/start, pause, stop, seed, world mode, custom ticks/s and named setups. Configuration link jumps below the observation and analysis area. Historical preset access, estimates and preset explanation are under Configuration.
- Display settings are a distinct collapsible group above the canvas. Fresh default FLUTTER renderer, identity color, biological points with seams, max numerical appearance sliders, soft overview enabled, 120 FPS redraw cap. Named setup appearance import/export still works. Diagnostics, signal overlays and recording are not automatically enabled just because sliders are at maximum.
- Single-world view has no A/B/C selector; seven totals cards are in a right-side vertical stack at desktop width, with a responsive grid below on narrow screens. Multi-world selection remains available.
- Canvas has independent Play, Pause, Stop buttons and three speed buttons outside the collapsible Sim dock. Play resumes a paused run or starts an inactive run; it is disabled during running, not an accidental restart. Main Restart stays explicit. Focus the canvas (click or Tab), press 1, 2, 3 for 30/60/120 TPS, 4 for uncapped simulation with visualization, Space for pause/resume. Custom numeric rate 1–1000, ±10 buttons and Apply/Enter. Speed settings may be changed while paused, and the engine reads them on resume. Compute-only mode remains an explicit Performance control. Changes between ordinary speed limits do not reset observation buffers. Playback selection is session-level, not a biology parameter.
- Right dock retains background field, bounds, clusters, camera controls, independent signal overlays and discovery. Help buttons use fixed 18×18 CSS dimensions, including inside the display toolbar. Hover and pause-before-focus retained.

## Signal overlay failure analysis

Two concrete source problems were addressed. v0.35 put live field canvas below particles, and its Canvas2D fallback drew contours on the background canvas. An optical renderer can obscure that background. Both contour renderers now have independent transparent layers above particles and below interaction overlays. Pointer events pass through to the simulation canvas. Adaptive levels had a minimum value of 1 in integer units, while projected medium/coarse fields may have fractional values below 1. The GLSL shader also used an absolute minimum derivative threshold. Adaptive thresholds now scale with field peak; fixed levels are deliberately unchanged. A zero or uniform plane can legitimately have no isolines. The signal panel reports requested field tick, zero signals, no overlays or waiting for field data.

FLF1 is unchanged. Only requested planes at the existing capped resolution are transported. Contour-only packets update only the visible contour layers, not particles or background; background field display still uses its existing raster path. Duplicate packet tags are ignored. One request per live/field stream remains pending, with a five-second timeout and cancellation on reset. A delayed live frame is labeled when independent totals have advanced substantially. The screenshots in the user's report were not accompanied by transport traces; the precise cause of their long live-view tick discrepancy is not established.

## History

Metric buttons toggle independent series. Population and total energy plus birth/death rates are initially on. Different units receive separate aligned bands, rather than normalizing energy and population onto a misleading common scale. Rate = 100 × (cumulative event count difference)/(tick difference), with no rate for the first sample. World A solid, B dashed, C dotted. CSV retains original totals and adds both per-100-tick rate columns. All energy reservoirs, cumulative events and detailed morphology metrics remain selectable.

## Validation and reproduction

- `tests/observatory036_browser_checks.py`: CSS-enabled Chromium mock-manager test, startup defaults, single-world selector, play/pause, all four shortcuts, custom speed, side stats, chart toggles, square help, visible weak-field contour pixels above an intentionally opaque particle layer, no particle redraw on contour-only refresh. Screenshot `docs/evidence/v036/observatory.png` is a synthetic fixture, not a native simulation.
- Existing development, observatory, signals, setup, performance, canvas docks and seed browser workflows passed. Their fixtures were updated only where controls moved or expected defaults changed. The seed fixture now strips observation-only view mode before direct physics validation.
- `python tests/manager_checks.py ManagerTest.test_live_stream_and_speed ManagerTest.test_runtime_field_controls`: real loopback manager with mock native worker, default and custom rate files, paused rate change, invalid rates, field requests and control masks.
- `python tests/field_view_glsl_checks.py`: Linux Mesa GLES compilation/link plus actual pixel draw on a weak projected plane and transparent output at mask zero. The test does not establish hardware WebGL performance.
- `node tests/field_view_checks.js`: 24 FLF1 packet fixtures.

No Cargo or hardware GPU available. No native build or TPS/FPS benchmark for v0.36. The existing v0.35 native acceptance tests remain relevant. Full historical aggregate suite was not rerun. No simulation source was modified; strict native build fingerprint inputs are identical to the supplied v0.35 archive. Playback and UI changes are not a checkpoint migration. Manager source changes may affect Universe archive provenance, so retain previous builds for existing searches.
