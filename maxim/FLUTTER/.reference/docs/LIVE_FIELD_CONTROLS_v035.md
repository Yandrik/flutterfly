# FLUTTER v0.35: Live Field Controls

## Scope

Based on v0.34 and the latest supplied `flutterfly(3).zip`. The left canvas dock controls the simulation. The right dock has Display, Signals and Discover tabs. Help stays behind information icons. No new presets, neural parameters, metabolism rules, food or predation. All field switches default on; visibility starts with the existing named setup preferences. Inactive configured mechanisms are not activated by a mask bit.

## Peer source comparison

`yannik/crates/sim-core/src/renderer.rs` around lines 890-908 binds the native GPU field textures to its contour render pipeline. `shaders/field_contours.wgsl` samples the textures in the fragment shader and draws anti-aliased contours. No simulation-to-host field copy is needed in that implementation. The peer renderer supports up to four selected channels in that pass. FLUTTER's browser and Rust engine do not share GPU buffers. This release adopts fragment shader contour evaluation but not a native renderer or exact peer optical mapping. The display is approximate, capped, bilinear and independent of the authoritative integer fields. Browser software fallback uses cached marching-squares geometry.

## Runtime controls

`src/sim.wgsl` reads an added `field_mask` uniform. Bits 0/1 = environment energy/density interactions, 2..14 = S1..S13, 15 = reserve/corpse, 16 = momentum. All-on mask is 131071. In polar mode S12 and S13 are components of one vector, so the manager and engine normalize both together. All other scalar signals are independent.

A command takes effect on a subsequent submitted tick. Energy injection, recycling and uptake are suppressed with energy off. Stored disabled energy, reserve/corpse and active signal lanes clear on that tick. Existing cellular energy remains. Signal production, secretion expenditure, sensing and transport are suppressed. Disabled momentum is cleared in the medium field, and flow sampling returns zero. Density sensing and crowding/affinity/niche interactions stop, but true occupancy, density deposition and population bookkeeping are retained. Quorum metabolism and other configured ecological rules remain in force, so switching fields may intentionally cause extinction. Re-enabling a field starts from its cleared state. These are destructive live interventions, not a way to restore previous values. The user can pause, set several switches and resume. Runtime changes are allowed only for a single non-recorded, non-checkpointed run. Matched worlds, checkpoint save/restore and snapshot recording remain read-only. Diagnostic reports can retain the first 1024 field change events and count any later events; no persistent recording by default. These are not a replayable checkpoint intervention protocol.

## FLF1 binary display stream

`src/field_view.rs` and `field_view.wgsl`: read-only GPU projection from committed field buffers. Native coarse fields use their own resolution and integrated-mass normalization. Only selected planes are dispatched. The visualization grid is min(G,128). Lazy projection allocation, one pending packet, latest-only manager cache, typed array views. Paused samples refresh when selection changes. The rate target is 20 Hz maximum, reduced for larger payloads toward a 12 MB/s aggregate budget (not a hard bandwidth cap). The browser polls for new versions only while an overlay is requested. Fast mode, hidden views and frozen views suppress requests; page unload sends a best-effort disable. Unexpected disconnect without unload is not yet a leased subscription. Field stream uses the same authenticated loopback transport; no file dump. The small control files are ephemeral. The engine's generic readback pool retains buffers by packet size; there are at most 16 channel counts per visualization width and device, with the existing bounded ring. Projection capacity is 16 FP32 planes, at most 1 MiB per world. Browser contour textures hold up to 13 R32F planes. No additional authoritative physics allocation for visualization.

Header, little-endian: ASCII FLF1, tick u32, original grid u32, display width u32, world count u32, mask u32. Followed by float32 planes, world-major then increasing selected bit, row-major within plane. Density is displayed in cell units; coarse signals normalized by stride squared. No per-cell structs or JSON numerical arrays. Field samples have independent ticks from detailed analysis. They must not be used for conservation tests or morphology/identity scientific analysis. The old full analysis format and recording policy are retained.

For one G>=128 world, one plane is 65536 bytes, three are 196608, all 13 signals 851968 bytes (plus 24-byte header). At 20 Hz three planes are about 3.93 MB/s; all signals target about 14 Hz at the budget. A/B/C shares the budget. Actual GPU timings, browser FPS and transfer latency need measurement on real hardware. Direct native rendering would eliminate this readback; browser-side rendering is an intermediate optimization.

## UI and verification

Discovery hover uses a separate transparent highlight layer, current live stable slot/birth identity and a group ring. Clicking requests pause, waits for committed acknowledgement, refreshes the analytical sample and validates the individual is still present before selecting. A group focus uses the observed centroid, not a proven persistent organism. Fullscreen preserves both docks. Food is shown unavailable until the metabolism/feeding system is integrated. The main view controls are mirrored in the canvas, with existing controls retained in difference-only layout. Settings and visual masks do not change simulation fields.

Portable commands:

```
node tests/field_view_checks.js
python tests/field_view_glsl_checks.py  # Linux Mesa software EGL only
python tests/manager_checks.py ManagerTest.test_runtime_field_controls
python tests/canvas_docks_browser_checks.py
python tests/signals_browser_checks.py
```

Native acceptance on the target device:

```powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo test --locked --release
cargo test --locked --release native_field_controls_and_projection -- --ignored --nocapture
```

The native test compares eight all-on runtime ticks with the compile-time all-on path, tests projection at fine/medium resolutions and verifies disabled committed field lanes clear. The Naga tests also parse the runtime shader specialization. No native Rust/WGSL compile, native state comparison or GPU performance measurements were possible in this environment. Chromium mock tests used Canvas2D fallback; the WebGL fragment shader compiled/linked under Mesa GLES, but the hardware WebGL path has not run. The new Params ABI is 200 bytes instead of 196. Previous checkpoints need their creating build. Full aggregate regression matrix not rerun. Retain v0.34 until the native gate passes.
