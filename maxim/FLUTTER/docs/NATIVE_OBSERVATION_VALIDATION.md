# Native observation release checkpoint

Compact task state for the current stabilization pass. Browser visual acceptance is reserved for the owner.

## State

- **DONE — Baseline:** `main` at `6efdfaad0ff737cb20b1e399a38475da977ffafe`; shared working tree is dirty with native observation and concurrent FLUTTER edits. No reset or checkout performed.
- **DONE — Implementation:** Native wgpu renderer and main observatory integration; FLN2 transport, run-scoped controls, viewer leases and per-world frames; offscreen rendering; GPU field contours; frame-bound encoding metadata; stable displayed-frame picking; legacy FLV reserved field preserved.
- **DONE — Defect fixed:** Native pick copied from the projected storage buffer without `COPY_SRC`; added usage and an ignored GPU regression test.
- **DONE — Picking race fixed:** Keep the latest eight sequence/tick/camera records. A displayed frame can still be picked after another frame is submitted only if simulation tick and camera are unchanged; changed-tick/camera requests are rejected. Pick errors now distinguish stale frames, empty pixels, and readback failures.
- **DONE — Deterministic isolation:** H16 developmental, 256-tick repeated native RGBA/JPEG and periodic/on-demand tests, single and A/B/C; state, genome and checkpoint payload hashes match. Five 64-tick intervention cases match headless vs native JPEG. Same-build checkpoint split/resume and A/C no-op equality pass.
- **DONE — Earlier GPU baseline:** 8/8 ignored GPU tests passed on RTX 4070 SUPER/Vulkan before the final picking change. That result is retained as historical evidence only.
- **DONE — Manager evidence:** 13/13 manager tests passed; normal no-browser launcher delivered GPU RGBA and JPEG frames, acknowledged controls, paused camera changes and a stable pick matching the displayed paused state. The first sandboxed test run was blocked by Windows loopback permission (`WinError 10013`); the same suite passed with local-socket permission.
- **DONE — Release integration:** `python tests/native_integration.py --engine target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --timeout 45` passed on the real GPU. RGBA 160×120 and JPEG q82 metadata/payloads matched; pause, paused camera, pick (slot 0 identity matched the scientific paused snapshot), resume, stop and manager shutdown passed.
- **DONE — Source review:** No reproduced renderer buffer, mapping, encoder-ownership, field-adapter or shutdown defect. Fixed transport reconnect hot-loop with abortable exponential backoff capped at 5 s. Picking now distinguishes empty pixels from stale frames and only reuses a prior frame while tick and camera still match.
- **DONE — Final syntax/unit pass:** `cargo test --locked` after the picking change: 33 passed/0 failed/8 GPU tests ignored; Python compilation and native JS syntax/wire checks passed. Release build passed.
- **DONE — Cleanup:** Updated the canonical native guide; removed unserved duplicate `web/native.html` and `web/native-viewer.js` after confirming no launch/source/test references. Other native modules, shaders, tests, benchmark tooling and historical assessment are referenced and retained.
- **DONE — Encoder investigation:** Host is RTX 4070 SUPER (621.01); its 8th-gen NVENC supports AV1. `ffmpeg`/`ffprobe` are absent; no hardware encode or browser decoder capability was exercised. JPEG remains the working portable path.
- **DONE — Final Git review:** HEAD remains `6efdfaad0ff737cb20b1e399a38475da977ffafe` on `main`; scoped FLUTTER status is 17 modified tracked files and 17 untracked additions, with no staged changes or tracked deletions. `git diff --check -- maxim/FLUTTER` passed. A separate root-level untracked AgentBrain capability report was left untouched.
- **IN PROGRESS — Closeout:** Finish this work session.
- **BLOCKED — Current Rust GPU test process:** Full debug and release ignored suites abort at `evaluation_map::native_evaluation_map` with Windows `0xc0000409 STATUS_STACK_BUFFER_OVERRUN`, before assertion output. The same occurred on RTX Vulkan and DX12, with a 16 MiB `RUST_MIN_STACK`; the targeted release pick test also aborted in the test binary. Independent source review found no host-side out-of-bounds in the evaluation-map buffers/strides, but did not establish root cause. Windows Application log access was denied. The release application itself passed the no-browser GPU integration, including picking. Remaining ignored tests could not run after the test process abort.
- **DONE — AgentBrain:** Updated the existing native observation record to revision 5 and follow-up plan to revision 2; no duplicate records created.
- **PENDING — Owner acceptance:** Visual/interactive browser acceptance remains with the owner; implementation and normal launcher are ready for it.
- **PENDING — Owner acceptance:** Visual/interactive browser acceptance, including the integrated primary observatory. No browser automation will be performed here.
- **DEFERRED — Follow-up:** 250k–1M benchmarks, hardware video encoding, compute-layout work, and checkpoint fingerprint narrowing. At 100k the engine allocated 3.49 GB of GPU buffers; a linear 250k estimate is 8.73 GB before driver/display allocations, so no larger run was forced on this 12.28 GB adapter. Same-build restore/continuation is verified; cross-build observation-only compatibility remains unproven.
- **KNOWN LIMITATION:** `cargo fmt --all -- --check` reports extensive pre-existing compact-format drift across the repository; do not mass-format during stabilization.

## Active operation and next actions

- **DONE:** Three independent read-only reviews completed; one reusable no-browser release integration harness added and passed.
- **PENDING:** Final Git status; update existing AgentBrain records and complete session `e7ebd008-6d7d-4928-afbe-5650c1969947`.

## Performance evidence

Release benchmark runs used 400 ticks, a 100-tick warm-up, two repeats per mode, randomized mode order, and 1920×1080 output. Values are medians; throughput variance is material.

| Capacity / target | Headless TPS | Telemetry TPS | Offscreen TPS | RGBA TPS / delivered FPS / MB | JPEG TPS / delivered FPS / MB | Legacy TPS |
|---|---:|---:|---:|---:|---:|---:|
| 25k / 30 FPS | 850.9 | 853.3 | 838.5 | 829.0 / 21.7 / 99.53 | 799.2 / 22.0 / 2.62 | 815.1 |
| 25k / 60 FPS | 824.6 | 848.7 | 840.3 | 706.6 / 41.5 / 203.21 | 788.7 / 41.4 / 4.95 | 785.5 |
| 100k / 30 FPS | 255.5 | 252.7 | 262.4 | 247.5 / 18.3 / 261.28 | 255.5 / 19.2 / 9.38 | 235.2 |

Offscreen mode renders without image readback/encoding. `native_delivered_fps` counts frames reaching the loopback manager, not browser presentation. The report records engine GPU buffer/staging allocations, not process RAM or total per-process VRAM; living population was not captured in the CSV. GPU timestamp fields were unavailable in frame metadata. Source CSVs remain under ignored `target/native_bench_*`.

## AgentBrain records

- Project: `859b7e96-4a6d-47a7-94a5-40873f8cce8b`
- Current work session: `e7ebd008-6d7d-4928-afbe-5650c1969947`
- Native observation record: `7ee2738d-4ffb-48f0-9317-41e122330809` (revision 5)
- Follow-up plan: `2888a0fa-df08-4be4-9c67-957abba4a292` (revision 2, Blocked pending owner acceptance/test diagnosis)
- Completed OpenCode session (read-only historical context): `66188434-eac8-45d1-89c8-96cc5d07a960`
