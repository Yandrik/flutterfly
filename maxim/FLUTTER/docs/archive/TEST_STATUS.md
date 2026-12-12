# v0.12 verification status

Passed in packaging environment:
- All eight prior Python reference/source suites (arithmetic, field-force, ecology/ABI, discovery, morphology-study, continuous coupling, release10, release11) plus release12: 10,000 signed vector emission / cost / response / decay cases, 1,000 bilinear derivative comparisons, matched arm/config checks, identity-aware pair survival and alignment fixtures.
- JS morphology tests and JS syntax, Python compilation.
- All five manager HTTP mock tests (start/stop/restart, continuous/pause, reports, live stream, 22 presets, mock Universe workers). Mock engine does not execute physics.
- Isolated Chromium configuration UI and Canvas fallback optical pixel tests; biological-core radius and low-alpha halo tested separately from seam, seam unchanged by core radius. WebGL2 unavailable in the packaging environment; fallback actually exercised. No claim of complete animated UI or GPU shader validation.

Not tested: native Rust compilation, Naga parsing of specialized WGSL, real GPU simulation, GPU optical path, benchmark, morphological emergence. Local `Start-FLUTTER.cmd` runs all required Python checks, Cargo tests including WGSL/Naga and actual selected-config no-op GPU validation before a normal run. Report any error; retain v0.11 separately. Real study/discovery execution remains unverified; mock Universe and config/report tests passed. Software cap remains 8192 and GPU buffer limits apply. No checkpoints or physical membrane simulation.
