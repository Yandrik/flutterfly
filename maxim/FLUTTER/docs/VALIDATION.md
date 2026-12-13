> Historical baseline documentation. For the 0.22 single-core source candidate and its separate validation status, see [UNIFIED_CONSOLIDATION.md](UNIFIED_CONSOLIDATION.md).

> **Historical GPU validation:** the checks below were performed by the local agent on the earlier integration. For v0.19 host/UI changes and the new tests see [GENOME_COHORTS.md](GENOME_COHORTS.md). No new GPU run is claimed.

# Validation status — December 2026

This report describes checks run on the current FLUTTER worktree. Historical v0.15/v0.16 measurements remain preserved in [BASELINE_BENCHMARKS.md](BASELINE_BENCHMARKS.md). Current hashes and raw measurements are in `docs/evidence/`.

## Passed

- `cargo test --locked --release --target x86_64-pc-windows-msvc`: 16 Rust/Naga tests, including all recurrent widths, sharded/single-shard WGSL validation, canonical compact-state roundtrip and toroidal indexing.
- `cargo build --locked --release --target x86_64-pc-windows-msvc`.
- `python tests/toroidal_checks.py`: 4 tests across full field widths 8–1024 and supported native levels.
- `python tests/release10_checks.py`, `release12_checks.py`, `release14_checks.py` and `release16_checks.py`: 5, 5, 5 and 8 tests respectively.
- `python tests/ecology_checks.py`.
- `python tests/manager_checks.py`: 7 mock HTTP manager tests passed with loopback sockets enabled. Coverage includes checkpoint listing/save/restore, exact search-manifest continuation, optional candidate checkpoints and the motion SVG endpoint.
- `node --check web/app.js`; Python compile checks for launch, discovery and new test scripts.
- `python tests/architecture_bench.py`: isolated RTX 4050 Vulkan comparison, one excluded warmup and 3 alternating repetitions per arm. H8/H16 reconstructed states and full genome hashes matched, and full/compact FLV1 packets matched. The refreshed medians were H8 +18.05% and H16 −8.00%; the prior run was +15.71% and −9.17%, so the percentage is run-sensitive.
- `python tools/discover.py --checkpoints --output target/motion-preview-archive-smoke --trials 1 --ticks 1000 --every 250 --seed 42 --search-seed 901 --seed-policy fixed --adapters 0`: current-build trial archived a founder-coloured animated `motion.svg`, exact FLCP01 checkpoint and full build/search manifest; SVG parsing and atlas-link checks passed. The preview samples five committed frames and caps each at 700 cells. Selected sample and metadata are in [motion-preview-smoke.svg](evidence/motion-preview-smoke.svg) and [motion-preview-smoke.json](evidence/motion-preview-smoke.json).
- `python tests/sharded_capacity.py`: one-tick H8 G64 capacity 840,000 GPU run. Two shards were used for 2.171 GB logical genome state; full genome hash and analytical readback completed.
- `python tests/gpu_fork.py`: current-build quick control, checkpoint save/restore, mature fork, intervention trace, corrupt/wrong checkpoint rejection and energy ledger passed.
- `python tests/windows_memory.py`: current-build G128 H8 4,000-tick sample reproduced the preserved state and genome hashes; process and board-memory samples are in `evidence/memory-final.json`.

## Blocked or not run

- `python tests/ui_checkpoint_checks.py` could not import `playwright` in this environment. JavaScript syntax passed and manager routes passed mock HTTP tests, but real browser interaction with the new buttons was not automated here.
- The integrated Peer Ecology profile and its multi-seed, multi-resource-cycle experiments are not implemented. Existing medium-flow evidence is short and shows no consistent retention gain.
- No EPYC 7F32 or Radeon AI PRO R9700 machine was available. No AMD backend, three-device deployment, cross-vendor parity or server-scale ecology result is claimed.
- The 840,000-slot test is an allocation and state-read/hash acceptance test at one tick. It does not establish long-run throughput or ecological behavior at that capacity.
