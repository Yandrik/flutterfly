# Retired peer comparison workflow

On 2026-12-17 the owner retired the offline peer runner. It was a separate comparison and research path, not part of the live FLUTTER application, launcher, or automated rendering diagnostics.

The cleanup removed the root `reference/` crate, `web/reference/` peer-run configurations, peer-only tools `developmental.py`, `reference_study.py`, `prepare_reference.py`, and `prepare_reference_zip.ps1`, `tools/peer_probe/`, and `tests/native_parity.py`. The runner depended on an external pinned source revision and required an extra build/cache path.

The historical peer results and comparison limits remain useful as research context. See [reference fidelity](REFERENCE_FIDELITY.md), [reference experiments](REFERENCE_EXPERIMENTS.md), [baseline benchmarks](BASELINE_BENCHMARKS.md), and [archived peer configurations](archive/peer-configs/). Commands in those records that invoke the removed peer runner are historical and will not work from this checkout.

The portable validation suite still includes `tests/reference20_checks.py`; it checks legacy FLUTTER preset values against archived fixtures and does not build or run the peer engine. The historical source map keeps the original peer paths and Git object IDs for provenance.
