# FLUTTER documentation

This guide covers Maxim’s Rust/wgpu simulation and local browser observatory. The repository also contains separate implementations by other contributors.

- [Architecture](ARCHITECTURE.md) maps the engine, manager, HTTP edge and browser.
- [Startup and tooling](OPERATIONS.md) covers launch options, reproducibility, benchmarks and checkout artifacts.
- [Rendering and stream diagnosis](RENDERING.md) covers optics, presentation, latency and visual acceptance.
- [Simulation and experiments](SIMULATION.md) covers genome modes, ecology, predation and checkpoint evidence.
- [Retired peer workflow](REFERENCE.md) records why the offline comparison runner was removed and where its historical findings remain.
- [Project chronology](HISTORY.md) records versioned decisions, experiments and open questions.
- [Source dispositions](SOURCE-MAP.csv) records the input paths, locators, status and coverage. Git paths in the map are historical locators.

AgentBrain.NET project `859b7e96-4a6d-47a7-94a5-40873f8cce8b` holds durable project work and decisions. Documentation statements about the current checkout describe static inspection. Historical test results apply to their recorded builds and workloads.

## Retained technical evidence

- [Performance and profiling](PERFORMANCE.md), [local benchmarks](BASELINE_BENCHMARKS.md) and [v0.40 validation](VALIDATION.md).
- [Peer fidelity and evidence limits](REFERENCE_FIDELITY.md), [reference experiments](REFERENCE_EXPERIMENTS.md) and [medium flow](MEDIUM_FLOW.md). Peer-runner commands in those records are historical and no longer available in this checkout.
- [Release evidence and fixtures](evidence/) and [older source notes and peer configurations](archive/). The source map records the retained path or Git object for each initial file.

All 125 files from the two `HistoryLogs/` exports have a disposition in the source map. Screenshot rows identify the original turn and the observation it supports. Source-package rows identify equivalent retained archives or summarize the relevant historical differences. Historical paths and line numbers identify the original exports. The exact early archives and knowledge-package members remain available in AgentBrain.NET allocation `304fd649-24c1-452c-99a9-127c88553f78`. See [conversation evidence](HISTORY.md#conversation-evidence) for the reviewed ranges.

The local `HistoryLogs/` export was removed on 2026-12-17 after every input was checked against the source map. The offline peer runner was retired on 2026-12-17; the source map retains its historical provenance and the app no longer carries its build or comparison tools.
