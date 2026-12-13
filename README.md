# Flutterfly

*Evolution until the first flutter is found.*

Flutterfly (also called **FLUTTER**, by the team *Strange Attractors*) is a hackathon project on the theme **Butterfly Effect**. It is a GPU artificial-life experiment. Hundreds of thousands to millions of cells move in continuous space. Each one is controlled by a small recurrent neural network that evolves by mutation and is never trained. Cells interact only through shared 2D fields of food, density and signals. They eat, divide with mutated DNA and die when they run out of energy. There is no fitness function. Whatever survives, survives.

We want to see whether multicellular, organism-like structures emerge from this, and how sensitive they are to tiny changes. We test the second question by branching a world and changing a single microscopic detail. Our hope is to find the first "flutter": a world where something butterfly-like appears.

The idea comes from Fraser Price's public neural-particle demonstrations. None of his code is used; see the research dossier below for what is and isn't known about them.

## How it works

- **Cells:** continuous positions on a toroidal (wrap-around) world, each with a heritable recurrent network. The network reads local fields and the cell's own state, and outputs movement, feeding, signalling and division.
- **Fields:** a multichannel grid of energy, cell density and signal channels, at several length scales. Cells never see each other directly, only through what they read from and write to these fields.
- **Selection:** comes only from the energy budget. Cells that gather energy divide and pass on mutated DNA; cells that run out die.
- **Butterfly effect:** a world can be checkpointed, branched and replayed deterministically on the same GPU, so a control world and a perturbed world can be compared tick by tick.
- **Discovery:** an outer loop runs many short worlds with randomised physics, scores them for open-endedness, archives the most varied ones in a behaviour atlas and breeds the winners into large showcase worlds.

Everything runs in Rust with [wgpu](https://wgpu.rs/) and WGSL compute shaders, so it works on Vulkan, Metal and DX12.

## Repository layout

Team members built several implementations side by side. Each folder is its own Cargo project with its own README.

| Folder | What it is |
|---|---|
| [`yannik/`](yannik/README.md) | Main simulator: a multi-GPU `sim-server` with a browser dashboard and live streaming, a native `sim-viewer`, and the Python discovery pipeline in `evaluator/`. Cells of one genome share one network and differentiate through persistent *tissue identity*; a world holds up to 16 competing genomes. |
| [`yannik_singlecell/`](yannik_singlecell/README.md) | A branch of the main simulator in which **every cell has its own network** and evolves within the world. Adds food pellets, oases, predation, contact adhesion, rewind and video export. |
| [`kai/flutterfly_rust/`](kai/flutterfly_rust/README.md) | A compact single-binary implementation showing three synchronised worlds in one window: A (control), B (perturbed) and C (twin). |
| [`maxim/FLUTTER/`](maxim/FLUTTER/README.md) | FLUTTER Live Observatory: a Windows-first simulator with genome banks, cohorts, ecology templates and deterministic counterfactual experiments. Detailed notes in `docs/`. |
| [`kai/`](kai/) | Design documents: the research dossier, the corrective spec and implementation plan (v0.2), and the original work package (v0.1, PDF). |
| [`resources/`](resources/) | Team notes: Yannik's forensic analysis of the reference videos (`Yannik_Findings/`), Kai's cell-specialization draft and spec update, and Maxim's notes on energy-source lifetime and metabolism. |
| [`cell_specifications.md`](cell_specifications.md), [`cell_specifications_final.md`](cell_specifications_final.md) | Rule set for cell traits (energy production, movement, resilience, …), their trade-offs and ATP costs. The final version fills in every open point of the draft. |
| [`AGENTS.md`](AGENTS.md) | Git safety rules for coding agents working in this shared checkout. |

## Quick start

You need a Rust toolchain and a GPU with Vulkan, Metal or DX12. The main simulator also needs Node.js with `pnpm` for the dashboard. `uv` with Python 3.12 is needed for discovery sweeps, and `ffmpeg` for video export.

```sh
cd yannik              # or yannik_singlecell
./start_flutterfly.sh  # Windows: start_flutterfly.cmd
```

Then open <http://localhost:8080>. The script builds the dashboard and starts `sim-server serve` on GPU 0 with the `clonal` preset. To run an automated discovery sweep:

```sh
cargo build --release -p sim-server
./run_eval.sh --fast --512k --tag quick --trials 50
```

The other implementations:

```sh
cd kai/flutterfly_rust && cargo run --release   # three-world comparison window
maxim\FLUTTER\Start-FLUTTER.cmd                 # Live Observatory (Windows)
```

See each folder's README for presets, command-line flags, dashboard features and benchmarks.

## Further reading

- [`kai/FLUTTER_Research_Dossier_v0.2.md`](kai/FLUTTER_Research_Dossier_v0.2.md): what is known about the reference demonstrations, with sources and limits.
- [`kai/FLUTTER_Correction_and_Implementation_Plan_v0.2.md`](kai/FLUTTER_Correction_and_Implementation_Plan_v0.2.md): the corrective spec, including the counterfactual branching experiment.
- [`yannik/spec.md`](yannik/spec.md): architecture of the main simulator and the discovery engine.
- [`yannik/behavior_atlas_spec.md`](yannik/behavior_atlas_spec.md): behaviour classification and the genome atlas.
- [`resources/Yannik_Findings/findings.md`](resources/Yannik_Findings/findings.md): frame-by-frame analysis of the reference videos.
