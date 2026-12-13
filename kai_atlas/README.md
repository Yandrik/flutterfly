# Flutterfly (atlas edition)

WebGPU neural-field artificial life simulator, multi-GPU live streaming server & browser dashboard, and automated "butterfly-ish" discovery pipeline (see [spec.md](spec.md)).

## Prerequisites

- **Rust** toolchain (`cargo`, edition 2024)
- **GPU** with Vulkan (Linux/Windows), Metal (macOS), or DX12 (Windows)
- **Node.js + `pnpm`** (for building `dashboard/`)
- **`uv` + Python 3.12** (optional, for automated discovery sweeps in `evaluator/`)
- **`ffmpeg`** (optional, for `sim-server render` / `breed-hero` MP4 video export)

## Quick Start

From the `kai_atlas/` directory (or from the repo root with `kai_atlas/` prefixed):

**Linux / macOS:**

```sh
./start_flutterfly.sh
```

**Windows:**

```cmd
start_flutterfly.cmd
```

Both scripts install & build the web dashboard (`dashboard/dist`) with `pnpm` and launch `sim-server serve` in release mode on `http://0.0.0.0:8080` using GPU `0` and the `clonal` preset. Open `http://localhost:8080` in your browser to view the live simulation and archive scatter atlas.

Override defaults via environment variables (or pass extra `sim-server serve` flags such as `--seed 123`):

| Variable | Default | Description |
|---|---|---|
| `FLUTTERFLY_GPUS` | `0` | Comma-separated GPU indices (e.g. `0,1,2`) or `auto` |
| `FLUTTERFLY_BIND` | `0.0.0.0:8080` | HTTP/WebSocket bind address |
| `FLUTTERFLY_PRESET` | `clonal` | Initial preset (`search`, `clonal`, `hero_1m`, `dense_2m`, `dense_3m`, or JSON path) |
| `FLUTTERFLY_ARCHIVE_DIR` | `./archive` | Discovery archive directory |
| `FLUTTERFLY_CHECKPOINTS_DIR` | `./checkpoints` | Saved `.flf` checkpoint directory |

```sh
# Example: serve across GPUs 0 and 1 on port 9000 with the 1M hero preset
FLUTTERFLY_GPUS=0,1 FLUTTERFLY_BIND=0.0.0.0:9000 FLUTTERFLY_PRESET=hero_1m ./start_flutterfly.sh
```

## Components

### 1. Multi-GPU Server & Web Dashboard (`sim-server` + `dashboard/`)

Inspect available hardware GPUs:

```sh
cargo run --release -p sim-server -- list-gpus
```

Manual build & start:

```sh
(cd dashboard && pnpm install && pnpm build)
cargo run --release -p sim-server -- serve \
  --gpus 0 \
  --bind 0.0.0.0:8080 \
  --preset clonal \
  --archive-dir ./archive \
  --checkpoints-dir ./checkpoints \
  --dashboard-dir ./dashboard/dist
```

Built-in presets:

| Preset | Grid | Target Pop | Notes |
|---|---:|---:|---|
| `search` | `512 × 512` | `250,000` | Default uniform-soup search profile |
| `clonal` | `512 × 512` | `250,000` | Sparse clonal founders (12k) for fast colony formation |
| `hero_1m` | `1024 × 1024` | `1,000,000` | Constant-density 4× area hero world |
| `dense_2m` | `1024 × 1024` | `2,000,000` | Dense hero world (`cell_diameter_texels = 0.72`) |
| `dense_3m` | `1024 × 1024` | `3,000,000` | Dense mega-world (`cell_diameter_texels = 0.58`) |

#### Neurons per cell

Every cell runs the world's shared recurrent network with 16 hidden neurons by default. The dashboard has a slider for it under **World**, applied on the next launch. `serve` and `run` take `--rnn-hidden N` (a multiple of 8, up to 4096); JSON presets and sweeps (`--set rnn_hidden=32`) use the same name:

```sh
./start_flutterfly.sh --neurons 32   # --rnn-hidden 32, with ./archive-n32 and ./checkpoints-n32
cargo run --release -p sim-core --example bench -- --rnn 8,16,32,64,64/64   # compare sizes
```

See [Separate archives](#separate-archives) for sweeping one size and viewing it.

Networks above 64 neurons run a looped shader instead of the unrolled one and keep 2 bytes of state per neuron per cell (8 KiB per cell at 4096), so large sizes tick slower and take longer to start. On an RTX 4090, 1M cells take roughly 4.5 ms per tick at 16 neurons, 7 ms at 64, 16 ms at 256, 35 ms at 1024 and 125 ms at 4096 (fan-in 32; the last two were measured before tissue identity was added and are somewhat slower now).

`--rnn-fan-in K` limits how many neurons each neuron listens to (a multiple of 4). The default, `0`, stands for 32, so networks of up to 32 neurons are fully connected. `--dense` connects everything at any size. Changing either restarts the world. Checkpoints remember their network; genome banks and specimens only fit worlds with the same one.

#### Tissue identity

Every cell carries 16 persistent identity values (32 bytes) next to its fast network state. They start at zero, daughters inherit them, and only the cell's own network changes them, slowly. All cells of a genome still share one DNA, which

- reads the cell's identity, the average identity of its neighbours, and how well the cell fits in among them,
- pushes the identity through 16 extra outputs (weak pushes inside `identity_deadzone` do nothing; `identity_rate` sets the speed),
- has its 24 actuator outputs scaled and shifted by the identity (`y' = (1 + G z) y + B z`), so differentiated cells behave differently while undifferentiated ones run the plain network.

The first four identity values also drive adhesion: cells move toward neighbourhoods their identity likes, as given by a 4 × 4 adhesion matrix in the DNA, scaled by `adhesion_strength` (`0` turns it off). This sorts mixed tissue into sharply bounded compartments. `identity_init_sigma` and `identity_init_dims` start a world with random tissue types for experiments; `identity_birth_sigma` is a tiny symmetry-breaking nudge at birth.

By default a cell's colour shows its identity (grey while undifferentiated, one stable colour per tissue). **Physics → Cell colour → Activity** (`color_source = "activity"`) shows the momentary network activity instead, as before. **Tissue adhesion** and **Identity change rate** can be changed live in the same section.

Checkpoints, specimens and genomes from before tissue identity no longer load.

#### Several genomes

A world holds 1 to 16 genomes (1 by default). Each cell runs one of them and passes it to its daughters; nothing mutates inside a world, so the genomes compete as they are. A genome is the whole DNA, including its own identity maps and adhesion matrix, and its size depends only on the neuron count and fan-in. Food, signals, crowding and the identity of neighbours are shared, and cells cannot sense which genome a neighbour runs.

Set the number with **World → Genomes** in the dashboard (applied on the next launch), `--genomes N` on `serve` and `run`, or `num_genomes` in a JSON preset:

```sh
./start_flutterfly.sh --genomes 4      # Windows: start_flutterfly.cmd --genomes 4
```

A uniform start gives every cell a random genome; a clonal start gives each founder colony one genome in turn. Genome 1 is the DNA a one-genome world with the same seed would have.

The dashboard's **Genomes** section lists every genome with its colour, live cell count and share. Pick one, then:

- **Export** downloads it as `genome-<number>-n<neurons>-<hash>.json`, the same format as a sweep's `genome.json`.
- **Import** replaces it with a genome file. Its cells run the new DNA from the next tick and keep their state. A file for another neuron count or fan-in is refused.
- **Reroll** and **Mutate** change that genome only. **Reroll DNA** and **Mutate DNA** under Physics change all of them.
- **Plant** hands a patch of living cells (about 2 % of the population, at least 200) to that genome, with blank network state and identity. A genome can die out; this brings it back.

**Physics → Cell colour → Genome** (`color_source = "genome"`) paints every cell in its genome's colour, and the cell inspector shows a cell's genome.

Sweeps still run one genome per world, so `run_eval.sh` and `--set num_genomes=...` refuse more. To let winners compete, start a world with several genomes and import their `genome.json` files. DNA launched from the Discovery Atlas and transplanted specimens go into genome 1.

Checkpoints hold all genomes of their world, and checkpoints from one-genome worlds load as before.

#### Field heatmap

**Visualization → Field heatmap** (or `F`) shows one world field over the cells, which keep 35 % of their colour saturation: food, one of the eight signals M0–M7, cell density or corpses. Signals are blue where negative, dark at zero and orange where positive; the other fields run from dark to light green. Contours are hidden meanwhile.

The legend gives the values. The scale is compressed (`asinh`), because typical values are far below the peaks, and by default its range follows the 99th percentile of the field over the whole world. Turn off **Auto range** to hold the scale and compare over time. Like the other view settings, it applies to everyone watching that GPU.

### 2. Native Desktop Viewer (`sim-viewer`)

Interactive `winit` + `egui` desktop viewer with live physics sliders, click-to-inspect, and WGSL shader hot-reload:

```sh
cargo run --release -p sim-viewer -- --preset clonal
```

### 3. Automated Discovery, Breeding & Showcase (`evaluator/`)

Build `sim-server` in release mode first (`cargo build --release -p sim-server`), then from `evaluator/` (full details in [evaluator/README.md](evaluator/README.md)):

```sh
cd evaluator
uv sync

# Milestone 3 synthetic butterfly gate
uv run flutterfly-eval verify-synthetic --out-dir /tmp/syn_check

# Run a discovery sweep (multiple workers can share one GPU)
uv run flutterfly-eval sweep --gpus 0 --workers-per-gpu 4 --trials 300

# Sweep larger worlds or override SimConfig parameters
uv run flutterfly-eval sweep --gpus 0 --workers-per-gpu 2 --trials 100 \
  --grid-size 1024 --target-pop 1000000 --clonal-founders 48000 \
  --init-mode clonal --set num_oases=6 --set crowd_max=3.2

# Optional Tier-2 VLM ranking on the top archive entries
OPENAI_API_KEY=... uv run flutterfly-eval vlm-judge --model <vision-model> --top 30

# Transplant the winning organism into a 1M–3M hero world and render a 60fps showcase MP4
uv run flutterfly-eval breed-hero --out-dir ../archive/hero --target-pop 1000000

# Generate a standalone HTML showcase report
uv run flutterfly-eval report --output ../archive/report.html --embed-images
```

Presets for `sweep` and `run_eval.sh`. Any explicit flag below wins over them:

| Flag | Grid | Target pop | Clonal founders |
|---|---:|---:|---:|
| `--256k` | `640²` | `256,000` | `38,000` |
| `--512k` | `896²` | `512,000` | `77,000` |
| `--1m` | `1280²` | `1,000,000` | `150,000` |
| `--1m-big` | `1536²` | `1,000,000` | `150,000` |
| `--2m` | `1792²` | `2,000,000` | `300,000` |
| `--2m-big` | `2176²` | `2,000,000` | `300,000` |

The plain sizes have the cell density of the default sweep; `-big` gives the same cells about 45 % more area. `--fast` halves the trial length (800 ticks instead of 1600) and combines with any size:

```sh
./run_eval.sh --fast --512k --tag quick --trials 50
```

Key `sweep` sizing & override flags (all default to the `512²` / `80k–250k` search profile):

- `--workers-per-gpu N` — run `N` trials concurrently on each GPU in `--gpus`
- `--grid-size G` — fine grid resolution (`>= 64`, multiple of `8`)
- `--target-pop N` — pin a fixed target cell population, or use `--min-target-pop` / `--max-target-pop` to change the swept range
- `--max-cells N` — explicit fixed-slot capacity `N_max` (auto-scales to `~1.28 × target_pop`, up to `4,194,304`)
- `--initial-pop N` / `--clonal-founders N` — control starting cell counts
- `--cell-diameter D`, `--init-mode {clonal,uniform}`, `--sensor-frame {polarity,cartesian}`
- `--set KEY=VALUE` — repeatable override for any `SimConfig` field (validated against `crates/sim-core/src/config.rs`)

#### Separate archives

`run_eval.sh` builds `sim-server` and runs a sweep. It and `start_flutterfly.sh` both take `--tag NAME` and `--neurons N`, which pick the folders `archive[-NAME][-nN]` and `checkpoints[-NAME][-nN]` (`-nN-dense` with `--dense`); without either, the plain `archive` and `checkpoints`. `start_flutterfly.sh` also takes `--genomes N` (see [Several genomes](#several-genomes)), which keeps the same folders. All other flags are passed on to `flutterfly-eval sweep` or `sim-server serve`:

```sh
./run_eval.sh --tag wings --neurons 64 --trials 300 --workers-per-gpu 4   # sweep into archive-wings-n64
./start_flutterfly.sh --tag wings --neurons 64                           # view it
./start_flutterfly.sh --tag wings --neurons 64 --genomes 4               # view it with room for four genomes
```

### 4. Direct Headless Trials & Video Export

```sh
# Single headless run dumping .flm eval maps, metrics.jsonl, and checkpoints
cargo run --release -p sim-server -- run \
  --preset clonal --gpu 0 --ticks 4000 --out-dir /tmp/trial_01 --save-checkpoint

# Render a 2x supersampled H.264 MP4 from a preset or .flf checkpoint
cargo run --release -p sim-server -- render \
  --input clonal --output /tmp/preview.mp4 --gpu 0 --frames 360 --fps 60
```

## Layout

```text
kai_atlas/
├── crates/
│   ├── sim-core/        # WebGPU compute engine, Voronoi/contour/bloom renderer, .flf/.flm I/O
│   ├── sim-viewer/      # Native desktop egui viewer with WGSL hot-reload
│   └── sim-server/      # Multi-GPU WebSocket streaming server, headless runner, ffmpeg exporter
├── dashboard/           # TypeScript + Vite live viewer & 2D archive scatter atlas
├── evaluator/           # Python SigLIP + symmetry discovery sweep, VLM judge, hero breeder, report
├── start_flutterfly.sh  # Linux/macOS build-and-run launcher
├── run_eval.sh          # Linux/macOS sweep launcher
├── launch_args.sh       # --tag, --neurons and --genomes handling shared by both scripts
├── start_flutterfly.cmd # Windows build-and-run launcher
└── spec.md              # Architecture and mathematical specification
```

## Tests

```sh
# Rust workspace tests
cargo test

# Python evaluator unit tests (no GPU, simulator, or network required)
(cd evaluator && uv run pytest)
```
