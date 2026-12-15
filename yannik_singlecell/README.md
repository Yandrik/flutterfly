# Flutterfly

WebGPU neural-field artificial life simulator, multi-GPU live streaming server & browser dashboard, and automated "butterfly-ish" discovery pipeline (see [spec.md](spec.md)).

## Prerequisites

- **Rust** toolchain (`cargo`, edition 2024)
- **GPU** with Vulkan (Linux/Windows), Metal (macOS), or DX12 (Windows)
- **Node.js + `pnpm`** (for building `dashboard/`)
- **`uv` + Python 3.12** (optional, for automated discovery sweeps in `evaluator/`)
- **`ffmpeg`** (optional, for videos from the dashboard, `sim-server render` and `breed-hero`)

## Quick Start

From the `yannik/` directory (or from the repo root with `yannik/` prefixed):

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

Every cell runs its own recurrent network with 8 hidden neurons by default. The dashboard has a slider for it under **World**, applied on the next launch. `serve` and `run` take `--rnn-hidden N` (a multiple of 8, up to 256); JSON presets and sweeps (`--set rnn_hidden=32`) use the same name:

```sh
./start_flutterfly.sh --neurons 32   # --rnn-hidden 32, with ./archive-n32 and ./checkpoints-n32
cargo run --release -p sim-core --example bench -- --rnn 8,16,32,64,64/64   # compare sizes
```

See [Separate archives](#separate-archives) for sweeping one size and viewing it.

`--rnn-fan-in K` limits how many neurons each neuron listens to (a multiple of 4). The default, `0`, stands for 32, so networks of up to 32 neurons are fully connected. `--dense` connects everything at any size. Changing either restarts the world. Checkpoints remember their network; genome banks and specimens only fit worlds with the same one.

Measured with the `search` preset (250k target population) on an RTX 4090:

| Neurons | Bytes per cell | Steps/s |
|---:|---:|---:|
| 8 | 416 | ~1,380 |
| 16 | 944 | ~1,120 |
| 32 | 2,384 | ~620 |
| 64 | 4,752 | ~340 |
| 64 with `--dense` | 6,800 | ~260 |

Genomes are stored in two buffers of at most 2 GiB each, which limits the 1M preset to 48 neurons (40 with `--dense`).

#### Live stream

**Stream** sets the picture: 16:9 (default) or square, Auto (default) or 720p to 4K, up to 60 fps. *Auto* streams as many pixels as the picture covers on your screen, in steps of 120 lines up to 4K: more would only cost bandwidth and decoding, since zooming renders afresh on the server. At zoom 1 the world's height fits the picture. The world wraps around, so a 16:9 picture repeats it seamlessly to the sides; from zoom 1.78 on nothing repeats. Like the camera, these settings apply to everyone watching that GPU.

Frames are JPEGs, so detail costs bandwidth: a busy world at quality 88 takes about 45 MB/s at 1080p30 and 145 MB/s at 1440p60. Over Wi-Fi or a VPN, choose 720p or 15 fps. An RTX 4090 with a 32-thread CPU keeps up with 1440p60 and 4K30.

Each frame is sent as 8 JPEG strips, which browsers decode in parallel (one 4K JPEG takes a single core 45–60 ms). Firefox only does so over HTTPS or on `localhost`, where it reaches 4K at about 28 fps and 1440p at about 48 fps; over plain HTTP it decodes one strip after another and manages about 14 fps at 4K. Browsers also receive at most about 130 MB/s over a WebSocket, about 26 fps of 4K at quality 88. For HTTPS without certificates of your own, put the server behind [Tailscale Serve](https://tailscale.com/kb/1312/serve):

```bash
tailscale serve --bg 8080
# then open https://<machine>.<tailnet>.ts.net/ from any device on the tailnet
```

#### Videos from the dashboard

**Video → Render Video** renders the current view and look offline as a 2x supersampled 16:9 H.264 MP4 (1080p, 1440p or 4K) while the live world carries on. It needs `ffmpeg`.

- **From**: *Now* continues from a snapshot of the live world. *Start of run* replays it from tick 0, from the checkpoint it was loaded from, or from where a bred world began. Physics changes made during the run are not replayed.
- **Ticks per frame** sets the speed: 1 at 60 fps is close to the default live speed of 64 steps/s.
- **Video quality**: for a busy world at 1080p60, *Compact* takes about 60 Mbit/s, *High* 95 and *Master* 155; 4K takes about 3.5 times as much.
- **Follow organism** keeps the organism at the centre of the view in the picture.

Videos are rendered one after another and stay in `./videos` (`--videos-dir`), where the dashboard lists them for download until you delete them.

During an experiment (see below) the dialog has more choices:

- **World**: *Side by side* (the default), *Original*, *Altered*, or *Two files*, which writes `<name>_original.mp4` and `<name>_altered.mp4` with identical frame timing for editing.
- **From** gains *Fork point*, which replays both worlds from the moment of the change.
- **Overlays**: world labels, tick counter, populations, a population graph, a ring marking the changed cell, and a caption describing the change. Side by side shows labels, tick and populations by default, plus the ring and caption from the fork point. Single worlds stay clean.
- **Follow in** chooses which world's organism the camera follows.

#### Butterfly experiments in the dashboard

**Fork world** (in the drawer) pauses the world. Right-click a cell, or use **Fork from this cell** on the cell card, to choose what to change:

- **Nudge** by 1%, 10% or 100% of a cell diameter in any direction, or **Move** it to a point.
- **Rotate** its polarity by some degrees, keeping its speed.
- **Weight**: change one byte of its neural network: the thrust output, a reproducible random weight, or an exact index.
- **Adhesion**: change its adhesion X, Y, Z or polarity bias.
- **Kill** or **Clone** it. Cloning needs a free slot.

The panel previews the exact change. **Fork & Play** copies the world, applies the change to the copy and runs both worlds in lockstep. The original develops exactly as it would without the experiment. The altered world gets the same food: every tick it takes the nutrient supply the original's population thermostat sets. Otherwise one cell more or less would change the food everywhere within a tick. Without the change the two worlds would stay identical, tick for tick. The altered world's own population no longer regulates its food, so it can drift further from the target population than the original.

The view splits into *Original* (cyan) and *Altered* (amber); **View** shows one of them full size instead. A graph below shows both populations since the fork. Right-clicking either half inspects that world. The bar above has these buttons:

- **Replay** runs both worlds again from the fork.
- **Try another** goes back to the fork point to choose a different change.
- **Save** keeps the fork point and the change in `checkpoints/experiments/<name>/`. Saved experiments are listed in the drawer and reopen paused at the fork point.
- **Video** opens the video dialog.
- **End…** continues the original, makes the altered world the world, or returns to the fork point.

Physics settings and rewind are locked during an experiment, and loading a world or breeding ends it.

#### Rewind in the dashboard and native viewer

Click **Rewind** or press `,` to pause at the previous snapshot. Use `.` to advance one tick or Space to resume. For example, from tick 1100 two rewinds take you to 1024 and then 512. Rewind restores the physics settings and keeps the current camera. Going back discards newer snapshots. On the dashboard this changes the shared world for everyone watching that GPU.

Recording starts at the initial or loaded tick and repeats every 512 ticks. One frozen GPU copy is immediately usable while the engine transfers up to 8 MiB per frame or server iteration into a rolling RAM history. If a transfer is still busy at the next boundary, the engine skips that snapshot. Resets, checkpoint loads and compute shader changes clear the history. Headless runs, sweeps and video exports do not record it.

History uses up to 4 GiB of RAM per live world, allocated as needed. The default 8-neuron clonal world uses about 47 MiB per snapshot with 3 MiB of staging. Clonal with 32 neurons fits 20 snapshots and Hero 1M with 8 neurons fits 6. Worlds that fit only one snapshot keep just the latest GPU copy. Rewind is unavailable if one snapshot exceeds 4 GiB or the device buffer limit.

#### Feeding experiments

Open **Feeding** in the dashboard or native viewer. For a pellet-only world, turn on **Food particles** and **Replace field energy**, then choose a **Pellet distribution**. Changes apply live.

**Replace field energy** clears dissolved nutrients before cells feed on the next tick. It stops ambient replenishment, nutrient oases, pellet leakage and energy recovery from dead cells. The food heatmap and nutrient gradient are then zero. Cells keep their stored energy, pay normal costs and can still eat pellets or prey. The switch is independent of particle spawning, so turning both food sources off can starve the world. Switching replacement off lets the field refill with its previous supply settings.

- **Uniform** (default) rolls the spawn chance independently for each empty food texel.
- **Background / tick** adds a uniform spawn chance across the whole world in all three oasis modes, even while an oasis fades. It defaults to 0.00002 per empty texel per tick (about five pellets per tick in an empty 512×512 world). Set it to zero to restrict new pellets to oases.
- **Fixed oases** keep producing pellets in the same regions indefinitely.
- **Moving oases** travel at the selected speed in texels per tick and wrap around the world.
- **Fade and relocate** keeps each oasis in place for two thirds of its lifetime, then gradually reduces spawning to zero and picks a new location. Relocations are staggered. Pellets already on the ground stay behind.

Choose 1–8 oases and a radius measured as a percentage of the world width. The default is four oases with a 12% radius. The oasis contribution is strongest at the centre and stops at the edge. The simulator concentrates the uniform spawn budget into those regions, so shrinking them increases local abundance. Crowding, probability saturation and fading can reduce the actual number of spawns. The seed and tick determine locations, including after rewind and checkpoint reload.

- **Food particles** spawn at random positions within empty food texels (base probability 0.002 per tick). The small gray pellets repel each other gently and exchange a weaker push with nearby cells. They can drift across the world seam.
- **Energy per pellet** sets the nutrition of new pellets from 0.1 to 5.0 in steps of 0.1 (default 1.5). Each pellet decays over 128 ticks. Its lost energy enters the nutrient field only when that field is enabled. Contact gives one cell the remainder, bypassing quorum metabolism. Set both spawn rates to zero in oasis modes to let existing pellets decay or get eaten without replacement. Switching particles off clears them immediately.
- **Predation** lets a cell eat a touching cell with a different lineage ID if it has at least 1.5 times the prey’s energy. The winner keeps 70% by default, subject to the cell energy cap. Both values are adjustable. Identical lineage IDs are protected, but a daughter whose lineage ID has drifted can become prey.
- The highest-energy eligible cell wins each meal, with stable cell IDs breaking ties. A cell targeted by a hunter cannot feed that tick. Contact is evaluated before movement. The counters show pellets eaten and kills on the last sampled tick. Kills also count as deaths.

Rewind and checkpoints preserve feeding settings and pellets. Version 4 pellets load at their old centres with their remaining energy intact. To benchmark all four combinations, run `cargo test --release -p sim-core --lib feeding_throughput -- --ignored --nocapture`.

#### Contact adhesion

**Adhesion → Contact adhesion** in the dashboard (**Contact adhesion** in the native viewer) lets cells hold on to the neighbours they touch, as their networks decide. It takes the place of the Lenia pull and of the crowding wall: while it is on, `lenia_strength`, `crowd_max` and `crowd_repulsion` move nothing. The switch and its sliders apply live. Two presets start with it: `adhesion_tissues` (a crowded world where tissues of different kinds hold territories) and `adhesion_colonies` (solid colonies around drifting nutrient oases).

```sh
cargo run --release -p sim-server -- run --preset adhesion_tissues --ticks 12000 --out-dir /tmp/tissues --save-checkpoint
```

- Every cell shows three **adhesion values** and a **polarity bias**, four extra outputs of its network. What it shows follows what the network asks for slowly (a tenth of the way per tick), and a daughter starts with her mother's.
- Two cells closer than **Reach** attract or repel with `Strongest pull × affinity`, where affinity is **Stickiness of every pair** plus the dot product of their adhesion values, kept within −1..1. Cells showing the same values stick; cells showing opposite ones part. The pull is in the units of the motor force, so a bond stronger than **Motor strength** holds a cell that swims away.
- The polarity bias makes a cell stickier at its poles (positive) or its sides (negative). **Poles vs sides** scales how much.
- **Opposites attract (third value)** (`adhesion_complement`, off by default) turns the rule round for the third adhesion value: cells showing opposite third values stick, cells showing the same ones part. Two kinds that differ there interleave like a chessboard instead of sorting apart, so a tissue can need two kinds of cell. It changes what the third value means, so a world that evolved without it behaves differently once it is on.
- Overlapping cells push apart with **Contact stiffness**. Bonds resist cells moving against each other, not cells moving together: a body whose cells all push the same way travels as fast as one of them alone, while a cell pushing through a tissue is held back. Cells pressed deep into each other brake.
- A cell's polarity turns towards that of the cells it is bonded to (opposite headings count as aligned), and a cell with a polarity bias divides towards its less sticky side. Together they grow long smooth arms where the stickiness alone grows short fingers.
- **Contact inhibition** raises the energy a squeezed cell needs to divide, so tissues grow where they have room. **Energy cost** is paid per tick for the adhesion values a cell shows.
- Cells sense their contacts through eight extra inputs: how crowded they are, the net grip, the direction towards their neighbours, the neighbours' mean adhesion values and how well their polarities align.
- Hue shifts with the adhesion values, so tissues of different kinds have different colours.

The network is the same in every world; with adhesion off, the extra inputs and outputs are idle and worlds run exactly as they did before. Checkpoints, genome banks and specimens from before adhesion load as they are: their genomes get the new weights at zero, so with adhesion switched on such cells all stick alike until mutation gives them something to do with it. Files written now are version 6 (checkpoints) and 4 (genome banks and specimens), which older builds cannot read.

The contact pass costs about 13% of the tick rate (clonal preset, 45k cells, RTX 4090: 3,090 → 2,700 ticks/s; `cargo test --release -p sim-core --lib adhesion_throughput -- --ignored --nocapture`). Sweeps search it once **Contact adhesion** is set to On, or to both, under **Adhesion** in the Sweep tab (`--ranges '{"adhesion": [true]}'`).

To watch the physics without evolution, `cargo run --release -p sim-core --example adhesion_demo -- sort /tmp/sort` writes checkpoints of two hand-made kinds of cells sorting out of a random mix (`weave` instead of `sort`: two kinds that interleave, with opposites attracting), and `--example adhesion_stats -- world.flf` prints how the cells of a checkpoint sit and what they show. `--example motion_demo -- swim /tmp/swim` prints how fast hand-made bodies of 1 to 469 cells travel, `--example growth_shapes -- /tmp/shapes` grows clones with different polarity biases and prints their shapes, and `--example continue_world -- world.flf 3000 out.flf` runs a checkpoint on with this build, to compare a change on the same evolved cells.

#### Seeing and measuring tissues

Two render modes show what adhesion does, in the dashboard's **Render mode**, the viewer's mode list (`M` cycles) and as `"mode"` in `render-crops`:

- **Adhesion** (`adhesion`) colours every cell by the three adhesion values it shows, straight to red, green and blue (`0.5 + 0.5 × value`), whatever its lineage and energy. Cells that show the same values stick, so a colour is a kind of tissue.
- **Stress** (`stress`) colours a cell red where its neighbours overlap it and blue where stretched bonds pull on it, recomputed from the positions of its Voronoi neighbours. It needs single cells (zoom 5 and above); the overview shows them grey.

`sim-server tissue-metrics world.flf [later.flf]` (CPU only, about a second for 100k cells; also `--example tissue_metrics`) writes JSON about the bodies in a checkpoint. A **bond** is two live cells within reach whose affinity (`adhesion_base + a_i·a_j`, clamped) is above a threshold; **bodies** are connected groups of bonds. It reports, for the thresholds `contact` (any contact), 0, 0.25 and 0.5: the body sizes, the share of cells alone, in bodies of 2–19, of 20–2,000 cells (organisms) and in the largest; per body the number of adhesion types and whether they hold their own regions (compartments) or mix; and how surface cells differ from inner ones. Given a later checkpoint of the same run it follows cells by their ids: how far they moved, how far bodies drifted, and which bodies persisted, split, merged or dissolved. `--summary` prints a flat digest, `--png prefix` writes pictures of the last checkpoint coloured by body, by adhesion type and by stress. Definitions are at the top of `crates/sim-core/src/tissue.rs`. Sweeps store the digest of each trial's final and mid-run checkpoints as `tissue` on its archive entry; it is reported, not scored.

Evolved worlds show adhesion values near the corners of the cube, so nearly every contact has an affinity near 1, and the thresholds change little; bodies are then the groups of cells in contact.

#### Field heatmap

**Visualization → Field heatmap** (or `F`) shows one world field over the cells, which keep 35 % of their colour saturation: food, one of the eight signals M0–M7, cell density or corpses. Signals are blue where negative, dark at zero and orange where positive; the other fields run from dark to light green. Contours are hidden meanwhile.

The legend gives the values. The scale is compressed (`asinh`), because typical values are far below the peaks, and by default its range follows the 99th percentile of the field over the whole world. Turn off **Auto range** to hold the scale and compare over time. Like the other view settings, it applies to everyone watching that GPU.

### 2. Native Desktop Viewer (`sim-viewer`)

Standalone interactive `winit` + `egui` desktop viewer with `.flf` checkpoint open/save/drag-and-drop, live physics sliders, click-to-inspect, and optional WGSL shader hot-reload (all shaders are embedded in the binary):

```sh
cargo run --release -p sim-viewer -- --preset clonal
cargo run --release -p sim-viewer -- path/to/world.flf
```

Cross-compile a single self-contained Windows executable (`target/x86_64-pc-windows-msvc/release/sim-viewer.exe`, statically linked CRT, no extra DLLs or files required) from Linux:

```sh
./build_windows_viewer.sh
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

Key `sweep` sizing & override flags (all default to the `512²` / `80k–250k` search profile):

- `--workers-per-gpu N` — run `N` trials concurrently on each GPU in `--gpus`
- `--grid-size G` — fine grid resolution (`>= 64`, multiple of `8`)
- `--target-pop N` — pin a fixed target cell population, or use `--min-target-pop` / `--max-target-pop` to change the swept range
- `--max-cells N` — explicit fixed-slot capacity `N_max` (auto-scales to `~1.28 × target_pop`, up to `4,194,304`)
- `--initial-pop N` / `--clonal-founders N` — control starting cell counts
- `--cell-diameter D`, `--init-mode {clonal,uniform}`, `--sensor-frame {polarity,cartesian}`
- `--set KEY=VALUE` — repeatable override for any `SimConfig` field (validated against `crates/sim-core/src/config.rs`)

#### Separate archives

`run_eval.sh` builds `sim-server` and runs a sweep. It and `start_flutterfly.sh` both take `--tag NAME` and `--neurons N`, which pick the folders `archive[-NAME][-nN]` and `checkpoints[-NAME][-nN]` (`-nN-dense` with `--dense`); without either, the plain `archive` and `checkpoints`. All other flags are passed on to `flutterfly-eval sweep` or `sim-server serve`:

```sh
./run_eval.sh --tag wings --neurons 64 --trials 300 --workers-per-gpu 4   # sweep into archive-wings-n64
./start_flutterfly.sh --tag wings --neurons 64                           # view it
```

#### Sweeps from the dashboard

The Discovery Atlas has a **Sweep** tab that starts, stops and steers sweeps on the archive the server shows. A sweep started there is the same process as `./run_eval.sh`, with the server's own `sim-server` binary and network size; one started in a terminal on the same archive can be steered there too.

- **New sweep**: trials, GPUs, workers per GPU, world size preset, `--fast`, and whether the live worlds on those GPUs pause meanwhile. *Stop* ends it like Ctrl-C; it can be continued later.
- **Steering** is saved as `steer.json` in the archive folder and read before every trial, so it applies to trials that start from then on and to later sweeps:
  - *Optimize for*: `lifeform` (the default), `butterfly`, `organism`, `open_ended`, or custom weights. `selection = lifeform·L + butterfly·B + organism·O` chooses parents, `merit = max(selection + 0.3·L·oe, oe·OE)` decides who holds a niche. The butterfly score is a tag on lifeforms: it is 0 for a body that fails as a lifeform. A CLI sweep takes `--objective NAME`; an objective in `steer.json` wins.
  - *Resources*: 0 (almost no nutrients) to 100 (abundant) pins `ambient_energy` and `oasis_power` on a log scale; 50 is the simulator default.
  - *Live population*: a minimum and maximum (worlds ending outside are not archived) and a goal (merit halves at ½× or 2× the goal).
  - *Exploration* and *mutation strength* of the search.
  - Per world, in the Inspector: **Breed From This** (mutations descend only from the pinned worlds), **Boost** (bonus on its merit) and **Ban** (retires it; permanent).
- Anyone who can reach the server can run and steer sweeps, like the rest of the dashboard.

Changing the objective does not bring back worlds that were retired under the previous one; use a new `--tag` for a clean comparison.

### 4. Direct Headless Trials & Video Export

```sh
# Single headless run dumping .flm eval maps, metrics.jsonl, and checkpoints
cargo run --release -p sim-server -- run \
  --preset clonal --gpu 0 --ticks 4000 --out-dir /tmp/trial_01 --save-checkpoint

# Render a 2x supersampled 1920x1080 H.264 MP4 from a preset or .flf checkpoint
cargo run --release -p sim-server -- render \
  --input clonal --output /tmp/preview.mp4 --gpu 0 --frames 360 --fps 60

# After warm-up, rotate one cell by 1° and render both futures side by side
cargo run --release -p sim-server -- render \
  --input checkpoints/world.flf --intervention rotate --degrees 1 \
  --world side-by-side --frames 1800 --fps 60 --ticks-per-frame 1 --output /tmp/comparison.mp4
```

`--intervention` takes one of these values:

- `nudge` with `--dx`/`--dy` in cell diameters;
- `move` with `--to X,Y`;
- `rotate` with `--degrees`;
- `weight` with `--delta` and either `--weight-index` or `--weight-seed` (otherwise the thrust output);
- `adhesion` with `--channel 0-3` and `--delta`;
- `kill`;
- `clone`.

It changes the cell nearest `--cx`/`--cy`, or `--slot N`.

`--world` takes `main`, `fork`, `side-by-side` or `separate`. `separate` writes `<stem>_original.mp4` and `<stem>_altered.mp4`.

`--overlays` takes `none` or a list from `labels,tick,population,graph,highlight,caption`. `--follow-world original|altered` chooses which world's organism the camera follows.

#### Random tries

`random-tries` forks one world N times. Each try changes a random live cell in a random way, runs to each measuring point and compares with the unchanged world:

```sh
target/release/sim-server random-tries --input checkpoints/world.flf --tries 1000 \
  --workers-per-gpu 4 --seed 7 --output runs/tries-world
```

- **Changes and sizes**: sizes are log-uniform, from imperceptible to large.
  - nudge 0.1–100% of a diameter;
  - move 1–20 diameters;
  - rotate ±0.1–30°;
  - a random neural weight or adhesion bias ±1–8;
  - kill;
  - clone.

  `--kinds` limits the choice.
- **Measuring points**: `--samples` (default `100,500,2000`).
- **Reproducible**: try *i* depends only on `--seed`, the fork and the kinds, so the number of workers (`--gpus 0,1`, `--workers-per-gpu N`) does not change the results.
- **Score**: regional density difference at the last measuring point. A try that becomes bit-identical to the unchanged world again is *absorbed*. One whose world dies out is *extinct*. Both stop early.
- **Output** in the folder: `run.json`, `origin.flf` (the fork point), `tries.jsonl` (one line per try, written as it finishes) and `summary.json` (rankings and divergence by kind and size). Running the command again on the folder continues the run, and a larger `--tries` adds tries. Other settings cannot change.
- **Saved experiments**: the `--save-top` (default 10) most divergent tries are saved as experiments in `checkpoints/experiments/` (`--checkpoints-dir`). Open them from the dashboard to watch or render them.

**From the dashboard**, the **Random tries** section in the drawer runs the same command on the GPU's live world as it is now. Choose these settings:

- how many tries;
- how long each runs (500, 2000 or 5000 ticks);
- which kinds of change;
- which GPUs run them (with more than one GPU) and how many run at once on each;
- whether the live world pauses meanwhile.

Use GPUs of the same model: each try is compared with the unchanged world of the GPU it ran on, and the run warns if the GPUs compute it differently. Runs are kept in `checkpoints/tries/` and run one at a time. Each shows progress and time left, and can be stopped, continued with more tries, or deleted. **Show** lists the tries from most to least divergent, with a table by kind. **Watch** opens a try at its fork point as an experiment: press Play to see both futures, then replay, save or render it like any other.

#### Single-cell butterfly experiments

From `yannik_singlecell/`, run a survey or revisit a specific cell in a saved world.

```sh
cargo build --release -p sim-server
target/release/sim-server butterfly-experiment --input search --samples 1,10,100,500 --output runs/search.json
target/release/sim-server butterfly-experiment --input checkpoints/world.flf \
  --slots 3345 --samples 1,10,50,100,200,300,500 --output runs/focus.json
```

`--input` accepts a preset name (default `search`), JSON config or checkpoint. Presets and configs warm up for 400 ticks. Checkpoints start at their saved tick. Override either with `--warmup N`. Sample offsets default to 1, 10, 100, 500, 1000 and 5000 ticks after the fork. Worlds near their cell limit refuse births, which couples distant regions, so monitor refused births in long experiments. Use a fresh output filename for each run. Allow room for two GPU worlds and two CPU snapshots.

The control runs with its thermostat as usual. The second control and every edited branch take the control's nutrient supply each tick. The runner verifies that two unedited runs have identical full state hashes at the fork and every sample. It stops on a mismatch. Each edit starts from that same snapshot and compares against cached control maps. The reported paired ticks per second time both controls on one GPU, including refusal tracking and excluding hashing, map extraction and rendering. Older checkpoints can use different shaders. The controls verify replay on the current engine and GPU only.

By default the runner chooses live cells near an asymmetric concentration of neighbours (edge), in the densest and sparsest neighbourhoods, and near the most food if present. It scores 3×3 groups of tiles about two cell diameters wide with wrapped boundaries. These are proxies, so the same cell can qualify twice and the sparsest site can still have neighbours. Pass comma-separated live slot numbers in `--slots` to choose exact cells at the fork.

For each target it tries seven independent edits.

- Move right by 1%, 10% or 100% of one diameter, preserving velocity and wrapping at the boundary.
- Rotate the polarity 1° counter-clockwise, keeping its length and the velocity.
- Remove immediately without releasing a corpse or energy.
- Change one signed byte by one step on the thrust output, choosing the strongest absolute hidden activation at the fork. This connection can still have little effect on the next tick.
- Place a copy one diameter to the right with its own ID, copying energy, lineage, genome, hidden state and adhesion. A full world skips cloning without replacing a resident.

**Reading the JSON.** The report records the config, GPU, shader and fork hashes, control samples, target identity, exact change and per-sample differences. `density_l1` is the sum of absolute cell count differences on a 256×256 map divided by both populations combined, or zero for two empty worlds. A value of 1 means no shared occupied bins. `regional_density_l1` uses the same calculation on 16×16 regions to suppress motion within a region. Neither score measures a fraction of individual cells.

`changed_bins` counts bins whose populations differ. Divide by `occupied_union` when nonzero for the affected share of occupied bins. The farthest changed bin uses wrapped distance from the original cell to the bin centre in world texels. A single cell crossing a bin boundary can move that distance abruptly. Velocity RMSE and dominant lineage changes use jointly occupied bins only. Equal quantized energies can break lineage ties by slot. Population delta is edited minus control. Treat `capacity_limited` trials cautiously because refused divisions introduce global competition. Each branch counts refusals on every tick, including between samples.

### 5. In the Browser, Without a Server (`sim-web` + `dashboard/local.html`)

The simulation also runs entirely in the browser on the viewer's own GPU through WebGPU, drawn straight into the page. It builds to a folder of static files that any static host can serve over HTTPS (or `localhost`): no `sim-server`, no special headers.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.100 --locked   # must match crates/sim-web
cd dashboard
pnpm build:browser   # dist-browser/: index.html, one .wasm (~1 MB, ~300 kB gzipped) and the scripts
pnpm wasm && pnpm dev:browser   # or develop against Vite's dev server
```

The page has two views:

- **Microscope**: a preset at full, ¼ or 1⁄16 of its area (same density, fewer cells, for weaker GPUs), with play/pause, speed, look, field contours (`C`), pan and zoom, live stats and a benchmark. **Add to atlas** runs the world shown as a trial and selects it on the map.
- **Cell genomes** (`G`): a panel that samples 128–512 random live cells' genomes on the GPU (`genome_sample.wgsl`), every 2 s while the world runs. Two genomes are compared by the share of their network weights that differ, which is close to the number of mutations between them, and cells are grouped into strains by average-linkage clustering at a threshold of 2–40 %. It shows the mean distance between two random cells (**Diversity**), the strains and their effective number (inverse Simpson), the distances between and within strains, a genome map (classical MDS of log distances) and where the strains are in the world. The sampled cells can be marked on the picture, coloured by strain or by their own colour; clicking one in either plot goes there.
- **Atlas**: every world tried in this browser on a map of live cells, mean speed, turnover, genome diversity, strains or generation, drawn by the server atlas's scatter plot. Experiments add to it, each trial a world run for 1k–8k ticks without a canvas, measured over its second half and pictured at the end:
  - **Random**: physics drawn from the sweeps' ranges (`search_ranges.json`, ported in `src/local/space.ts`);
  - **Fill the map**: mutates worlds from thinly filled parts of the map, plus some random ones;
  - **Evolve**: mutated children of the picked world (2 to 5 levers changed, as `search_space.mutate` does).

  Each trial also samples 256 genomes at its end and records their diversity and effective strains at the 5 % threshold. **Recent worlds** lists the latest trials, newest first, to pick one again. **Watch** runs a picked world in the microscope from tick 0. The worlds live in the browser's IndexedDB, and Export/Import move them between browsers as JSON (without pictures). On an RTX 4090 in Firefox 162 the full-size `clonal` and `search` worlds run at about 2,500 ticks/s, roughly 60–80% of native. It needs a browser with WebGPU: current Chrome or Edge, Safari 26, Firefox 141+ on Windows, or Firefox with WebGPU enabled elsewhere.

`wasm-bindgen` is pinned to 0.2.100, and the CLI has to be that exact version too. `wgpu` 24's device-lost callback doesn't work in the browser, so the page watches for device loss itself and shows a notice.

## Layout

```text
yannik/
├── crates/
│   ├── sim-core/        # WebGPU compute engine, Voronoi/contour/bloom renderer, .flf/.flm I/O
│   ├── sim-viewer/      # Native desktop egui viewer with WGSL hot-reload
│   ├── sim-server/      # Multi-GPU WebSocket streaming server, headless runner, ffmpeg exporter
│   └── sim-web/         # The engine and renderer for the browser (WebAssembly + WebGPU)
├── dashboard/           # TypeScript + Vite live viewer & 2D archive scatter atlas; local.html runs in the browser alone
├── evaluator/           # Python SigLIP + symmetry discovery sweep, VLM judge, hero breeder, report
├── start_flutterfly.sh  # Linux/macOS build-and-run launcher
├── run_eval.sh          # Linux/macOS sweep launcher
├── launch_args.sh       # --tag and --neurons handling shared by both scripts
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
