# flutterfly-eval

Automated evaluation and "butterfly-ish" discovery for Flutterfly (`../spec.md`, section 7).

```sh
uv sync
uv run pytest                                   # no GPU, simulator or network needed
uv run flutterfly-eval verify-synthetic --out-dir /tmp/syn_check     # Milestone 3 gate
uv run flutterfly-eval sweep --gpus 0,1,2 --trials 1000
uv run flutterfly-eval sweep --gpus 0 --workers-per-gpu 4 --trials 300
uv run flutterfly-eval sweep --gpus 0 --workers-per-gpu 2 --grid-size 1024 --target-pop 1000000 --clonal-founders 48000 --trials 100
OPENAI_API_KEY=... uv run flutterfly-eval vlm-judge --model <vision model> --top 30
uv run flutterfly-eval breed-hero --out-dir ../archive/hero          # Milestone 4 reel
uv run flutterfly-eval report --output ../archive/report.html
```

`--sim-server` defaults to `../target/release/sim-server`, `--archive-dir` to `../archive` and
`--checkpoints-dir` to `../checkpoints`. `sim-server serve` reads the same two directories when it
is started from the parent directory.

## One trial

1. `search_space.py` proposes a `SimConfig`: Sobol exploration first, then mutations of archive elites.
2. `sim-server run` simulates it in `--work-dir`. `flm.py` gates it (Tier 0), also while it runs.
3. `roi.py` tracks organisms over the newest eval maps.
4. `scoring.py` crops each organism at up to four checkpoints, turns it nose-up (`symmetry.py`) and
   scores symmetry and similarity to the synthetic butterflies (`embedder.py`).
5. `archive.py` admits the run if it is novel or beats its nearest neighbor. The transient files are
   deleted; the best `--max-checkpoints` active entries keep a full `.flf`.

A sweep can be interrupted and started again on the same archive. One archive holds embeddings of
one CLIP model and accepts one sweep at a time; `vlm-judge` may run next to it.

## Hero world

`breed-hero` takes the best organism of the archive and films it in a larger world (`hero.py`):

```sh
uv run flutterfly-eval breed-hero --archive-dir ../archive --checkpoints-dir ../checkpoints \
  --sim-server ../target/release/sim-server --out-dir ../archive/hero \
  --target-pop 1000000 --copies 4 --warmup-ticks 120 --frames 360 --fps 60 --width 1080 --height 1080
```

- The winner is the best in `vlm_judge.json` if `vlm-judge` has run, otherwise the one with the
  highest butterfly score. Entries with a stored checkpoint go first. `--exp-id` picks any entry.
- A missing checkpoint is simulated again and stored in `--checkpoints-dir`. This needs the GPU
  model and compute shaders of the original run; a replay that ends in another world is an error.
- `--out-dir` receives `specimen.flsp`, `hero.flf`, `hero_preview_6x.png`, `storyboard.json`,
  `hero_meta.json` and `hero_showcase.mp4` (needs `ffmpeg`). `--no-render-video` skips the video.
- `--genome-bank` fills the background with the archive's elite genomes instead of random ones.
- With `--follow-roi` (default) the camera tracks the organism, and the storyboard only sets zoom
  and shading.

A changed storyboard can be rendered again with `sim-server render --input hero.flf --storyboard
storyboard.json --warmup-ticks 0 --follow-roi --output reel.mp4`.

## Genome Atlas

Every sweep trial also goes into `<archive-dir>/atlas/` ([spec](../behavior_atlas_spec.md)),
including trials the archive turned away or that stopped early. Each tracked structure (up to 32 per
trial) is described by numbers such as size, elongation, hollowness, symmetry, tissue types, speed,
straightness, turning, spin, pulsing and growth (`behavior.py`). Rules turn those numbers into
classes (`taxonomy.py`), and the classes are stored with the genome and physics ("recipe") that
grew the structure (`atlas.py`, SQLite). `--no-atlas` turns this off.

```sh
uv run flutterfly-eval atlas classes                       # what the classes mean
uv run flutterfly-eval atlas --archive-dir ../archive summary
uv run flutterfly-eval atlas --archive-dir ../archive query --class glider --class differentiated
uv run flutterfly-eval atlas --archive-dir ../archive show 42   # one structure in full
uv run flutterfly-eval atlas --archive-dir ../archive export 7 --observation 42 --out ../recipes/glider
cargo run --release -p sim-server -- run --preset ../recipes/glider/preset.json \
  --genome ../recipes/glider/genome.json --ticks 1600 --out-dir /tmp/glider   # grow it again
```

`query` counts in how many seeds a recipe grew a structure with all the named classes, and ranks
by the lower end of the 95 % confidence interval, so 3 of 3 seeds beat 1 of 1. A recipe counts as
confirmed at 3 of 3. Today sweeps try every recipe on one seed only, so expect `1/1` until
confirmation runs exist. After changing a threshold in `taxonomy.py`, `atlas reclassify`
re-labels the stored structures without simulating anything. The genome of an export can also be
loaded into a running world with the dashboard's genome **Import**.

## Showcase report

`report` writes one HTML file without scripts (`report.py`): key figures, the PCA atlas, the latest
hero world and a card per entry with its images, scores, VLM verdict, physics and replay commands.

```sh
uv run flutterfly-eval report --archive-dir ../archive --output report.html --top 20 --embed-images
```

Images are linked relative to the report, so keep it next to the archive. `--embed-images` puts
them into the file instead, 1 to 3 MB per entry; the hero video always stays a separate file.

## Running on multiple Radeon GPUs

From this directory, try a short sweep in a fresh archive with a unique tag.

```sh
../run_eval.sh --tag perf-test --gpus 0,1,2 --workers-per-gpu 2 --trials 30
```

The launcher builds the matching simulator and uses ROCm PyTorch on Linux when
`/dev/kfd` is present and `nvidia-smi` finds no GPU. Override detection with
`FLUTTERFLY_TORCH=rocm` or `locked` and the wheel index with `FLUTTERFLY_ROCM_INDEX`.
Use `uv run --no-sync` for other commands after setup. A regular sync restores the CUDA wheels.
Look for `Loaded … on cuda` even on ROCm. The shared embedder uses one device, selectable
with `--device cuda:1`. The simulation GPUs use the indices from `sim-server list-gpus`.

Compare completed trials per minute with one and two workers per GPU using separate tags.
More workers overlap simulation and CPU analysis but require more host memory, VRAM and
`/dev/shm`. The timing log separates simulation, tracking, crop scoring and time waiting for
and updating the archive. The launcher defaults OpenBLAS to one thread unless
`OPENBLAS_NUM_THREADS` is already set.

The evaluator requests `--tail-checkpoints` so only the last four planned snapshots are
downloaded and compressed. An interrupted trial may have none. Standalone `sim-server run`
keeps its rolling checkpoint behavior unless you pass this flag.
