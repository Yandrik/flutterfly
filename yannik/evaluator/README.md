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

## AMD GPUs

`uv.lock` pins the PyPI wheel of torch, which is CUDA-only: on an AMD card the embedder falls back
to the CPU and logs a warning. `../run_eval.sh` detects this (no `nvidia-smi`, `/dev/kfd` present),
installs the ROCm build into `.venv` once and then runs with `--no-sync`. A plain `uv run` or
`uv sync` puts the CUDA wheel back, so on such a machine use `uv run --no-sync ...` for the other
commands. `FLUTTERFLY_TORCH=rocm|locked` overrides the detection and `FLUTTERFLY_ROCM_INDEX` the
wheel index.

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

## Showcase report

`report` writes one HTML file without scripts (`report.py`): key figures, the PCA atlas, the latest
hero world and a card per entry with its images, scores, VLM verdict, physics and replay commands.

```sh
uv run flutterfly-eval report --archive-dir ../archive --output report.html --top 20 --embed-images
```

Images are linked relative to the report, so keep it next to the archive. `--embed-images` puts
them into the file instead, 1 to 3 MB per entry; the hero video always stays a separate file.

## AMD GPUs

`uv.lock` pins the PyPI (CUDA) build of PyTorch, which falls back to the CPU on a ROCm host. That
works, only slower. To embed on a Radeon, replace the wheels with a ROCm build from
<https://pytorch.org/get-started/locally/> and keep uv from restoring the locked ones:

```sh
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/<rocm version>
uv run --no-sync flutterfly-eval sweep --gpus 0,1,2
```

ROCm builds report themselves as `cuda`, so no flag is needed. `--gpus` are `sim-server list-gpus`
indices; the embedder's GPU is chosen separately with `--device`.
