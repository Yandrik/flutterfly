# flutterfly-eval

Automated evaluation and "butterfly-ish" discovery for Flutterfly (`../spec.md`, section 7).

```sh
uv sync
uv run pytest                                   # no GPU, simulator or network needed
uv run flutterfly-eval verify-synthetic --out-dir /tmp/syn_check     # Milestone 3 gate
uv run flutterfly-eval sweep --gpus 0,1,2 --trials 1000
OPENAI_API_KEY=... uv run flutterfly-eval vlm-judge --model <vision model> --top 30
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
