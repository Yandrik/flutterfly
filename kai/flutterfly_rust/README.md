# flutterfly_rust

GPU-resident implementation of **FLUTTER** — neural-particle ecosystems with
counterfactual branching (NPF-1). Written in Rust on top of
[wgpu](https://wgpu.rs/) and [winit](https://github.com/rust-windowing/winit),
as specified by
[`FLUTTER_Correction_and_Implementation_Plan_v0.2.md`](../FLUTTER_Correction_and_Implementation_Plan_v0.2.md).

One window shows up to **three synchronized worlds** — A (control),
B (butterfly / perturbation), C (twin) — each an independent simulation
running identical kernels and configuration on the GPU. The point of the
experiment is to show how a single microscopic state change can alter the
emergence or persistence of spatial structures and ecological histories.

## What it simulates

Every live cell has an independent, heritable recurrent neural controller
(~2,250 floats each), occupies a continuous position on a toroidal domain, and
couples to its neighbors **only through shared fields**:

- `E` — consumable energy resource
- `D` — particle density (derived from positions)
- `S[0..F-3]` — signed communication signals

Selection happens endogenously through energy-dependent persistence and
division with mutation — no training loss, no explicit fitness, no engineered
organism templates.

## Building

Requires a stable Rust toolchain and a Vulkan-capable GPU (Linux).

```sh
cargo build --release
```

Run the binary:

```sh
cargo run --release
# or
./target/release/flutterfly_rust
```

The release profile uses `lto = true` and `opt-level = 3`.

## Configuration (environment variables)

| Variable            | Default                              | Meaning                                  |
|---------------------|--------------------------------------|------------------------------------------|
| `FLUTTER_GRID`      | `192` (clamped to 64–1024)           | Field grid size `G` (texels per side)    |
| `FLUTTER_CELLS`     | `grid * grid / 3`                    | Maximum cell capacity                    |
| `FLUTTER_FOUNDERS`  | `cap / 4`                            | Initial founder population               |
| `FLUTTER_SEED`      | `0x17D0A8E1` (≥ 1)                    | World seed shared by all three worlds    |

Example:

```sh
FLUTTER_GRID=512 FLUTTER_SEED=42 cargo run --release
```

## Controls

| Key     | Action                                                        |
|---------|---------------------------------------------------------------|
| `Space` | Pause / resume                                                |
| `1`/`2`/`3` | Show only world A / B / C (triptych view)                 |
| `R`     | Reseed all worlds                                             |
| `P`     | Schedule a perturbation of world B at the next boundary       |
| `O`     | Toggle C into "intervention" mode (second experiment)         |
| `F`     | Toggle energy heatmap                                         |
| `G`     | Toggle density overlay                                        |
| `+`/`-` | Zoom                                                          |
| `Esc`   | Quit                                                          |

## Layout

```text
flutterfly_rust/
├── Cargo.toml
├── shaders/
│   ├── common.wgsl   # shared structs & constants (must match src/main.rs)
│   ├── sim.wgsl      # neural + field simulation kernels
│   └── render.wgsl   # visualization kernels
└── src/
    └── main.rs       # app, windowing, buffer/parameter plumbing
```

## Notes

- The model constants in `src/main.rs` (`F_CH`, `IN`, `HID`, `OUT`, cell and
  action record sizes) **must stay in sync with `shaders/common.wgsl`**.
- Simulation parameters (`SimParams`) are a `Pod` struct passed as a uniform
  buffer; world configuration is logged with the seed for reproducibility.

## Project context

- `../FLUTTER_Correction_and_Implementation_Plan_v0.2.md` — the technical
  specification (NPF-1 reference model, P0/P1/P2 scope).
- `../FLUTTER_Research_Dossier_v0.2.md` — evidence register distinguishing
  creator-reported claims from original design choices.