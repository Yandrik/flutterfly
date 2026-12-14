# Flutterfly — WebGPU Neural-Field Artificial Life & Open-Ended Discovery Specification

> **Status:** v0.3 — Finalized Architecture (Single 3-GPU Machine, Post-Review Revision)  
> **File:** `/home/yannik/repos/flutterfly/yannik/spec.md`  
> **Goal:** Build a cross-GPU WebGPU (`Rust + wgpu + WGSL`) artificial-life simulator running **250k–3M independent evolving neural-network cells** over **three persistent multi-scale 2D morphogen grids** at interactive rates (`60–150 steps/s`) on a **single 3-GPU machine**, paired with **live local/LAN web-dashboard streaming**, **same-GPU deterministic replay**, and an **outer-loop discovery engine** supporting both open-ended visual diversity and targeted semantic discovery (*"is a butterfly-ish organism forming?"*).
>
> **Terminology:** Throughout this spec, **"cell"** means an organism particle/agent, and **"texel"** means a cell of the 2D spatial field grid.

---

## 1. Core Architectural Principles

Synthesized from forensic analysis of `cells1..4.mp4`, lessons from `frankenlife`, and architectural review:

1. **Throughput is evolution.** Evolution depends on generations per minute at scale. We drop cross-vendor bit-exact float64 determinism in favor of **same-GPU bit-exact determinism** (via fixed-point `i32` scatter atomics, stateless counter PRNG, and deterministic free-list slot matching) at near-peak GPU speed. Hero renders execute on the discovering GPU class; checkpoints remain portable across GPUs for interactive inspection.
2. **Three independent persistent grids beat explicit local diffusion and FFT.** Depositing directly into three persistent `f32` grids (`G`, `G/2`, `G/8`) with per-tick 9-tap blur + decay gives smooth exponential tails spanning `2` to `100+` cell diameters, finite-speed trailing wakes behind swimmers (`cells2-important.mp4`), zero CFL subcycling, and zero downsample/upsample overhead.
3. **Strict energy accounting without free energy.** Fields use `f32` (never `f16`, which silently drops small debits/decays). Uptake uses two-pass fixed-point integer contention with floored cell credits so rounding can only ever lose energy.
4. **Compact independent RNNs + fixed-slot memory.** Every cell owns its own `int8`-packed leaky `tanh` RNN (`H = 8` default, `~384 B/cell`). Fixed slots with free-list matching mean only newborn daughters' weights (~1–2% per tick) are written — cutting memory bandwidth and VRAM in half vs. per-tick compaction.
5. **Symmetric physics with optional chirality + Particle-Lenia density preference.** A persistent cell polarity vector + reflection-symmetric steering basis makes bilateral symmetry ("butterfly-ish" winged swimmers) a natural attractor rather than a rare fluke, while `chirality` and `sensor_frame` toggles preserve rotating spirals (`cells1`/`cells2`) and geometric/anisotropic regimes (`cells4`). Particle-Lenia density preference $G'(U)\nabla U$ yields hollow membranes and vesicles in $O(N)$ without an $O(k^2)$ pairwise collision pass.
6. **Single 3-GPU host, strictly decoupled compute/render/eval.** No Kubernetes, no distributed queue, no object store. Raster-capable GPUs only; standard WebGPU render passes serve both `sim-viewer` and offscreen `sim-server` streaming/eval; inner physics never sees vision rewards.

---

## 2. System Architecture (Single 3-GPU Machine)

```mermaid
flowchart LR
    subgraph Host["Single 3-GPU Host (Shared NVMe / /dev/shm — Zero Cluster Orchestration)"]
        subgraph Server["sim-server (Rust + wgpu, GPUs 0 / 1 / 2)"]
            Engine["SimEngine (WGSL Compute)\n3 Persistent f32 Grids + Compact int8 RNNs\nFixed-Point Scatter + Fixed-Slot Free-List"]
            Render["SimRenderer (WGSL Render)\nVoronoi Cones + log-Field Isocontours\nStained-Glass / Dome / Bloom"]
            Ckpt["CheckpointIO\nmeta.json + zstd GPU buffers"]
            WS["Axum HTTP + WebSocket\nSingle Local/LAN Port + ACK Flow Control"]

            Engine -->|Zero-copy GPU buffers| Render
            Engine <--> Ckpt
            Render -->|Offscreen RGBA -> JPEG| WS
            Engine -->|HUD + 256x256 Eval Map| WS
        end

        subgraph Eval["Local Evaluator & Discovery (Python)"]
            T0["Tier 0: Early-Stop Gate\nNaN / extinct / frozen / flat check"]
            ROI["CPU Connected Components\n256x256 density+lineage+vel tracking\n>=3 persistent snapshots (100-200t)"]
            T1["Tier 1: Local SigLIP/CLIP\nMotion-Aligned Symmetry + Synthetic\nVoronoi-Butterfly Target + OE (trend/lag/pop)"]
            Archive["Cosine-kNN Novelty Archive\n+ Butterfly Leaderboard + Genome Bank"]
            T2["Tier 2: Manual/Batch VLM Judge\nBlind caption + forced choice on Top 20-50"]

            T0 --> ROI --> T1 --> Archive --> T2
        end

        Ckpt <-->|Local NVMe / tmpfs| Eval
        Server <-->|Localhost CLI / HTTP jobs| Eval
    end

    subgraph Dev["Local Interactive Viewer & Hero Export"]
        Viewer["sim-viewer (winit + wgpu + egui)\n60fps + Live Sliders + WGSL Hot-Reload\n2x Supersampled ffmpeg MP4"]
        Engine -.->|Direct local mode| Viewer
    end

    subgraph Web["Web Dashboard (Browser over LAN / Tailscale)"]
        UI["2D Scatter Atlas + Live Canvas\nRemote Pan/Zoom 1x-200x + Seed/Breed Controls"]
    end

    WS <-->|WS: ACK-gated JPEG Frames + JSON Telemetry/Camera| UI
    Archive <-->|REST/WS: Atlas state & steering| UI
```

### 3-GPU Allocation Strategy
- **GPUs `0` & `1`:** Run parallel headless discovery trials (`250k` cells on `512²` for fast sweeps, or `1M` on `1024²` for hero validation).
- **GPU `2`:** Hosts the interactive live streaming simulation for the web dashboard **plus** local SigLIP/CLIP inference (`~1–2 GB` VRAM) — or joins GPUs `0`/`1` in full 3-GPU overnight batch sweeps.
- **Zero network overhead for evaluation:** Eval snapshots (`256²` raw maps + rendered organism crops) and checkpoints stay on `/dev/shm` or local NVMe.

### Repository Layout
```text
flutterfly/
  yannik/
    spec.md
    crates/
      sim-core/             # Pure wgpu simulation, renderer, checkpoints (zero windowing)
        src/
          config.rs         # Preset / outer-loop parameter schema (serde JSON/TOML)
          engine.rs         # SimEngine compute pipeline & fixed-slot lifecycle
          renderer.rs       # SimRenderer (Voronoi cones, LOD splats, contours, bloom)
          checkpoint.rs     # Flat binary checkpoints + genome bank I/O (zstd)
        shaders/
          field_step.wgsl           # 9-tap blur + decay + drifting oases (G, G/2, G/8)
          cell_uptake_demand.wgsl   # Fixed-point i32 uptake demand + density + momentum scatter
          cell_sense_rnn.wgsl       # Bicubic B-spline sense + H=8 int8 RNN + polarity + emission scatter
          field_resolve.wgsl        # i32 -> f32 resolve + energy debit clamp
          lifecycle_scan.wgsl       # Deterministic 3-pass Blelloch prefix sum on dead/birth flags
          lifecycle_apply.wgsl      # Rotated free-list matching + energy split + daughter mutation
          voronoi_splat.wgsl        # Instanced Voronoi cone depth + ID + radial splat
          voronoi_shade.wgsl        # 1px (x+1,y+1) seams + stained_glass/dome + bloom
          field_contours.wgsl       # log-field screen-space isocontours faded on plateaus
          macro_lod.wgsl            # Low-zoom (<4x) anti-aliased density accumulation
      sim-server/           # Multi-GPU local daemon (--gpus 0,1,2) + Axum WS/HTTP + ffmpeg export
      sim-viewer/           # Local winit + wgpu + egui live viewer with sliders & WGSL hot-reload
    evaluator/              # Python Tier-0/1/2 eval, CPU connected-component ROI, synthetic butterfly targets, archive
    dashboard/              # Vite web UI (2D CLIP scatter atlas + live ACK-gated <canvas> viewer)
```

---

## 3. Mathematical & Physical World Model (`SimEngine`)

### 3.1 Scale Invariance & Constant-Density Profiles
All physical radii, speeds, and diffusion scales are specified in **cell diameters ($d_c$)**, with explicit `cell_diameter_texels` (default `1.0` fine texel). Search and hero profiles hold **cell density per texel² constant** so discovered presets transfer directly without retuning:

| Profile | Grid ($G \times G$) | Target Pop ($N_{\text{target}}$) | Density (cells/texel²) | Purpose |
|---|---:|---:|---:|---|
| **Search** | `512 × 512` | `250,000` | `0.95` | High-speed outer-loop sweeps across GPUs 0/1/2 |
| **Hero 1M** | `1024 × 1024` | `1,000,000` | `0.95` | Identical physics density to Search; 4× world area |
| **Dense Hero** | `1024 × 1024` | `2,000,000–3,000,000` | `1.9–2.9` | Showcase mega-worlds (`cell_diameter_texels` scaled accordingly) |

### 3.2 Three Independent Persistent `f32` Grids (Zero Downsample/Upsample)
All fields live on a periodic 2D torus $\Omega = [0, G) \times [0, G)$ stored as **`f32`** (`rgba32float`, eliminating `f16` underflow/conservation bugs). Total VRAM per ping-pong copy at `G = 1024` is only **~36.3 MB**:

| Grid | Resolution | Channels (`rgba32float`) | Role & Steady-State Range ($\approx \sigma_{\text{step}}/\sqrt{\lambda}$) |
|---|---|---|---|
| **Fine (`G`)** | `G × G` | `2 × rgba32float` (`8` ch): `E`, `D_fine`, `P_x`, `P_y`, `M_0`, `M_1`, `M_2`, `D_corpse` | Nutrient energy `E ≥ 0`, fine crowding density, local momentum/polarity field `(Px, Py)`, short-range morphogens `M_0..M_2` ($\text{range} \approx 2\text{–}6\,d_c$) |
| **Medium (`G/2`)** | `(G/2)²` | `1 × rgba32float` (`4` ch): `D_med`, `M_3`, `M_4`, `M_5` | Medium density for Particle-Lenia DoG kernel + medium-range filaments/spines `M_3..M_5` ($\text{range} \approx 10\text{–}30\,d_c$) |
| **Coarse (`G/8`)** | `(G/8)²` | `1 × rgba32float` (`4` ch): `M_6`, `M_7`, `P_coarse_x`, `P_coarse_y` | Long-range body-plan morphogens `M_6..M_7` ($\sigma_{\text{step}} \approx 5.7\,d_c$, $\lambda \approx 0.002\text{–}0.01 \Rightarrow \text{range} \approx 60\text{–}130\,d_c$) + macro flow |

- **All `8` morphogens (`M_0..M_7`) are BOTH sensed and emitted** (no blind/wasted channels).
- **Per-tick evolution (`field_step.wgsl`):** Each grid independently runs a **single-pass 9-tap (3×3 binomial) blur + exponential decay** $\lambda_k$ (plus drifting/pulsing Gaussian nutrient oases on `E`). This naturally yields $C^2$-smooth exponential-tail Green's functions and finite-speed trailing morphogen wakes behind swimmers.
- **Deposit & Sample Precision (No Grid Artifacts):**
  - **Scatter deposit:** **Bilinear (4-texel)** fixed-point `i32` `atomicAdd` straight into each target grid (`G`, `G/2`, `G/8`), eliminating nearest-texel self-force lattice artifacts.
  - **Read sampling:** **Bicubic B-spline sampling with exact analytic gradient** via `textureLoad` (4×4 tap on `G/2` & `G/8`, or analytic cubic on `G`), ensuring $C^2$-continuous forces across coarse `G/8` boundaries and zero dependence on hardware texture-filter precision.

### 3.3 Energy Accounting, Chemistry & Particle-Lenia Density Preference
- **Two-Pass Fixed-Point Uptake (Rounding Only Destroys Energy):**
  1. Each live cell computes desired uptake $u_i^{\text{req}} = U_{\max} \frac{E}{E + K_m} \Delta t$ and deposits `clamp(round(u_req * SCALE_E), 0, I32_MAX)` bilinearly into `demand_i32[G × G]`.
  2. In `cell_sense_rnn.wgsl`, each cell reads the exact resolved contention ratio $r = \min(1.0, E_{\text{texel}} / \text{total\_demand})$ and credits **floored** energy `floor(r * u_req * SCALE_E) / SCALE_E`, while `field_resolve.wgsl` debits $\min(E_{\text{texel}}, \text{total\_demand})$ in `f32`. No texel ever goes negative and rounding can never create free energy.
- **Heritable Affinity & Toxicity:** Each cell carries a heritable affinity vector $a_i \in [-1, 1]^3$ against short-range channels `M_0..M_2` (plus corpse channel). Metabolic conversion efficiency $\eta = \eta_{\max} \tanh(\text{clamp}(k \, a_i \cdot \hat{M}_{0..2} - b, -10, 10))$ (with $\epsilon = 10^{-5}$ normalization guard) yields food gain ($\eta > 0$) or chemical toxicity ($\eta < 0$).
- **Explicit Metabolic Costs:** Basal upkeep $c_{\text{base}} (1 + \kappa_{\text{age}} \cdot \text{age}) \Delta t$, motor cost $c_{\text{move}} \|F_{\text{motor}}\|^2 \Delta t$, emission cost $\sum_k c_{\text{emit},k} |q_k| \Delta t$, and fixed mitosis cost $E_{\text{div}}$. Dying cells (`energy <= 0`) deposit a lysis fraction $\rho_{\text{lysis}}$ into `E` and `D_corpse`.
- **Particle-Lenia Density Preference (~5 lines, $O(N)$, Replaces Pairwise Contact Pass):**
  - Instead of monotonic $-\kappa \nabla D$ (and skipping an $O(k^2)$ pairwise contact pass that bottlenecks dense 3M-cell cores), compute the Difference-of-Gaussians density signal $U = D_{\text{fine}} - w_{\text{dog}} D_{\text{med}}$ and apply:
    $$F_{\text{dens}} = \kappa_{\text{dens}} \, G'(U) \, \nabla U, \qquad G(U) = \exp\!\left(-\frac{(U - \mu_i)^2}{2\sigma_{\text{dens}}^2}\right)$$
    where $\mu_i$ is a heritable preferred density (plus a hard short-range repulsion when $D_{\text{fine}} > D_{\text{max}}$). Cells actively seek target density rings, spontaneously forming **hollow membranes, vesicles, and cohesive sheets** while staying strictly $O(N)$ even in compressed Voronoi cores (`cells1` 61× / `cells2` 63×).

### 3.4 Per-Cell State, Polarity & Compact Independent RNN (`H = 8`, Zero `shader-f16`)
- **Fixed-Slot Storage (`0..N_max`, Zero `shader-f16` Extension):**
  - All per-cell dynamic fields pack strictly into `f32` and `u32` (`unpack2x16snorm` / `pack2x16snorm` — core WGSL on every GPU!):
    - `pos: vec2<f32>` (8 B), `vel: vec2<f32>` (8 B)
    - `polarity: vec2<f32>` (8 B — persistent unit heading vector $p_i$)
    - `energy: f32`, `age: f32` (8 B)
    - `hidden_packed: array<u32, 4>` (16 B — `8` signed `snorm16` hidden activations $h_t \in [-1, 1]^8$)
    - `traits_packed: array<u32, 2>` (8 B — `affinity: vec3`, `target_density μ_i` packed via `snorm16`)
    - `lineage_id: u32`, `flags_color: u32` (8 B — alive bit + packed live RGBA8 color for rendering)
    - **Total dynamic state:** `64 bytes/cell` (SoA buffers for coalesced access).
- **Persistent Polarity Vector $p_i$:**
  - Each tick, live cells deposit velocity/polarity into `(P_x, P_y)` on the fine grid; $p_i$ relaxes smoothly toward the local blurred momentum vector (normalized with $\epsilon$ guard, preserving prior $p_i$ when stationary!). Solves undefined `v/|v|` for jammed tissue cells and creates coherent collective streaming.
- **Reflection-Symmetric Steering Basis (Default) + Preset Toggles:**
  - **Inputs $x_t \in \mathbb{R}^{24}$:**
    - Scalar field values (`10`): `E_norm`, `U_dens`, `M_0..M_7` (all 8 morphogens).
    - Reflection-invariant gradients (`10`): gradient magnitudes $|\nabla c_k|$ (`5`: `E`, `U`, `M_0`, `M_3`, `M_6`) and polarity projections $p_i \cdot \nabla c_k$ (`5`: same 5 channels across all 3 spatial tiers!).
    - Intrinsics (`4`): `energy_norm`, `age_norm`, `speed_norm`, `tanh(clamp(dE_dt, -10, 10))`.
  - **Toggle `sensor_frame`:** `"polarity"` (default — reflection-invariant, makes bilateral wing symmetry the natural default!) or `"cartesian"` (replaces `|∇c|, p·∇c` with raw `∂x, ∂y` to unlock `cells4.mp4`'s geometric/circuit/dripping universes).
  - **Leaky `tanh` RNN (`H = rnn_hidden`, `8` by default, up to `64`; recurrent fan-in `rnn_fan_in`, at most `32` by default):**
    $$z_t = \tanh\big(\text{clamp}(W_{\text{in}} x_t + W_{\text{rec}} h_{t-1} + b_h, -10.0, 10.0)\big)$$
    $$h_t = (1 - \alpha) \odot h_{t-1} + \alpha \odot z_t, \qquad \alpha = \sigma(b_{\text{leak}})$$
    *(A leaky `tanh` unit with self-weight $> 1$ is already bistable for persistent cell types and oscillatory for waves — no 3-gate GRU overhead needed.)*
  - **Linear Action Readout ($O = 14$):**
    - `y[0]`: forward thrust along $p_i$ (`a_0 * p_i`).
    - `y[1..6]`: chemotactic gradient gains along `∇E, ∇U, ∇M_0, ∇M_3, ∇M_6` ($\sum a_k \nabla c_k$).
    - `y[6]`: perpendicular turning / chirality force (`chirality_scale * y[6] * p_perp`). Setting `chirality_scale = 0.0` guarantees exact mirror symmetry; `chirality_scale > 0` unlocks turning swimmers & rotating spiral vortices (`cells1`/`cells2`).
    - `y[7..15]`? Keep total readout cleanly `O = 16` (`y[0..7]` motor + `y[7..15]` emissions on all `8` morphogens `M_0..M_7` + `y[15]` division drive; fixed/heritable split share $\beta = 0.5$ or derived from `h_0` — keeps `O = 16` nicely 4-aligned!).
- **Quantized `int8` Weights & Adapter Limits:**
  - `I = 24, H = 8, O = 16`: `24×8 + 8×8 + 8×16 + (8 + 8 + 16)` = **`416 params` = `416 bytes/cell` (`104 × u32`)** decoded via core WGSL `unpack4x8snorm(w) * 4.0`.
  - At `250k` cells: **`104 MB`** total weights. At `1M` cells: **`416 MB`**. At `3M` cells: **`1.25 GB`** (sharded across `2` storage bindings; `wgpu` explicitly requests `maxStorageBufferBindingSize >= 1 GiB` and `maxStorageBuffersPerShaderStage >= 12`).
- **Live Cell Coloring:** Hue derived from `atan2(h_0, h_1)` blended with lineage hue seed, lightness modulated by `energy` / activity — honestly visualizes intra-organism differentiation without painted shapes.

### 3.5 Mutation, Init Modes, Thermostat & Fixed-Slot Lifecycle
- **PRNG:** Stateless **`pcg4d`** (or **`Threefry-2x32`**) — pure 32-bit integer arithmetic supported natively in WGSL (no 64-bit multiply-high required).
- **Per-Genome Mutation Rate:** Parameterized as expected mutations **per genome per division** (`λ_mut ∈ [0.2, 1.0]`, NOT per-weight), applying quantized integer steps $\Delta w \in \mathbb{Z}$ to `k ~ Poisson/Bernoulli` randomly indexed weights, plus small mutations to `affinity` and `μ_i`, and optional asymmetric epigenetic split `h_child = clamp(h_parent + σ_asym * ε, -1, 1)`.
- **Three Initialization Modes (`init_mode` preset toggle):**
  1. `"uniform"` — Uniform random soup (`cells3.mp4` style abiotic emergence).
  2. `"clonal"` — Sparse `5k–10k` random founders growing into clonal multi-cell colonies (enables kin selection immediately).
  3. `"genome_bank"` — Seeds founders from saved elite genomes (~1k genomes exported from top prior runs, or transplanted whole specimens with positions + states + weights) so evolution accumulates across search generations!
- **GPU-Resident Thermostat:** A tiny 1-workgroup shader maintains an integer/float EMA of live count `N` strictly on GPU (zero wall-clock async readback!) to smoothly modulate nutrient oasis power $P_{\text{eff}} = P_0 \cdot \text{clamp}((N_{\text{target}} / \max(N, 1))^\gamma, 0.25, 4.0)$.
- **Comparable Forks:** Every cell has a stable random id, hashed from parent to daughter, that keys all randomness of a birth; storage slots never do, because they come from one global free list and would let a single death re-roll births world-wide. `SimEngine::freeze_supply` pins the thermostat's current supply in both worlds at the fork, removing the other instant global coupling. A world at `max_cells` still allocates births globally (`SimStats::births_refused`), so such runs are not valid for local-perturbation experiments.
- **Fixed-Slot Free-List Lifecycle (Deterministic, Zero Weight Double-Buffer):**
  1. `lifecycle_scan.wgsl` runs deterministic 3-pass Blelloch prefix sums over `dead_flag` (producing `free_list[0..n_free]`) and `birth_flag` (with the scan rotated by a per-tick hash `rot = pcg(seed, tick) % N_max` so low slots gain zero cap advantage!).
  2. `lifecycle_apply.wgsl` assigns accepted birth `k` (`k < n_free`) directly to `dst = free_list[k]`, performs the parent/daughter energy split *only* for accepted births (no refund pass needed!), initializes daughter state, and copies+mutates **only the daughter's `416 B` weights** into `weights[dst]`.

---

## 4. GPU Tick Pipeline & Day-1 Performance Verification

| Pass | Shader | Reads | Writes | Determinism |
|---|---|---|---|---|
| 1 | `field_step.wgsl` | `G, G/2, G/8` prev + oases | `G, G/2, G/8` curr | Per-texel 9-tap blur + decay; `pcg4d` oasis drift |
| 2 | `cell_uptake_demand.wgsl` | `cells`, `G` curr | `demand_i32`, `dens_i32`, `mom_i32` | Bilinear 4-texel fixed-point `i32` `atomicAdd` |
| 3 | `cell_sense_rnn.wgsl` | `cells`, `weights`, `G, G/2, G/8` curr, `demand_i32` | `cells`, `emit_i32` (`G, G/2, G/8`), `dead_flag`, `birth_flag`, `stats_u32` | Bicubic `textureLoad` + `pcg4d` + clamped `i32` `atomicAdd` |
| 4 | `field_resolve.wgsl` | `G, G/2, G/8` curr + `i32` deltas | `G, G/2, G/8` next + thermostat EMA | Exact `i32 -> f32` resolve; floored cell energy credits |
| 5 | `lifecycle_scan.wgsl` | `dead_flag`, `birth_flag` | `free_list`, rotated `birth_idx`, `live_count` | Deterministic 3-pass Blelloch prefix sum |
| 6 | `lifecycle_apply.wgsl` | `cells`, `weights`, `free_list`, `birth_idx` | `cells[dst]`, `weights[dst]` (daughters only!) | Stable fixed slots; `pcg4d(seed, tick, parent_id, w_idx)` mutation |

> **Day-1 Micro-Benchmark Gate:** Random 4-texel scatter atomics across `8` channels + bicubic texture taps may dominate sequential RNN reads by `2–4×`. Before optimizing higher layers, Milestone 1 benchmarks a stub of Passes 1–4 at `250k / 512²` and `1M / 1024²` on the actual 3-GPU machine to verify real `steps/s` and tune `H` / channel scatter packing if needed.

---

## 5. Visualization (`SimRenderer`) & Interactive Tooling (`sim-viewer`)

Zero-copy binding against `SimEngine`'s GPU buffers:

1. **Zoom LOD (`1x → 200x`):**
   - `zoom < 4x`: `macro_lod.wgsl` additive exposure-mapped splats into `Rgba16Float` (zero sub-pixel aliasing flicker).
   - `zoom >= 4x` (crossfaded `3x–6x`): `voronoi_splat.wgsl` instanced quads wrapping each cell to its **nearest toroidal image relative to the camera** (no 3×3 duplication!). Writes `@builtin(frag_depth) = r_norm` (`Depth32Float`), `rt0 (Rgba16Float) = (color.rgb, r_norm)`, `rt1 (R32Uint) = slot_id + 1`.
2. **Voronoi Shading & Bloom (`voronoi_shade.wgsl`):**
   - **True 1px Voronoi seams:** Compare `rt1(x, y)` against only `(x+1, y)` and `(x, y+1)` (2-neighbor check avoids 2px doubled seams).
   - **Radial density-to-bokeh falloff:** Smooth radial falloff on `r_norm` produces crisp stained-glass polygons in dense cores and soft glowing bokeh on sparse rims (`cells2-important.mp4` 63×).
   - **Modes:** `stained_glass` (Day-1 primary), `voronoi_dome` (hemisphere normal lighting — small add-on), cheap separable **bloom pass**, plus optional `brightfield` polish for final renders.
3. **Log-Field Isocontours (`field_contours.wgsl`):**
   - Contour `log(abs(v) + eps)` across selected `G / G/2 / G/8` channels so rings remain evenly spaced near bright cores and far halos alike.
   - Multiply line alpha by `smoothstep(g_min, g_max, length(grad_v))` to cleanly fade contours on flat plateaus (zero blotching!).
4. **Day-1 Interactive Discovery Tools in `sim-viewer`:**
   - Embedded **`egui` live parameter sliders** (diffusion, decay, density preference, chirality, costs, mutation, shader tweaks) + **WGSL shader hot-reload** on file save — lets you hand-discover an alive, gorgeous regime on Day 1 before launching automated sweeps!
   - Minimal reference HUD (`zoom`, `pop`, `achieved/target steps/s`, `fps`, preset ID, click-to-inspect cell).
   - **Hero Video Export (`sim-server render`):** Renders at **2× supersampling** (e.g. `2160×2160` downscaled to `1080×1080` for crisp free AA!), with readback rows properly padded to **256-byte alignment** (`1080 × 4 = 4320 → 4352 B`), piped straight to `ffmpeg` (`libx264`, BT.709).

---

## 6. Host-to-Web Streaming Protocol (`sim-server` ↔ `dashboard`)

Single local/LAN Axum HTTP+WebSocket server on the 3-GPU machine (`/ws/gpu/{0|1|2}`):

- **Channel 1 — JSON Control & Telemetry (`5–10 Hz`, ~2 KB/s):**
  - *Server → Web:* `tick`, `pop`, `steps_per_sec`, `target_steps_per_sec`, `render_fps`, `field_gini`, `non_finite_count`, tracked ROI boxes.
  - *Web → Server:* `camera_set { cx, cy, zoom, follow_roi }`, `sim_control { paused, target_steps_per_sec, step_once }`, `render_style { mode, contours, bloom }`, `frame_ack { seq }`, `load_job { preset, seed | checkpoint_id }`.
- **Channel 2 — ACK-Gated Server-Rendered Frames (Binary WS, `15–60 fps`):**
  - **20-byte header:** `u32 magic ("FLFR") | u32 tick | u32 seq | u16 width | u16 height | u8 layout | u8 codec | u8 flags | u8 0` + payload. `layout`: 0 the world, 1 the altered world, 2 both side by side. `codec`: 0 JPEG, 1 H.264. `flags` bit 0: H.264 keyframe. (The last four bytes were once `u32 layout`, which JPEG frames still match.)
  - **JPEG:** encoded via **`jpeg-encoder`** in parallel strips joined by restart markers, quality `70–96`.
  - **H.264:** one Annex B access unit per frame from the GPU's Vulkan Video encoder (`gpu-video`, on its own wgpu device on the simulation's GPU), High profile, no B-frames, BT.709 limited range. Keyframes start with SPS and PPS, so a decoder can start at any of them; the server corrects the SPS level to the stream's size, rate and bitrate. Bitrate (VBR, peaks 1.5×): 45 Mbit/s at 1080p30 and quality 88, scaled by (pixels × fps)^0.8, doubling every 4 quality steps. A new size, rate or bitrate rebuilds the encoder (~2 ms), which starts with a keyframe; a higher bitrate waits for the next periodic keyframe (every 6 s).
  - *Web → Server:* `viewport_set { width, height, target_fps, quality, codec }` (`codec` per viewer: `"jpeg"` or `"h264"`; H.264 falls back to JPEG on GPUs without an encoder, and telemetry reports `h264_available` and `h264_kbps`). `stream_keyframe` asks for a keyframe (at most one per second per GPU) after a decoder error or pause.
  - **Strict backpressure:** Server enforces **at most 2 frames in flight** using client `frame_ack { seq }`, preventing TCP/WS kernel buffer latency buildup. Zero streaming render cost when no browser is attached, and each codec is only encoded while one of its viewers has room for a frame. H.264 viewers cannot skip frames: one that falls 4 frames behind, or misses frames in the server's queue, gets nothing until the next keyframe, which it asks for. Browsers ACK an H.264 frame once the decoder has taken it in (WebCodecs) or it has been appended to the `<video>` buffer (Media Source Extensions, used over plain HTTP).

---

## 7. Automated Evaluation & "Butterfly-ish" Discovery (`evaluator/`)

Runs locally on the same 3-GPU machine, reading `/dev/shm` / NVMe dumps directly from `sim-server`.

### 7.1 Tier 0 — Instant Early-Stop Gate (Every `250` Ticks, Free)
Kills dead/broken runs in `< 5s`:
- Any `non_finite_count > 0` (immediate abort & log!),
- Extinction (`pop < 0.05 * N_target`),
- Static/frozen (`mean_speed < eps` or consecutive coarse-map MSE `< eps`),
- Uniform featureless soup (`field_gini < 0.15`).

### 7.2 Ground-Truth Organism Tracking (CPU Connected Components on `256²` Readback)
Instead of a GPU ROI shader, `sim-server` dumps a tiny `256²` coarse map of `(density, dominant_lineage, vx, vy)` every **`100–200` ticks** (long enough to observe genuine locomotion!). Python runs `scipy.ndimage.label` / `cv2.connectedComponentsWithStats` and tracks components across snapshots:
- **Persistence & Coherence Gate (kills transient explosions before CLIP runs):**
  - Persists across **`≥ 3` consecutive snapshots** (`300–600` ticks) with bounded area variance,
  - High **lineage purity** (predominantly 1–2 clonal lineages, not random collision noise),
  - Surrounded by a **low-density void margin**,
  - Contains **`≥ 2` distinct color/state regions** (internal differentiation!).
- Only components passing this ground-truth filter trigger zoomed crop rendering (`384×384`) + a 4-frame tracked motion strip spaced `100–200` ticks apart.

### 7.3 Tier 1 — Motion-Aligned Symmetry + Synthetic-Voronoi CLIP Target + Open-Endedness
1. **Motion-Axis Alignment & Bilateral Symmetry (`S_sym`):**
   - Rotate each persistent organism crop so its **tracked velocity axis points straight up (vertical)**.
   - Compute mirror correlation across the **vertical motion axis only** (subtracting radial-isotropy score so featureless circles score `~0` while winged/tailed bilaterally symmetric organisms score high!).
2. **In-Style Synthetic Voronoi Butterfly Targets & Failure-Mode Distractors:**
   - Before a single organism evolves, render **synthetic butterfly silhouettes through our own `voronoi_splat` + `voronoi_shade` shaders** (with randomized bright organ colorings) and embed them with local **SigLIP / CLIP**, paired with per-family distractor prototypes (isolated circles, amorphous noise, full-frame Voronoi mosaics, wavy filaments, and radial rosettes).
   - Gives **domain-matched target embeddings** (no photo-vs-Voronoi domain gap!) AND lets us unit-test the entire scoring pipeline on Day 1.
   - Score every crop by worst-case contrastive margin (`pos - max_family(neg)`), calibrated to an absolute `[0, 1]` scale (`target_cal`: `0 = distractor ceiling`, `1 = synthetic butterfly`) and gated by relative-border crop isolation so soup/wallpaper can never inflate via archive-relative z-scores.
3. **Open-Endedness (`OE`):** Over macro trajectory embeddings $e_t$: combine `trend` (slope of change), `lag` (distance from earlier timestamps — penalizes limit cycles), and `pop` (archive novelty), downweighting raw frame-to-frame `self` delta so simple flicker isn't rewarded.

### 7.4 Archive, Genome Bank & Manual/Batch Tier-2 VLM Judge
- **Cosine-kNN CLIP Novelty Archive (~25 lines of NumPy):** Admits a run if its CLIP distance to its nearest archive neighbor exceeds a threshold, OR if it beats its nearest neighbor on two-stage calibrated `butterfly_score + 0.6 * organism_score` or `1.8 * OE`. Never reshuffles niches (unlike moving PCA!), preserves `cells3`/`cells4`-style visual diversity, and projects to 2D PCA **purely for the dashboard scatter plot**.
- **Lightweight Storage + Genome Bank & Specimen Breeding:**
  - Store only `(preset, seed, tick, shader_hash, adapter_name)` for ordinary archive entries; materialize full `.flf` checkpoints only for top winners.
  - Export `~1,000` genomes from elite runs into a **genome bank** to seed subsequent generations, and allow exporting a top tracked organism (positions + states + weights) to transplant into fresh worlds (organism-level artificial selection with 100% endogenous inner physics!).
- **Tier 2 — Batch/Manual VLM Verification (Top 20–50 Candidates):**
  - Keep VLM API calls out of the hot search loop for hackathon speed. Run batch verification on the top 20–50 Tier-1 hits using **blind captioning first**, followed by **forced-choice selection against distractors** and **order-swapped pairwise duels** to prevent VLM prompt inflation.

---

## 8. Hackathon Roadmap & Cut-Line

1. **Milestone 1 — Benchmark Stub + Living GPU Core + `egui` Voronoi Viewer (Hours 0–16):**
   - Day-1 micro-benchmark of 3-grid scatter + bicubic sample + `H=8` `int8` RNN (`250k @ 512²`, `1M @ 1024²`).
   - Complete 6-pass `sim-core` + `sim-viewer` with `stained_glass` Voronoi cones, `log`-field contours, bloom, **`egui` live sliders + WGSL hot-reload**.
   - **Gate:** `250k @ 512²` running `> 100 steps/s`, bit-exact same-GPU replay hash verified, interactively hand-tuned preset showing lively self-organizing structures from Day 1.
2. **Milestone 2 — 3-GPU `sim-server`, Checkpoints & Web Streaming (Hours 16–28):**
   - `sim-server --gpus 0,1,2`, flat zstd checkpoints, ACK-gated `turbojpeg` WebSocket stream, `256²` eval map dumper, minimal browser `<canvas>` remote pan/zoom viewer.
   - **Gate:** Live `15–30 fps` pan/zoom of a running GPU simulation from browser over LAN + identical replay from checkpoint.
3. **Milestone 3 — Ground-Truth ROI + Synthetic-Voronoi Butterfly Hunt (Hours 28–42):**
   - Python `evaluator/` (Tier-0 gate, CPU connected-component persistence tracker, motion-aligned symmetry, synthetic Voronoi butterfly CLIP target, cosine-kNN archive, genome bank) + 2D scatter atlas in `dashboard/`.
   - **Gate:** Synthetic butterfly test passes end-to-end; overnight 3-GPU sweep (`300–1,000+` worlds) populates dashboard atlas and surfaces top symmetric/differentiated organisms.
4. **Milestone 4 — Hero Renders, Specimen Breeding & Demo Polish (Hours 42–48+):**
   - Run manual Tier-2 VLM pass on top 20–50 hits; optionally breed/transplant best organism into `1M–3M` hero world (`1024²`) on discovering GPU; export 2× supersampled 60fps 1080p `ffmpeg` showcase videos (+ optional `voronoi_dome` / `brightfield` passes).

### Explicit Non-Goals
- Distributed cluster orchestration (K8s, Ray, S3) — single 3-GPU host only.
- Cross-vendor bit-exact float64 determinism or compute-only A100/H100 rasterizers.
- Short-range $O(k^2)$ pairwise contact/collision sweeps (replaced by Particle-Lenia density preference + Voronoi cone shading).
- Unstable moving-PCA MAP-Elites binning or blocking auto-VLM calls in the hot loop.
- WebRTC streaming (H.264 over the WebSocket is in place; WebRTC would only add NAT traversal).
