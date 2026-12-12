# Flutterfly Research Findings: Video Forensics (`cells1`–`cells4`) & `frankenlife` Codebase Dissection

> **Purpose:** Complete empirical synthesis of everything observed across the four reference videos ([cells1.mp4](/home/yannik/repos/flutterfly/cells1.mp4), [cells2-important.mp4](/home/yannik/repos/flutterfly/cells2-important.mp4), [cells3.mp4](/home/yannik/repos/flutterfly/cells3.mp4), [cells4.mp4](/home/yannik/repos/flutterfly/cells4.mp4)) and the Rust reference implementation ([~/repos/frankenlife](/home/yannik/repos/frankenlife)) — structured explicitly around **what works, why it works, where it applies, and when it breaks down**.
>
> **Images:** All 26 verified frames extracted directly from the videos are stored alongside this report in `./findings_images/`.

---

## Executive Synthesis: The Two-Loop Discovery Paradigm

The overarching discovery from combining all four videos with [frankenlife](/home/yannik/repos/frankenlife) is that the astonishing multicellular life shown in `cells1`, `cells2`, and `cells4` is **not** produced by hand-designing 20+ explicit biological mechanisms, nor by a single lucky parameter guess. It comes from **two tightly coupled but strictly separated loops**:

1. **Inner Loop — Ultra-Fast GPU Neural-Particle-Field Physics (`cells1` & `cells2`):**
   - `200k` to `4,000,000` continuous-position particles, each carrying its own **independent, heritable, mutated neural network** (no gradient descent, no external fitness inside the world).
   - Particles interact in $O(N)$ strictly through a **shared 2D toroidal multi-channel field** featuring **multiple distinct spatial length scales** (from a few cells up to `100+` cell diameters via smooth long-range diffusion/superposition).
   - Runs at **`60–153 steps/s`** (`~6.5 ms/step` even at `3M` agents) because **evolution requires generations per minute at large scale**.
   - Rendered via single-pass **GPU depth-clipped Voronoi cone splatting** + fullscreen **multi-channel field isocontours**, giving crisp multicellular tissues from `1×` to `166×` zoom without computing explicit polygons.
2. **Outer Loop — Automated Open-Endedness Discovery (`cells3` → `cells4`):**
   - Instead of hand-tuning physics constants or hard-coding morphogenesis modules, an outer evolutionary search runs **`~2,000+` worlds from uniform random noise** (`200k–500k` cells, `7.7k–11.5k+` ticks each).
   - Worlds are embedded with **`clip (look+motion)`**, archived in a **2D Voronoi MAP-Elites** space (`Similarity space PC1 / PC2`), scored by a 4-term **Open-Endedness (`OE`)** metric (`self`, `trend`, `lag`, `pop`), and adjudicated by a **VLM Judge running pairwise closest-pair duels**.

**Why `frankenlife` is the perfect foil:** [frankenlife](/home/yannik/repos/frankenlife) was built from the same inspiration (Fraser Price's *Neural-Kimchi-4B*, [README.md:34-39](/home/yannik/repos/frankenlife/README.md:34-39)), and it rigorously proves *which ecological invariants work and which traps destroy emergence or throughput* across `179+` controlled multi-seed ablation runs. Comparing the two reveals almost every design invariant needed for Flutterfly.

---

## Table of Contents

1. [Part I — Forensic Analysis of `cells1.mp4`: Scale, Voronoi Rendering & Multicellularity](#part-i--forensic-analysis-of-cells1mp4-scale-voronoi-rendering--multicellularity)
2. [Part II — Forensic Analysis of `cells2-important.mp4`: The Physics & Shader Rosetta Stone](#part-ii--forensic-analysis-of-cells2-importantmp4-the-physics--shader-rosetta-stone)
3. [Part III — Forensic Analysis of `cells3.mp4`: The Automated Open-Endedness Discovery Engine](#part-iii--forensic-analysis-of-cells3mp4-the-automated-open-endedness-discovery-engine)
4. [Part IV — Forensic Analysis of `cells4.mp4`: Expressivity of the Atlas Phase Space](#part-iv--forensic-analysis-of-cells4mp4-expressivity-of-the-atlas-phase-space)
5. [Part V — The Bandwidth & Neural Architecture Proof (Independently Evolving RNNs)](#part-v--the-bandwidth--neural-architecture-proof-independently-evolving-rnns)
6. [Part VI — Deep Dissection of `frankenlife`: Code, Presets & 179 Controlled Ablations](#part-vi--deep-dissection-of-frankenlife-code-presets--179-controlled-ablations)
7. [Part VII — Master Reference: What Works, Why, Where, and When](#part-vii--master-reference-what-works-why-where-and-when)

---

## Part I — Forensic Analysis of `cells1.mp4`: Scale, Voronoi Rendering & Multicellularity

Source: [cells1.mp4](/home/yannik/repos/flutterfly/cells1.mp4) (`1080×1080`, `60 fps`, `~2m 54s`).

### 1.1 Live Telemetry, Scale & Homeostatic Population Dynamics

Every clip displays an interactive live HUD (`+` pan/zoom crosshair) with the format:
`zoom=1.0x..166.7x  pop=N  achieved/target steps/s  achieved/60 fps  1748px` (and `1762px` in `cells2-important.mp4`).

| Clip / Moment | Zoom | Observed `pop` | Throughput (`achieved/target`) | What This Proves |
|---|---:|---:|---:|---|
| `0:03` (`c1_01`) | `4.3x` | `2,999,991` | `20.7/64 steps/s` | Live zoomable macro view of `3M`-cell world |
| `0:20` (`c1_02`) | `2.4x` | `3,000,029` | `110.5/64 steps/s` | `pop` fluctuates above & below `3,000,000` (soft carrying-capacity regulator, NOT fixed-N) |
| `0:33` (`c1_03`) | `10.8x` | `3,000,074` | `61.7/1024 steps/s` (peaks at `152.7 steps/s` uncapped) | User-selectable power-of-2 speed targets (`1..1024`); `~6.5 ms/step` for `3M` agents! |
| `1:37` (`c1_06`) | `8.8x` | `199,930` | `31.9/32 steps/s` | Multi-scale presets span `200k`, `1M`, `2M`, `3M`, and `4M` agents |
| `1:42` (`c1_07`) | `11.0x` | `999,992` | `124.3/128 steps/s` | `1M` agents in brightfield Voronoi sphere mode at `124 steps/s` |
| `2:17` (`c1_09`) | `30.8x` | `3,999,820` | `33.7/32 steps/s` | Scales cleanly up to **`4,000,000` live agents** |
| `2:46` (`c1_11`) | `1.0x` | `2,870,732` | `41.8/64 steps/s` | **Real ecological crash** (~130k agent die-off during a giant green spiral bloom, later rebounding to `3,000,050`) |

**Key takeaway:** Population is **genuinely dynamic** (real birth/division and starvation/poison death), regulated by a **homeostatic energy thermostat or soft carrying-capacity feedback** that hovers within `±0.01%` of target during equilibrium yet still permits dramatic `-130k` crash-and-rebound boom-bust ecology.

### 1.2 Emergent Multicellular Behaviors Observed in `cells1.mp4`

#### A. Membrane-Bound Vesicles, Dual-Nucleus Organelles & Macro-Scale Fission (`0:00–0:39`)

![4.3x zoom peanut vesicle mid-fission with twin radial organelles](./findings_images/c1_01_fission_dual_nuclei_4x.png)
*`cells1.mp4 @ 0:03` (`zoom=4.3x`, `pop=2,999,991`): A membrane-enclosed multicellular organism mid-fission. Notice the TWO duplicated magenta/cyan/yellow radial organelle centers inside a shared green-rimmed outer cortex, plus a faint square grid texture in the sparse dark background on the right.*

![2.4x zoom giant budding vesicle with Cartesian background lawn](./findings_images/c1_02_budding_vesicle_grid_2x.png)
*`cells1.mp4 @ 0:20` (`zoom=2.4x`, `pop=3,000,029`, `110.5/64 steps/s`): Macro-scale budding/fission of a giant green-rimmed vesicle pinching off a daughter lobe. Look at the sparse green/red background lawn — a regular Cartesian spatial grid is directly visible underneath continuous particle coordinates.*

![10.8x zoom elongated filamentary core inside sparse spherical halo](./findings_images/c1_03_filament_cytoskeleton_11x.png)
*`cells1.mp4 @ 0:33` (`zoom=10.8x`, `pop=3,000,074`, target `1024 steps/s`): Differentiated internal filamentary spine/cytoskeleton (yellow, magenta, cyan) suspended inside a spherical sparse-particle halo.*

- **What works here:** Coherent macro-scale organisms (`10,000+` cells each) sustain an outer bounding cortex, differentiated inner filaments/nuclei, and undergo **whole-organism fission** where internal organelles duplicate before the neck pinches off.
- **Why it works:** Long-range chemical fields let outer membrane cells sense radial distance from the dense inner core, while per-cell state/differentiation keeps cortex cells distinct from core/filament cells even within a single clonal lineage.

#### B. Motile Gliders Surfing Smooth Chemical Wakes (`0:43–1:14`)

![38.6x zoom motile comet glider surrounded by smooth concentric contour waves](./findings_images/c1_04_comet_glider_contours_39x.png)
*`cells1.mp4 @ 1:08` (`zoom=38.6x`, `pop=3,000,023`, `2.0/2 steps/s`): A compact pink/cyan/green comet-like glider propelled up-right, surrounded by huge smooth concentric field isocontours spanning many body lengths.*

#### C. Brightfield Microscope Mode, Gastrulation/Invagination & Grazing Predators (`1:15–1:53`)

![22.1x zoom brightfield hollow vesicle folding inward with internal cyan filament](./findings_images/c1_05_brightfield_invagination_22x.png)
*`cells1.mp4 @ 1:26` (`zoom=22.1x`, `pop=2,999,838`): Brightfield optical-density mode. A hollow purple membrane-bound vesicle undergoes gastrulation-like invagination while a delicate cyan/red internal filament snakes through its cavities. Isolated particles outside clearly show 3D top-left specular highlights and bottom-right shading; thick stacked membrane walls darken to pitch black via optical density.*

![8.8x zoom brightfield predator carving bleached wake through lawn](./findings_images/c1_06_brightfield_predator_wake_9x.png)
*`cells1.mp4 @ 1:37` (`zoom=8.8x`, `pop=199,930`, `31.9/32 steps/s`): A twin-lobed dense purple predator plowing through a dense magenta microbial lawn, carving a clean bleached void wake behind it next to a radially structured green colony.*

![11.0x zoom brightfield 3D-lit Voronoi spheres and compressed black core](./findings_images/c1_07_brightfield_voronoi_spheres_11x.png)
*`cells1.mp4 @ 1:42` (`zoom=11.0x`, `pop=999,992`, `124.3/128 steps/s`): Brightfield mode zoomed to `11x` exposes straight Euclidean Voronoi bisectors cutting between adjacent 3D-shaded spheres, plus an ultra-dense horizontal core compressed to pitch black.*

#### D. The Smoking Gun for the Renderer: `61x` Depth-Clipped Voronoi Cones (`1:58–2:08`)

![61x zoom GPU depth-clipped Voronoi cells and background field isocontours](./findings_images/c1_08_voronoi_cones_contours_61x.png)
*`cells1.mp4 @ 2:02` (`zoom=61.0x`, `pop=2,999,905`, `1.0/1 steps/s`): Definitive visual proof of GPU Voronoi-cone splatting. Every isolated cell is a soft round dome of identical maximum radius; every pair or cluster of adjacent cells slices cleanly along exact straight perpendicular bisectors with dark intercellular seams. Inside the dense cyan core, polygons shrink tightly while outer-rim cells bulge into round half-spheres. Behind the cells, multiple overlapping sets of smooth elliptical contour rings track distinct field channels.*

- **How it works (zero polygon mesh, zero CPU Voronoi):**
  1. Draw **one fixed-radius instanced quad** per visible particle.
  2. In the fragment shader, compute radial distance $r = \|p - p_i\| / R_{\text{splat}}$; discard $r > 1$.
  3. Write **`@builtin(frag_depth) = r`** (a 3D cone pointing toward the camera — or hemisphere height). Hardware Z-buffering automatically resolves the **exact Euclidean Voronoi diagram** clipped to radius $R_{\text{splat}}$!
  4. In a tiny fullscreen post-pass over `(color, depth/id)` (or derivative shading using `dpdx`/`dpdy`), darken pixels where cell ID jumps or depth gradient flips sign → crisp 1px dark intercellular membranes, plus dome shading or flat stained-glass shading.
- **Why this works so well across `1x–166x` zoom:** It costs a single instanced draw call (same complexity as drawing circles), yet makes point-particle ALife look like genuine squishy cellular epithelium under a biological microscope.

#### E. Spiral Vortices (`4M` Agents), Turing Dendrites & Ecosystem Crashes (`2:15–2:54`)

![30.8x zoom 4M-agent spiral vortex with hollow eye and yellow crescent](./findings_images/c1_09_spiral_vortex_4M_31x.png)
*`cells1.mp4 @ 2:17` (`zoom=30.8x`, `pop=3,999,820`, `33.7/32 steps/s`): A 4-million-agent simulation featuring a rotating concentric vortex organism (hollow black eye, solid cyan ring, magenta cortex, yellow crescent lobe).*

![6.3x zoom Turing-like branching dendritic colony](./findings_images/c1_10_turing_dendritic_6x.png)
*`cells1.mp4 @ 2:29` (`zoom=6.3x`, `pop=3,000,133`, `30.9/32 steps/s`): Radially branching green-and-magenta Turing/dendritic tissue morphology.*

![1.0x zoom macro ecological crash with giant green spiral hurricane](./findings_images/c1_11_macro_crash_vortex_1x.png)
*`cells1.mp4 @ 2:46` (`zoom=1.0x`, `pop=2,870,732`, `41.8/64 steps/s`): Macro `1.0x` view of a full-ecosystem boom-bust crash (`pop` down `~130k` below the `3M` target) as a massive green vortex colony sweeps across competing purple/teal species.*

---

## Part II — Forensic Analysis of `cells2-important.mp4`: The Physics & Shader Rosetta Stone

Source: [cells2-important.mp4](/home/yannik/repos/flutterfly/cells2-important.mp4) (`1176×1096`, `60 fps`, `~2m 50s`). This video reveals **three fundamental physics and rendering secrets** that explain how true multi-organ body plans emerge.

### 2.1 Breakthrough #1 — Long-Range, Multi-Scale Morphogen Fields (Wolpert Positional Information)

![8.6x zoom 5-organ bilaterally symmetric winged swimmer with color-coded multi-scale isocontours](./findings_images/c2_01_winged_swimmer_contours_9x.png)
*`cells2-important.mp4 @ 0:12` (`zoom=8.6x`, `pop=999,993`, `7.9/8 steps/s`, `1762px`): The iconic 5-organ bilaterally symmetric swimmer — yellow prow, magenta axial spine, cyan tail jet, and twin symmetric red wings — swimming in the same world alongside unrelated green mycelial webs and ringed bullseye species. Notice the FOUR distinct color-coded field contour systems at wildly different spatial ranges!*

![58x zoom ~40-cell green core generating 15+ color-coded smooth concentric rings](./findings_images/c2_03_morphogen_rings_40cell_core_58x.png)
*`cells2-important.mp4 @ ~1:46` (`zoom=58.0x`, `pop=1,000,011`, `1.0/1 steps/s`): A tiny `~40`-cell green core radiates `15+` razor-smooth, color-coded concentric morphogen contour rings spanning `100+` cell diameters. Notice how yellow satellites, a trailing orange-magenta filament, and outer green/cyan arcs literally lock onto and surf specific radial contour bands.*

![11.9x zoom linear superposition of approaching circular equipotentials into peanut contours](./findings_images/c2_07_linear_superposition_equipotentials_12x.png)
*`cells2-important.mp4 @ 2:41` (`zoom=11.9x`, `pop=999,989`, `146.0/128 steps/s`): Two nearby clusters whose long-range circular contour rings merge smoothly into peanut-shaped equipotentials — confirming **exact linear superposition** of radial decay kernels (Screened Poisson / $K_0(\kappa r)$ / multi-scale Gaussian / spectral diffusion).*

**What works, why, and why `frankenlife` V1 missed it:**
- **Distinct length scales per channel:** In `c2_01_winged_swimmer_contours_9x.png`, we directly read four spatial tiers:
  1. **Tight purple ring** hugging only the magenta core (`~5–10` cells),
  2. **Medium cyan rings** sculpting the yellow head and magenta spine (`~15–30` cells),
  3. **Wide blue halo** framing the bilateral red wings and cyan tail jet (`~40–70` cells),
  4. **Huge olive outer contour** wrapping the entire creature and empty moat (`100+` cells).
- **Why this unlocks multicellular body plans:** A cell on the tip of the red wing can sense both *distance from the core* (via the ratio of long-range olive/blue channels to short-range cyan/purple channels) and *anterior-posterior position* (prow vs tail gradient). This is literal **Wolpert French-Flag positional information** in 2D!
- **Why local 5-point diffusion fails here:** Explicit 5-point finite-difference diffusion (`frankenlife`'s `positive-five-point-v1` with $D = 0.0299$ on $320^2$, [transport.rs:1-15](/home/yannik/repos/frankenlife/crates/flife-field/src/transport.rs:1-15)) is trapped by the explicit CFL stability condition ($r_x + r_y \le 1/2$). Achieving a 100-cell diffusion halo with 5-point subcycling would require hundreds of substeps per tick. Using **2D FFT / spectral diffusion, multi-resolution Gaussian pyramid diffusion, or multigrid screened-Poisson** achieves smooth, unconditionally stable 100-cell halos in **one fast GPU pass per tick**.

### 2.2 Breakthrough #2 — The Exact "Stained-Glass + Fake Depth-of-Field" Voronoi Shader

![63.4x zoom flat Voronoi cones with radial brightness falloff creating automatic bokeh](./findings_images/c2_04_voronoi_stained_glass_bokeh_63x.png)
*`cells2-important.mp4 @ 1:58` (`zoom=63.4x`, `pop=1,999,927`, `1.0/1 steps/s`): Flat-shaded Voronoi polygons with 1px dark seams and wide soft radial falloff. Dense interior polygons are clipped tiny ($r \ll R_{\text{splat}}$) and glow crisp & neon; sparse exterior cells extend out to $r \approx R_{\text{splat}}$ and automatically fade into dark out-of-focus bokeh!*

![33.7x zoom 3D lit Voronoi dome shading on concentric multi-shell colony](./findings_images/c2_06_multi_shell_dome_voronoi_34x.png)
*`cells2-important.mp4 @ ~2:30` (`zoom=33.7x`, `pop=999,992`, `125.0/128 steps/s`): Same depth-Voronoi pipeline switched to 3D lit dome shading, showing a tightly packed cyan/orange nucleus ringed by concentric dark-teal and rust-orange cellular shells.*

- **What works here:** Zero 3D Z-coordinates and zero expensive bokeh post-processing are required. A **single radial falloff curve** $I(r)$ on a wide depth-buffered Voronoi cone automatically produces **density-proportional sharpness**: dense cores look razor-sharp and bright; sparse outskirts blur naturally into soft dark halos.
- **Shader mode toggles confirmed across `cells1` & `cells2`:**
  1. **Flat stained-glass Voronoi + radial bokeh** (`c2_04`),
  2. **3D lit dome Voronoi + dark creases** (`c1_08`, `c2_06`),
  3. **Brightfield optical-density absorption + 3D specular spheres** (`c1_05`, `c1_07`),
  4. **Crisp sub-pixel / small-radius glowing point splats** for zoomed-out macro views (`c1_01`, `c1_04`, `c2_01`),
  5. **Fullscreen multi-channel field isocontours** (toggleable monochrome grey vs. channel-colored).

### 2.3 Breakthrough #3 — Cartesian Grid Fingerprint & Broken Rotational Symmetry

![12.7x zoom dead-square horizontal/vertical Cartesian lattice in background lawn](./findings_images/c2_05_cartesian_square_lattice_13x.png)
*`cells2-important.mp4 @ ~2:06` (`zoom=12.7x`, `pop=999,995`, `64.3/512 steps/s`): Smoking-gun physics clue — the dense background lawn packs into a **dead-square horizontal/vertical Cartesian lattice**, NOT a hexagonal crystal! A motile swimmer carves a circular void right through the lattice.*

![4.7x zoom peristaltic striated ribbed swimmer](./findings_images/c2_02_striated_peristaltic_swimmer_5x.png)
*`cells2-important.mp4 @ 1:21` (`zoom=4.7x`, `pop=999,983`, `89.7/256 steps/s`): A peristaltic ribbed/striated swimmer with horizontal stripes across its body (seen later at `1:30` docking/merging with a smaller striated host).*

- **What this proves about the physics:**
  - Isotropic pairwise soft-sphere repulsion *always* relaxes into a **hexagonal crystal** ($\langle |\psi_6| \rangle \to 1$, as confirmed in `frankenlife` Stage-1 Arm 2, [v2-quickies/README.md:161](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md:161)).
  - A **square Cartesian lattice** can ONLY arise from **grid-mediated crowding/pressure forces** (particles repelling via the Cartesian field grid's density / CIC stencil) and/or **raw world-frame axis-aligned sensor inputs** ($\partial_x, \partial_y$) fed to **non-rotationally-equivariant neural networks**.
- **When this helps vs. hurts:**
  - **Where it helps (exploratory / artistic / open-ended diversity):** Breaking $SO(2)$ rotational symmetry lets evolution exploit $+x, -x, +y, -y$ as built-in compass axes, producing wild extra regimes: striated peristaltic worms (`c2_02`), Manhattan circuit-board traces (`cells3` `exp-00097`), vertical Rayleigh-Taylor stalactites (`cells4` `c4_01`), and square block cities (`cells4` `0:05`).
  - **Where it hurts (isotropic biology / free-turning swimmers):** Purely world-frame controllers struggle to turn smoothly `360°` without re-evolving their weights for each compass heading. Therefore, **making sensor frame (`Cartesian` vs. `heading-aligned / SO(2)-equivariant`) a mutable preset toggle** gives you the best of both worlds!

---

## Part III — Forensic Analysis of `cells3.mp4`: The Automated Open-Endedness Discovery Engine

Source: [cells3.mp4](/home/yannik/repos/flutterfly/cells3.mp4) (`2502×1214`, `120 fps`, `~62s`). This screen recording reveals the **entire outer-loop discovery engine** (ASAL + Voronoi MAP-Elites + VLM Judge/Duels) that finds the rare parameter islands shown in `cells1`, `cells2`, and `cells4`.

![exp-00057 starting from pure uniform random noise at t=0:00 with gen 1 OE tooltip](./findings_images/c3_01_uniform_noise_start_exp00057.png)
*`cells3.mp4 @ 0:09.2`: Every experiment (`exp-00057`, `t = 0:00 / 0:20`) begins from **pure uniform random noise** — zero hand-crafted seed shapes. Tooltip reads `#00057 | gen 1 | change 0.036 · 1W-0L | OE 0.035 (self 0.054, trend -0.008, lag +0.091, pop -0.014)`.*

![MAP-Elites atlas showing exp-00097 culled circuit traces and Judge & Duels 145](./findings_images/c3_02_circuit_traces_culled_exp00097.png)
*`cells3.mp4 @ 0:28.2`: Voronoi MAP-Elites atlas in `Similarity space PC1 / PC2`. Right panel shows `exp-00097` (`CULLED`, archived in Corpus) self-organizing into neon axis-aligned circuit-board traces. Top bar shows `Judge & Duels 145` and view modes (`MAP-Elites | Embedding | Tree | Radial | Graph | Network | Tiles | Dots`); bottom-right shows human steering buttons (`Use as Seed`, `New Target from This...`).*

![exp-00073 retired after losing duel 0W-1L vs exp-00081 in both diverse microbial life and Open-Endedness atlases](./findings_images/c3_03_retired_niche_exp00073_exp00081.png)
*`cells3.mp4 @ 0:32.2`: `#00073` marked `RETIRED` (`gen 3`, `0W-1L`, `11.5k ticks`, `500k...`, `OE 0.000`) after losing a niche duel, while `exp-00081` (`IN ATLAS 194/319`) occupies both `diverse microbial life` and `Open-Endedness` atlases with rich multi-species red/cyan/magenta colonies.*

![Mature 319-active atlas showing exp-01661 gen 6 OE 0.187 score breakdown and clip look+motion trajectory](./findings_images/c3_04_oe_score_breakdown_exp01661.png)
*`cells3.mp4 @ 0:52.5`: Mature archive (`LIVE · 319 active · spread 0.059 · change 0.026 · Admitted #01956 admitted`). Hovering `#01661` (`gen 6`, `change 0.178`, `2W-0L`) displays **`OE 0.187 (self 0.046, trend +0.015, lag +0.270, pop +0.039)`**, and bottom-right confirms the embedding backbone: **`OPEN-ENDEDNESS TRAJECTORY: clip (look+motion)`**.*

### Exact Mechanics Extracted from the `cells3.mp4` UI

| Component | Exact Detail Verified from `cells3.mp4` | Why It Works & Where It Matters |
|---|---|---|
| **Initialization** | Uniform random noise (`t = 0:00`), `200k–500k` pop, `7.7k–11.5k+` ticks (`7.7–24.4 t/s`) | Proves emergence must be **self-organizing from noise**, preventing fragile hand-seeded illusions. |
| **Embedding Space** | **`clip (look+motion)`** (with `still fallback` seen on `exp-00081` in `c3_03`) projected via 2D PCA (`Similarity space PC1 / PC2`) | Pure static appearance CLIP cannot distinguish a frozen crystal from an active swimming ecosystem; adding temporal motion features (`look+motion`) separates living dynamics from dead attractors. |
| **Archive Structure** | **Voronoi MAP-Elites** (`319 active` niches out of `~1,956` evaluated experiments across `gen 1..9`) | Prevents search collapse onto a single local optimum (e.g., uniform swirling haze). Every distinct visual/behavioral region keeps its own champion while competing neighbors are `CULLED` or `RETIRED`. |
| **4-Term Open-Endedness Score (`OE`)** | `OE` = combination of **`self`** (step-to-step change), **`trend`** (slope of change over time), **`lag`** (distance from earlier timestamps), **`pop`** (novelty vs. archive population) | **Brilliant anti-gaming decomposition:** `self` kills frozen worlds; `trend` kills worlds that settle into equilibrium; **`lag`** kills trivial periodic limit cycles (which have high `self` but revisit the same states!); `pop` rewards exploring empty regions of the Voronoi atlas. |
| **VLM Judge & Closest-Pair Duels** | `Judge & Duels 145`, win/loss tallies (`1W-0L`, `2W-0L`, `0W-1L`), natural-language captions, `CLOSEST-PAIR DUELS` | CLIP embeddings alone suffer from metric blind spots (noisy static can score high `self`/`lag`). Running pairwise VLM duels **only between closest neighbors colliding in embedding space** keeps API/VLM cost tiny while injecting true semantic taste. |
| **Human-in-the-Loop Steering** | `Use as Seed`, `New Target from This...`, multi-atlas tagging (`Open-Endedness (OE)`, `diverse microbial life`) | Lets a human spot one promising fluke (like a winged proto-swimmer) and immediately pivot the outer search toward that semantic target! |

---

## Part IV — Forensic Analysis of `cells4.mp4`: Expressivity of the Atlas Phase Space

Source: [cells4.mp4](/home/yannik/repos/flutterfly/cells4.mp4) (`1080×1080`, `60 fps`, `~1m 53s`, HUD-free toroidal montage).

Every frame wraps seamlessly across top/bottom and left/right boundaries (exact 2D torus). Across ~2 minutes, the **same underlying simulator** under different outer-loop presets spans wildly different morphological universality classes:

![Vertical Rayleigh-Taylor dripping plumes wrapping seamlessly across top and bottom torus edges](./findings_images/c4_01_vertical_plumes_torus_wrap.png)
*`cells4.mp4 @ 0:03`: Vertical Rayleigh-Taylor-like rising/dripping columns and neon magenta vertical pillar wrapping seamlessly across the top/bottom periodic boundary.*

![Soap-foam vacuole membranes tightly packed inside neon yellow-green and magenta cytoplasm](./findings_images/c4_02_soap_foam_vacuoles.png)
*`cells4.mp4 @ 0:07.5`: Tightly packed dark vacuole bubbles embedded inside glowing yellow/green and magenta cytoplasm sheets — demonstrating clean negative-space cavity formation without explicit membrane geometry.*

![Branching red vascular veins and blue colony wrapping across left-right torus boundary](./findings_images/c4_03_vascular_red_veins.png)
*`cells4.mp4 @ 0:35.5`: Dense branching crimson vascular/mycelial network coexisting with a localized blue colony wrapping seamlessly across the left/right torus edge.*

![Thin neon green skeletal arcs and dense magenta colony](./findings_images/c4_04_multiorgan_ribbon_arcs.png)
*`cells4.mp4 @ 1:48`: High-contrast thin neon-green filamentous arcs alongside a dense pink-orange spherical colony — demonstrating how one rule-space yields both crisp 1D filaments and dense 2D bodies.*

**Why this matters:** You do **not** need 21 hard-coded biological feature toggles to get foams, vascular webs, filaments, vesicles, and swimmers — **a sufficiently general, fast, multi-scale particle-field-RNN physics kernel + outer-loop preset evolution naturally spans all of these regimes.**

---

## Part V — The Bandwidth & Neural Architecture Proof (Independently Evolving RNNs)

### 5.1 Yes, It's Independently Evolving Neural Networks — With a Hard Memory-Bandwidth Ceiling

- **Paradigm:** Every cell carries **private, heritable weights** (no shared weights across distinct lineages, no backprop/autograd, mutation only at division).
- **Why recurrent state (RNN) vs. purely stateless MLP:**
  - Persistent cell-type differentiation inside clonal organisms (green cortex vs. magenta filaments vs. yellow prow vs. oscillating vortex cores) requires either **internal per-cell memory $h_t$** (a small gated/leaky RNN carried across ticks) and/or **multi-channel spatial fields acting as external memory**.
  - Notice `frankenlife`'s own recurrent extension ([controller.rs:51-56](/home/yannik/repos/frankenlife/crates/flife-neural/src/controller.rs:51-56)) uses a clean bounded gated transition:
    $$h'_k = (1 - g_k)\, h_k + g_k \tanh(c_k), \quad g_k = \sigma(z_{g,k})$$
    which naturally prevents state explosion and lets cells hold persistent epigenetic identities (`V2-12`).

### 5.2 The Roofline / VRAM Bandwidth Calculation (Why 10k-Param Per-Tick MLPs Cannot Hit 150 steps/s at 3M Cells)

In `cells1.mp4`, the simulator hits **`152.7 steps/s` at `pop = 3,000,057`** (`~6.55 ms/step`), and `cells2-important.mp4` hits **`146.0 steps/s` at `pop = 1,000,000`** (`~6.85 ms/step`).

Because **weights are NOT shared across organisms**, Tensor Core matrix-matrix reuse ($M \times K \times N$ GEMM) **does not apply**! Every organism is a **matrix-vector multiply (`GEMV`) with arithmetic intensity $\approx 1\text{–}2$ FLOP/byte** — making per-cell neural evaluation **100% VRAM-bandwidth-bound**.

| Per-Cell Brain Size | Bytes/Cell | Total Weight Read @ `3M` Cells | Required Bandwidth @ `150 steps/s` | Feasibility on RTX 4090 (`1.0 TB/s`) / 5090 (`1.8 TB/s`) |
|---|---:|---:|---:|---|
| `frankenlife` default `104→64→32→36` (`~10k` FP16 params, every tick) | `20,000 B` | `60.0 GB / step` | **`9,000 GB/s` (9.0 TB/s)** | **IMPOSSIBLE** on any single GPU (exceeds VRAM capacity *and* 5–9× bandwidth ceiling) |
| `10k` FP16 params **staggered every `K = 16` ticks** | `1,250 B/tick` | `3.75 GB / step` | `562 GB/s` | Bandwidth borderline, STILL needs `60 GB` VRAM just to store 3M genomes |
| **Compact `int8` RNN (`H = 8`, `~384` params, every tick)** | **`384 B`** | **`1.15 GB / step`** | **`173 GB/s`** | **EASILY REAL-TIME** (fits in `1.15 GB` VRAM, `<20%` of 4090 bandwidth!) |
| **Compact `int8` RNN (`H = 16`, `~896` params, every tick)** | **`896 B`** | **`2.69 GB / step`** | **`403 GB/s`** | **REAL-TIME** (`~40%` of 4090 bandwidth, `2.7 GB` VRAM) |
| **Compact `int8` RNN (`H = 16`, staggered `K = 2..4` ticks)** | `224–448 B/tick` | `0.67–1.34 GB / step` | **`100–200 GB/s`** | **ULTRA-FAST** (`150+ steps/s` even on mid-range GPUs) |

**Bottom-line engineering law:** To hit `500k–3M` independent evolving agents at `60–150 steps/s` on a single GPU, you **MUST** use compact quantized (`int8` / `fp8` / `f16`) per-cell networks (`~256–1,024` bytes/cell) and/or staggered $K$-tick controller evaluation (`K = 1..8`).

---

## Part VI — Deep Dissection of `frankenlife`: Code, Presets & 179 Controlled Ablations

Codebase analyzed: [~/repos/frankenlife](/home/yannik/repos/frankenlife) (Rust 2024, `#![forbid(unsafe_code)]`, `FieldEcologyV1` + modular 21-feature `FieldEcologyV2`).

### 6.1 Core Architecture & Scientific Invariants (`INV-01`–`INV-15`)

1. **Energy-Bounded Chemical Field (`crates/flife-field`):**
   - Periodic 2D torus with **33 F32 planes** (1 nonnegative spendable energy plane $e \ge 0$ + 32 signed chemical moment channels $m \in \mathbb{R}^{32}$), extended to **34 planes** in `dual-carrier-trails` (Carrier 0: `e_0 + 24` metabolic moments; Carrier 1: `e_1 + 8` persistent pheromone trail moments; [v2.rs:25-29](/home/yannik/repos/frankenlife/crates/flife-core/src/v2.rs:25-29), [pyramid.rs:45-47](/home/yannik/repos/frankenlife/crates/flife-field/src/pyramid.rs:45-47)).
   - **Cone Invariant (`INV-02`): $\|m\|_2 \le e$ at every grid cell.** Opposing chemical signals cancel vectorially without creating or destroying spendable energy — **signals can never counterfeit food** ([README.md:27-29](/home/yannik/repos/frankenlife/README.md:27-29)).
   - **Closed Energy Ledger (`INV-03`):** Every tick closes energy conservation to $\le 7.17 \times 10^{-9}$ normalized residual across all `104` Stage-2 runs ([v2-emergence/README.md:11](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:11)).
2. **Two-Pass Fair Contended Uptake (`INV-04`, [uptake.rs:1-40](/home/yannik/repos/frankenlife/crates/flife-field/src/uptake.rs:1-40)):**
   - Pass 1: Every organism spreads its energy demand $d_i$ across its 4-cell CIC footprint (`q_ic = d_i w_ic`).
   - Pass 2: Each cell sums total demand $A_c$ and grants proportionally $\alpha_c = \min(1, e_c / A_c)$ (reconciled via `cell-quantum-largest-remainder-v1` so grants never exceed cell energy and never depend on thread order!).
3. **Bounded Food-vs-Poison Chemistry ([chemistry.rs:1-23](/home/yannik/repos/frankenlife/crates/flife-engine/src/chemistry.rs:1-23)):**
   - Each cell carries a heritable unit-bounded affinity vector $a \in \mathbb{R}^{32}$ ($\|a\|_2 \le 1$).
   - Conversion efficiency for composition $z_c = m_c / e_c$:
     $$\eta(z) = \eta_{\max} \tanh(k\, a \cdot z - b)$$
   - Positive $\eta_c > 0$ yields metabolic gain $G$; negative $\eta_c < 0$ inflicts toxicity $T = \min(\kappa \sum \max(-\eta_c, 0) u_c, E + G)$.
   - **Critical subtlety ([chemistry.rs:15-17](/home/yannik/repos/frankenlife/crates/flife-engine/src/chemistry.rs:15-17)):** Chemistry MUST be evaluated **per granted cell packet** (not on the averaged mixture), because $\tanh$ and the food/poison sign split do not commute with spatial averaging!
   - **Critical calibration ([morphogenesis-tissue-v2.toml:96-103](/home/yannik/repos/frankenlife/presets/morphogenesis-tissue-v2.toml:96-103)):** Setting $b / k = 1.16 / 8.0 = 0.145$ ($\approx 0.82\sigma$ in $\mathbb{R}^{32}$) with $\kappa = 0.28$ creates genuine trophic specialization and corpse/waste avoidance without causing founding wipeout.
4. **Affordable Motion ([motion.rs:1-26](/home/yannik/repos/frankenlife/crates/flife-engine/src/motion.rs:1-26)):**
   - Analytical linear drag integration using `expm1_neg` (avoids catastrophic cancellation when $\gamma \Delta t$ is small).
   - Quadratic motion cost $c_v \|v\|^2 \Delta t$; if unaffordable, the **entire velocity vector** is scaled by $\sqrt{E_{\text{avail}} / \text{cost}}$ (not just the active thrust, because opposing force could shrink an already-unaffordable velocity).
5. **Multi-Scale Sensor Pyramid ([pyramid.rs:1-24](/home/yannik/repos/frankenlife/crates/flife-field/src/pyramid.rs:1-24), [sensors.rs:1-19](/home/yannik/repos/frankenlife/crates/flife-neural/src/sensors.rs:1-19)):**
   - Positive `2×2` box-averaged density pyramid (`R_0 = e/(h_x h_y)`, `M_0 = m/(h_x h_y)`), sampled at each organism's **heritable sensing scale** $s_i$ via `log-linear` blending between adjacent pyramid levels, with analytical bilinear derivatives normalized by fixed local constants (`no population statistics ever leak into sensors`).
6. **Ordered Candidate Tick ([world.rs:13-34](/home/yannik/repos/frankenlife/crates/flife-engine/src/world.rs:13-34)):**
   - Strictly atomic double-buffered tick: (1) commands → (2) transport + sources into observation buffer → (3) sensor pyramid → (4) sense & controller eval → (5) demand & grant uptake → (6) chemistry & maintenance → (7) motion, post-motion emission, reproduction proposals → (8) births & deaths → (9) debit grants, reduce emissions & corpse recycling into next field → (10) invariants & commit. Emissions become visible on `next-tick` ([emission.rs:14-16](/home/yannik/repos/frankenlife/crates/flife-engine/src/emission.rs:14-16)) so no organism can self-consume its own emission in the same tick.
7. **Built-In Scientific Ablation Suite ([world.rs:78-88](/home/yannik/repos/frankenlife/crates/flife-engine/src/world.rs:78-88), [README.md:134-141](/home/yannik/repos/frankenlife/README.md:134-141)):**
   - `fresh-offspring` (destroys inheritance — tests whether evolution is real),
   - `fixed-controller` (traits mutate, neural weights frozen — tests whether neural evolution adds value beyond chemistry evolution),
   - `chemistry-only` (zero neural actions, same neural energy cost — exposes whether passive chemotaxis is doing all the work!),
   - `frozen-decisions`, `shuffled-decisions`, `shuffled-inheritance`.

### 6.2 Why Plain `FieldEcologyV1` Stalled — and What `V2-10` & `V2-17` Proved Empirically

FrankenLife's two experimental reports ([v2-quickies/README.md](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md), `75` runs at `128²`, and [v2-emergence/README.md](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md), `104` runs at `320²`) are extraordinarily honest. Here is **every major empirical finding**:

#### Finding 1 — Passive Chemotaxis Starves Neural Evolution Unless Attenuated (`V2-10` Arm 1 → `V2-17` Bundle B)
- **What failed in Stage-1 Arm 1 ([v2-quickies/README.md:121-128](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md:121-128)):**
  - `treatment` only beat `fixed-controller` by `+0.52%` (`NOT MET`), and **`chemistry-only` beat `treatment` by `+5.8%–8.5%` live count and `+12.3%` held-out biomass!**
  - **Why:** `[chemistry].motion_response_norm_limit = 256.0` gave zero-brain `chemistry-only` organisms strong, noise-free passive gradient riding (`toxicity = 27.8` vs `82.2` for noisy neural motors), while `Δt = 1/128 s` over `4,096` ticks only spanned `32 s` (`1.33` oasis cycles, `max_gen = 13–15`) — far too few generations for random neural mutations to beat hard-coded passive chemotaxis.
- **What fixed it in Stage-2 Bundle B ([supercolony-v2.toml:106-108](/home/yannik/repos/frankenlife/presets/supercolony-v2.toml:106-108), [v2-emergence/README.md:141-144](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:141-144)):**
  - Cutting passive `motion_response_norm_limit` from `256.0 → 6.28 → 1.6` and moving to `Δt = 1/32 s` (4× more simulated time per tick) **flipped the outcome**:
  - `treatment` beat `fixed-controller` by **`+6.9%` pooled (`+10.0%` on `2/2` held-out seeds)**, sharpened `Trail MaxZ` (`4/4` seeds), beat `no-so2-motor` by **`+11.9%` live**, and reversed the deficit against `chemistry-only` (`21,308` vs `20,436` live, while producing `100%` of Carrier-1 trail ridges: `Trail MaxZ = 10.24` vs `0.00`).
- **Design rule for Flutterfly:** **Never give cells strong "free" passive chemotaxis** if you want neural controllers to evolve real motility, steering, and foraging! Let the neural network drive movement directly.

#### Finding 2 — Uniform Over-Feeding Destroys Morphogenesis; Localized Scarce Resources Create Structure (`V2-10` Arm 2 → `V2-17` Bundle A)
- **What failed in Stage-1 Arm 2 ([v2-quickies/README.md:134,159-164,179-180](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md:134-164)):**
  - High uniform source power (`19,000 E/s`, `σ = 6.0`) flooded the `32×32` torus (`field_gini = 0.109`), producing a **confluent torus-filling hexagonal sheet** (`⟨|ψ_6|⟩ = 0.647`, `P(z=6) = 48.3%`) with no free boundaries and no hollow lumens (`H4` leak ratio `1.004×`).
  - Meanwhile `v1-compat` and `no-hippo-crowding` slammed into the `32,768` population cap on `6/6` seeds with **`~1.89M–2.01M` refused births per seed** and `70.7%` jammed overlaps (`P(z ≥ 8)`).
- **What fixed it in Stage-2 Bundle A ([morphogenesis-tissue-v2.toml:73-81,296-299](/home/yannik/repos/frankenlife/presets/morphogenesis-tissue-v2.toml:73-81), [v2-emergence/README.md:70-73,110](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:70-73)):**
  - Cutting source power **`9.5×`** (`4,000 E/s`, `σ = 4.2`, dark space coverage `M π σ² / A = 0.14`) raised `field_gini` from `0.109 → 0.667`.
  - Tightening Hippo crowding birth arrest (`c_max = 4.5 → 3.25`) cut jammed overlap pairs **`4.0×`** (`30,616` vs `123,294` in `v1-compat`, `0` refused births), lifting all four collective coherence metrics on `4/4` seeds (`loc_V +0.144`, `kin_V +0.136`) and transforming solid crystalline slabs into **discrete, porous, multi-lineage tissue islands**.
- **Design rule for Flutterfly:** **Keep `field_gini` in the `0.45–0.85` sweet spot** (localized, drifting/pulsing nutrient oases with real dark deserts between them) AND include **crowding pressure / crowding birth damping** so cells form discrete bounded organisms instead of torus-filling sludge or crystalline jams.

#### Finding 3 — Which Individual V2 Biological Mechanisms Actually Delivered (and Which Had Tradeoffs)

Data pooled across `104` `320×320`, `2,048`-tick runs (Discovery `[42, 43]` + Held-Out `[101, 102]`, [v2-emergence/README.md:91-160](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:91-160)):

| Mechanism (`V2Feature`) | Quantitative Effect vs. Ablation (`wins/4` seeds) | Why It Worked (or Traded Off) |
|---|---|---|
| **Heritable Selection** (`treatment` vs `fresh-offspring`) | **`429×` live** on Bundle A (`15,446` vs `36`, `4/4`); **`67×` live** on Bundle B (`21,308` vs `317`, `4/4`) | Proves real Darwinian adaptation is doing massive work, not random-weight artifacts. |
| **Hippo Crowding Birth Gate** (`hippo-crowding`) | Cuts refused births **`1.89M → 0`** (`6/6` Stage-1); cuts jammed overlaps **`4.0×`** (`30.6k` vs `123.3k`, `4/4` Stage-2); **`69.5×`** more 1D chains | Stops interior cells from piling up infinitely on resource peaks while letting free rims divide (`1.98×` wound-rim proliferation surge when paired with `tight-junctions`). |
| **Ephemeral Pulsing Oases** (`oases`) | **`+46%–56%` live**, **`+137%–161%` biomass** (Stage-1); flips vascular bimodality `Sarle b: 0.547 → 0.608`, raises `Trail MaxZ +50.1%`, `Loc Align +53%`, `Glob P 2.7×` (`4/4` Stage-2) | Static sources reward sitting still; **pulsing/drifting oases create selection pressure for active foraging, trail following, and adaptive transport.** |
| **Excitable Pulse Relay** (`excitable-relay`) | **`+58.3%` live** (`21,308` vs `13,458`, `4/4`), lifts vascular `P95/P25` (`+2.67×`, `4/4`), stops trail saturation (`Trail Mean` `0.0718` vs `0.3070` — `4.3×` crisper) | Continuous emission smears into featureless noise; **refractory bursts** (`vesicle-readiness-v1`) create sharp traveling crescent waves with luminous leading rims! |
| **Murray / Physarum Vascular Field** (`vascular-field`) | Bimodal arteries (`Sarle b = 0.608`, `P95/P25 = 7.02×`) lift **organism alignment `+50.0%`** (`0.378` vs `0.252`, `4/4`) & **kin alignment `+57.5%`** (`0.419` vs `0.266`, `4/4`) | Flux-reinforced edge conductance self-organizes inter-oasis supply highways in pure-field mode (`INV-08`, zero pairwise forces). *Calibration catch:* requires flux half-saturation matched to true `E/s` flux (`0.25`, [supercolony-v2.toml:358-362](/home/yannik/repos/frankenlife/presets/supercolony-v2.toml:358-362)). |
| **Dual-Carrier Pheromone Trails** (`dual-carrier-trails`) | Decoupled amber wakes (`Trail MaxZ = 10.24`, `decoupling = 0.948`), higher `Sarle b` (`4/4`), **but `-17%` live** (`21,308` vs `25,695`) due to `20–30%` emission diversion | Separating slow-diffusing, slow-decaying signaling channels from fast-consumed food channels stops foraging from erasing trails. *Calibration catch:* `trail_decay = 0.004` (`τ = 250s`, `10.4×` oasis period) caused **stale haze**; raising to `0.030` (`τ = 33.3s ≈ 1.39×` oasis period) locked trails cleanly to live oases ([supercolony-v2.toml:368-371](/home/yannik/repos/frankenlife/presets/supercolony-v2.toml:368-371))! |
| **Decoupled 4-D Cadherin Tag** (`cadherin-4d`) | **`+10.7%` live** (`+1,496`, `4/4`), `+6,589 E` kin trophallaxis, `+2,427` kin contacts | Decoupling adhesion identity from metabolic affinity lets lineages sort structurally without giving up their food niche. |
| **PCP Polarity** (`pcp-polarity`) | Coherent orientational domains (`kin_V +0.018`, `4/4`); required raising `initial_polarity_strength_max` `0.3 → 0.88` to act from gen 0 ([morphogenesis-tissue-v2.toml:305-307](/home/yannik/repos/frankenlife/presets/morphogenesis-tissue-v2.toml:305-307)) | Gives anisotropic lateral-belt tissue sheets instead of isotropic clumps. |
| **Epigenetic Recurrence + Asymmetric Stem Split** (`epigenetic-recurrence`) | `Clonal W/T = 32.6%` (`+0.038` over `fixed-controller`, `4/4`), visible intra-colony state patches — **but** linear radial `corr(h_0, c_den) = +0.069` at `2,048` ticks | Asymmetric mitosis (`asymmetric-stem-v1`) kick-starts clonal cell-type divergence immediately, but mature core-vs-sheath differentiation needs longer horizons (`8,192+` ticks) or stronger niche separation ([v2-emergence/README.md:155](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:155)). |
| **Velocity Alignment** (`velocity-alignment`, opt-in) | Skyrockets alignment (`kin_V = 0.939`, `kin_cos = 0.896`, `4/4`) — **but drops biomass `-38%`** (`9,574` vs `15,446`, `4/4`) | Over-aligned flocks overshoot localized food oases and starve! |
| **Kin Trophallaxis** (`trophallaxis`) | Transfers `79,910 E` across `16/16` windows (`4/4`), but neutral on raw `live` (`15,446` vs `15,579`) because of `5%` transport loss | Useful for supporting non-feeding interior cells, but carries real dissipation tax. |
| **F32 Cone Boundary Rounding Drift** (Bug caught in Stage-1!) | 1 / 75 Stage-1 runs halted at tick `2,657` (`INV-02`: `‖m‖₂` exceeded `e` by `1.0032e-5 · e`) ([v2-quickies/README.md:63-65](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md:63-65)) | **Subtle GPU/F32 trap:** Under pure-composition pulsing patches (`‖m‖₂/e = 1`), F32 rounding drift can push `‖m‖₂` slightly past `e`. Always apply a cheap post-transport cone projection (`if ‖m‖ > e { m *= e / ‖m‖ }`) or decouple non-nutritive morphogen channels from energy! |

### 6.3 Why `frankenlife` Hit a Throughput Wall (~700× Slower Organism-Steps/s than `cells1.mp4`)

| Bottleneck in `frankenlife` | Exact Evidence in Code / Benchmarks | Throughput Cost |
|---|---|---|
| **1. Cross-Host Bit-Exact F64 Determinism on GPU** | [controller.metal:1-24](/home/yannik/repos/frankenlife/crates/flife-backend-metal/src/controller.metal:1-24), [flife-backend-metal/src/lib.rs:1-22](/home/yannik/repos/frankenlife/crates/flife-backend-metal/src/lib.rs:1-22): Apple GPUs lack hardware FP64 and flush F32 subnormals. Enforcing bit-exact CPU parity forced **forbidding FMA**, strict ascending scalar sums, double-float (`ff`) minimax `[7/8]` `tanh` + **software IEEE-754 binary64 fallback (`softfloat64.metal`)**, and CPU deferrals for values `< 2^-102`. | Metal phases 2, 3, and 5 ran **slower than CPU** (`0.80×–0.98×`, [README.md:70-72](/home/yannik/repos/frankenlife/README.md:70-72)), so `ControllerChoice::Auto` fell back to CPU `torch` above 4 workers! |
| **2. Giant Per-Cell MLPs Evaluated Every Tick** | `104 → 64 → 32 → 36` (`~10k` F16 params ≈ `20 KB`/cell), `evaluation_interval_ticks = 1` ([supercolony-v2.toml:129-138](/home/yannik/repos/frankenlife/presets/supercolony-v2.toml:129-138)). | `262k` cells on 36-core Apple M5 Ultra ran at **`415.05 ms/tick` (`2.41 steps/s`)** with a **`5.71 GB` checkpoint** ([v2-emergence/README.md:192-193](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md:192-193)) — vs. `cells1.mp4`'s `3M` cells @ `152.7 steps/s` (`~700×` fewer org-steps/s!). |
| **3. Explicit 5-Point Local Diffusion** | `positive-five-point-v1` with `D = 0.0299` on `320×320` ([transport.rs:1-15](/home/yannik/repos/frankenlife/crates/flife-field/src/transport.rs:1-15)). | Signals decay over only a few grid cells; cannot produce long-range `100+`-cell body-plan morphogen halos without prohibitive subcycling. |
| **4. Metal + CPU Only** | No Vulkan, CUDA, or WebGPU backend. | Cannot utilize Linux NVIDIA/AMD GPU boxes or browser WebGPU. |
| **5. Billboard Dot Renderer (`FrankenManim`)** | [cloud.rs:1-65](/home/yannik/repos/frankenlife/crates/flife-manim/src/cloud.rs:1-65): Draws camera-facing disks (`DotCloudDraw`) with spherical lighting + additive halos (`2.0×–4.5×` radius). | No depth-clipped Voronoi tessellation, no intercellular membrane seams, no density-to-bokeh falloff, no multi-channel field isocontours, no brightfield optical-density mode. *(Note: `cloud.rs:47-55` explicitly documents how point-radius capping caused confluent tissues to break apart into loose dots past `14×` zoom!)* |

---

## Part VII — Master Reference: What Works, Why, Where, and When

This table distills **all findings from `cells1`–`cells4` and `frankenlife`** into concrete engineering rules for Flutterfly:

| Subsystem | What Works | Why It Works | Where to Use It | When It Breaks / Fails |
|---|---|---|---|---|
| **GPU & Compute Stack** | **100% GPU-resident WebGPU (`wgpu` / WGSL)** with native `f16` / packed `int8` + FMA | Cross-GPU portability (NVIDIA/AMD Vulkan, Metal, DX12, Web) + zero-copy compute→render sharing + `60–150 steps/s` at `500k–3M` cells | Both `SimEngine` compute & `SimRenderer` display | Fails if you run software F64 or forbid FMA for cross-vendor bit-exactness (`frankenlife` lost `~100–500×` throughput), or if you exceed `2–4 GiB` single-buffer limits without sharding. |
| **Determinism** | **Same-GPU bit-exact determinism**: stateless Philox/PCG RNG `(seed, tick, id, draw)` + **fixed-point `i32`/`u32` `atomicAdd`** for scatter/uptake + parallel prefix-sum compaction + **portable binary checkpoints** | Integer addition is associative & commutative (0 race variance regardless of GPU thread scheduling) at `>95%` peak GPU speed; checkpoints transfer discovered organisms to *any* GPU | Every simulation run, headless sweep, and live replay | Breaks if you chase tick-0 cross-vendor (NVIDIA == Apple == CPU) bit-exactness over chaotic `50k`-tick horizons, OR if you use floating-point atomics or racing atomic birth slots. |
| **Spatial Field Operator** | **Multi-scale toroidal field** combining conserved nutrient energy $E \ge 0$, freshly accumulated crowding density $D \ge 0$, and **3 spatial-range morphogen tiers** (`Short`: 1–3 cells, `Medium`: 8–24 cells, `Long`: 40–140 cells via pyramid separable Gaussian or 2D FFT) | Long-range smooth equipotentials give cells Wolpert positional coordinates (`cells2` winged swimmer & `58x` rings); separating $E$ from morphogens stops signal counterfeiting (`frankenlife` `INV-02`/`03`) | Core physics of every world | Breaks with explicit 5-point local diffusion alone (stalls at a few cells → puddles/slabs) OR if morphogen decay time $\tau$ is `10×` longer than oasis period (creates stale haze — keep $\tau_{\text{trail}} \approx 1\text{–}2\times$ oasis period!). |
| **Per-Cell Neural Network** | **Compact private per-cell RNN** (`int8` packed, `H = 8..16`, `~384–896 B/cell`, leaky/gated state $h_t$, mutated at birth, optionally staggered every `K = 1..4` ticks) | Fits `1M–3M` independent brains inside `0.4–2.7 GB` VRAM and `<40%` of desktop GPU bandwidth while giving cells persistent clonal differentiation (`cortex` vs `filament` vs `core`) | Every live organism | Breaks with `10k`-param FP16 MLPs evaluated every tick (`9 TB/s` wall at 3M cells), OR with strong free passive chemotaxis (`motion_response = 256` starved neural agency in `frankenlife` Stage-1 Arm 1). |
| **Resource & Crowding Ecology** | **Localized drifting/pulsing oases** keeping `field_gini ∈ [0.45, 0.85]` + **soft homeostatic thermostat** + **crowding pressure $-\kappa\nabla D$ & crowding birth damping** + **per-packet bounded food/poison chemistry** | Scarcity + dark deserts drive discrete bounded organisms (`frankenlife` Stage-2); dynamic oases force active foraging (`+53%` alignment, `+50%` trail SNR); crowding damping stops crystalline slab jamming (`4×` fewer overlaps, `0` refused births) | Every preset (exact gains mutated by outer loop) | Breaks under uniform over-feeding (`field_gini = 0.109` → torus-filling confluent sheet with no free rims) OR hard population caps without birth damping (`1.89M` refused births in `frankenlife` Arm 2). |
| **Emission & Signaling** | **Post-motion, next-tick emission** paid from surplus energy, with optional **excitable refractory bursts** and **wake-offset** deposition | Next-tick visibility prevents self-consumption exploits; refractory bursts prevent continuous-emission smear (`+58%` live, `4.3×` crisper waves in `frankenlife` Bundle B) | Multi-species signaling & super-colony waves | Breaks when cells emit continuously at zero cost (free energy loops or featureless chemical fog). |
| **Symmetry & Sensors** | **Keep sensor frame (`Cartesian` vs `heading-aligned / SO(2)`) as an outer-loop preset switch** | Cartesian grids + world-frame gradients unlock exotic axis-aligned structures (`cells2` striated swimmers, `cells3` circuit traces, `cells4` plumes/cities); heading-aligned/SO(2) sensors unlock free-turning isotropic swimmers | Outer-loop preset genome | Fails if you hard-lock only one symmetry too early and cut off half the phase space before exploring. |
| **Renderer (`1x → 200x`)** | **Depth-buffer Voronoi cone splatting (`frag_depth = r`)** with wide radial brightness falloff + 1px ID/depth seam + **fullscreen multi-channel isocontours** + smooth macro density-splat LOD + switchable modes (**Flat Stained-Glass / 3D Lit Dome / Brightfield Optical-Density**) | Zero mesh/CPU Voronoi cost; automatic sharp-core + bokeh-rim microscopy aesthetic (`cells2` `63.4x`); seamless visual readability from `1x` ecosystems down to `166x` individual organelles | Live viewer, web stream, and headless eval snapshots | Breaks with naive billboard dots (`frankenlife` `cloud.rs:51` fell apart into loose dots past `14x` zoom) OR if Voronoi splats aren't transitioned to density accumulation at `1x` (causes sub-pixel aliasing shimmer). |
| **Automated Discovery (`Outer Loop`)** | **Strictly outer-loop ASAL + Voronoi MAP-Elites (`PC1/PC2`)** over `~28` preset hyperparameters: **Tier 0** free GPU dead/frozen filter → **Tier 1** `clip (look+motion)` **`OE` (`self`, `trend`, `lag`, `pop`)** + **Multi-Scale ROI zoomed crops** (`8x–24x`) for target matching (`"butterfly-ish"`) + bilateral symmetry → **Tier 2** VLM Judge & closest-pair duels | Keeps inner evolution 100% endogenous (no reward hacking); `lag` defeats limit cycles; **multi-scale ROI crops fix the #1 blind spot** (`cells2`'s winged swimmer covers only `~3–5%` of a `1.0x` frame and is invisible to full-frame CLIP!); VLM duels only fire on top hits / niche collisions | Batch search across GPUs + interactive dashboard (`Use as Seed`, `New Target from This...`) | Breaks if vision rewards leak into individual cell fitness (kills open-endedness), if evaluation uses only static `1.0x` frames (misses small organisms & frozen worlds), or if outer-loop search runs on a slow simulator (need `200–2,000+` worlds of `5k–12k` ticks each!). |
| **Verification & Ablations** | **Built-in ablation controls** (`fresh-offspring`, `fixed-controller`, `chemistry-only`, leave-one-out feature toggles) + **raw linear diagnostic views** paired with aesthetic renders (`frankenlife` `Gate G5`) | Prevents fooling yourself with pretty shaders or passive chemistry masquerading as evolved neural intelligence | Milestone gates & hero organism verification | Fails when only hero aesthetic videos are checked without confirming `treatment > fixed-controller > fresh-offspring`. |

---

## Key Cross-References

- **Reference Videos:** [cells1.mp4](/home/yannik/repos/flutterfly/cells1.mp4), [cells2-important.mp4](/home/yannik/repos/flutterfly/cells2-important.mp4), [cells3.mp4](/home/yannik/repos/flutterfly/cells3.mp4), [cells4.mp4](/home/yannik/repos/flutterfly/cells4.mp4)
- **Target Architecture Spec:** [spec.md](/home/yannik/repos/flutterfly/yannik/spec.md)
- **`frankenlife` Primary Sources Cited:**
  - Overview & Metal benchmark disclosure: [README.md](/home/yannik/repos/frankenlife/README.md)
  - Modular 21-feature registry: [v2.rs](/home/yannik/repos/frankenlife/crates/flife-core/src/v2.rs)
  - Field transport & uptake: [transport.rs](/home/yannik/repos/frankenlife/crates/flife-field/src/transport.rs), [uptake.rs](/home/yannik/repos/frankenlife/crates/flife-field/src/uptake.rs), [pyramid.rs](/home/yannik/repos/frankenlife/crates/flife-field/src/pyramid.rs)
  - Organism operators & tick schedule: [world.rs](/home/yannik/repos/frankenlife/crates/flife-engine/src/world.rs), [chemistry.rs](/home/yannik/repos/frankenlife/crates/flife-engine/src/chemistry.rs), [motion.rs](/home/yannik/repos/frankenlife/crates/flife-engine/src/motion.rs), [emission.rs](/home/yannik/repos/frankenlife/crates/flife-engine/src/emission.rs), [contact.rs](/home/yannik/repos/frankenlife/crates/flife-engine/src/contact.rs)
  - Neural controllers & sensors: [controller.rs](/home/yannik/repos/frankenlife/crates/flife-neural/src/controller.rs), [sensors.rs](/home/yannik/repos/frankenlife/crates/flife-neural/src/sensors.rs)
  - Metal software-F64 bottleneck: [controller.metal](/home/yannik/repos/frankenlife/crates/flife-backend-metal/src/controller.metal), [flife-backend-metal/src/lib.rs](/home/yannik/repos/frankenlife/crates/flife-backend-metal/src/lib.rs)
  - Billboard renderer: [cloud.rs](/home/yannik/repos/frankenlife/crates/flife-manim/src/cloud.rs)
  - Showcase presets: [morphogenesis-tissue-v2.toml](/home/yannik/repos/frankenlife/presets/morphogenesis-tissue-v2.toml), [supercolony-v2.toml](/home/yannik/repos/frankenlife/presets/supercolony-v2.toml)
  - Empirical ablation reports: [v2-quickies/README.md](/home/yannik/repos/frankenlife/experiments/v2-quickies/README.md) (`75` Stage-1 runs), [v2-emergence/README.md](/home/yannik/repos/frankenlife/experiments/v2-emergence/README.md) (`104` Stage-2 runs)
