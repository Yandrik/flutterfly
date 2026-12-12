> **Historical release notes.** See [current integration](INTEGRATION.md) and [hardware verification](BASELINE_BENCHMARKS.md) for the updated engine, checkpoint support and measured results.

# Engine contract — 0.14

## Baseline and scope

This checkpoint extends FLUTTER 0.13 (Structural Field Ecology). The original Fraser Price implementation remains unpublished; this is an independent experimental field-only model. The architecture is informed by the supplied findings and peer implementation, not a claim to reproduce their exact physics. No direct neighbor IDs, imposed bonds, fixed species, or cell-level fitness objective are introduced.

The committed state remains GPU-resident. Each cell has private heritable recurrent weights (8/16/32/64 hidden units; 642/1394/3282/8594 weights), four ecological genes, energy, age, identity, velocity and persistent orientation. Sixteen environmental channels carry external energy, density, thirteen signed signals and reserve energy. The last two signed signals can carry a directional vector. Reproduction, mutation, density preference, chemical-dependent conversion, age costs, CIC uptake, immigration, polar response and existing delayed intervention retain the 0.12 rules. Mutation budget is still an expected number of changes, not a fixed count. Default hidden width is eight; the legacy preset preserves the previous width.

## Native field layout (retained from 0.13)

`native_fields=1` uses separate actual spatial grids with a shared buffer binding. Require G divisible by eight. On the GPU, old/mid field buffers and integer reduction buffers are laid out in three consecutive ranges:

| Grid | Offset in texels | Physical spacing | Channels |
|---|---:|---:|---|
| Fine G×G | 0 | 1 | external energy, population density, reserve, S1–S4, polar pair S12/S13 if enabled |
| Medium (G/2)² | G² | 2 | S5–S9, medium density estimate in gradient-motor mode |
| Long (G/8)² | G²+(G/2)² | 8 | S10–S11, plus S12–S13 when scalar mode is selected |

The old/mid texel record still has 16 i32 lanes (64 B); the accumulator still has 20 atomic lanes (80 B). This preserves the binding structure and avoids extra storage bindings. Unused coarse lanes are allocated but not used. Total field storage increases by 26.5625% compared with the original fine grid. This is a deliberately simple first layout, not yet a compact per-channel layout.

### Transport and sampling

A signal is deposited into its native grid using CIC (four-point integer partition) when enabled, or one native bin otherwise. Divide positions by the level spacing before determining texel coordinates, and wrap on that level. Signed mass partitions sum to the original emission amount; the existing emission energy cost is unchanged. Coarse values represent integrated signal mass, not concentration.

For native medium/long grid value v, with D = max(8, signal_diff), conservative diffusion is:

    z = v - 4*trunc(v/D) + sum(trunc(neighbor/D))

on four periodic neighbors. Signed sum is conserved prior to decay and clipping. Lifetime divisors are 3*signal_decay and 8*signal_decay respectively; decay removes ceil(abs(z)/lifetime) towards zero. Clipping is at ±8192*spacing², so the bound is area-normalized. Fine scalar signals retain local transport and their native-mode decay; the vector field stays fine with its own lifetime. The legacy solver is still selectable and uses the previous dyadic or separable filters. Native mode does not use either old transport toggle.

Neural observations use bilinear concentration (coarse mass divided by spacing²; normalized and clamped as in 0.12). Gradients divide by the physical spacing, not just texel spacing. Resource accounting remains fine-grid only; signal mass is not an additional energy resource. This is not a reaction–diffusion solver, Gaussian pyramid, spectral solver, or true physical extracellular matrix.

### Scheduling and determinism

Clear the entire allocation; diffuse fine and native coarse ranges, then run existing propose/settle/birth/immigration/density/finalize passes. Native mode skips the old horizontal and vertical blur passes. The fine display reconstruction for coarse channels runs only before analytical snapshots, not every simulation tick. It is not used by the simulation. Exact state comparisons hash/read the entire committed storage (including native grids), while the display receives the reconstructed fine field channels. The packed FLV1 48-byte live-cell stream is unchanged. Position interventions rebuild fine density only, preserving chemicals.

A/C matching does not compare genomes at every tick; the final genome check remains separate. GPU cross-adapter reproducibility still needs measurement. The new solver is an experimental change in the ecology and is not expected to reproduce trajectories from 0.12. To reproduce an older configuration, set native_fields=0; missing fields in an old imported config default to this legacy value.

## 0.14 ecology changes

The main preset enables `sensor_frame=3`: local field values and analytical gradients, rotated into a persistent heading frame (including sensed velocity). The motor combines signed thrust with signed relative gradients of external energy, density and three scalar signals. The relative-gradient vector is g = gradient/(0.08 + abs(value)), compressed as g/(1+length(g)). Velocity is damped by 0.68 with bounded motor contribution 0.19; a radial speed cap of 0.5 applies. Existing density preference, alignment and pressure remain optional. Outputs 7–10 also still drive corresponding chemical emissions: this deliberately reuses the 18-output architecture, rather than claiming independent motor and secretion controls. The v0.13 Cartesian motor remains available.

In native mode, the medium grid density lane sums four committed fine texels. The motor's density sensing/preference uses area-normalized medium density; it is an instantaneous downsample, not the peer's independently diffused density/momentum field. No direct neighbor search enters the physics. External resource decay removes ceil(v/lifetime) before replenishment when `resource_decay` is nonzero; this is dissipative energy loss, not a closed energy system. Zero disables it. `source_count=0` selects area-scaled hotspot count (3 at G=64, 12 at G=128, capped at 48). Radius stays in field units. `founder_mode=1` gives all initial agents identical weights and ecological genes, but independent positions, headings and founder IDs. Mutation and immigration remain available. This is a controlled initialization alternative, not a forced colony. Missing imported keys default to legacy resource decay off, fixed three sources and random founders.

Main defaults: eight neurons (642 FP32 neural weights), native fields, motor 3, neural evaluation every tick, 0.6 expected weight mutations per birth, ambient energy 2, resource lifetime divisor 192, supply 120, hotspot radius 6, immigration period 48, density preference strength 90, chemistry strength 65. These are hypotheses to test, not a demonstrated organism-producing regime. Peer reference differs in controller layout (416 packed INT8 weights), motor outputs, independently transported density/momentum, population regulation and scale. See ROADMAP.md.

## Rendering and observation

Read-only biological point view with finite optical support (default radius 0.65 field units, adjustable); seams appear only where optical disks overlap. The halo uses the chosen cell palette, fades smoothly, and has its own radius and intensity. Core radius scales linearly with magnification in biological mode and maps internal energy to optical size only; raw point mode is a separate debug view. Zoom 0.5–4096×, toroidal tiling at zoom-out, logarithmic slider and focus-cell view spanning three field units. Wrap lines are debug overlays, not walls.

Retained-neighbor overlay: bounded spatial hash and sampled pairs within 1.4 field units, same living identities observed across two distinct analytical snapshots. Draw only still-living pairs still within that distance, with a transverse fade and endpoint colors. It is not an attachment, force, signal transfer, or proof of cooperation; results depend on snapshot cadence and sampling caps. The actual occupancy measurement uses empty 4-field-unit-scale bins, with equal-count uniform baseline, independently of optical coverage. Empty pixels alone do not establish physical absence of material or membranes.

## Performance and scaling

The configured slot ceiling is 1,000,000. Adapter binding and free-memory limits still apply. Genome storage can use two FP32 bindings; cell, field, reduction, birth and live buffers must each fit one binding. H8 has a lossless 168-byte device cell record by default; H16's lossless 200-byte record is opt-in. Both reconstruct the canonical 392-byte cell and retain the 48-byte FLV1 live projection. GPU timestamp profiling and bounded asynchronous staging rings are available; see [PERFORMANCE.md](PERFORMANCE.md). The latest matched G128 run measured compact H8 +18.05% median throughput and compact H16 −8.00%; the prior run measured +15.71% and −9.17%. H16 remains opt-in. Scale-equivalent ecology is not guaranteed because source motion, population and other nonlinear processes change with the world.

## Source boundaries

`src/main.rs`: host, ABI and passes; `src/sim.wgsl`: simulation; `src/live.wgsl`: read-only live projection. `tools/config.py`: schema and all presets; `tools/launch.py`: validation, local API and lifecycle; `tools/discover.py`, `tools/study.py`, `tools/benchmark.py`: independent research tools. Browser source is separated into app.js, optics.js, morphology.js, style.css and index.html; the manager serves only the known assets and API routes. No stale standalone index.html copies are written into each run. The archived docs describe older releases only; their launch commands and mechanics may not be current.

## 0.15 transport

The 0.14 ecology contract above remains unchanged. See [PERFORMANCE.md](PERFORMANCE.md) for the host transport, sampling and recording changes.

## Historical 0.16 host and discovery changes

The original 0.16 checkpoint introduced same-adapter grouped copies and varied/fixed discovery seeds; its 32,768 software capacity and synchronous staging description are historical. Current readback rings, GPU layout, capacity, exact checkpoints and browser search-continuation details are documented in [PERFORMANCE.md](PERFORMANCE.md), [INTEGRATION.md](INTEGRATION.md) and [ROADMAP.md](ROADMAP.md).
