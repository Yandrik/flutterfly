I picked out the core sim files on both sides and gave them to a Fable agent at medium effort, with `yannik_singlecell` as the reference. Below is its report as it returned it. I haven't checked its claims myself. It only read the code and ran nothing, so its speed claims are inferred from the source, not measured.

**Files compared**
- **yannik_singlecell:** `crates/sim-core/src/{engine.rs, engine/rewind.rs, config.rs, layout.rs, rnn.rs}` plus the sim shaders (`cell_sense_rnn`, `cell_uptake_demand`, `feeding`, `field_step`, `field_resolve`, `lifecycle_scan`, `lifecycle_apply`, `macro_lod`).
- **maxim:** `FLUTTER/src/{main.rs, sim.wgsl, ecology.wgsl, live.wgsl, telemetry.wgsl, bank.rs, checkpoint.rs}`.

## Verdict

**Same core ideas, executed very differently.** Out of the box ("Development" preset), Maxim's sim isn't an evolving single-cell ecology at all:
- There's **no mutation, no starvation and no quorum feeding**.
- **Food pellets, predation and built-in flow alignment are missing**.
- It's **much heavier per cell**.

Two things you need to read the rest:
- **`maxim/FLUTTER/reference/src/main.rs` is not a CPU reference.** It's a thin runner that links `yannik/crates/sim-core` (pinned at `cb3da3b`) and streams it to Maxim's viewer.
- **Most of Maxim's matching features are compile-time flags that default to off** (`sim.wgsl:1-21`, patched in at `main.rs:518-548`). Several are modelled on `yannik/`, the developmental variant, not on `yannik_singlecell`. So what Maxim actually does depends heavily on the preset (`tools/config.py:160-198`).

## Architecture in brief

| | yannik_singlecell | Maxim |
|---|---|---|
| Fields | 3 float texture sets at G, G/2, G/8 (nutrient, density, momentum, 8 morphogens, corpses) | One i32 buffer with 16 lanes per texel; the coarse grids are appended to it; 1024 units ≈ 1 energy |
| Cell record | 64 B | 392 B (168 B compact) |
| Genome | int8, 416 B at H8 | f32, 2584 B at H8 |
| Controller | 24 inputs → H leaky-tanh neurons (heritable leak) → 16 outputs | 51 inputs → H → 18 outputs, softsign |
| Tick | Single pass, up to 16 ticks per submission | Up to 11 passes, 1 tick per submission by default |
| Default scale | 512² grid, 100k cells | 128² grid, ~2.8k cells, shared frozen genome |

## Feature comparison

- **Same idea, executed differently:**
  - The three-scale fields.
  - Diffusion: Maxim uses an integer 5-point flux, which spreads much more slowly and rounds small values away.
  - Decay: coarser in Maxim.
  - Energy sources: Maxim has no thermostat by default.
  - Bicubic sampling: optional in Maxim and needs far more reads.
  - Uptake.
  - Metabolism costs.
  - Crowding repulsion.
  - Division: Maxim uses hashed slots, so births get lost when the target slot is taken.
  - Mutation: off by default in Maxim.
  - Checkpoints: Maxim has no rewind.
- **Missing in Maxim (at least by default):**
  - Food pellets and predation (`feeding.wgsl`).
  - Momentum field and polarity alignment to local flow.
  - Quorum-gated energy conversion.
  - Corpse field and lysis.
  - Density-preference force (strength 0).
- **Extra in Maxim:**
  - 13 signal channels plus a reserve channel.
  - 16 persistent identity lanes.
  - Immigration and reserve donation.
  - Staggered controller updates.
  - A/B/C twin worlds.
  - Genome banks and cohorts.
  - A population feedback controller.
- **Different by design:**
  - Density sensing is a tick old in Maxim.
  - Maxim's controller gets no age or net-energy input, and can reuse emission outputs as steering gains.
  - Death can come from a random turnover draw, not just starvation.
  - Random numbers are keyed by slot index, not by a stable cell id.

## What changes the dynamics most

1. **No evolution by default.** There's one frozen genome, and `spawn` returns before copying weights (`sim.wgsl:777`). Only the "Evolution" preset brings back private mutating genomes.
2. **Cells can't starve by default.** With turnover on, the starvation branch is skipped (`sim.wgsl:652`). Population is held up by a feedback term, not by the energy budget.
3. **No quorum pressure.** A lone cell isn't penalised unless you use the "Coupled" preset, so cells have no metabolic reason to form bodies.
4. **No built-in cohesion or alignment.** Any structure has to come entirely from the controller.
5. **Laggier, shorter-range signals.** Density is a tick old, and the weak integer diffusion with rounding changes how faint signals behave.
6. **Births get lost near capacity.** Lower slot indices win ties, and because random numbers follow slot layout, one extra death changes later births.
7. **Genomes aren't interchangeable.** The two controllers take different inputs and give different outputs.
8. **Slower per cell.** Records are 6× bigger, genomes are float, sampling reads every channel separately, and there are 11 passes per tick. Maxim also tops out at 1M slots, against 4.19M in yannik_singlecell.

I can ask the agent follow-ups. One that might be worth asking: how close Maxim's "Evolution" or "Coupled" preset gets, since most of the gap is in the defaults.