I ran a second Fable agent at medium effort, this time with `yannik` as the reference against Maxim's sim. Below is what it reported. I haven't checked its claims myself. It only read the code and ran nothing, so the performance point is inferred, not measured.

## Verdict

**Same ideas, executed differently.** Maxim's default ("Development" preset) copies the reference's motion, lifecycle and identity constants closely. But it leaves out three things and starts its networks about 4× weaker, so it won't reproduce the reference's organism-forming regime:
- **quorum-gated feeding** (the energy rule)
- **identity adhesion**
- **the shared flow field**

This lines up with Maxim's own setup:
- Many of Maxim's flags were modelled on `yannik`.
- His reference runner, `maxim/FLUTTER/reference/`, links `yannik` at commit `cb3da3b`.
- His doc `REFERENCE_FIDELITY.md` still describes an older version of the reference controller.

## Architecture in brief

| | yannik | Maxim |
|---|---|---|
| Fields | Float textures in 3 tiers (G, G/2, G/8): nutrient, density, momentum, 8 morphogens, corpses, identity fields Z0–Z3 | Integer lanes in one buffer, 3 tiers |
| Genome | 1–16 shared genomes, never mutated in-sim; evolution happens in an outer CPU search | Private mutating per-cell genomes by default, or a frozen bank (the launch default uses one frozen genome) |
| Controller | 56 inputs → H tanh neurons → 40 outputs, unrolled vec4 code | 51 field inputs + 16 identity → H → 18 outputs, plus 24 extra under a flag |
| Tick | Single fused pass | Up to 11 passes |
| Cell record | 64 B | 392 B |

What Maxim actually runs depends on how it's launched:
- **Bare binary:** none of the reference-style flags are on.
- **App launch default:** the Development preset, which turns on the reference-style controller and lifecycle, cubic sampling and tanh.
- **"Coupled" preset:** adds quorum metabolism, the corpse field, two-sided (bilateral) sensing, the population thermostat and PI population control.

## Feature comparison (Maxim's launch default)

- **Copied faithfully:**
  - persistent identity (16 values with the same rate, dead zone and output mapping)
  - per-neuron leak and tanh
  - Michaelis-Menten uptake
  - steric repulsion constants
  - the turnover formula
  - 65% of energy returned on death
  - bicubic sampling
  - daughter noise levels
- **Same idea, executed differently:**
  - integer fields
  - diffusion about 4–7× weaker per tick
  - decay: 3 lifetimes instead of 8 rates
  - medium density lags behind moving groups
  - raw gradients instead of normalised ones
  - costs: no age factor, and movement is charged on speed rather than effort
  - births allocated by hashed slots, so some can be dropped
  - random numbers keyed by slot rather than by a stable cell id
- **Missing in Maxim:**
  - identity fields and adhesion (so no tissue sorting)
  - neighbourhood-identity inputs
  - momentum deposit and polarity relaxing toward the flow
  - clonal-pocket initial layout
- **Missing by default (only in the Coupled preset):**
  - quorum-gated energy conversion
  - corpse field
  - thermostat
  - PI population control
  - bilateral sensing
- **Other differences:**
  - initial weight std is 0.28 vs 1.12
  - initial nutrient is about 0.03 vs 1.0
  - hidden state starts at zero instead of with noise
- **Extra in Maxim:**
  - in-sim mutation with private genomes
  - 4 mutating trait genes
  - immigration and reserve donation
  - staggered controller updates
  - A/B/C matched worlds

## What changes the dynamics most

1. **No quorum feeding.** Every cell earns energy everywhere, so expect even lawns of cells instead of separate bodies with empty space between them.
2. **Weaker networks.** Random genomes sit near the linear regime, so there's less spontaneous differentiation and identity switching.
3. **No adhesion.** Identity only affects a cell's own outputs, so tissues can't sort.
4. **No shared flow field.** Groups of cells don't get a collective body axis.
5. **Different energy pressure.** The world starts nearly empty of nutrient, has no thermostat, and the cost model is different.
6. **Weaker population control.** Proportional only and a tick late, with droppable births and slot-dependent randomness.
7. **Slower per cell.** Records are 6× bigger, there are 11 passes per tick, and channels are sampled one at a time. In private-genome mode each cell also carries about 11.6 KB of weights.

Compared with the first run against `yannik_singlecell`, Maxim's sim tracks `yannik` more closely. The gaps are now a few specific mechanisms rather than whole subsystems.