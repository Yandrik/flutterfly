# FLUTTER — Research dossier for human and coding agents

**Version:** 0.2 | **Date:** 2026-12-11 | **Status:** evidence register, not implementation authority  
**Project:** Strange Attractors / FLUTTER — Butterfly Effect hackathon  
**Companion:** `FLUTTER_Correction_and_Implementation_Plan_v0.2.md`

## 0. Read this first

The existing `FLUTTER_Work_Package_v0.1` describes a conventional lattice-based evolutionary simulation. That is no longer the intended core. The desired system is an independent, continuous-space artificial-life experiment inspired by Fraser Price's public neural-particle demonstrations. Individual neural controllers, field-only ecological coupling, mutation and energy-dependent persistence are the key features. The hackathon's contribution is controlled branching of the same world to show sensitivity to microscopic changes.

This dossier distinguishes **creator-reported evidence**, **third-party references**, **derived calculations**, and **our hypotheses**. It is not a recovered implementation, a claim of numerical parity, or an instruction to access private code. The companion plan is the proposed engineering authority, subject to the implementation owner's review. Do not treat unverified media, suggested equations or capacity estimates as confirmed facts.

## 1. Evidence and provenance

Access date: 2026-12-11. X itself and some mirrors failed to load. Creator statements below were checked via publicly indexed mirrors; they remain self-reported rather than independently benchmarked. A mirror of a post is not a second independent source. Source IDs in this file are local references with durable URLs, not chat-only citations.

| ID | Status | Finding | Scope / limit |
|---|---|---|---|
| E01 | User-provided; media inaccessible | Target X post: https://x.com/fraserpricee/status/2130338573597671604 | Neither direct page nor attempted mirror yielded playable footage. No frame-level observations can be attributed to it. |
| E02 | Creator-reported; checked | Agents have continuous positions over a multichannel spatial field; interaction is exclusively mediated by reading, taking from and depositing into that field. Earlier example: 1k × 1k × 32. | November 7 description; not a verified December configuration. 1k is not necessarily 1024. [S1] |
| E03 | Creator-reported; checked | Neural-Kimchi-4B used about 400k distinct randomly mutated neural networks, roughly 10k parameters each, without conventional training. | November example; 4B aggregate parameters is arithmetic, not an LLM. [S2, S7] |
| E04 | Creator-reported; checked | December example: about 3M cells, recurrent controllers averaging 20k parameters, around 60B total; four RTX PRO GPUs; about 13 minutes elapsed. | No tick count, precision, peak/live population distinction, phase timings, or exact speed comparison disclosed in the scale post. [S3] |
| E05 | Creator-reported; checked | Energy availability controls persistence, with random spawning, division with inherited mutations, and death on exhaustion. No explicit fitness score was reported. | Exact spawning schedule, division trigger, energy accounting, and mutation distribution are unknown. [S3, S4] |
| E06 | Creator-reported; checked | Fish-like multicellular forms are described as emerging rather than being encoded; another environment produces mold-like patterns and reportedly plateaus quickly. | Claim of emergence is from the author, not a verified morphology measurement. The mold demonstration reportedly includes deliberate removal of lineages; do not treat that run as an untouched control. [S3, S5] |
| E07 | Creator-reported; checked | Detailed implementation was intentionally withheld while work is ongoing; author indicated intent to release eventually. | No official complete source repository or technical paper located in this search; not proof none exists. Respect publication boundaries. [S6] |
| E08 | Creator-reported; secondary context | A separate homelab post mentions four RTX PRO 6000 Max-Q cards, a Threadripper 9960X and 64 GB system RAM. | The Dec 7 scale post only says RTX PRO. Do not assume the exact same configuration or clock/power settings for every run. [S8] |

### Source links for the creator

- **S1 — field architecture, Nov 7:** [Original](https://x.com/fraserpricee/status/2119044972389216331) / [indexed mirror](https://xitter.gq/fraserpricee/status/2119044972389216331). The earlier description was also embedded in the Dec 5 reply S6.
- **S2 — Neural-Kimchi-4B, Nov 6:** [indexed repost](https://teapawt.org/preprintpigeon/reposts), search for `Neural-Kimchi-4B`; corroborating independent project README S7. Direct original post ID not established here.
- **S3 — scale and mold context, Dec 7:** [Original](https://x.com/fraserpricee/status/2130072333356577007) / [indexed mirror](https://www.xitter.cf/fraserpricee/status/2130072333356577007).
- **S4 — energy, division, mutation, Dec 6:** [Original](https://x.com/fraserpricee/status/2129587053880840255) / [mirror](https://teapawt.org/fraserpricee/status/2129587053880840255).
- **S5 — fish-like emergence:** [indexed creator timeline](https://www.nitter.cf/fraserpricee), search for the Dec 7 explanation of evolutionary simulation; [alternate mirror](https://teapawt.org/fraserpricee). Earlier chat identified [this candidate post](https://x.com/fraserpricee/status/2129943442667262031); direct video/page was not confirmed in this pass.
- **S6 — disclosure status, Dec 5:** [Original](https://x.com/fraserpricee/status/2129190124231532749) / [mirror](https://xitter.gq/fraserpricee/status/2129190124231532749).
- **S7 — independent project, not creator source:** https://github.com/Dicklesworthstone/frankenlife
- **S8 — separate hardware disclosure:** [indexed replies](https://xitter.gq/fraserpricee/with_replies?cursor=DAAHCgABHY-O9Jb___ELAAIAAAATMjEyOTYxMTQ3ODMyMzg3MTg1MAgAAwAAAAIAAA); search for `homelab`. Not a run manifest.

Other candidate original links collected in the preceding discussion, **not individually reverified** here: [Nov 29 scale](https://x.com/fraserpricee/status/2127165834611372212), [Dec 7 behavior coloring](https://x.com/fraserpricee/status/2130012477933179139), [Dec 7 mold clip](https://x.com/fraserpricee/status/2130072330957201503). Use as follow-up leads, not authoritative parameter sources.

## 2. Architectural reading of the public evidence

A useful abstract model is a collection of continuous-position agents with independent controller parameters and recurrent state, living in a shared discretized tensor. Each step, local observations enter the controller, and controller actions influence subsequent position, energy and local field state. Birth copies parameters with mutation; death removes an agent. The field carries the effects of other agents. Ecological outcomes are selected indirectly through differential persistence and reproduction, not an external training loss.

This description is an interpretation of E02–E06, not an exact tick algorithm. The discrete **field grid** is not a discrete **agent occupancy lattice**. Multiple agents may occupy a grid region in our proposed model; whether Fraser limits crowding in some other way is unknown.

```text
        local field observation
                 |
                 v
 continuous agent [weights + recurrent state]
                 |
                 v
   bounded movement / resource / field actions
                 |
                 v
        shared spatial field
                 |
            local feedback
```

The minimum fidelity criterion is primitive-level similarity: independent neural genomes, field-mediated effects, no direct pairwise interactions, endogenous selection. Reproducing a specific organism morphology is an experimental goal, not a feature that may be drawn or forced into existence.

### Unknowns — do not silently fill these in as creator facts

- Exact input sensors, orientation, sample locations, gradients, receptive-field size and field interpolation.
- Field channel semantics, sign constraints, transport, decay, replenishment, conservation, and treatment of density.
- RNN topology, recurrent update rate, activations, parameter precision, initial distribution and genotype sharing policy.
- Actuator semantics, motion dynamics, maximum speed, boundaries and whether any mechanical effects are represented indirectly through fields.
- Birth admission, spawning policy, mutation magnitude/rate, offspring placement and inheritance of hidden state.
- Energy sources/sinks, death recycling, local contention, saturation and numerical integration.
- GPU kernel design, training/inference schedule, time step, number of ticks, visualization algorithm and exact source video playback speed.
- Whether reported forms reproduce as coordinated multicellular units versus merely being persistent moving clusters; no formal multicellularity claim is independently established.

## 3. Public research references (independent, not confirmed creator citations)

The search did not establish that Fraser cited these projects. They are relevant literature and design precedents identified independently. A public URL is not a license grant; verify applicable license and hackathon reuse rules before importing anything.

| Reference | What to learn | What not to assume |
|---|---|---|
| FrankenLife [repository](https://github.com/Dicklesworthstone/frankenlife) | Independently inspired by Neural-Kimchi; per-agent neural ecology, deterministic field accounting and branching as design concepts. | Not Fraser's code; reported running implementation is much smaller than its ambitions; Metal-oriented portions are not a ready ROCm backend. Custom license rider, see below. |
| Coralai — Barbieux [paper](https://arxiv.org/abs/2406.09654), [repo](https://github.com/aidanbx/coralai) | Intrinsic evolution of neural cellular automata on a shared substrate; ecology and resource constraints. | Discrete grid/NEAT-style approach is not the target continuous-particle architecture. |
| Particle Lenia — Mordvintsev et al. [article, notebook and demos](https://google-research.github.io/self-organising-systems/particle-lenia/) | Continuous particle dynamics, self-organized motile shapes, energy formulations; useful visual and conceptual reference. | Different update mechanism; no evidence its exact potentials underlie Fraser's work. |
| ALIEN [project](https://www.alien-project.org/), [upstream repository](https://github.com/chrxh/alien) | GPU artificial-life visualization, inspection, zooming, neural cells and emergent evolutionary experiments. | Has explicit bonds and cell types. Site reports AMD HIP/SCALE source build options and experimental AMD installer; do not assume compatibility on our machine. |
| Sakana AI / Luke Darlow — Digital Ecosystems [interactive project](https://pub.sakana.ai/digital-ecosystem/), [repo](https://github.com/SakanaAI/digital-ecosystem) | Checkpointing, branching, interactive parameter steering and edge-of-chaos exploration. | Uses gradient learning, unlike mutation-only FLUTTER. |
| Jain et al. — Self-Replicating Neural Cellular Automata [preprint](https://arxiv.org/abs/2609.19902), [portal](https://s4nyam.github.io/sonca/), [repo](https://github.com/s4nyam/Self-Replicating-NCA) | Phenotype/genotype diversity metrics, hash-based coloring and lineage observation. | Grid-based research, not the same model. Verify portal/repo before use; paper abstract was checked. |

### FrankenLife licensing caveat — important for coding agents

Its [LICENSE](https://github.com/Dicklesworthstone/frankenlife/blob/main/LICENSE), checked 2026-12-11, is MIT-derived **with an additional OpenAI/Anthropic restriction**, including certain people/entities acting for or under the direction of restricted parties. It is not standard MIT. Prior chat's description as simply open source was imprecise. Do not ask coding agents to clone, ingest, reproduce, port, or incorporate its code or detailed design material as an implementation dependency unless the team obtains a clear authorization/license determination for the intended use. This dossier records the existence of the public reference only; the companion plan is a separately proposed rule set, not derived code. Keep third-party provenance explicit and do not represent our project as an official port.

## 4. Hardware and scaling implications

User-supplied target: AMD EPYC 7F32, 64 GB host RAM, 3 × AMD Radeon AI PRO R9700. Each card has 32 GB GDDR6 and 640 GB/s rated memory bandwidth ([AMD product](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html)); aggregate 96 GB is not one contiguous allocation. Verify installed driver/OS against [AMD ROCm support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html).

### Derived estimates, not measurements

For N agents, P weights/controller, b bytes/weight, r full controller updates/second:

- weight storage per independent world: `N * P * b` bytes;
- if every weight is fetched from VRAM each update: `N * P * b * r` bytes/s;
- idealized bandwidth ceiling: `640e9 / (N * P * b)` evaluations of the entire population per second per GPU;
- double-buffered FP32 field storage: `2 * G * G * F * 4` bytes.

At 3M × 20k, 60B parameters require 120 GB at FP16 or 240 GB at FP32, before anything else. The original storage precision is unknown. At 400k × 20k FP16, one world needs 16 GB weights and a full read per update implies a theoretical 40 updates/s at peak bandwidth. At 100k × 10k, it needs 2 GB and 320 updates/s idealized ceiling. At 1024² × 32 FP32, two field buffers are 268.4 MB. Additional field passes, weights, scratch, activations, mutation, contention and rendering are not included. Dense per-agent controllers are likely memory-traffic sensitive; benchmark rather than extrapolate a measured tick rate from peak FLOPS. A capacity ceiling is not an achieved speed; field and controller update rates need not be equal.

One world per GPU is the first scaling choice because it avoids inter-GPU traffic in the ecological tick. Prioritize enough generations within the presentation window over maximal population. Run multiple smaller paired experiments sequentially or batched only after the core demo is stable. Preserve comparable initial density when scaling domain size; increasing cells while holding area fixed changes the ecology, not just the compute load.

## 5. Visual evidence and requested look

No footage from E01 was played or inspected. Related projects provide visual ideas, not verified target frames. Desired candidate visual outcomes: luminous microscopic particles, persistent rings and filaments, moving coherent clusters, branching fronts, interaction zones, and lineage or behavior-dependent color. Target the underlying simulation, not a renderer that fabricates shapes. All visual geometry must come from committed simulation state. Trails/glow are cosmetic and optional; offer a raw point/density toggle to distinguish actual structures from effects.

When the team obtains the original video legitimately, log: URL and capture time, clip timebase and playback speed if available, frame timestamps, scale bar/zoom, apparent particle size, motion coherence, cluster lifetime, births/deaths/possible fission, color changes, inferred versus visible traits, and potential editing/seed interventions. Compare against real simulation output at matched spatial scales; do not infer equations from aesthetics. Append findings with confidence levels. Until then use the label **inspired by public descriptions; video fidelity unverified**.

## 6. Agent handoff rules

1. Read the companion correction before using v0.1 implementation details. Treat v0.1 lattice and trait model as superseded, not a fallback silently presented as equivalent.
2. Maintain a distinction between creator claims, third-party references and proposed FLUTTER decisions. Cite original URLs in research notes. Do not invent missing parameters or benchmark results.
3. Ask the implementation owner for the existing repository/branch, current progress, runtime environment and reuse constraints. This dossier has not inspected their working tree.
4. Build small, controlled experiments first; do not claim multicellularity, formal chaos, or reproduction of Fraser's specific output without evidence. Report negative/null results too.
5. Keep implementation self-contained in the synthetic simulation; no external autonomous actions, online learning services or deployment permissions are implied by these files.
