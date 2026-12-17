# Simulation and experiments

Development, Coupled and Evolution are presets of the active FLUTTER engine. The name Development also appears in historical documents about the separate [pinned peer runner](REFERENCE.md). These models have different controller interfaces and state formats. See [configuration](../tools/config.py), [engine](../src/engine.rs) and [bank](../src/bank.rs) for current behavior. Earlier v0.19–v0.20 notes about copied founder genomes predate indexed/banked representations.

## Ecology and predation

Field-mediated metabolism, density, flow and signals can create correlated shape and behavior. Shape, neural color or persistence alone cannot identify adhesion, lineage, division or functional cooperation. Use matched seeds, controls, interventions and counts, including negative and neutral outcomes. A no-op A/C twin and the first sampled divergence are useful checks for A/B/C experiments. Historical comparative source audits found differences in founder placement/hidden noise, turnover, resource supply, transport and affinity or density feedback. Changes in several mechanisms at once do not isolate a cause of the morphology gap.

In the Rundown export (`6b1c3ae8`, lines **3167–3220**), an early run at tick 45,400 showed matching A/C population and mean generation in the displayed sample, while B had 12 surviving founders to A/C’s six. The assistant clarified that the colors in that view encoded founders rather than generations. Later owner reports of unchanged deltas prompted intervention diagnostics and observation at the applied tick (lines **4097–4538**). That early displayed A/C match is narrower evidence than a canonical state hash comparison.

The screenshot at line **2496** shows an earlier A/C state-byte match with a B density difference. Screenshots at **3176**, **3492–3493**, **4109**, **6592** and **6935–6936** show later lineage and morphology observations, including noisy runs, nonuniform densities and stronger visible lineage structure. These motivate longer matched runs with direct retention, lineage and perturbation telemetry. A single image cannot establish biological function or parity with a peer.

[feeding.rs](../src/feeding.rs) and [feeding.wgsl](../src/feeding.wgsl) implement experimental interactions. Owner direction in AgentBrain plan `2888a0fa-df08-4be4-9c67-957abba4a292` is to investigate **emergent, heritable predation** without fixed predator labels and preserve FLCP01 loadability. That plan records transient founder-level telemetry and 30 matched feeding038 trials. Reported kills concentrated among a few surviving founder lineages and population outcomes depended on seed. That is a basis for controlled follow-up, with no demonstrated durable specialization.

## Checkpoints and measurements

[checkpoint.rs](../src/checkpoint.rs) is authoritative for FLCP01 header and compatibility checks. Same-build continuation evidence does not establish cross-build compatibility. The separate peer bridge uses FLF1 and its pinned peer identity. Keep run configurations, source/build identity and exact commands with retained experiment evidence. Large one-tick allocations measure capacity or memory behavior. Throughput requires timed runs and controlled workload, including hidden width, grid size, population and observation mode.

AgentBrain project records `f93f68f2-111a-4565-bef7-9b1f7c3ad611` and `54dae45d-1ff9-41ac-89ae-8dfd4f8c93e4` retain inconclusive morphology findings and workload-specific performance results. Hash-identical CSV copies belong to one trial artifact.

## December 11 morphology exports

These values describe the last sampled observation per world. The original run configuration is incomplete. Tick/population pairs describe recorded output only.

| CSV export | Rows | Last tick/population by world |
| --- | ---: | --- |
| flutter-morphology-20261211-221311-232597.csv | 303 | A 10000/1309, B 10000/1309, C 10000/1309 |
| flutter-morphology-20261211-221603-335603.csv | 303 | A 10000/1309, B 10000/1303, C 10000/1309 |
| flutter-morphology-20261211-223823-740335.csv | 603 | A 20000/1310, B 20000/1310, C 20000/1310 |
| flutter-morphology-20261211-224204-000862.csv | 363 | A 20000/1298, B 20000/1298, C 20000/1298 |
| flutter-morphology-20261211-224422-304213.csv | 606 | A 20000/1310, B 20000/1301, C 20000/1310 |

The 22:17:16 export is byte-identical to the 22:13:11 export. Source paths and digests are in the [source map](SOURCE-MAP.csv).
