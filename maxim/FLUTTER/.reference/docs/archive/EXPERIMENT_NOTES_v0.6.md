# v0.6 input observations — 11 December 2026

Three supplied morphology CSV exports all end at tick 20,000. Full config files absent; mapping to Moving energy / Energy commons / Delayed intervention inferred from test sequence and intervention metadata, not independently confirmed by the files.

| Export time | Intervention | First neural difference | First sampled match after earlier divergence | Peak founder distance | Final founder distance | A final population / cluster coverage |
|---|---|---:|---:|---:|---:|---|
| 22:38:23 | weight #0 +0.001 tick 0 slot 0 | 1 | 1600 | 0 | 0 | 1310 / 55.6489% |
| 22:42:04 | weight #0 +0.001 tick 0 slot 0 | 1 | 1200 | 0 | 0 | 1298 / 46.4561% |
| 22:44:22 | weight #8576 +0.01 tick 2000 slot 882 | 2001 | no later sampled equality | 34.6734% | 1.2506% | 1310 / 55.6489% |

A/C exported metrics agree at all sampled ticks. Early perturbations were applied and affected neural state, but compared cell/field states later matched; this does not prove genome equality or exact continuous equality. In delayed intervention the first observed founder distance above zero is tick 2100; peak neural-difference cell count 1206; final count 1. Final B population 1301. A's largest cluster was 933 during Moving energy and 526 at the end; maximum recorded largest-cluster observed span 6600 ticks. Energy commons reached 700 cells in largest cluster, max recorded span 3300 ticks; a single founder accounts for all living cells at final sample. Cluster tracking is observational and uniform-null comparison cannot distinguish externally forced clustering from functional cooperation. The CSVs lack raw frames, configuration metadata and render timing; no FPS or performance claims can be inferred.

Decision: preserve the v0.5 ecology, prioritize a separate live rendering stream, observation mode and settings guidance. Do not force propagation or alter deterministic random streams to improve visuals.
