# Supplied v0.4 experiments — 11 Dec 2026

Three morphology CSVs were inspected. Each had 303 rows (A/B/C, ticks 0–10,000 every 100). A and C summary metrics match at all recorded ticks; A is identical across all three exports. The files do not contain settings, exact hashes, perturbation type or magnitude; the mapping to intended tests is not established.

| CSV timestamp | First A/B summary difference | First founder-share difference | Peak founder distance | Final founder distance |
|---|---:|---:|---:|---:|
| 221311-232597 | none observed | none observed | 0% | 0% |
| 221603-335603 | 700 | 900 | 20.04% | 11.15% |
| 221716-947771 | none observed | none observed | 0% | 0% |

At tick 10,000, control A has 1,309 cells, 4 detected clusters, 55.84% of cells in clusters (uniform-random null 0 at this sample), largest cluster mass 487, observed span 6,100 ticks and alignment 0.508. The largest group at other observations may be different; continuity is based on consecutive observed membership overlap, not continuous physical structure. Peak cluster coverage 70.63%. The differing B run finishes with 1,303 cells, 4 clusters, largest cluster mass 644 and observed span 2,700 ticks; dominant founder 231 has 78.05% share versus A's 71.66%. No evidence yet that these groups are functional multicellular organisms. Moving environmental resource patches may explain much of the aggregation.

Decision: retain the v0.4 ecology to isolate intervention behavior; introduce raw state tracing, exact parameter selection and scheduled perturbations before adding more ecological rules. More complete run exports will allow diagnosis of non-propagating changes. No change to the 16-channel/8,594-parameter controller in v0.5.
