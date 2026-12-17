> Historical baseline documentation. For the 0.22 single-core source candidate and its separate validation status, see [UNIFIED_CONSOLIDATION.md](UNIFIED_CONSOLIDATION.md).

# Reference experiments · 12 December 2026

> Historical workflow: the peer runner and peer-only commands described below were retired on 2026-12-17. Use these results as historical evidence, not as current setup instructions. See [the retirement record](REFERENCE.md).

All machine records are in [evidence/consolidation](evidence/consolidation/). The results apply to this Windows run on hardware index 0, RTX 4050 Laptop GPU, 6141 MiB, driver 591.59, Vulkan. Cargo 1.100.1, wgpu 0.19.4 for F and 24.0.5 for D/S. F reported 2,147,483,648 bytes maximum storage binding and timestamp support. D reported 2,147,483,647. These are API limits. The other DX12 entries alias the same board. No AMD or cross-vendor test. Vulkan validation layer unavailable.

## Baseline and native parity

[Baseline hashes and performance](evidence/consolidation/baseline.json) record the original release executable, private replay, final build and the intermediate binaries used for the long studies. Pre-change F cargo tests passed (17). The G64 H8 seed 42 fixture used 156 founders, 1250 slots, adapters 0,0,0, no perturbation, every 64, verify-weights and hash-genomes. A direct 128-tick run, old restore from 64, and new direct run all gave A/B/C state 2d5f1df24e28ef94, genomes dd12ae2a798b687c and 216 live. Old .flcp inputs were not migrated.

Both untouched peer checkouts compiled. Running the CRLF shader inputs failed at the literal BEGIN RNN marker. Rebuilding from the pinned LF Git blobs fixed this without changing peer code. S rejected the bilateral sensor. Its [effective input](evidence/consolidation/single.json) uses polarity plus the S mutation fields. [S metrics](evidence/consolidation/single.jsonl) show 334 then 94 live at ticks 64 and 128. [D metrics](evidence/consolidation/native.jsonl) show 1322 and 2780. These runs compare different controllers, initialization and demography. The difference cannot be attributed to sharing alone.

[Parity records](evidence/consolidation/parity.json) include native checkpoint headers, GPU limits, shader and state hashes and sampled adapter trajectories. The test passes the native [exported genome](evidence/consolidation/peer-genome-42.json) to the bridge. The 128 fixture is the original file. The other cases scale the 512 clonal counts by area with absolute lengths unchanged. Automatic fan-in 0 resolves to 16 in the checkpoint. The native and bridge genome JSON values, genome hash, compute shader and tick 128 state hash agree at every size. Restoring the native checkpoint reproduces the uninterrupted bridge hashes at 128, 192 and 256. D hashes tick, stats, cells, genome, overflow hidden planes, raw grids and cell IDs (`engine.rs` 1174–1194). Container timestamps vary. This test establishes same-device numerical replay at sampled ticks.

| Width | Founders | Capacity | Target | Live 128 | Live 256 |
|---|---:|---:|---:|---:|---:|
| 64 | 156 | 1250 | 703 | 686 | 699 |
| 128 | 625 | 5000 | 2813 | 2780 | 2819 |
| 256 | 2500 | 20000 | 11250 | 11251 | 11238 |
| 512 | 10000 | 80000 | 45000 | 44768 | 44963 |

Seed 42 D at G128 reported effective ambient 0.032682 at tick 64, 0.008335 at 128 and 0.006003 at 256, despite base 0.006. Birth requests and accepts at 128 were both 38. D sampled fields are native floats. F's mapped integer supply is a separate model. The effective rate is a snapshot of the supply controller, not an integrated mass budget.

## Developmental mechanisms

[28 paired trajectories](evidence/consolidation/developmental.jsonl) cover seven G128 arms for seeds 42, 43 and holdouts 101, 102. Each runs to 30,000 ticks at native dt 1 with samples every 1000. Each pair asserts the same tick-zero state and genome hashes. No nonfinite guards fired. The first pilot that set turnover to zero before initialization changed neutral chroma, lineage and affinity (`engine.rs` 1543 onward). Its [rejected trajectory](evidence/consolidation/rejected-initialization.jsonl) is excluded. The final protocol changes config after initialization, before stepping. The static-traits variant removes only the two packed trait writes in disposable shader inputs. This also changes chroma history.

| Seed | Native live | Native empty | No pressure empty | No density preference empty | Both off empty | Starvation live |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 2801 | .8629 | .8632 | .8574 | .8582 | 0 |
| 43 | 2810 | .8998 | .9406 | .8910 | .9018 | 0 |
| 101 | 2808 | .8786 | .8787 | .8879 | .8607 | 0 |
| 102 | 2813 | .8787 | .9550 | .8969 | .9697 | 0 |

Empty fraction counts unit texels with no live particle center. Pressure removal concentrated two worlds and barely affected the other two. In seed 102 both forces off also reduced population to 2465. Neutral static traits increased mean speed from .0205 to .0342 for seed 42, but decreased it from .1266 to .1134 for 101. Disabling thermostat gain at unchanged base supply left 2806–2818 live with turnover. This control does not match realized injection. All four turnover-off worlds were already extinct at the first 1000-tick observation. That switch changes the division, death, energy and trait-update bundle. It does not isolate starvation alone or establish that private evolution must fail.

## Evolutionary ecology mechanisms

[Protocol](evidence/consolidation/ecology.json) and [all 24 outcomes](evidence/consolidation/ecology.csv) use F H16, one frozen bank, G128, 625 founders, 5000 capacity, three thousand ticks sampled every 200. This is a shorter within-F screen. Retention includes deaths in its denominator and tracks pairs by slot and birth tick. Entries below are retention / final population.

| Seed | Mapped ecology | Density preference off | Pressure off | Both off |
|---|---|---|---|---|
| 42 | .802 / 3702 | .006 / 4178 | .821 / 3606 | .607 / 4421 |
| 43 | .950 / 1310 | .039 / 4918 | .919 / 1063 | .220 / 4891 |
| 101 | .924 / 1816 | .030 / 4847 | .913 / 1740 | .615 / 2887 |
| 102 | .932 / 1192 | .673 / 2632 | .907 / 1041 | .538 / 4351 |

Removing preferred-density steering alone consistently lowered retention and increased population. Turning off pressure too recovered some retention on three seeds. The effects interact. Neither enabling direct alignment nor resetting daughter memory replicated the first three large losses. Every baseline ended with zero detected cavity area. The both-off endpoint cavities on three seeds are candidates only. The measured retention is compatible with generic stabilization. It cannot demonstrate division of labor or resource exchange. No automatic default force adjustment was made.

## Storage, throughput and application checks

[Bank tests](evidence/consolidation/banks.json) include 40 cases crossing unique, 1, 2, 4 and 8 genomes with frozen/evolving inheritance and four seeds. Additional G64 tests cover import, [16,31,47,63] custom allocation, private memory variation, 397 births, three edit scopes, A/C isolation, full A checkpoint equality after restore and state equality through import. The K=4 H8 records occupy 10,336 bytes. The optional individual intervention needs one additional scratch record. [Search evidence](evidence/consolidation/search.json) records two genome-only trials extended to three from the exact manifest with different hashes and fixed geometry.

[Paired timing and GPU pass profiles](evidence/consolidation/profile.json) use one headless world, G128, H8, 625 founders, 5000 slots, K=4 frozen, 1000 ticks. One warmup pair precedes three alternating measured pairs. Median wall rates were 3223 and 4085 ticks/s for baseline and bank respectively, with reported GPU buffer bytes 17,448,072 and 4,538,408. Genome payload fell from 12,920,000 to 10,336 bytes. Median of per-run propose GPU p50 was .08163 and .06963 ms. All eight trials had the same projected point and field data after normalizing founder labels, including 1037 final live and 1449 births. This comparison uses serialized analytical points with rounded actions and memory. Raw bank and identity layouts deliberately differ. It is not full byte equality. No sustained throughput, board-memory, optical FPS, live-wire byte equivalence or speedup outside this workload is claimed. Desktop compiler and test load were not isolated.

Final verification included the Windows starter with -SetupOnly in the shared checkout, 18 Rust tests, 14 portable suites, six manager checks, Node shuffle and morphology tests, mock Edge environment and checkpoint UI tests and real headless Edge with the loopback manager at 1366×768 and 1920×1080. The real test exercises D pause, resume, stop, import, save and continue, F custom allocation, a checkpoint fork, committed position edit and exact A/C. Earlier test failures exposed stale fixture version, mock function arity, incorrect text encoding, missing scripts and obsolete capacity expectations. Those fixtures were updated and rerun. Clean offline onboarding on another machine, keyboard coverage, all renderer combinations and pixel-level native fidelity remain unverified.

## Reproduction

Run in maxim/FLUTTER, using fresh output names. The scripts below use a release build under target/release. The Windows starter also builds the explicit MSVC target. Prepare_reference reads the Git commit locally. For banking tests the historical binary must come from the unmodified baseline revision.

~~~powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo build --locked --release
python tools/prepare_reference.py
$rev = 'cb3da3b3f79be24d49d949da92ba81cbe825b712'
cargo build --locked --manifest-path "target/$rev/yannik/Cargo.toml" --target-dir target/peer -p sim-server --config profile.dev.debug=0
cargo build --locked --manifest-path "target/$rev/yannik_singlecell/Cargo.toml" --target-dir target/single -p sim-server --config profile.dev.debug=0
target/single/debug/sim-server.exe run --preset docs/evidence/consolidation/single.json --ticks 128 --eval-interval 64 --out-dir target/single-repeat --save-checkpoint
python tests/native_parity.py
python tests/bank_gpu.py
python tests/bank_profile.py target/baseline.exe
python tools/reference_study.py repeat
python tools/study.py --engine target/release/flutter-wgpu.exe --adapters 0 --seeds 42,43,101,102 --ticks 3000 --every 200 --reference --output studies/ecology-repeat
python tests/run_reference.py
python tests/manager_checks.py
python tests/consolidation_browser.py
~~~

Browser tests need Playwright and an installed Chromium browser specified by FLUTTER_CHROMIUM. The long studies ran before final viewer metadata and compatibility checks were added. Binary hashes are recorded separately. Re-run on a new GPU before comparing trajectories. Remaining controls include matched integrated injection, output shuffle, signal removal, spatial and temporal nulls, longer F turnover studies and localized disturbance versus sham.
