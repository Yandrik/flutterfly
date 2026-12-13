# FLUTTER 0.21

Open **Start-FLUTTER.cmd** from this directory in the shared Git checkout. Keep the terminal open. The starter checks Windows build prerequisites, runs tests, builds the local engines and opens one loopback observatory. First setup can require WinGet, Rust and Cargo dependency downloads. Use `-SetupOnly` to build without opening the app or `-NoBrowser` for the manager alone.

## Choose a model

**Evolutionary ecology** starts with a unique controller per founding cell. Choose one global genome, balanced cohorts or a custom split under Environment. Select frozen inheritance to use a shared GPU bank. Custom percentages such as `10,20,30,40` require frozen inheritance and no immigration. Leave derived seeds blank to follow the simulation seed. Universe can vary whole genomes while holding spatial initialization fixed. Save a checkpoint to continue a run or fork it into matched A/B/C worlds. For a local experiment choose position. For bank changes choose an explicit cohort index or the entire bank. Only B receives the edit.

**Developmental reference** uses Yannik's actual pinned sim-core. Start with 128² and seed 42. Use the native [WorldGenome fixture](docs/evidence/consolidation/peer-genome-42.json) to replay that genome. Session saves are optional. Choose a saved session and an absolute end tick above its saved tick, or zero to continue indefinitely. The viewer samples native state. GPU 0, a single world, regulated turnover and one frozen genome are intentional. Native continuation is available here. Universe and A/B/C currently run only in evolutionary ecology.

The reference build needs Git history containing cb3da3b3f79be24d49d949da92ba81cbe825b712. Developmental and evolutionary genome formats are incompatible. Existing .flcp saves require their original build. Do not replace an old installation needed to replay them.

## Headless examples

~~~powershell
.\Start-FLUTTER.cmd -SetupOnly
target/peer/debug/flutter-reference.exe web/reference/peer-128.json runs/native-example 256 64 0
target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --adapters 0,0,0 --grid 64 --initial 157 --capacity 1250 --hidden-size 8 --controller-mode 1 --genome-groups 4 --cohort-percent 10,20,30,40 --bank-output runs/cohorts.json --ticks 256 --every 64 --out runs/bank-example --perturb none --verify-weights --hash-genomes
~~~

Use fresh output paths. Native arguments are config, directory, absolute end tick, sample interval and GPU index. To import, place either input.json (WorldGenome) or resume.flf in a fresh output directory before launch. For F, pass `--bank-input runs/cohorts.json` instead of bank output to reuse an exported bank. The F bank file contains one hashed entry per cohort. Keep controller layout and sensor frame identical. Import is headless for F. The UI exports bank data with the run report.

See [what the models do](docs/REFERENCE_FIDELITY.md), [the measured experiments](docs/REFERENCE_EXPERIMENTS.md), [model contracts](docs/CONSOLIDATION_PLAN.md), [roadmap](docs/ROADMAP.md) and [archived 0.20 guide](docs/archive/README_v0.20.md).
