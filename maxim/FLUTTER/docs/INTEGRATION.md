# Local integration update

Read [the comparison](PEER_COMPARISON.md), [measured baseline](BASELINE_BENCHMARKS.md) and [decisions and memory budget](MERGE_PLAN.md). The launcher, browser workflow, founder palette and field-only model remain in place.

## Reproducible mature forks

Run from maxim/FLUTTER after building the release engine. Choose fresh paths. This example is a small functional test.

~~~powershell
python tools/discover.py --output discovery/demo --checkpoints --trials 1 --ticks 2000 --every 100 --search-seed 701
python tools/discover.py --resume-search discovery/demo --checkpoints --trials 2 --ticks 2000 --every 100 --search-seed 701
python tools/fork_trial.py discovery/demo/trial-0000 runs/demo-noop --steps 100 --noop
python tools/fork_trial.py discovery/demo/trial-0000 runs/demo-fork --steps 100 --delta 0.01
~~~

The fork helper records every tick in simulation.log and writes final latest.json. It uses a living high-energy target with deterministic slot tie-break. Check intervention.status for unavailable targets and rounding. Trial directories include config, result hashes, preview, temporal log and an optional world.flcp. Resume replays proposal RNG and archive updates in trial order using the same build, settings and adapter order. It reuses completed outcomes, including failures. An incomplete trial without result.json requires preserving its directory elsewhere before retry. Use one process per search directory. The browser now provides compatible search extension, optional per-trial checkpoints and exact candidate forks as well.

## Browser checkpoint workflow

Open **Checkpoints & mature-world forks**. Select **Save world checkpoint on stop/completion** before a run to write one exact world-A FLCP01 file under that run folder. It is written when the finite run completes or the user stops a continuous run. Files are uncompressed; genome size scales with capacity and controller width.

The saved-world selector lists both ordinary run checkpoints and retained Universe trial checkpoints. **Load saved settings** copies the checkpoint's configuration and resolves all three worlds to the checkpoint's adapter. **Continue exact state** restores the selected world with a no-op experiment and starts a continuous run. **Fork with intervention** restores its exact state, preserves the current intervention controls, and moves an already-passed intervention tick to at least one tick after the checkpoint. A new run has a new trace; prior A/B/C history is not part of FLCP01.

In **Universe**, choose **Keep exact trial checkpoints** when starting a search to retain one FLCP01 per trial. A saved candidate then has a **Fork saved world** action. Candidate cards also expose animated founder-coloured motion sampled from committed temporal observations; trial `motion.svg` files and links are retained in the CLI atlas. Choose a compatible previous search to replay its proposals and extend its trial target; its manifest binds the base config, search seed/policy, adapter list, checkpoint policy, engine binary, discovery source and manager source. Legacy manifests that lack these fingerprints are listed as legacy and cannot be continued in the browser. The command-line `discover.py --resume-search` remains available for archives created by the CLI.

A current-build one-trial example, with its config, seed, temporal metrics and engine/source fingerprints, is preserved in [motion-preview-smoke.json](evidence/motion-preview-smoke.json) alongside the founder-coloured [motion SVG](evidence/motion-preview-smoke.svg). Its FLCP01 checkpoint is in `target/motion-preview-archive-smoke/trial-0000/world.flcp`; the evidence JSON records its SHA-256. Exact per-trial FLCP01 retention remains opt-in in the workflow above.

Checkpoints are local files selected from the manager's own run archive. Restore checks the file checksum and exact adapter, shader, parameter, ABI and initial-population metadata. Use a matching build and physics settings. FLCP01 is integrity checked, not authenticated; the UI is intended for trusted local run folders.

Native options `--checkpoint FILE` and `--resume FILE` remain available for world-A save and restore. Ticks and intervention time are absolute. Use identical physics, shader, Rust host source, ABI, genome-shard layout and adapter metadata. FLCP01 contains tick, metadata including parameter bytes, cells with identity counters and hidden state, canonical fields, all logical genome slots (shards are reassembled in canonical order) and an FNV checksum. Seed, tick, slot and birth identity address randomness. Scratch is overwritten on the next step. Display projections now target scratch and preserve legacy analytical hash bytes. No compression or automatic deletion. Files are exclusively created and synced. A torn write fails verification. Use trusted local files only. The checksum is not authentication. A restore starts a fresh trace and does not recover prior B/C timelines or the browser session.

The optional expert daughter noise setting defaults to -1 (legacy reset), 0 copies parent memory, positive values add bounded uniform noise to daughter hidden state. It is a different scientific model. For profiling use --limits and --batch 1..32. Batch 1 remains the default. Stage percentiles cover the first 4096 live publications. See the baseline for test scope.

## Optional field transport

In Morphology lab, use Expert settings to set Medium field to 1 for transported density or 2 for density and momentum. The default 0 retains the original physics. See [study and validation](MEDIUM_FLOW.md). The new build changes the source and shader fingerprints, so earlier FLCP01 files and searches require their original build. Existing config files default to mode 0.
