# FLUTTER consolidation handoff

## Current request from the user

Consolidate the FLUTTER and Yannik systems into **one simulation system based on FLUTTER's existing simulator**. Do not leave two user-facing engines with separate physics, settings, templates, or presets. Bring the strongest mature peer mechanisms into the FLUTTER core, then expose them through one simplified, standardized configuration and template system. Retain FLUTTER's strongest engineering and experimentation tools.

This is the latest and controlling direction. Older FLUTTER documents describe a two-model application with Developmental Reference as a separate runtime backend. Treat those documents as historical design context where they conflict with this request. The Developmental implementation remains a useful source oracle and comparison fixture, not the second production simulation path.

## Requirements and guardrails

- Base the consolidated engine on FLUTTER's current simulation code in src/, especially src/main.rs, src/sim.wgsl, and src/live.wgsl. Port and test mechanisms; do not keep a split runtime where the same option means different physics in different engines.
- Compare the actual equations, update order, initialization, genome ownership, field transport, resource accounting, lifecycle and controller ABI in source. Matching config numbers, preset names, or images is not evidence of equivalence.
- Keep field-mediated organization emergent. Do not add programmed organisms, target shapes, forced cohesion, pairwise attraction, bonds, or other mechanisms that prescribe an aggregate.
- Preserve FLUTTER's strongest work where it fits the consolidated engine: shared global and multi-cohort genomes, independently scoped interventions, A/B/C counterfactuals, no-op controls, exact checkpoints and forks, Universe/search, browser visualization and morphology diagnostics.
- Make each visible setting map to one explicit simulation parameter or remove it. A template should be a named preset of the same schema, not a parallel configuration system. Separate engine physics from renderer options and from experiment metadata.
- Preserve the unmodified peer projects. Use their source as read-only comparison material and port selected mechanisms into FLUTTER.
- Validate on native GPU execution. Keep reproducible configs, seeds, code/shader fingerprints and raw metrics. Use controlled ablations and retain failures/extinctions. State when exact initial-state matching is impossible.
- Do not claim Fraser parity or successful emergence from visual similarity alone.

## Available source and evidence

- FLUTTER base: maxim/FLUTTER/src/, tools/config.py, tools/launch.py, web/, tests/, and docs/.
- Yannik shared-genome implementation: yannik/. Its crates/sim-core is the source behind the pinned Developmental adapter.
- Yannik single-cell implementation: yannik_singlecell/. This is a distinct implementation with private per-cell genomes and mutation; do not conflate it with the shared-genome engine.
- Supplied findings and frames: resources/Yannik_Findings/findings.md and resources/Yannik_Findings/findings_images/.
- Additional related files: cell_specifications.md, cell_specifications_final.md, and resources/Kai/spec_update.md. The Kai specification is a design document, not evidence of reference mechanics; its explicit binding/cohesion concepts are outside the user's constraints.
- The task brief refers to a sources/ directory containing original Fraser/FrankenLife material, but no sources/ directory is present in this checkout. The supplied findings are secondary forensic evidence. The public FrankenLife project describes itself as an independent model inspired by Fraser's screenshots, not a port or numerical reproduction: https://github.com/Dicklesworthstone/frankenlife. Do not present FrankenLife or Yannik as Fraser's unpublished source. If the missing source archive is provided, inspect and pin it before making source-level claims.

## Current code split to remove

The current FLUTTER UI has a Model selector. web/app.js hides most FLUTTER configuration when Developmental Reference is selected and switches to a small recipe/seed/genome form. tools/developmental.py launches reference/, which calls the pinned Yannik sim-core. The evolutionary model instead uses FLUTTER's own Rust/WGPU engine and the large tools/config.py schema. This creates two run paths and two meanings for settings.

The merge should move peer-derived rules into FLUTTER's single core and make the existing FLUTTER configuration drive that core. Keep direct Yannik execution only where useful for parity/replay evidence. Do not solve the split by making the two forms look alike.

## Existing FLUTTER capability and reference differences

Read docs/REFERENCE_FIDELITY.md, docs/REFERENCE_EXPERIMENTS.md, and docs/CONSOLIDATION_PLAN.md before changing code, then verify their claims against current source. The documents contain useful source comparisons and ablation results but predate this latest single-core direction.

The documents characterize the main differences as follows; verify each against the pinned source:

- FLUTTER uses a 51-input, 18-output controller, multichannel fields, and an existing shared genome-bank/cohort model with scoped intervention machinery.
- Yannik yannik/ uses one global WorldGenome with per-cell recurrent state and developmental regulation; Yannik yannik_singlecell/ uses private per-cell genomes and a different controller/layout. These are not interchangeable.
- Their field channels, units, sampling kernels, transport, forces, energy accounting, neural outputs and lifecycle sequencing differ. Determine which mechanisms causally explain morphology before porting.
- FrankenLife's public design/code is a third independently authored model. Its energy-plus-chemical invariant, demand/grant accounting, paid emission and transactional life cycle may inform correctness, but it is not evidence of Fraser's exact implementation and must not be blindly mixed into the FLUTTER baseline.

## Suggested work sequence

1. Record the starting commit, working tree, source hashes and current test/GPU baseline. Keep existing work and archive outputs.
2. Produce a compact source-diff matrix for FLUTTER, both Yannik implementations, available original findings, and FrankenLife where source is available. Mark missing evidence and incompatible units explicitly.
3. Choose one FLUTTER-native state/configuration contract. Identify each peer mechanism to port, its exact equations/order, required state/layout changes, and expected effect on morphology. Separate exact compatibility settings from experimental changes.
4. Port in reviewable stages. Keep a native-peer oracle available for matched runs, but do not expose it as a second production model.
5. Simplify configuration into one schema and a small, standardized template set (reference baseline, scale/population, environment, genome policy, experiment/ablation, custom). Templates must only populate the same schema.
6. Validate source behavior on the native GPU, repeat exact runs, compare raw state and morphology, then run matched ablations for each adopted mechanism. Record regressions and remaining blockers.

## Handoff state

The existing consolidation commits are now on main (fast-forwarded from codex/flutter-consolidation). During the interrupted follow-up, an attempted native renderer/config change was backed out; no simulation change from that attempt is part of this handoff. The cleanup helper at tools/prepare_reference_zip.ps1 is a dry run unless -Apply is supplied. It preserves the pinned peer source snapshot needed by reference/Cargo.toml. Run archives are opt-in via -IncludeRunData; FLUTTER target build and experiment artifacts are separately opt-in via -IncludeTargetArtifacts.
