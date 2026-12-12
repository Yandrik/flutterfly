# Medium density and momentum experiment

The model remains field-mediated. Expert settings under Neural evolution & fields expose medium_flow, also available via --medium-flow. The launcher defaults to 0. Modes 1 and 2 require native grids, cloud-in-cell deposition and gradient motor 3. They introduce no new buffers or neural outputs. Existing configurations lacking this setting retain their previous behavior. Checkpoints and resumable searches are build-specific.

## Model

- Mode 0 uses the instantaneous 2x2 density sum and polar alignment.
- Mode 1 stores integrated density in medium lane 1. Mode 2 additionally stores signed x and y velocity sums in lanes 2 and 3. These lanes do not overlap medium signals 6 through 10.
- At diffusion, each texel sends trunc(v/16) to each periodic neighbor. Decay then removes ceil(abs(z)/8) toward zero. This carry is sensed before adding the next deposits. Constant input D would give a pre-deposition fixed point of 7D without rounding or spatial variation. Density sensing divides by 7 and the ordinary area and CIC scales. Initial memory is empty.
- Each living cell contributes its four fine density portions to the corresponding medium bins after lifecycle updates. Momentum contributions are round(2 times the portion times velocity), independently signed by axis. At 32768 slots and component speed at most 0.5, each lane receives at most 8388608 absolute units per tick. The decay bounds the integrated magnitude by 67108864 units from zero. Fine density still accounts for population.
- Mode 2 interpolates momentum and mass, then divides by max(mass,2048). This replaces the polar vector in the existing signed neural alignment response. Other polar sensing, secretion, energy charges and steering remain. This measures a change of alignment input, not a general benefit of adding more channels. No new passive alignment force.

## Measured results

[16 single-world runs](evidence/medium64.jsonl) on the local RTX 4050 Vulkan adapter. G64, 1536 founders, capacity 3072, H8, seed 42 and holdouts 43, 101, 102. Each ran 3000 ticks with 100-tick samples. All arms used the same movement, energy, mutation and initial conditions apart from the listed settings. Means across four seeds follow.

|Mode and alignment strength|Final population|Neighbor retention including deaths|Local velocity cosine|Longest tracked rim, ticks|
|---|---:|---:|---:|---:|
|0, polar 60|1124.50|43.28%|0.139|575|
|1, polar 60|1148.75|43.05%|0.128|525|
|2, flow 60|1135.00|42.46%|0.128|525|
|2, disabled|1136.50|42.28%|0.133|600|

There was no consistent retention improvement. The four seeds cover only one nominal source cycle each. A tracked rim can be a transient resource aggregation. Keep mode 0 as default. Longer studies, G128 treatment runs and functional assays remain open.

## Verification

From maxim/FLUTTER with the release binary and fresh output paths run

~~~powershell
python tests/medium_gpu.py target/medium-check
python tests/medium_study.py target/medium-study
python tests/replay_baseline.py target/medium-replay
python tests/gpu_fork.py target/medium-fork
~~~

The first 24-wide test found incorrect negative-side neighbor selection in the experimental stencil. On the 12-wide medium level the observed results matched index 3 instead of 11 for the negative seam. Explicit unsigned periodic indices corrected all 144 bins in all three lanes. The test compares actual checkpoints before and after a controlled age limit removes new deposition. It checks zero-input transport, density mass, exact signed decay, uninterrupted vs resumed byte equality, complete no-op genome equality and equal displayed points and resources with alignment disabled. The current `tests/toroidal_checks.py` covers seams for every full field width 8–1024 and native-level indices at every supported multiple of 8; `tests/medium_gpu.py` still covers the medium transport negative-neighbor seam on device.

Rust validated all three modes at H8/16/32/64. Default state and genome hashes reproduced the [three-size baseline](evidence/replay.json) and the [mature fork](evidence/medium-build-fork.json) reproduced the previous intervention trace. The Edge mock checked the new control and manager tests passed. [Build fingerprints](evidence/medium-build-sha256.json) cover the revised source.
