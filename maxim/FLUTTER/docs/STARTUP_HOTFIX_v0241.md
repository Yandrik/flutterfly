# 0.24.1 startup hotfix

Reported Windows result: 19 passed, one failed (`compact_cell_layout_round_trips_canonical_state`); all shader validation tests passed. The old test checked for `array<f32,H>`, but `Opt::shader_with_shards` now substitutes the actual stored width. The compact layout includes H recurrent lanes plus 24 extra lanes for the enriched controller (16 identity, 8 action). The test now independently computes that width, checks both shader declarations and live offsets, and round-trips the extra state in H8 and H16 configurations. No startup checks are skipped.

Only test code in src/main.rs was changed, plus README and this evidence. Production simulation and WGSL bytes are unchanged. Note that checkpoint.rs hashes the entire main.rs, so the build/ABI fingerprint changes even for this test-only edit. Keep existing checkpoints and their corresponding builds.

Validation here: portable suite passed; static reproduction of shader substitutions passed; native Cargo unavailable. On Windows run `cargo test --locked --release compact_cell_layout_round_trips_canonical_state` followed by `cargo test --locked --release` or the regular launcher. Hardware execution not verified.
