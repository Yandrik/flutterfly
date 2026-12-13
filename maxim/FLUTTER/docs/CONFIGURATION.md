# Configuration and defaults

The canonical schema and `DEFAULT` mapping are in `tools/config.py`. Presets and environment category profiles are defined there and in `tools/environments.py`. The manager validates submitted settings against that schema before starting the engine.

## Startup configuration

The startup selection is the active `Development` preset (`REFERENCE_TEMPLATE`, which currently points to `PEER_DEVELOPMENT`):

| Setting | Default |
|---|---:|
| Grid | 128 × 128 |
| Initial population | 2,813 |
| Capacity per world | 6,250 |
| Hidden neurons | 16 |
| Seed | Random 31-bit value at manager startup; template seed is 42, and `-Seed` fixes it explicitly |
| Tick limit | 0 (run until stopped) |
| Experiment mode | Single world |
| Genome inheritance | One shared frozen genome |
| Developmental controller/lifecycle | Enabled |
| Turnover rate / target | 0.012 / 60% |
| Quorum metabolism / corpse field / bilateral sensing | Enabled |
| Resource thermostat / population PI | Enabled |
| Food particles / predation | Off |
| Snapshot recording | Off |

These are configuration defaults, not a guarantee of any particular morphology or ecological outcome. The separate schema fallback defaults are documented directly in `tools/config.py`; use the active preset as the observatory's initial configuration.

## Randomization and preservation

Category randomization samples eligible settings in the selected category and respects its current compatibility rules. Global randomization covers eligible non-genome fields while protecting genomes, genome initialization and inheritance, seed, geometry, architecture and custom cohort proportions. Undo restores the previous pending configuration. Randomization changes pending settings; restart a run to apply them.

Configuration export includes named setup and rendering controls. Import validates known fields and preserves display-only settings for raw physics configuration imports. Older named setups without the v0.40 intensity field receive legacy intensity 1 so their previous appearance is retained. The renderer's FLUTTER intensity control ranges from 0.5 to 4, with a new-setup default of 1.8; neural saturation remains an independent control.

## Reproducibility

Keep the exported JSON configuration, seed, engine identity and output directory with each study. Checkpoint provenance and compatibility are enforced by the Rust checkpoint code. Do not edit checkpoint headers or bypass provenance checks to cross engine builds. See `docs/evidence/` for curated historical fixtures and measurement inputs.
