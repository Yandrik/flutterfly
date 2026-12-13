//! Tissue metrics of one checkpoint, or two of the same run, as JSON, and pictures of bodies,
//! adhesion types and stress. See `sim_core::tissue` for the options and definitions; the same
//! command is `sim-server tissue-metrics`.
//!
//! ```sh
//! cargo run --release -p sim-core --example tissue_metrics -- world.flf [later.flf] --png out/world
//! ```

fn main() -> anyhow::Result<()> {
    sim_core::tissue::cli(std::env::args().skip(1))
}
