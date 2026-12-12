//! Shared developmental DNA (`WorldGenome`): one full-`f32` RNN parameter vector shared by every
//! cell in a world.
//!
//! Weight layout mirrors `rnn::Offsets` in `vec4<f32>` order (`W_in`, `W_rec`, `b_h`, `b_leak`,
//! `W_out`, `b_out`, identity gain map, identity bias map, adhesion matrix). Because every cell reads the same small uniform buffer (<= 32 KiB even at
//! 64 dense neurons), weights stay broadcast-cached on the GPU and evolve smoothly in `f32` in the
//! outer search loop without quantization noise.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::checkpoint::write_atomic;
use crate::config::SimConfig;
use crate::layout::{GROWTH_OUTPUT, RNN_OUTPUTS, pcg4d};
use crate::rnn::RnnShape;

pub const GENOME_FORMAT_VERSION: u32 = 2;
const GENOME_INIT_SALT: u32 = 0xD2A0_0001;
const GENOME_MUT_SALT: u32 = 0xD2A0_0002;
/// Spread of the random identity gain and bias maps at `init_identity_gain = 1`.
const IDENTITY_MAP_STD: f32 = 0.35;

/// Complete serializable shared developmental genome for a world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldGenome {
    #[serde(default = "default_format_version")]
    pub format_version: u32,
    pub rnn_hidden: u32,
    pub rnn_fan_in: u32,
    /// Flat `f32` parameter vector of length `shape.weight_vec4s() * 4`.
    pub weights: Vec<f32>,
}

fn default_format_version() -> u32 {
    GENOME_FORMAT_VERSION
}

impl Default for WorldGenome {
    fn default() -> Self {
        Self::zero(RnnShape::default())
    }
}

impl WorldGenome {
    /// All-zero genome (used for null-genome controls and synthetic rendering).
    pub fn zero(shape: RnnShape) -> Self {
        Self {
            format_version: GENOME_FORMAT_VERSION,
            rnn_hidden: shape.hidden(),
            rnn_fan_in: shape.fan_in(),
            weights: vec![0.0; shape.weight_vec4s() as usize * 4],
        }
    }

    /// Deterministic developmental genome sampled from `cfg.seed` and initialization gains.
    pub fn from_seed(cfg: &SimConfig) -> Result<Self> {
        Self::from_seed_slot(cfg, 0)
    }

    /// The `cfg.num_genomes` genomes a fresh world starts with.
    pub fn set_from_seed(cfg: &SimConfig) -> Result<Vec<Self>> {
        (0..cfg.num_genomes)
            .map(|slot| Self::from_seed_slot(cfg, slot))
            .collect()
    }

    /// Genome number `slot` of the world seeded by `cfg`; slot 0 is [`Self::from_seed`].
    pub fn from_seed_slot(cfg: &SimConfig, slot: u32) -> Result<Self> {
        let shape = cfg.rnn_shape()?;
        let at = shape.offsets();
        let total_vec4s = at.total as usize;
        let mut weights = vec![0.0f32; total_vec4s * 4];

        let seed_lo = cfg.seed as u32;
        let seed_hi = (cfg.seed >> 32) as u32 ^ GENOME_INIT_SALT ^ slot.wrapping_mul(0x9E37_79B1);
        let base_std = cfg.init_weight_std * 4.0;
        let sparsity = cfg.init_sparsity.clamp(0.0, 0.95);
        let leak_lo = cfg.init_leak_min.min(cfg.init_leak_max);
        let leak_hi = cfg.init_leak_min.max(cfg.init_leak_max);

        for vec4_idx in 0..total_vec4s {
            let idx = vec4_idx as u32;
            let r_val = pcg4d([seed_lo, seed_hi, idx, 0x10]);
            let r_mask = pcg4d([seed_lo, seed_hi, idx, 0x20]);
            let out = &mut weights[vec4_idx * 4..vec4_idx * 4 + 4];

            if idx >= at.adhesion {
                // Adhesion matrix: like sticks to like on average, with random cross terms that
                // need not be symmetric (so one tissue can chase or wrap another).
                let row = (idx - at.adhesion) as usize;
                for lane in 0..4 {
                    let like = if lane == row { 0.7 } else { 0.0 };
                    out[lane] = cfg.init_adhesion_std * (like + 0.7 * triangular(r_val[lane]));
                }
                continue;
            }

            if idx >= at.b_leak && idx < at.w_out {
                // Multi-timescale leak biases spanning fast sensors to slow epigenetic memory.
                for lane in 0..4 {
                    let u = (r_val[lane] >> 8) as f32 / 16_777_216.0;
                    out[lane] = leak_lo + u * (leak_hi - leak_lo);
                }
                continue;
            }

            let (scale, apply_sparsity) = if idx < at.w_rec {
                (base_std, true)
            } else if idx < at.b_h {
                (base_std * cfg.init_rec_gain, true)
            } else if idx < at.b_leak {
                (base_std * 0.5, false)
            } else if idx < at.b_out {
                (base_std * cfg.init_out_gain, true)
            } else if idx < at.id_gain {
                (base_std * 0.5, false)
            } else {
                // How strongly a cell's identity scales and shifts its outputs.
                (cfg.init_identity_gain * IDENTITY_MAP_STD, true)
            };

            for lane in 0..4 {
                if apply_sparsity && sparsity > 0.0 {
                    let u = (r_mask[lane] >> 8) as f32 / 16_777_216.0;
                    if u < sparsity {
                        out[lane] = 0.0;
                        continue;
                    }
                }
                out[lane] = triangular(r_val[lane]) * scale;
            }
        }

        debug_assert_eq!(weights.len(), total_vec4s * 4);
        debug_assert!(RNN_OUTPUTS % 4 == 0);

        Ok(Self {
            format_version: GENOME_FORMAT_VERSION,
            rnn_hidden: shape.hidden(),
            rnn_fan_in: shape.fan_in(),
            weights,
        })
    }

    pub fn shape(&self) -> Result<RnnShape> {
        RnnShape::new(self.rnn_hidden, self.rnn_fan_in)
    }

    /// Validates format version, resolved network shape, exact length, and finiteness.
    pub fn validate(&self, expected: RnnShape) -> Result<()> {
        ensure!(
            self.format_version == GENOME_FORMAT_VERSION,
            "unsupported genome format version {} (expected {GENOME_FORMAT_VERSION})",
            self.format_version
        );
        let shape = self.shape()?;
        ensure!(
            shape == expected,
            "genome has {shape}, but world expects {expected}"
        );
        let need = expected.weight_vec4s() as usize * 4;
        ensure!(
            self.weights.len() == need,
            "genome has {} floats, expected {need} for {expected}",
            self.weights.len()
        );
        ensure!(
            self.weights.iter().all(|w| w.is_finite()),
            "genome contains non-finite weights"
        );
        Ok(())
    }

    /// Raw little-endian `f32` bytes matching the GPU uniform buffer.
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.weights)
    }

    /// Deterministic BLAKE3 digest of shape and weights.
    pub fn hash(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.rnn_hidden.to_le_bytes());
        hasher.update(&self.rnn_fan_in.to_le_bytes());
        hasher.update(self.as_bytes());
        hasher.finalize().to_hex().to_string()
    }

    /// Digest of a world's genomes; with a single genome, that genome's [`Self::hash`].
    pub fn set_hash(genomes: &[Self]) -> String {
        if let [genome] = genomes {
            return genome.hash();
        }
        let mut hasher = blake3::Hasher::new();
        for genome in genomes {
            hasher.update(genome.hash().as_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Bias of the growth-drive output: shifts every cell toward division or apoptosis.
    pub fn growth_bias_mut(&mut self) -> &mut f32 {
        let shape = self.shape().expect("genome has a valid shape");
        &mut self.weights[(shape.offsets().b_out * 4 + GROWTH_OUTPUT) as usize]
    }

    /// Returns a deterministically mutated copy perturbing `fraction` of weights with `sigma`.
    pub fn mutate(&self, seed: u64, fraction: f32, sigma: f32) -> Self {
        let mut child = self.clone();
        let frac = fraction.clamp(0.0, 1.0);
        let sig = sigma.max(0.0);
        if frac == 0.0 || sig == 0.0 {
            return child;
        }
        let lo = seed as u32;
        let hi = (seed >> 32) as u32 ^ GENOME_MUT_SALT;
        for (i, w) in child.weights.iter_mut().enumerate() {
            let r = pcg4d([lo, hi, i as u32, 0x30]);
            let u = (r[0] >> 8) as f32 / 16_777_216.0;
            if u < frac {
                *w = (*w + triangular(r[1]) * sig).clamp(-12.0, 12.0);
            }
        }
        child
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_vec_pretty(self)?;
        write_atomic(path, |file| {
            use std::io::Write;
            file.write_all(&json)?;
            Ok(())
        })
    }

    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("cannot read genome {}", path.display()))?;
        let genome: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("cannot parse genome JSON {}", path.display()))?;
        let shape = genome.shape()?;
        genome.validate(shape)?;
        Ok(genome)
    }
}

/// Zero-mean, unit-variance triangular deviate (matches `engine.rs`).
#[inline]
fn triangular(r: u32) -> f32 {
    (((r & 0xFFFF) + (r >> 16)) as f32 / 65535.0 - 1.0) * 2.449_489_7
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_init_and_json_roundtrip() {
        let cfg = SimConfig::search_default();
        let shape = cfg.rnn_shape().unwrap();
        let a = WorldGenome::from_seed(&cfg).unwrap();
        let b = WorldGenome::from_seed(&cfg).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.hash(), b.hash());
        a.validate(shape).unwrap();

        let dir = std::env::temp_dir().join(format!("flutterfly-genome-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.json");
        a.save_json(&path).unwrap();
        let loaded = WorldGenome::load_json(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(loaded, a);

        let mutated = a.mutate(123, 0.15, 0.25);
        assert_ne!(mutated.hash(), a.hash());
        mutated.validate(shape).unwrap();
    }
}
