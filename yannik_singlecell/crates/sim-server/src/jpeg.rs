//! Multi-threaded JPEG encoding for the live stream.

use anyhow::{Context, Result, ensure};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

/// Largest MCU the encoder uses, so strips of whole multiples end on an MCU row.
const MCU: usize = 16;
const MAX_THREADS: usize = 16;

/// Chroma sampling for a quality, and the side of the MCU that comes with it.
fn sampling(quality: u8) -> (SamplingFactor, usize) {
    if quality < 90 {
        (SamplingFactor::R_4_2_0, 16)
    } else {
        (SamplingFactor::R_4_4_4, 8)
    }
}

/// Encodes tightly packed RGBA as one baseline JPEG. Horizontal strips are compressed in parallel
/// and joined with restart markers, at which a decoder starts afresh just like each strip did.
pub fn encode_rgba(rgba: &[u8], width: u16, height: u16, quality: u8) -> Result<Vec<u8>> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    encode_strips(rgba, width, height, quality, threads.clamp(1, MAX_THREADS))
}

fn encode_strips(
    rgba: &[u8],
    width: u16,
    height: u16,
    quality: u8,
    strips: usize,
) -> Result<Vec<u8>> {
    let row = usize::from(width) * 4;
    ensure!(
        width > 0 && height > 0 && rgba.len() == row * usize::from(height),
        "RGBA buffer does not match {width}x{height}"
    );
    let rows = usize::from(height).div_ceil(strips * MCU) * MCU;
    let encode = |strip: &[u8]| -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(strip.len() / 8);
        let mut encoder = Encoder::new(&mut out, quality);
        let (factor, mcu) = sampling(quality);
        encoder.set_sampling_factor(factor);
        let mcus = usize::from(width).div_ceil(mcu) * (rows / mcu);
        encoder.set_restart_interval(u16::try_from(mcus).context("JPEG strip is too large")?);
        encoder.encode(strip, width, (strip.len() / row) as u16, ColorType::Rgba)?;
        Ok(out)
    };
    let parts = std::thread::scope(|scope| {
        let workers: Vec<_> = rgba
            .chunks(rows * row)
            .map(|strip| scope.spawn(move || encode(strip)))
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("JPEG strip encoder panicked"))
            .collect::<Result<Vec<_>>>()
    })?;

    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for (i, part) in parts.iter().enumerate() {
        let header = Header::find(part)?;
        let scan = &part[header.scan..part.len() - 2]; // without the end-of-image marker
        if i == 0 {
            out.extend_from_slice(&part[..header.scan]);
            out[header.height..header.height + 2].copy_from_slice(&height.to_be_bytes());
        } else {
            out.extend_from_slice(&[0xFF, 0xD0 + ((i - 1) % 8) as u8]);
        }
        out.extend_from_slice(scan);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

/// Offsets into an encoded JPEG: the frame height field and the first byte of scan data.
struct Header {
    height: usize,
    scan: usize,
}

impl Header {
    fn find(jpeg: &[u8]) -> Result<Self> {
        let mut at = 2; // after the start-of-image marker
        let mut height = None;
        while let Some(&[0xFF, marker, hi, lo]) = jpeg.get(at..at + 4) {
            let next = at + 2 + usize::from(u16::from_be_bytes([hi, lo]));
            match marker {
                0xC0 => height = Some(at + 5),
                0xDA => {
                    let height = height.context("JPEG has no frame header")?;
                    return Ok(Self { height, scan: next });
                }
                _ => {}
            }
            at = next;
        }
        anyhow::bail!("JPEG has no scan")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_join_into_the_same_file_as_one_encoder_with_restarts() {
        for (w, h, strips) in [
            (64u16, 160u16, 3),
            (70, 333, 16),
            (1920, 1080, 16),
            (16, 8, 4),
        ] {
            let mut x = 7u32;
            let rgba: Vec<u8> = (0..usize::from(w) * usize::from(h) * 4)
                .map(|i| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((i / 97) as u8).wrapping_add((x >> 29) as u8)
                })
                .collect();
            for quality in [80, 92] {
                let mut whole = Vec::new();
                let mut encoder = Encoder::new(&mut whole, quality);
                let (factor, mcu) = sampling(quality);
                encoder.set_sampling_factor(factor);
                let rows = usize::from(h).div_ceil(strips * MCU) * MCU;
                let interval = usize::from(w).div_ceil(mcu) * (rows / mcu);
                encoder.set_restart_interval(interval as u16);
                encoder.encode(&rgba, w, h, ColorType::Rgba).unwrap();
                let joined = encode_strips(&rgba, w, h, quality, strips).unwrap();
                assert!(joined == whole, "{w}x{h} q{quality} differs");
            }
        }
    }
}
