//! JPEG encoding for native observation frames.
//!
//! Directly reused from Yannik's `sim-server/src/jpeg.rs` (MIT). The only changes are the error
//! type (`String` instead of `anyhow::Error`) and the removal of the tracing dependency.
//! Horizontal strips are compressed in parallel and joined with restart markers, so a decoder
//! can restart independently at every strip boundary.

use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

const MCU: usize = 16;
const MAX_THREADS: usize = 16;

fn sampling(quality: u8) -> (SamplingFactor, usize) {
    if quality < 90 {
        (SamplingFactor::R_4_2_0, 16)
    } else {
        (SamplingFactor::R_4_4_4, 8)
    }
}

pub fn encode_rgba(rgba: &[u8], width: u16, height: u16, quality: u8) -> Result<Vec<u8>, String> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    encode_strips(rgba, width, height, quality, threads.clamp(1, MAX_THREADS))
}

fn encode_strips(
    rgba: &[u8],
    width: u16,
    height: u16,
    quality: u8,
    strips: usize,
) -> Result<Vec<u8>, String> {
    let row = usize::from(width) * 4;
    if width == 0 || height == 0 || rgba.len() != row * usize::from(height) {
        return Err(format!("RGBA buffer does not match {width}x{height}"));
    }
    let rows = usize::from(height).div_ceil(strips * MCU) * MCU;
    let encode = |strip: &[u8]| -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(strip.len() / 8);
        let mut encoder = Encoder::new(&mut out, quality);
        let (factor, mcu) = sampling(quality);
        encoder.set_sampling_factor(factor);
        let mcus = usize::from(width).div_ceil(mcu) * (rows / mcu);
        let interval = u16::try_from(mcus).map_err(|_| "JPEG strip is too large".to_string())?;
        encoder.set_restart_interval(interval);
        encoder
            .encode(strip, width, (strip.len() / row) as u16, ColorType::Rgba)
            .map_err(|e| format!("JPEG encode failed: {e}"))?;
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
            .collect::<Result<Vec<_>, String>>()
    })?;

    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for (i, part) in parts.iter().enumerate() {
        let header = Header::find(part)?;
        let scan = &part[header.scan..part.len() - 2];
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

struct Header {
    height: usize,
    scan: usize,
}

impl Header {
    fn find(jpeg: &[u8]) -> Result<Self, String> {
        let mut at = 2;
        let mut height = None;
        while let Some(&[0xFF, marker, hi, lo]) = jpeg.get(at..at + 4) {
            let next = at + 2 + usize::from(u16::from_be_bytes([hi, lo]));
            match marker {
                0xC0 => height = Some(at + 5),
                0xDA => {
                    let height = height.ok_or_else(|| "JPEG has no frame header".to_string())?;
                    return Ok(Self { height, scan: next });
                }
                _ => {}
            }
            at = next;
        }
        Err("JPEG has no scan".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_join_into_one_stream() {
        let (w, h) = (64u16, 160u16);
        let rgba: Vec<u8> = (0..usize::from(w) * usize::from(h) * 4)
            .map(|i| ((i / 97) % 251) as u8)
            .collect();
        let joined = encode_strips(&rgba, w, h, 85, 3).unwrap();
        assert_eq!(&joined[..2], &[0xFF, 0xD8]);
        assert_eq!(&joined[joined.len() - 2..], &[0xFF, 0xD9]);
    }
}
