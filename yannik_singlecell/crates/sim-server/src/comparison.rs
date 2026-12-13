//! Video frames that show one or both worlds of an experiment, with optional overlays, and the
//! frame loop that the `render` command and the dashboard's video jobs share.
//!
//! Overlays are drawn into the rendered RGBA frame on the CPU, so every output goes through the
//! same MP4 encoder. With no overlays and a single world, a frame is exactly what the renderer
//! produced.

use std::time::{Duration, Instant};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sim_core::butterfly::InterventionRecord;
use sim_core::config::{CameraState, RenderConfig};
use sim_core::experiment::PopulationSample;
use sim_core::{FieldAutoRange, SimEngine, SimRenderer};
use tiny_skia::{FillRule, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};

use crate::video::Mp4Encoder;

/// Colours of the two worlds, everywhere: dashboard, graph and videos.
pub const ORIGINAL: [u8; 3] = [0x4c, 0xd4, 0xe6];
pub const ALTERED: [u8; 3] = [0xff, 0xb0, 0x3d];
const BACKGROUND: [u8; 3] = [0x09, 0x0b, 0x0f];

/// The overlays a video can carry. All off gives a clean picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Overlays {
    /// "Original" / "Altered" on each world.
    pub labels: bool,
    /// The tick, and ticks since the change.
    pub tick: bool,
    /// Live cells of each world.
    pub population: bool,
    /// Animated population graph below the worlds.
    pub graph: bool,
    /// A fading ring where the change was made.
    pub highlight: bool,
    /// What was changed, written on the altered world for the first seconds.
    pub caption: bool,
}

impl Overlays {
    /// What a comparison shows unless told otherwise. Individual worlds stay clean.
    pub fn comparison(from_fork_point: bool) -> Self {
        Self {
            labels: true,
            tick: true,
            population: true,
            graph: false,
            highlight: from_fork_point,
            caption: from_fork_point,
        }
    }

    pub fn needs_populations(&self) -> bool {
        self.population || self.graph
    }
}

/// Which worlds one output file shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Composition {
    Main,
    Fork,
    /// Original on the left, altered on the right.
    SideBySide,
}

/// One video file being written.
pub struct Output {
    pub composition: Composition,
    pub overlays: Overlays,
    pub encoder: Mp4Encoder,
}

/// What the overlays of one frame need to know.
pub struct FrameInfo<'a> {
    pub tick: u32,
    /// Tick of the intervention, if the video belongs to an experiment.
    pub fork_tick: Option<u32>,
    /// Tick of the first and last frame, for the graph's time axis.
    pub start_tick: u32,
    pub end_tick: u32,
    /// Populations up to and including this frame.
    pub history: &'a [PopulationSample],
    pub has_fork: bool,
    pub record: Option<&'a InterventionRecord>,
    /// Seconds of video since the intervention, if the video starts at it.
    pub since_fork_s: Option<f32>,
}

/// How long the highlight ring and the caption stay fully visible, then fade out.
const HIGHLIGHT_S: (f32, f32) = (2.5, 4.0);
const CAPTION_S: (f32, f32) = (4.5, 6.0);

fn fade(t: Option<f32>, (hold, end): (f32, f32)) -> f32 {
    match t {
        None => 1.0,
        Some(t) if t <= hold => 1.0,
        Some(t) => (1.0 - (t - hold) / (end - hold)).clamp(0.0, 1.0),
    }
}

struct Pane {
    fork: bool,
    x: u32,
    width: u32,
    height: u32,
}

/// Draws frames; holds the font.
pub struct Compositor {
    font: FontRef<'static>,
}

static FONT: &[u8] = include_bytes!("../assets/Inter-SemiBold.otf");

impl Compositor {
    pub fn new() -> Result<Self> {
        Ok(Self { font: FontRef::try_from_slice(FONT).context("bundled font is unreadable")? })
    }

    /// One frame of `composition`, `width` x `height`, tightly packed sRGB RGBA.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &self,
        renderer: &mut SimRenderer,
        main: &SimEngine,
        fork: Option<&SimEngine>,
        composition: Composition,
        overlays: &Overlays,
        camera: &CameraState,
        style: &RenderConfig,
        (width, height): (u32, u32),
        supersample: bool,
        info: &FrameInfo,
    ) -> Result<Vec<u8>> {
        let world_h = if overlays.graph { (height as f32 * 0.74) as u32 & !1 } else { height };
        let panes = match composition {
            Composition::Main => vec![Pane { fork: false, x: 0, width, height: world_h }],
            Composition::Fork => vec![Pane { fork: true, x: 0, width, height: world_h }],
            Composition::SideBySide => {
                let half = width / 2;
                vec![
                    Pane { fork: false, x: 0, width: half, height: world_h },
                    Pane { fork: true, x: half, width: half, height: world_h },
                ]
            }
        };
        let plain = panes.len() == 1 && world_h == height && *overlays == Overlays::default();
        let mut canvas = if plain { Vec::new() } else { background(width, height) };
        for pane in &panes {
            let engine = if pane.fork { fork.context("this video needs the altered world")? } else { main };
            let world = engine.resources();
            let rgba = if supersample {
                renderer.render_to_rgba8_supersampled(&world, camera, style, pane.width, pane.height)?
            } else {
                renderer.render_to_rgba8(&world, camera, style, pane.width, pane.height)?
            };
            if plain {
                return Ok(rgba);
            }
            let row = pane.width as usize * 4;
            for (y, src) in rgba.chunks_exact(row).enumerate() {
                let at = (y * width as usize + pane.x as usize) * 4;
                canvas[at..at + row].copy_from_slice(src);
            }
        }
        let size = tiny_skia::IntSize::from_wh(width, height).context("empty frame")?;
        let mut pixmap = Pixmap::from_vec(canvas, size).context("frame size")?;
        let u = height as f32 / 1080.0;
        let grid = main.config().grid_size as f32;
        if panes.len() == 2 {
            let x = (width / 2) as f32;
            let mut path = PathBuilder::new();
            path.move_to(x, 0.0);
            path.line_to(x, world_h as f32);
            stroke(&mut pixmap, &path.finish().unwrap(), [255, 255, 255], 0.55, 2.0 * u);
        }
        let last = info.history.last();
        for pane in &panes {
            let (x0, pw, ph) = (pane.x as f32, pane.width as f32, pane.height as f32);
            let tint = if pane.fork { ALTERED } else { ORIGINAL };
            let ppw = pw.min(ph) / grid * camera.zoom.max(1e-3);
            if overlays.highlight
                && let Some(record) = info.record
            {
                let alpha = fade(info.since_fork_s, HIGHLIGHT_S);
                if alpha > 0.0 {
                    let [fx, fy] = record.focus();
                    let cx = x0 + pw / 2.0 + wrap_delta(fx - camera.cx, grid) * ppw;
                    let cy = ph / 2.0 + wrap_delta(fy - camera.cy, grid) * ppw;
                    let diameter = main.config().cell_diameter_texels * ppw;
                    let r = (2.2 * diameter).max(22.0 * u);
                    if let Some(ring) = PathBuilder::from_circle(cx, cy, r) {
                        stroke(&mut pixmap, &ring, [0, 0, 0], 0.5 * alpha, 6.0 * u);
                        stroke(&mut pixmap, &ring, tint, alpha, 3.0 * u);
                    }
                    if let Some(ring) = PathBuilder::from_circle(cx, cy, r * 1.7) {
                        stroke(&mut pixmap, &ring, tint, 0.45 * alpha, 1.5 * u);
                    }
                }
            }
            let mut lines: Vec<(String, [u8; 3])> = Vec::new();
            if overlays.labels {
                lines.push((if pane.fork { "Altered" } else { "Original" }.into(), tint));
            }
            if overlays.population
                && let Some(s) = last
            {
                let pop = if pane.fork { s.fork } else { s.main };
                let mut text = format!("{} cells", thousands(i64::from(pop)));
                if pane.fork && info.has_fork {
                    text += &format!("  ({})", signed(i64::from(s.fork) - i64::from(s.main)));
                }
                lines.push((text, [235, 238, 242]));
            }
            let mut y = 30.0 * u;
            for (i, (text, colour)) in lines.iter().enumerate() {
                let size = if i == 0 && overlays.labels { 34.0 } else { 26.0 } * u;
                y += self.pill(&mut pixmap, text, x0 + 30.0 * u, y, size, *colour, 1.0) + 10.0 * u;
            }
            if overlays.caption
                && (pane.fork || panes.len() == 1)
                && let Some(record) = info.record
            {
                let alpha = fade(info.since_fork_s, CAPTION_S);
                if alpha > 0.0 {
                    let text = record.describe();
                    let size = 30.0 * u;
                    let w = self.text_width(&text, size) + 36.0 * u;
                    let x = x0 + (pw - w).max(0.0) / 2.0;
                    self.pill(&mut pixmap, &text, x, ph - 90.0 * u, size, [255, 255, 255], alpha);
                }
            }
        }
        if overlays.tick {
            let mut text = format!("Tick {}", thousands(i64::from(info.tick)));
            if let Some(fork) = info.fork_tick {
                text += &format!("  ·  {} since the change", signed(i64::from(info.tick) - i64::from(fork)));
            }
            let size = 26.0 * u;
            let w = self.text_width(&text, size) + 36.0 * u;
            self.pill(&mut pixmap, &text, width as f32 - w - 30.0 * u, 30.0 * u, size, [235, 238, 242], 1.0);
        }
        if overlays.graph {
            self.graph(&mut pixmap, info, world_h as f32, u);
        }
        Ok(pixmap.take())
    }

    fn text_width(&self, text: &str, size: f32) -> f32 {
        let font = self.font.as_scaled(PxScale::from(size));
        let mut width = 0.0;
        let mut prev = None;
        for c in text.chars() {
            let id = font.glyph_id(c);
            if let Some(p) = prev {
                width += font.kern(p, id);
            }
            width += font.h_advance(id);
            prev = Some(id);
        }
        width
    }

    /// Text with its baseline at `y`, blended with `alpha`.
    fn text(&self, pm: &mut Pixmap, text: &str, x: f32, y: f32, size: f32, colour: [u8; 3], alpha: f32) {
        let font = self.font.as_scaled(PxScale::from(size));
        let (w, h) = (pm.width() as i32, pm.height() as i32);
        let data = pm.data_mut();
        let mut caret = x;
        let mut prev = None;
        for c in text.chars() {
            let id = font.glyph_id(c);
            if let Some(p) = prev {
                caret += font.kern(p, id);
            }
            let glyph = id.with_scale_and_position(PxScale::from(size), point(caret, y));
            caret += font.h_advance(id);
            prev = Some(id);
            let Some(outline) = self.font.outline_glyph(glyph) else { continue };
            let bounds = outline.px_bounds();
            outline.draw(|gx, gy, coverage| {
                let px = bounds.min.x as i32 + gx as i32;
                let py = bounds.min.y as i32 + gy as i32;
                if px < 0 || py < 0 || px >= w || py >= h {
                    return;
                }
                let a = (coverage * alpha).clamp(0.0, 1.0);
                let at = (py * w + px) as usize * 4;
                for (i, &c) in colour.iter().enumerate() {
                    let d = f32::from(data[at + i]);
                    data[at + i] = (d + (f32::from(c) - d) * a).round() as u8;
                }
            });
        }
    }

    /// Text on a dark rounded backdrop whose top-left corner is `(x, y)`. Returns its height.
    #[allow(clippy::too_many_arguments)]
    fn pill(&self, pm: &mut Pixmap, text: &str, x: f32, y: f32, size: f32, colour: [u8; 3], alpha: f32) -> f32 {
        let (pad_x, pad_y) = (0.6 * size, 0.32 * size);
        let height = size + 2.0 * pad_y;
        let width = self.text_width(text, size) + 2.0 * pad_x;
        if let Some(path) = rounded_rect(x, y, width, height, height / 2.0) {
            fill(pm, &path, [0, 0, 0], 0.58 * alpha);
        }
        let ascent = self.font.as_scaled(PxScale::from(size)).ascent();
        let baseline = y + pad_y + (size + ascent) / 2.0 - size * 0.1;
        self.text(pm, text, x + pad_x, baseline, size, colour, alpha);
        height
    }

    /// Animated population graph filling the frame below `top`.
    fn graph(&self, pm: &mut Pixmap, info: &FrameInfo, top: f32, u: f32) {
        let (w, h) = (pm.width() as f32, pm.height() as f32);
        let mut sep = PathBuilder::new();
        sep.move_to(0.0, top);
        sep.line_to(w, top);
        stroke(pm, &sep.finish().unwrap(), [255, 255, 255], 0.18, 1.5 * u);
        let Some(last) = info.history.last() else { return };
        let origin = info.fork_tick.unwrap_or(info.start_tick);
        let (left, right) = (130.0 * u, w - 40.0 * u);
        let (plot_top, bottom) = (top + 64.0 * u, h - 52.0 * u);
        if right <= left || bottom <= plot_top {
            return;
        }

        // Legend: current values and their difference.
        let size = 26.0 * u;
        let mut x = left;
        let base = top + 42.0 * u;
        let mut entry = |pm: &mut Pixmap, label: &str, value: String, colour: [u8; 3]| {
            if let Some(dot) = PathBuilder::from_circle(x + 7.0 * u, base - 9.0 * u, 7.0 * u) {
                fill(pm, &dot, colour, 1.0);
            }
            x += 22.0 * u;
            self.text(pm, label, x, base, size, colour, 1.0);
            x += self.text_width(label, size) + 12.0 * u;
            self.text(pm, &value, x, base, size, [235, 238, 242], 1.0);
            x += self.text_width(&value, size) + 40.0 * u;
        };
        entry(pm, "Original", thousands(i64::from(last.main)), ORIGINAL);
        if info.has_fork {
            entry(pm, "Altered", thousands(i64::from(last.fork)), ALTERED);
            let diff = signed(i64::from(last.fork) - i64::from(last.main));
            self.text(pm, &format!("Difference {diff}"), x, base, size, [170, 176, 186], 1.0);
        }

        // Axes: the real population, padded, with round steps.
        let values = info.history.iter().flat_map(|s| {
            let fork = info.has_fork.then_some(s.fork);
            std::iter::once(s.main).chain(fork)
        });
        let (lo, hi) = values.fold((u32::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let span = f64::from(hi - lo).max(f64::from(hi) * 0.02).max(10.0);
        let step = nice_step(span / 4.0);
        let y_min = ((f64::from(lo) - span * 0.1) / step).floor() * step;
        let y_max = ((f64::from(hi) + span * 0.1) / step).ceil() * step;
        let x_span = f64::from(info.end_tick.saturating_sub(origin).max(1));
        let px = |tick: u32| left + ((f64::from(tick.saturating_sub(origin)) / x_span) as f32) * (right - left);
        let py = |v: f64| bottom - (((v - y_min) / (y_max - y_min)) as f32) * (bottom - plot_top);
        let label = 20.0 * u;
        let mut v = y_min;
        while v <= y_max + step * 0.01 {
            let y = py(v);
            let mut line = PathBuilder::new();
            line.move_to(left, y);
            line.line_to(right, y);
            stroke(pm, &line.finish().unwrap(), [255, 255, 255], 0.08, 1.0 * u);
            let text = thousands(v.round() as i64);
            let tw = self.text_width(&text, label);
            self.text(pm, &text, left - tw - 14.0 * u, y + label * 0.35, label, [150, 156, 166], 1.0);
            v += step;
        }
        let x_step = nice_step(x_span / 5.0).max(1.0);
        let mut t = 0.0;
        while t <= x_span + 0.5 {
            let x = left + (t / x_span) as f32 * (right - left);
            let text = if info.fork_tick.is_some() { signed(t as i64) } else { thousands(t as i64) };
            let tw = self.text_width(&text, label);
            self.text(pm, &text, x - tw / 2.0, bottom + 32.0 * u, label, [150, 156, 166], 1.0);
            t += x_step;
        }
        let mut axis = PathBuilder::new();
        axis.move_to(left, plot_top);
        axis.line_to(left, bottom);
        axis.line_to(right, bottom);
        stroke(pm, &axis.finish().unwrap(), [255, 255, 255], 0.3, 1.5 * u);

        let series = |fork: bool| {
            let mut path = PathBuilder::new();
            for (i, s) in info.history.iter().enumerate() {
                let (x, y) = (px(s.tick), py(f64::from(if fork { s.fork } else { s.main })));
                if i == 0 { path.move_to(x, y) } else { path.line_to(x, y) }
            }
            if info.history.len() == 1 {
                path.line_to(px(last.tick) + 0.5, py(f64::from(if fork { last.fork } else { last.main })));
            }
            path.finish()
        };
        // The original is drawn wider underneath, so it stays visible where the two agree.
        if let Some(path) = series(false) {
            stroke(pm, &path, ORIGINAL, 1.0, if info.has_fork { 5.0 } else { 3.0 } * u);
        }
        if info.has_fork
            && let Some(path) = series(true)
        {
            stroke(pm, &path, ALTERED, 1.0, 2.0 * u);
        }
        let mut now = PathBuilder::new();
        now.move_to(px(info.tick), plot_top);
        now.line_to(px(info.tick), bottom);
        stroke(pm, &now.finish().unwrap(), [255, 255, 255], 0.35, 1.5 * u);
    }
}

fn background(width: u32, height: u32) -> Vec<u8> {
    let [r, g, b] = BACKGROUND;
    [r, g, b, 255].repeat(width as usize * height as usize)
}

fn paint(colour: [u8; 3], alpha: f32) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(colour[0], colour[1], colour[2], (alpha.clamp(0.0, 1.0) * 255.0) as u8);
    paint.anti_alias = true;
    paint
}

fn stroke(pm: &mut Pixmap, path: &Path, colour: [u8; 3], alpha: f32, width: f32) {
    let stroke = Stroke { width, ..Stroke::default() };
    pm.stroke_path(path, &paint(colour, alpha), &stroke, Transform::identity(), None);
}

fn fill(pm: &mut Pixmap, path: &Path, colour: [u8; 3], alpha: f32) {
    pm.fill_path(path, &paint(colour, alpha), FillRule::Winding, Transform::identity(), None);
}

fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    let r = r.min(w / 2.0).min(h / 2.0);
    let mut p = PathBuilder::new();
    p.move_to(x + r, y);
    p.line_to(x + w - r, y);
    p.quad_to(x + w, y, x + w, y + r);
    p.line_to(x + w, y + h - r);
    p.quad_to(x + w, y + h, x + w - r, y + h);
    p.line_to(x + r, y + h);
    p.quad_to(x, y + h, x, y + h - r);
    p.line_to(x, y + r);
    p.quad_to(x, y, x + r, y);
    p.close();
    p.finish()
}

fn wrap_delta(d: f32, g: f32) -> f32 {
    d - g * (d / g).round()
}

/// 1, 2 or 5 times a power of ten, at least `raw`.
fn nice_step(raw: f64) -> f64 {
    let raw = raw.max(1e-9);
    let base = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * base).find(|&s| s >= raw).unwrap_or(10.0 * base)
}

pub fn thousands(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

fn signed(n: i64) -> String {
    if n > 0 { format!("+{}", thousands(n)) } else if n < 0 { format!("−{}", thousands(-n)) } else { "±0".into() }
}

/// Everything the frame loop needs.
pub struct Shoot<'a> {
    pub main: &'a mut SimEngine,
    pub fork: Option<&'a mut SimEngine>,
    pub renderer: &'a mut SimRenderer,
    pub outputs: &'a mut [Output],
    pub frames: u32,
    pub ticks_per_frame: u32,
    pub fps: u32,
    pub size: (u32, u32),
    pub supersample: bool,
    pub record: Option<InterventionRecord>,
    pub fork_tick: Option<u32>,
    /// The first frame is the moment of the intervention.
    pub from_fork_point: bool,
}

/// Per-frame camera and look; may move the camera, e.g. to follow an organism.
pub type Direct<'a> =
    dyn FnMut(u32, &SimEngine, Option<&SimEngine>, &mut CameraState, &mut RenderConfig) -> Result<()> + 'a;

/// Renders `shoot.frames` frames into every output, advancing both worlds by the same ticks
/// between frames. All outputs get the same number of frames. Returns false, leaving the files
/// unfinished, once `progress(frame)` says to stop.
pub fn shoot(
    shoot: Shoot,
    camera: &mut CameraState,
    style: &mut RenderConfig,
    direct: &mut Direct,
    progress: &mut dyn FnMut(u32) -> bool,
) -> Result<bool> {
    let Shoot {
        main,
        mut fork,
        renderer,
        outputs,
        frames,
        ticks_per_frame,
        fps,
        size,
        supersample,
        record,
        fork_tick,
        from_fork_point,
    } = shoot;
    let compositor = Compositor::new()?;
    let mut auto_range = FieldAutoRange::default();
    let need_stats = outputs.iter().any(|o| o.overlays.needs_populations());
    let start_tick = main.tick();
    let end_tick = start_tick + frames.saturating_sub(1) * ticks_per_frame;
    let mut history = Vec::new();
    let t0 = Instant::now();
    for frame in 0..frames {
        if !progress(frame) {
            return Ok(false);
        }
        if frame > 0 {
            // The altered world takes the original's food, as it did live.
            match fork.as_deref_mut() {
                Some(f) => main.step_with_follower(f, ticks_per_frame),
                None => main.step(ticks_per_frame),
            }
        }
        let fork_ref = fork.as_deref();
        direct(frame, main, fork_ref, camera, style)?;
        let seconds = f64::from(frame) / f64::from(fps);
        auto_range.update_at(t0 + Duration::from_secs_f64(seconds), renderer, &main.resources(), style)?;
        if need_stats {
            history.push(PopulationSample {
                tick: main.tick(),
                main: main.read_stats().live_count,
                fork: fork_ref.map_or(0, |f| f.read_stats().live_count),
            });
        }
        let info = FrameInfo {
            tick: main.tick(),
            fork_tick,
            start_tick,
            end_tick,
            history: &history,
            has_fork: fork_ref.is_some(),
            record: record.as_ref(),
            since_fork_s: from_fork_point.then_some(seconds as f32),
        };
        for out in outputs.iter_mut() {
            let rgba = compositor.frame(
                renderer, main, fork_ref, out.composition, &out.overlays, camera, style, size,
                supersample, &info,
            )?;
            out.encoder.write(&rgba)?;
        }
    }
    for out in outputs.iter_mut() {
        out.encoder.finish()?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::butterfly::{Change, Intervention};
    use sim_core::config::SimConfig;
    use sim_core::GpuContext;

    #[test]
    fn numbers_read_well() {
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(thousands(-1000), "-1,000");
        assert_eq!(signed(12), "+12");
        assert_eq!(signed(0), "±0");
        assert_eq!(nice_step(3.2), 5.0);
        assert_eq!(nice_step(1200.0), 2000.0);
        assert_eq!(fade(Some(0.0), HIGHLIGHT_S), 1.0);
        assert_eq!(fade(Some(10.0), HIGHLIGHT_S), 0.0);
        assert_eq!(fade(None, HIGHLIGHT_S), 1.0);
    }

    #[test]
    fn side_by_side_is_both_worlds_next_to_each_other() {
        let Some(gpu) = (0..GpuContext::list_adapters().len())
            .find_map(|i| GpuContext::new_headless(i).ok())
        else {
            return;
        };
        let cfg = SimConfig {
            grid_size: 136,
            max_cells: 4096,
            initial_pop: 1500,
            target_pop: 2000,
            ..SimConfig::search_default()
        };
        let engine = || SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone()).unwrap();
        let (mut main, mut fork) = (engine(), engine());
        main.step(5);
        fork.step(9);
        let mut renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            16,
            16,
        )
        .unwrap();
        let compositor = Compositor::new().unwrap();
        let camera = CameraState { zoom: 2.0, ..CameraState::centered(136) };
        let style = RenderConfig::default();
        let record = InterventionRecord {
            tick: 0,
            slot: 0,
            cell_id: 1,
            position: [60.0, 70.0],
            action: Intervention::Kill,
            change: Change::Removed,
        };
        let history = [
            PopulationSample { tick: 0, main: 1500, fork: 1499 },
            PopulationSample { tick: 9, main: 1510, fork: 1503 },
        ];
        let info = FrameInfo {
            tick: 9,
            fork_tick: Some(0),
            start_tick: 0,
            end_tick: 100,
            history: &history,
            has_fork: true,
            record: Some(&record),
            since_fork_s: Some(1.0),
        };
        let (w, h) = (256usize, 128usize);
        let mut frame = |composition, overlays: &Overlays| {
            compositor
                .frame(&mut renderer, &main, Some(&fork), composition, overlays, &camera, &style, (w as u32, h as u32), false, &info)
                .unwrap()
        };
        let both = frame(Composition::SideBySide, &Overlays::default());
        let all = Overlays { labels: true, tick: true, population: true, graph: true, highlight: true, caption: true };
        assert_eq!(frame(Composition::SideBySide, &all).len(), w * h * 4);
        assert_eq!(frame(Composition::Fork, &all).len(), w * h * 4);
        let alone = frame(Composition::Main, &Overlays::default());
        let left = renderer.render_to_rgba8(&main.resources(), &camera, &style, 128, 128).unwrap();
        let right = renderer.render_to_rgba8(&fork.resources(), &camera, &style, 128, 128).unwrap();
        assert_eq!(alone, renderer.render_to_rgba8(&main.resources(), &camera, &style, 256, 128).unwrap());
        assert_ne!(left, right);
        // Two pixels either side of the seam carry the divider.
        for y in 0..h {
            let row = &both[y * w * 4..(y + 1) * w * 4];
            assert_eq!(&row[..504], &left[y * 512..y * 512 + 504], "row {y}");
            assert_eq!(&row[520..], &right[y * 512 + 8..(y + 1) * 512], "row {y}");
        }
    }
}
