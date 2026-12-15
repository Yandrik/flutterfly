//! Flutterfly in the browser: one world simulated and drawn on the page's GPU through WebGPU.
//!
//! Everything here runs on the browser's event loop. Stepping and drawing only queue GPU work;
//! whatever has to come back to the CPU (stats, ...) is a `Promise`, because a browser can only
//! hand GPU memory back once control has returned to it.
#![cfg(target_arch = "wasm32")]

use std::io::Write;

use sim_core::{
    CameraState, GenomeSample, GenomeSampler, GpuContext, RenderConfig, SimConfig, SimEngine,
    SimRenderer, SimStats,
};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
    // Without a clock: `SystemTime` panics in a browser.
    let _ = tracing_subscriber::fmt()
        .with_writer(|| ConsoleLine(Vec::new()))
        .without_time()
        .with_max_level(tracing::Level::INFO)
        .try_init();
}

/// One log line, sent to the browser console when the formatter drops it.
struct ConsoleLine(Vec<u8>);

impl Write for ConsoleLine {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for ConsoleLine {
    fn drop(&mut self) {
        let line = String::from_utf8_lossy(&self.0);
        let line = line.trim_end();
        if !line.is_empty() {
            web_sys::console::log_1(&line.into());
        }
    }
}

fn js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// The config of a built-in preset, as JSON: `search`, `clonal`, `adhesion`, `membrane`, ...
#[wasm_bindgen]
pub fn preset(name: &str) -> Result<String, JsError> {
    let cfg = match name {
        "membrane" | "vesicles" | "membrane_vesicles_512" => SimConfig::membrane_vesicles_512(),
        "search" | "default" | "butterfly_search_512" => SimConfig::search_default(),
        "clonal" | "clonal_butterfly_512" => SimConfig::clonal_butterfly_512(),
        "adhesion" | "adhesion_tissues" | "adhesion_tissues_512" => {
            SimConfig::adhesion_tissues_512()
        }
        "adhesion_colonies" | "adhesion_colonies_512" => SimConfig::adhesion_colonies_512(),
        "hero" | "hero_1m" | "hero_1m_1024" => SimConfig::hero_1m(),
        other => return Err(JsError::new(&format!("Unknown preset {other:?}"))),
    };
    serde_json::to_string(&cfg).map_err(js_error)
}

/// A world on the browser's GPU, drawn into one canvas, or into none for background runs.
#[wasm_bindgen]
pub struct World {
    gpu: GpuContext,
    engine: SimEngine,
    renderer: SimRenderer,
    canvas: Option<Canvas>,
    camera: CameraState,
    render: RenderConfig,
    /// Made on the first genome sample.
    sampler: Option<GenomeSampler>,
}

struct Canvas {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

fn parse_config(json: &str) -> Result<SimConfig, JsError> {
    let cfg: SimConfig = serde_json::from_str(json).map_err(js_error)?;
    cfg.validate().map_err(js_error)?;
    Ok(cfg)
}

#[wasm_bindgen]
impl World {
    /// Starts the world described by `config` (a `SimConfig` as JSON, e.g. from [`preset`]; left
    /// out fields keep the search defaults) at tick 0. It draws into `canvas`, an
    /// `HTMLCanvasElement` or an `OffscreenCanvas`, or with `null` only into snapshots.
    pub async fn create(canvas: JsValue, config: String) -> Result<World, JsError> {
        let cfg = parse_config(&config)?;
        let gpu = GpuContext::new_browser().await.map_err(js_error)?;
        gpu.device.on_uncaptured_error(Box::new(|error| {
            tracing::error!("WebGPU error: {error}");
        }));
        let target = if canvas.is_null() || canvas.is_undefined() {
            None
        } else if let Some(canvas) = canvas.dyn_ref::<web_sys::HtmlCanvasElement>() {
            Some((
                wgpu::SurfaceTarget::Canvas(canvas.clone()),
                canvas.width(),
                canvas.height(),
            ))
        } else if let Some(canvas) = canvas.dyn_ref::<web_sys::OffscreenCanvas>() {
            let (w, h) = (canvas.width(), canvas.height());
            Some((wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone()), w, h))
        } else {
            return Err(JsError::new(
                "Expected an HTMLCanvasElement, an OffscreenCanvas or null",
            ));
        };
        let canvas = match target {
            None => None,
            Some((target, width, height)) => {
                let surface = gpu.instance.create_surface(target).map_err(js_error)?;
                let caps = surface.get_capabilities(&gpu.adapter);
                // Browsers offer plain (not sRGB) formats; the renderer encodes sRGB itself then.
                let format = caps
                    .formats
                    .first()
                    .copied()
                    .ok_or_else(|| JsError::new("No canvas format"))?;
                let config = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format,
                    width: width.max(1),
                    height: height.max(1),
                    present_mode: wgpu::PresentMode::Fifo,
                    alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                    view_formats: vec![],
                    desired_maximum_frame_latency: 2,
                };
                surface.configure(&gpu.device, &config);
                Some(Canvas { surface, config })
            }
        };
        let (format, width, height) = canvas
            .as_ref()
            .map_or((wgpu::TextureFormat::Rgba8Unorm, 1, 1), |c| {
                (c.config.format, c.config.width, c.config.height)
            });
        let camera = CameraState::centered(cfg.grid_size);
        let engine =
            SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).map_err(js_error)?;
        let renderer =
            SimRenderer::new(gpu.device.clone(), gpu.queue.clone(), format, width, height)
                .map_err(js_error)?;
        Ok(World {
            gpu,
            engine,
            renderer,
            canvas,
            camera,
            render: RenderConfig::default(),
            sampler: None,
        })
    }

    /// Replaces the world with a new one from `config` at tick 0, on the same GPU device. The
    /// camera goes back to the whole world; the look stays.
    pub fn reset(&mut self, config: String) -> Result<(), JsError> {
        let cfg = parse_config(&config)?;
        self.camera = CameraState::centered(cfg.grid_size);
        self.engine = SimEngine::new(self.gpu.device.clone(), self.gpu.queue.clone(), cfg)
            .map_err(js_error)?;
        Ok(())
    }

    /// Queues `steps` ticks on the GPU without waiting for them.
    pub fn step(&mut self, steps: u32) {
        self.engine.step(steps);
    }

    /// Ticks queued so far.
    pub fn tick(&self) -> u32 {
        self.engine.tick()
    }

    /// The world's config as JSON.
    pub fn config(&self) -> Result<String, JsError> {
        serde_json::to_string(self.engine.config()).map_err(js_error)
    }

    /// Draws the current state into the canvas.
    pub fn render(&mut self) -> Result<(), JsError> {
        let Some(canvas) = &self.canvas else {
            return Err(JsError::new("This world has no canvas"));
        };
        let frame = match canvas.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                canvas.surface.configure(&self.gpu.device, &canvas.config);
                return Ok(());
            }
            Err(error) => return Err(js_error(error)),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("web frame"),
            });
        let resources = self.engine.resources();
        self.renderer
            .render_to_view(&mut encoder, &view, &resources, &self.camera, &self.render);
        self.gpu.queue.submit([encoder.finish()]);
        frame.present();
        Ok(())
    }

    /// Resolves to a `width` x `height` picture of the current view as RGBA8 bytes (top row
    /// first), drawn offscreen: for thumbnails, and where no canvas can be shown.
    pub fn snapshot(&mut self, width: u32, height: u32) -> Result<js_sys::Promise, JsError> {
        let resources = self.engine.resources();
        let snapshot = self
            .renderer
            .snapshot(&resources, &self.camera, &self.render, width, height)
            .map_err(js_error)?;
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            let rgba = snapshot
                .rgba()
                .await
                .map_err(|e| JsValue::from(js_error(e)))?;
            Ok(js_sys::Uint8Array::from(rgba.as_slice()).into())
        }))
    }

    /// Follows a new canvas size, in device pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        let Some(canvas) = &mut self.canvas else {
            return;
        };
        if (width, height) == (canvas.config.width, canvas.config.height) {
            return;
        }
        canvas.config.width = width;
        canvas.config.height = height;
        canvas.surface.configure(&self.gpu.device, &canvas.config);
        self.renderer.resize(width, height);
    }

    /// Centre (world texels) and zoom (1 = the world's height fills the canvas).
    pub fn set_camera(&mut self, cx: f32, cy: f32, zoom: f32) {
        self.camera = CameraState { cx, cy, zoom };
        self.camera.wrap(self.engine.config().grid_size);
    }

    /// The look, as a partial `RenderConfig` in JSON; fields left out keep their value.
    pub fn set_render(&mut self, json: &str) -> Result<(), JsError> {
        let mut value = serde_json::to_value(&self.render).map_err(js_error)?;
        let patch: serde_json::Value = serde_json::from_str(json).map_err(js_error)?;
        if let (Some(base), Some(patch)) = (value.as_object_mut(), patch.as_object()) {
            for (key, v) in patch {
                base.insert(key.clone(), v.clone());
            }
        }
        self.render = serde_json::from_value(value).map_err(js_error)?;
        Ok(())
    }

    /// Resolves to the stats of the last queued tick as a JSON string, once the GPU is there.
    pub fn stats(&self) -> js_sys::Promise {
        let readback = self.engine.stats_readback();
        let tick = self.engine.tick();
        wasm_bindgen_futures::future_to_promise(async move {
            let bytes = readback
                .bytes()
                .await
                .map_err(|e| JsValue::from(js_error(e)))?;
            Ok(JsValue::from(stats_json(
                tick,
                &SimStats::from_bytes(&bytes),
            )))
        })
    }

    /// Resolves once the GPU has finished everything queued so far.
    pub fn idle(&self) -> js_sys::Promise {
        // wgpu has no `onSubmittedWorkDone` on the web yet; a readback waits for the same thing.
        let readback = self.engine.stats_readback();
        wasm_bindgen_futures::future_to_promise(async move {
            readback
                .bytes()
                .await
                .map_err(|e| JsValue::from(js_error(e)))?;
            Ok(JsValue::UNDEFINED)
        })
    }

    /// Resolves to the genomes of about `count` random live cells of the last queued tick:
    /// `{ words, live, slots, x, y, lineage, color, genomes }`, with one entry per cell in the
    /// typed arrays and `words` packed int8 weight words per cell in `genomes`, ordered by slot.
    pub fn genomes(&mut self, count: u32, seed: u32) -> Result<js_sys::Promise, JsError> {
        if self.sampler.is_none() {
            let sampler = GenomeSampler::new(self.gpu.device.clone(), self.gpu.queue.clone())
                .map_err(js_error)?;
            self.sampler = Some(sampler);
        }
        let sampler = self.sampler.as_mut().expect("made above");
        let readback = sampler.start(&self.engine, count, seed).map_err(js_error)?;
        let words = self.engine.rnn_shape().weight_words();
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            let bytes = readback
                .bytes()
                .await
                .map_err(|e| JsValue::from(js_error(e)))?;
            let sample = GenomeSample::from_bytes(&bytes, words, count as usize)
                .map_err(|e| JsValue::from(js_error(e)))?;
            Ok(sample_object(&sample)?.into())
        }))
    }

    /// The browser's GPU adapter and its limits, as JSON.
    pub fn adapter(&self) -> Result<String, JsError> {
        serde_json::to_string(&self.gpu.info).map_err(js_error)
    }
}

fn sample_object(sample: &GenomeSample) -> Result<js_sys::Object, JsValue> {
    let cells = &sample.cells;
    let u32s = |f: fn(&sim_core::SampledCell) -> u32| -> JsValue {
        js_sys::Uint32Array::from(cells.iter().map(f).collect::<Vec<_>>().as_slice()).into()
    };
    let f32s = |f: fn(&sim_core::SampledCell) -> f32| -> JsValue {
        js_sys::Float32Array::from(cells.iter().map(f).collect::<Vec<_>>().as_slice()).into()
    };
    let genomes: Vec<u32> = cells
        .iter()
        .flat_map(|c| c.genome.iter().copied())
        .collect();
    let object = js_sys::Object::new();
    for (key, value) in [
        ("words", JsValue::from(sample.words)),
        ("live", JsValue::from(sample.live_count)),
        ("slots", u32s(|c| c.slot)),
        ("x", f32s(|c| c.pos[0])),
        ("y", f32s(|c| c.pos[1])),
        ("lineage", u32s(|c| c.lineage_id)),
        ("color", u32s(|c| c.flags_color & 0x00ff_ffff)),
        (
            "genomes",
            js_sys::Uint32Array::from(genomes.as_slice()).into(),
        ),
    ] {
        js_sys::Reflect::set(&object, &key.into(), &value)?;
    }
    Ok(object)
}

fn stats_json(tick: u32, s: &SimStats) -> String {
    let live = s.live_count.max(1) as f32;
    serde_json::json!({
        "tick": tick,
        "live_count": s.live_count,
        "births": s.births_accepted,
        "deaths": s.deaths_this_tick,
        "birth_requests": s.birth_requests,
        "kills": s.kills_this_tick,
        "non_finite": s.non_finite_count,
        "mean_speed": s.speed_sum_fixed as f32 / 1024.0 / live,
        "mean_energy": s.energy_sum_fixed as f32 / 256.0 / live,
        "pop_ema": s.pop_ema,
    })
    .to_string()
}
