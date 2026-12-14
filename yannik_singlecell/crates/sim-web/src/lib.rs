//! Flutterfly in the browser: one world simulated and drawn on the page's GPU through WebGPU.
//!
//! Everything here runs on the browser's event loop. Stepping and drawing only queue GPU work;
//! whatever has to come back to the CPU (stats, ...) is a `Promise`, because a browser can only
//! hand GPU memory back once control has returned to it.
#![cfg(target_arch = "wasm32")]

use std::io::Write;

use sim_core::{
    CameraState, GpuContext, RenderConfig, SimConfig, SimEngine, SimRenderer, SimStats,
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

/// A world on the browser's GPU, drawn into one canvas.
#[wasm_bindgen]
pub struct World {
    gpu: GpuContext,
    engine: SimEngine,
    renderer: SimRenderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    camera: CameraState,
    render: RenderConfig,
}

#[wasm_bindgen]
impl World {
    /// Starts the world described by `config` (a `SimConfig` as JSON, e.g. from [`preset`])
    /// at tick 0, drawing into `canvas`: an `HTMLCanvasElement` or an `OffscreenCanvas`.
    pub async fn create(canvas: JsValue, config: String) -> Result<World, JsError> {
        let cfg: SimConfig = serde_json::from_str(&config).map_err(js_error)?;
        let gpu = GpuContext::new_browser().await.map_err(js_error)?;
        gpu.device.on_uncaptured_error(Box::new(|error| {
            tracing::error!("WebGPU error: {error}");
        }));
        let (target, width, height) =
            if let Some(canvas) = canvas.dyn_ref::<web_sys::HtmlCanvasElement>() {
                (
                    wgpu::SurfaceTarget::Canvas(canvas.clone()),
                    canvas.width(),
                    canvas.height(),
                )
            } else if let Some(canvas) = canvas.dyn_ref::<web_sys::OffscreenCanvas>() {
                let (w, h) = (canvas.width(), canvas.height());
                (wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone()), w, h)
            } else {
                return Err(JsError::new(
                    "Expected an HTMLCanvasElement or an OffscreenCanvas",
                ));
            };
        let surface = gpu.instance.create_surface(target).map_err(js_error)?;
        let caps = surface.get_capabilities(&gpu.adapter);
        // Browsers offer plain (not sRGB) formats; the renderer encodes sRGB itself then.
        let format = caps
            .formats
            .first()
            .copied()
            .ok_or_else(|| JsError::new("No canvas format"))?;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &surface_config);
        let camera = CameraState::centered(cfg.grid_size);
        let engine =
            SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).map_err(js_error)?;
        let renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            format,
            surface_config.width,
            surface_config.height,
        )
        .map_err(js_error)?;
        Ok(World {
            gpu,
            engine,
            renderer,
            surface,
            surface_config,
            camera,
            render: RenderConfig::default(),
        })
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
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface
                    .configure(&self.gpu.device, &self.surface_config);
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
        if (width, height) == (self.surface_config.width, self.surface_config.height) {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface
            .configure(&self.gpu.device, &self.surface_config);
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

    /// The browser's GPU adapter and its limits, as JSON.
    pub fn adapter(&self) -> Result<String, JsError> {
        serde_json::to_string(&self.gpu.info).map_err(js_error)
    }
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
