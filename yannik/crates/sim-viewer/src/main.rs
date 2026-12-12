use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use sim_core::config::{
    CameraState, FieldView, InitMode, RenderConfig, RenderMode, SensorFrame, SimConfig,
};
use sim_core::{CellInspectInfo, FieldAutoRange, GpuContext, SimEngine, SimRenderer, SimStats};
use tracing::{error, info, warn};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[derive(Parser, Debug)]
#[command(name = "sim-viewer", about = "Flutterfly interactive WebGPU ALife viewer")]
struct Cli {
    /// Built-in preset name (`search`, `clonal`, `hero`, `dense`) or path to a JSON SimConfig.
    #[arg(long, default_value = "search")]
    preset: String,

    /// Override random seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Pin to a specific hardware GPU index (0-based).
    #[arg(long)]
    gpu: Option<usize>,

    /// Directory watched for WGSL shader hot-reload.
    #[arg(long)]
    shaders_dir: Option<PathBuf>,

    /// Initial window width.
    #[arg(long, default_value_t = 1440)]
    width: u32,

    /// Initial window height.
    #[arg(long, default_value_t = 960)]
    height: u32,
}

fn load_initial_config(cli: &Cli) -> Result<SimConfig> {
    let mut cfg = match cli.preset.as_str() {
        "membrane" | "vesicles" => SimConfig::membrane_vesicles_512(),
        "search" | "default" => SimConfig::search_default(),
        "clonal" => SimConfig::clonal_butterfly_512(),
        "hero" | "hero_1m" => SimConfig::hero_1m(),
        "dense" | "dense_2m" => SimConfig::dense_hero_2m(),
        path => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read preset JSON at {path}"))?;
            serde_json::from_str(&text)
                .with_context(|| format!("Failed to parse preset JSON at {path}"))?
        }
    };
    if let Some(seed) = cli.seed {
        cfg.seed = seed;
    }
    cfg.validate()?;
    Ok(cfg)
}

fn detect_shaders_dir(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    let candidates = [
        PathBuf::from("crates/sim-core/shaders"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sim-core/shaders"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

struct ViewerState {
    window: Arc<Window>,
    gpu: GpuContext,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: SimEngine,
    renderer: SimRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    config: SimConfig,
    camera: CameraState,
    render_cfg: RenderConfig,
    field_auto_range: FieldAutoRange,
    /// Field that the F key brings back.
    last_field: FieldView,

    paused: bool,
    step_once: bool,
    target_steps_per_sec: f32,
    step_accumulator: f64,
    last_frame: Instant,

    // Rolling metrics
    fps_ema: f32,
    sps_ema: f32,
    last_stats: SimStats,
    last_stats_poll: Instant,

    // Pointer interaction
    dragging: bool,
    last_cursor: [f64; 2],
    inspected: Option<CellInspectInfo>,

    // UI state
    show_controls: bool,
    show_hud: bool,
    status_banner: Option<(String, bool, Instant)>,

    // Shader hot-reload
    shaders_dir: Option<PathBuf>,
    _watcher: Option<RecommendedWatcher>,
    reload_rx: Option<Receiver<()>>,
    last_reload_attempt: Instant,
}

impl ViewerState {
    fn new(window: Arc<Window>, cli: &Cli, config: SimConfig) -> Result<Self> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = GpuContext::create_instance();
        let surface = instance
            .create_surface(window.clone())
            .context("Failed to create wgpu window surface")?;
        let gpu = GpuContext::new_for_surface(instance, &surface, cli.gpu)?;

        let caps = surface.get_capabilities(&gpu.adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &surface_config);

        let engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config.clone())?;
        let renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            surface_format,
            width,
            height,
        )?;
        let last_stats = engine.read_stats();

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, surface_format, None, 1, false);

        let shaders_dir = detect_shaders_dir(cli.shaders_dir.clone());
        let (watcher, reload_rx) = match &shaders_dir {
            Some(dir) => Self::start_shader_watcher(dir),
            None => (None, None),
        };

        let camera = CameraState::centered(config.grid_size);

        Ok(Self {
            window,
            gpu,
            surface,
            surface_config,
            engine,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            config,
            camera,
            render_cfg: RenderConfig::default(),
            field_auto_range: FieldAutoRange::default(),
            last_field: FieldView::M0,
            paused: false,
            step_once: false,
            target_steps_per_sec: 64.0,
            step_accumulator: 0.0,
            last_frame: Instant::now(),
            fps_ema: 60.0,
            sps_ema: 0.0,
            last_stats,
            last_stats_poll: Instant::now(),
            dragging: false,
            last_cursor: [0.0, 0.0],
            inspected: None,
            show_controls: true,
            show_hud: true,
            status_banner: None,
            shaders_dir,
            _watcher: watcher,
            reload_rx,
            last_reload_attempt: Instant::now() - Duration::from_secs(10),
        })
    }

    fn start_shader_watcher(
        dir: &PathBuf,
    ) -> (Option<RecommendedWatcher>, Option<Receiver<()>>) {
        let (tx, rx) = mpsc::channel();
        let watcher_res = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(event) = res {
                let is_write = matches!(
                    event.kind,
                    EventKind::Modify(_) | EventKind::Create(_) | EventKind::Any
                );
                let is_wgsl = event
                    .paths
                    .iter()
                    .any(|p| p.extension().is_some_and(|e| e == "wgsl"));
                if is_write && is_wgsl {
                    let _ = tx.send(());
                }
            }
        });

        match watcher_res {
            Ok(mut watcher) => {
                if let Err(err) = watcher.watch(dir, RecursiveMode::NonRecursive) {
                    warn!("Could not watch shader directory {:?}: {err}", dir);
                    (None, None)
                } else {
                    info!("Watching {:?} for WGSL shader hot-reload", dir);
                    (Some(watcher), Some(rx))
                }
            }
            Err(err) => {
                warn!("Failed to create shader file watcher: {err}");
                (None, None)
            }
        }
    }

    fn set_banner(&mut self, msg: impl Into<String>, is_error: bool) {
        let msg = msg.into();
        if is_error {
            error!("{msg}");
        } else {
            info!("{msg}");
        }
        self.status_banner = Some((msg, is_error, Instant::now()));
    }

    fn reload_shaders(&mut self) {
        let Some(dir) = self.shaders_dir.clone() else {
            self.set_banner("No shaders directory configured for hot-reload", true);
            return;
        };
        self.last_reload_attempt = Instant::now();
        let mut errs = Vec::new();
        if let Err(e) = self.engine.reload_shaders_from_dir(&dir) {
            errs.push(format!("Compute: {e}"));
        }
        if let Err(e) = self.renderer.reload_shaders_from_dir(&dir) {
            errs.push(format!("Render: {e}"));
        }
        if errs.is_empty() {
            self.set_banner("Hot-reloaded WGSL shaders cleanly", false);
        } else {
            self.set_banner(format!("WGSL reload failed (kept previous): {}", errs.join(" | ")), true);
        }
    }

    fn poll_shader_reload(&mut self) {
        let mut triggered = false;
        if let Some(rx) = &self.reload_rx {
            while rx.try_recv().is_ok() {
                triggered = true;
            }
        }
        if triggered && self.last_reload_attempt.elapsed() > Duration::from_millis(200) {
            self.reload_shaders();
        }
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&self.gpu.device, &self.surface_config);
        self.renderer.resize(new_size.width, new_size.height);
    }

    fn screen_to_world_delta(&self, dx: f64, dy: f64) -> (f32, f32) {
        let min_dim = self.surface_config.width.min(self.surface_config.height).max(1) as f32;
        let world_per_px = self.config.grid_size as f32 / (min_dim * self.camera.zoom);
        (dx as f32 * world_per_px, dy as f32 * world_per_px)
    }

    fn zoom_at_cursor(&mut self, factor: f32) {
        let w = self.surface_config.width.max(1) as f32;
        let h = self.surface_config.height.max(1) as f32;
        let min_dim = w.min(h);
        let g = self.config.grid_size as f32;

        let offset_px_x = self.last_cursor[0] as f32 - w * 0.5;
        let offset_px_y = self.last_cursor[1] as f32 - h * 0.5;
        let old_scale = g / (min_dim * self.camera.zoom);
        let world_x = self.camera.cx + offset_px_x * old_scale;
        let world_y = self.camera.cy + offset_px_y * old_scale;

        self.camera.zoom = (self.camera.zoom * factor).clamp(0.5, 220.0);
        let new_scale = g / (min_dim * self.camera.zoom);
        self.camera.cx = world_x - offset_px_x * new_scale;
        self.camera.cy = world_y - offset_px_y * new_scale;
        self.camera.wrap(self.config.grid_size);
    }

    fn inspect_at_cursor(&mut self) {
        let px = (self.last_cursor[0].round() as u32).min(self.surface_config.width.saturating_sub(1));
        let py = (self.last_cursor[1].round() as u32).min(self.surface_config.height.saturating_sub(1));
        let res = self.engine.resources();
        let slot = self
            .renderer
            .pick_slot_at_pixel(&res, &self.camera, &self.render_cfg, px, py);
        self.inspected = slot.and_then(|id| self.engine.inspect_cell(id));
    }

    fn save_screenshot(&mut self) {
        let filename = format!(
            "flutterfly_{}_t{:06}.png",
            self.config.preset_name,
            self.engine.tick()
        );
        let path = PathBuf::from(&filename);
        let res = self.engine.resources();
        match self.renderer.save_png(
            &res,
            &self.camera,
            &self.render_cfg,
            self.surface_config.width,
            self.surface_config.height,
            &path,
        ) {
            Ok(()) => self.set_banner(format!("Saved screenshot: {filename}"), false),
            Err(e) => self.set_banner(format!("Screenshot failed: {e}"), true),
        }
    }

    fn save_preset_json(&mut self) {
        let filename = format!("{}_preset.json", self.config.preset_name);
        match serde_json::to_string_pretty(&self.config)
            .map_err(anyhow::Error::from)
            .and_then(|s| std::fs::write(&filename, s).map_err(anyhow::Error::from))
        {
            Ok(()) => self.set_banner(format!("Saved preset JSON: {filename}"), false),
            Err(e) => self.set_banner(format!("Failed to save preset: {e}"), true),
        }
    }

    fn apply_reset(&mut self, new_cfg: SimConfig) {
        match self.engine.reset(new_cfg.clone()) {
            Ok(()) => {
                self.config = new_cfg;
                self.camera = CameraState::centered(self.config.grid_size);
                self.last_stats = self.engine.read_stats();
                self.inspected = None;
                self.set_banner(
                    format!("Reset '{}' (seed {})", self.config.preset_name, self.config.seed),
                    false,
                );
            }
            Err(e) => self.set_banner(format!("Reset failed: {e}"), true),
        }
    }

    fn build_ui(&mut self, ctx: &egui::Context) {
        let mut config_dirty = false;
        let mut reset_request: Option<SimConfig> = None;
        let mut want_reload = false;
        let mut want_screenshot = false;
        let mut want_save_preset = false;

        // Minimal corner HUD (matching cells1/cells2 aesthetic)
        if self.show_hud {
            egui::Area::new(egui::Id::new("hud_overlay"))
                .fixed_pos(egui::pos2(12.0, 12.0))
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgba_unmultiplied(8, 10, 14, 195))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
                            let mean_speed = if self.last_stats.live_count > 0 {
                                (self.last_stats.speed_sum_fixed as f32 / 1024.0)
                                    / self.last_stats.live_count as f32
                            } else {
                                0.0
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "FLUTTERFLY  {}  |  tick {}  |  pop {} / {}",
                                    self.config.preset_name,
                                    self.engine.tick(),
                                    self.last_stats.live_count,
                                    self.config.target_pop,
                                ))
                                .color(egui::Color32::from_rgb(230, 240, 255)),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "zoom {:.1}x  |  {:.1}/{:.0} t/s  |  {:.0} fps  |  spd {:.2}  |  b/d +{}/-{}",
                                    self.camera.zoom,
                                    self.sps_ema,
                                    self.target_steps_per_sec,
                                    self.fps_ema,
                                    mean_speed,
                                    self.last_stats.births_accepted,
                                    self.last_stats.deaths_this_tick,
                                ))
                                .color(egui::Color32::from_rgb(165, 200, 225)),
                            );
                            if self.last_stats.non_finite_count > 0 {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "WARNING: non_finite_count = {}",
                                        self.last_stats.non_finite_count
                                    ))
                                    .color(egui::Color32::from_rgb(255, 80, 80)),
                                );
                            }
                        });
                });
        }

        // Transient status banner (hot-reload / screenshot / errors)
        if let Some((msg, is_err, ts)) = &self.status_banner {
            if ts.elapsed() < Duration::from_secs(5) {
                let bg = if *is_err {
                    egui::Color32::from_rgba_unmultiplied(120, 20, 20, 230)
                } else {
                    egui::Color32::from_rgba_unmultiplied(18, 65, 48, 220)
                };
                egui::Area::new(egui::Id::new("status_banner"))
                    .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 12.0))
                    .interactable(false)
                    .show(ctx, |ui| {
                        egui::Frame::new()
                            .fill(bg)
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new(msg).color(egui::Color32::WHITE));
                            });
                    });
            }
        }

        // Click-to-inspect cell window
        if let Some(info) = &self.inspected {
            let mut open = true;
            egui::Window::new(format!("Cell Slot #{}", info.slot_id))
                .open(&mut open)
                .default_pos(egui::pos2(12.0, 96.0))
                .resizable(false)
                .show(ctx, |ui| {
                    ui.monospace(format!("Alive:    {}", info.alive));
                    ui.monospace(format!("Lineage:  {}", info.cell.lineage_id));
                    ui.monospace(format!(
                        "Pos:      ({:.2}, {:.2})",
                        info.cell.pos[0], info.cell.pos[1]
                    ));
                    ui.monospace(format!(
                        "Vel:      ({:.3}, {:.3})",
                        info.cell.vel[0], info.cell.vel[1]
                    ));
                    ui.monospace(format!(
                        "Polarity: ({:.2}, {:.2})",
                        info.cell.polarity[0], info.cell.polarity[1]
                    ));
                    ui.monospace(format!(
                        "Energy:   {:.3}   Age: {:.0}",
                        info.cell.energy, info.cell.age
                    ));
                    ui.monospace(format!(
                        "Affinity: [{:.2}, {:.2}, {:.2}]",
                        info.affinity[0], info.affinity[1], info.affinity[2]
                    ));
                    ui.monospace(format!("Target U: {:.3}", info.target_density));
                    ui.separator();
                    ui.label(format!("Hidden state ({} neurons):", info.hidden.len()));
                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        for (i, h) in info.hidden.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.monospace(format!("h{i:<2}: {:+.2}", h));
                                let frac = (h * 0.5 + 0.5).clamp(0.0, 1.0);
                                ui.add(egui::ProgressBar::new(frac).desired_width(110.0));
                            });
                        }
                    });
                });
            if !open {
                self.inspected = None;
            }
        }

        // Right-hand collapsible parameter studio
        if self.show_controls {
            egui::SidePanel::right("controls_panel")
                .default_width(310.0)
                .resizable(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading("Flutterfly Controls");
                        ui.label(
                            egui::RichText::new(format!(
                                "GPU {}: {}",
                                self.gpu.info.index, self.gpu.info.name
                            ))
                            .small(),
                        );
                        ui.separator();

                        // Playback & quick actions
                        ui.horizontal(|ui| {
                            if ui.button(if self.paused { "Resume" } else { "Pause" }).clicked() {
                                self.paused = !self.paused;
                            }
                            if ui.button("Step").clicked() {
                                self.paused = true;
                                self.step_once = true;
                            }
                            if ui.button("Reset Cam").clicked() {
                                self.camera = CameraState::centered(self.config.grid_size);
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui.button("Reload WGSL").clicked() {
                                want_reload = true;
                            }
                            if ui.button("PNG").clicked() {
                                want_screenshot = true;
                            }
                            if ui.button("Save JSON").clicked() {
                                want_save_preset = true;
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.target_steps_per_sec, 1.0..=512.0)
                                .logarithmic(true)
                                .text("Target t/s"),
                        );

                        ui.separator();
                        egui::CollapsingHeader::new("Presets & World Reset")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    if ui.button("Membrane").clicked() {
                                        reset_request = Some(SimConfig::membrane_vesicles_512());
                                    }
                                    if ui.button("Search 60k").clicked() {
                                        reset_request = Some(SimConfig::search_default());
                                    }
                                    if ui.button("Clonal 512").clicked() {
                                        reset_request = Some(SimConfig::clonal_butterfly_512());
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if ui.button("Hero 1M").clicked() {
                                        reset_request = Some(SimConfig::hero_1m());
                                    }
                                    if ui.button("Dense 2M").clicked() {
                                        reset_request = Some(SimConfig::dense_hero_2m());
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Seed:");
                                    ui.add(egui::DragValue::new(&mut self.config.seed));
                                    if ui.button("Random").clicked() {
                                        self.config.seed = self
                                            .config
                                            .seed
                                            .wrapping_mul(6364136223846793005)
                                            .wrapping_add(1442695040888963407);
                                        reset_request = Some(self.config.clone());
                                    }
                                });
                                egui::ComboBox::from_label("Init mode")
                                    .selected_text(format!("{:?}", self.config.init_mode))
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut self.config.init_mode,
                                            InitMode::Uniform,
                                            "Uniform",
                                        );
                                        ui.selectable_value(
                                            &mut self.config.init_mode,
                                            InitMode::Clonal,
                                            "Clonal",
                                        );
                                    });
                                if ui.button("Apply Seed / Init & Reset").clicked() {
                                    reset_request = Some(self.config.clone());
                                }
                            });

                        egui::CollapsingHeader::new("Visualization & Shaders")
                            .default_open(true)
                            .show(ui, |ui| {
                                egui::ComboBox::from_label("Mode")
                                    .selected_text(format!("{:?}", self.render_cfg.mode))
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut self.render_cfg.mode,
                                            RenderMode::StainedGlass,
                                            "Stained Glass",
                                        );
                                        ui.selectable_value(
                                            &mut self.render_cfg.mode,
                                            RenderMode::VoronoiDome,
                                            "Voronoi Dome",
                                        );
                                        ui.selectable_value(
                                            &mut self.render_cfg.mode,
                                            RenderMode::Brightfield,
                                            "Brightfield",
                                        );
                                    });
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.splat_radius_cells, 0.8..=6.0)
                                        .text("Splat radius"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.bokeh_gamma, 0.5..=4.0)
                                        .text("Bokeh gamma"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.seam_strength, 0.0..=1.0)
                                        .text("1px seam"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.exposure, 0.2..=3.5)
                                        .text("Exposure"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.bloom_strength, 0.0..=1.2)
                                        .text("Bloom"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.render_cfg.macro_gain, 0.1..=4.0)
                                        .text("Macro gain"),
                                );
                                ui.checkbox(&mut self.render_cfg.contours_enabled, "Log-field contours");
                                if self.render_cfg.contours_enabled {
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.render_cfg.contour_opacity,
                                            0.0..=1.5,
                                        )
                                        .text("Contour alpha"),
                                    );
                                    ui.add(
                                        egui::Slider::new(&mut self.render_cfg.contour_freq, 0.5..=8.0)
                                            .text("Contour freq"),
                                    );
                                }
                                egui::ComboBox::from_label("Field heatmap")
                                    .selected_text(self.render_cfg.field_view.label())
                                    .show_ui(ui, |ui| {
                                        for field in FieldView::ALL {
                                            ui.selectable_value(
                                                &mut self.render_cfg.field_view,
                                                field,
                                                field.label(),
                                            );
                                        }
                                    });
                                if self.render_cfg.field_view != FieldView::Off {
                                    self.last_field = self.render_cfg.field_view;
                                    ui.add(
                                        egui::Slider::new(&mut self.render_cfg.field_opacity, 0.0..=1.0)
                                            .text("Field opacity"),
                                    );
                                    ui.checkbox(&mut self.render_cfg.field_auto_range, "Auto range");
                                    ui.add_enabled(
                                        !self.render_cfg.field_auto_range,
                                        egui::Slider::new(&mut self.render_cfg.field_range, 0.01..=300.0)
                                            .logarithmic(true)
                                            .text("Field range"),
                                    );
                                    ui.small("Blue negative, dark zero, orange positive. Green: never negative.");
                                }
                            });

                        egui::CollapsingHeader::new("Physics, Polarity & Lenia")
                            .default_open(true)
                            .show(ui, |ui| {
                                let prev_frame = self.config.sensor_frame;
                                egui::ComboBox::from_label("Sensor frame")
                                    .selected_text(format!("{:?}", self.config.sensor_frame))
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut self.config.sensor_frame,
                                            SensorFrame::Bilateral,
                                            "Bilateral (O(2) Symmetric)",
                                        );
                                        ui.selectable_value(
                                            &mut self.config.sensor_frame,
                                            SensorFrame::Polar,
                                            "Polar (SO(2) Chiral)",
                                        );
                                        ui.selectable_value(
                                            &mut self.config.sensor_frame,
                                            SensorFrame::Cartesian,
                                            "Cartesian (Anisotropic)",
                                        );
                                    });
                                config_dirty |= self.config.sensor_frame != prev_frame;

                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.motor_strength, 0.0..=1.0)
                                            .text("Motor"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.swirl_strength, 0.0..=1.5)
                                            .text("Swirl"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.turnover_rate, 0.0..=0.08)
                                            .text("Turnover rate"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.coarse_diff_passes, 1..=8)
                                            .text("Coarse passes"),
                                    )
                                    .changed();
                                ui.horizontal(|ui| {
                                    if ui.button("Reroll DNA").clicked() {
                                        self.config.seed = self
                                            .config
                                            .seed
                                            .wrapping_mul(6364136223846793005)
                                            .wrapping_add(1442695040888963407);
                                        if let Ok(genomes) = sim_core::WorldGenome::set_from_seed(&self.config) {
                                            for (slot, g) in (0u32..).zip(genomes) {
                                                let _ = self.engine.set_genome(slot, g);
                                            }
                                            config_dirty = true;
                                        }
                                    }
                                    if ui.button("Mutate DNA").clicked() {
                                        let salt = (self.engine.tick() as u64).wrapping_add(self.config.seed);
                                        for slot in 0..self.config.num_genomes {
                                            let genome = &self.engine.genomes()[slot as usize];
                                            let next = genome.mutate(salt.wrapping_add(u64::from(slot)), 0.16, 0.25);
                                            let _ = self.engine.set_genome(slot, next);
                                        }
                                    }
                                });
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.chirality_scale, 0.0..=1.0)
                                            .text("Chirality"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.polarity_relax, 0.0..=0.5)
                                            .text("Polarity relax"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.lenia_strength, 0.0..=1.5)
                                            .text("Lenia dens"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.lenia_dog_weight, 0.0..=1.5)
                                            .text("Lenia DoG w"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.lenia_sigma, 0.1..=2.0)
                                            .text("Lenia sigma"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.crowd_repulsion, 0.0..=2.0)
                                            .text("Crowd repul"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.drag, 0.05..=0.95)
                                            .text("Drag"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.emit_strength, 0.0..=1.5)
                                            .text("Emit strength"),
                                    )
                                    .changed();
                            });

                        egui::CollapsingHeader::new("Fields, Oases & Metabolism")
                            .default_open(false)
                            .show(ui, |ui| {
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.diff_fine, 0.0..=1.0)
                                            .text("Diff fine"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.diff_med, 0.0..=1.0)
                                            .text("Diff med"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.diff_coarse, 0.0..=1.0)
                                            .text("Diff coarse"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.oasis_power, 0.0..=1.0)
                                            .text("Oasis power"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.oasis_radius, 8.0..=140.0)
                                            .text("Oasis radius"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.ambient_energy, 0.0..=0.03)
                                            .text("Ambient E"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.quorum_km, 0.0..=1.5)
                                            .text("Quorum Km"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.affinity_bias, -0.5..=0.8)
                                            .text("Quorum thresh"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.cost_basal, 0.001..=0.05)
                                            .text("Basal cost"),
                                    )
                                    .changed();
                                config_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut self.config.divide_threshold, 1.0..=4.5)
                                            .text("Div thresh"),
                                    )
                                    .changed();
                            });

                        ui.separator();
                        ui.small("Drag: pan | Wheel: zoom | R-click: inspect | F: field | Space: pause | Tab: UI | F5: reload WGSL");
                    });
                });
        }

        if let Some(cfg) = reset_request {
            self.apply_reset(cfg);
        } else if config_dirty {
            self.engine.update_config(self.config.clone());
        }
        if want_reload {
            self.reload_shaders();
        }
        if want_screenshot {
            self.save_screenshot();
        }
        if want_save_preset {
            self.save_preset_json();
        }
    }

    fn render_frame(&mut self) {
        self.poll_shader_reload();

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;
        if dt > 1e-6 {
            let inst_fps = (1.0 / dt) as f32;
            self.fps_ema = self.fps_ema * 0.92 + inst_fps * 0.08;
        }

        let mut steps_to_run: u32 = 0;
        if self.step_once {
            steps_to_run = 1;
            self.step_once = false;
        } else if !self.paused {
            self.step_accumulator += dt * self.target_steps_per_sec as f64;
            let max_per_frame = 16u32;
            steps_to_run = (self.step_accumulator.floor() as u32).min(max_per_frame);
            self.step_accumulator = (self.step_accumulator - steps_to_run as f64).min(2.0);
        }

        if steps_to_run > 0 {
            self.engine.step(steps_to_run);
            if dt > 1e-6 {
                let inst_sps = steps_to_run as f32 / dt as f32;
                self.sps_ema = self.sps_ema * 0.88 + inst_sps * 0.12;
            }
        } else if self.paused {
            self.sps_ema *= 0.85;
        }

        if self.last_stats_poll.elapsed() >= Duration::from_millis(120) {
            self.last_stats = self.engine.read_stats();
            self.last_stats_poll = Instant::now();
        }

        let surface_tex = match self.surface.get_current_texture() {
            Ok(t) => t,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.surface_config);
                return;
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                error!("GPU surface out of memory");
                return;
            }
            Err(_) => return,
        };
        let target_view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            self.build_ui(ctx);
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder =
            self.gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("viewer-frame"),
                });

        // Zero-copy render of simulation directly to swapchain
        {
            let resources = self.engine.resources();
            if let Err(e) =
                self.field_auto_range
                    .update(&self.renderer, &resources, &mut self.render_cfg)
            {
                warn!("Field range error: {e}");
            }
            self.renderer.render_to_view(
                &mut encoder,
                &target_view,
                &resources,
                &self.camera,
                &self.render_cfg,
            );
        }

        // Overlay egui HUD + live sliders
        self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            self.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }

        self.gpu.queue.submit(std::iter::once(encoder.finish()));
        surface_tex.present();

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
    }
}

struct ViewerApp {
    cli: Cli,
    initial_config: SimConfig,
    state: Option<ViewerState>,
}

impl ApplicationHandler for ViewerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Flutterfly — WebGPU Neural-Field ALife")
            .with_inner_size(PhysicalSize::new(self.cli.width, self.cli.height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create viewer window"),
        );
        match ViewerState::new(window, &self.cli, self.initial_config.clone()) {
            Ok(state) => self.state = Some(state),
            Err(e) => {
                error!("Failed to initialize viewer: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        let egui_resp = state.egui_state.on_window_event(&state.window, &event);
        if egui_resp.consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::CursorMoved { position, .. } => {
                if state.dragging {
                    let dx = position.x - state.last_cursor[0];
                    let dy = position.y - state.last_cursor[1];
                    let (wx, wy) = state.screen_to_world_delta(dx, dy);
                    state.camera.cx -= wx;
                    state.camera.cy -= wy;
                    state.camera.wrap(state.config.grid_size);
                }
                state.last_cursor = [position.x, position.y];
            }
            WindowEvent::MouseInput {
                state: btn_state,
                button,
                ..
            } => match button {
                MouseButton::Left => {
                    state.dragging = btn_state == ElementState::Pressed;
                }
                MouseButton::Right if btn_state == ElementState::Pressed => {
                    state.inspect_at_cursor();
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll_y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                };
                if scroll_y.abs() > 1e-4 {
                    let factor = 1.15f32.powf(scroll_y);
                    state.zoom_at_cursor(factor);
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => event_loop.exit(),
                        KeyCode::Space => state.paused = !state.paused,
                        KeyCode::Period => {
                            state.paused = true;
                            state.step_once = true;
                        }
                        KeyCode::BracketRight => {
                            state.target_steps_per_sec = (state.target_steps_per_sec * 2.0).min(512.0);
                        }
                        KeyCode::BracketLeft => {
                            state.target_steps_per_sec = (state.target_steps_per_sec * 0.5).max(1.0);
                        }
                        KeyCode::KeyR => {
                            state.camera = CameraState::centered(state.config.grid_size);
                        }
                        KeyCode::KeyC => {
                            state.render_cfg.contours_enabled = !state.render_cfg.contours_enabled;
                        }
                        KeyCode::KeyF => {
                            state.render_cfg.field_view = match state.render_cfg.field_view {
                                FieldView::Off => state.last_field,
                                _ => FieldView::Off,
                            };
                        }
                        KeyCode::KeyB => {
                            state.render_cfg.bloom_strength =
                                if state.render_cfg.bloom_strength > 0.01 { 0.0 } else { 0.32 };
                        }
                        KeyCode::KeyM => {
                            state.render_cfg.mode = match state.render_cfg.mode {
                                RenderMode::StainedGlass => RenderMode::VoronoiDome,
                                RenderMode::VoronoiDome => RenderMode::Brightfield,
                                RenderMode::Brightfield => RenderMode::StainedGlass,
                            };
                        }
                        KeyCode::KeyH => state.show_hud = !state.show_hud,
                        KeyCode::Tab => state.show_controls = !state.show_controls,
                        KeyCode::KeyS => state.save_screenshot(),
                        KeyCode::F5 => state.reload_shaders(),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                state.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,naga=warn,wgpu_core=warn,wgpu_hal=warn")),
        )
        .init();

    let cli = Cli::parse();
    let initial_config = load_initial_config(&cli)?;

    let event_loop = EventLoop::new().context("Failed to create winit event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = ViewerApp {
        cli,
        initial_config,
        state: None,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}
