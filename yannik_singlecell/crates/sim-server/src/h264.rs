//! H.264 live stream: one hardware encoder per GPU worker, through Vulkan Video (`gpu-video`).
//!
//! The simulation stays on its own wgpu device. This module opens a second device (wgpu 30, which
//! `gpu-video` needs) on the same physical GPU, uploads each rendered RGBA frame to it, converts
//! it to NV12 on the GPU and hands it to the hardware encoder. Encoding runs on its own thread, so
//! the simulation loop never waits for it, and only while an H.264 viewer is attached.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use gpu_video::parameters::{
    ColorRange, ColorSpace, EncoderParametersH264, RateControl, VideoDeviceDescriptor,
    VideoParameters, WgpuConverterParameters,
};
use gpu_video::{
    InputFrame, VideoAdapterExt, VideoDevice, VideoDeviceExt, WgpuRgbaToNv12Converter,
    WgpuTexturesEncoderH264,
};
use sim_core::GpuAdapterInfo;
use tokio::sync::broadcast;
use tracing::{info, warn};
use wgpu30 as wgpu;

use crate::protocol::{FrameLayout, StreamCodec};
use crate::worker::EncodedFrame;

/// Bitrate at 1080p30 and quality 88.
const BASE_BITRATE: f64 = 45_000_000.0;
const MIN_BITRATE: f64 = 2_000_000.0;
/// Level 5.1/5.2 High profile allows 300 Mbit/s, and VBR peaks at 1.5 times the average.
const MAX_BITRATE: f64 = 200_000_000.0;
/// Bitrate doubles with every 4 quality steps.
const QUALITY_PER_DOUBLING: f64 = 4.0;
/// A safety keyframe this often, so a stream that went wrong unnoticed recovers.
const KEYFRAME_PERIOD: Duration = Duration::from_secs(6);
/// Keyframes viewers ask for come at most this often; each costs ~1 MB at 1080p.
const KEYFRAME_MIN_GAP: Duration = Duration::from_secs(1);
/// A lower bitrate (the link cannot keep up) waits this long after a keyframe. A higher one waits
/// for the next periodic keyframe, since rebuilding the encoder starts with one.
const BITRATE_DROP_MIN_GAP: Duration = Duration::from_secs(2);
/// The encoder is dropped after this long without frames.
const IDLE_CLOSE: Duration = Duration::from_secs(5);

/// Average bitrate for a picture of this size and rate at a quality of 70–96 (JPEG's scale).
pub fn bitrate_bps(width: u16, height: u16, fps: u8, quality: u8) -> u64 {
    let load = f64::from(width) * f64::from(height) * f64::from(fps) / (1920.0 * 1080.0 * 30.0);
    // Bigger pictures need fewer bits per pixel for the same look.
    let base = BASE_BITRATE * load.powf(0.8);
    let scale = 2f64.powf((f64::from(quality) - 88.0) / QUALITY_PER_DOUBLING);
    (base * scale).clamp(MIN_BITRATE, MAX_BITRATE) as u64
}

/// The lowest H.264 level (`level_idc`, e.g. 42 for 4.2) whose limits cover this stream.
pub fn level_idc(width: u32, height: u32, fps: u32, max_bitrate_bps: u64) -> u8 {
    // (level_idc, MaxMBPS, MaxFS, MaxBR in kbit/s for High profile), from Table A-1.
    const LEVELS: [(u8, u64, u64, u64); 12] = [
        (30, 40_500, 1_620, 12_500),
        (31, 108_000, 3_600, 17_500),
        (32, 216_000, 5_120, 25_000),
        (40, 245_760, 8_192, 25_000),
        (41, 245_760, 8_192, 62_500),
        (42, 522_240, 8_704, 62_500),
        (50, 589_824, 22_080, 168_750),
        (51, 983_040, 36_864, 300_000),
        (52, 2_073_600, 36_864, 300_000),
        (60, 4_177_920, 139_264, 300_000),
        (61, 8_355_840, 139_264, 600_000),
        (62, 16_711_680, 139_264, 800_000),
    ];
    let (w_mbs, h_mbs) = (u64::from(width.div_ceil(16)), u64::from(height.div_ceil(16)));
    let frame = w_mbs * h_mbs;
    let kbps = max_bitrate_bps.div_ceil(1000);
    LEVELS
        .iter()
        .find(|&&(_, mbps, fs, br)| {
            frame <= fs
                && frame * u64::from(fps) <= mbps
                && kbps <= br
                // Neither side may exceed sqrt(8 * MaxFS) macroblocks.
                && w_mbs * w_mbs <= 8 * fs
                && h_mbs * h_mbs <= 8 * fs
        })
        .map_or(62, |l| l.0)
}

/// Annex B NAL units of `data`, as (start of the NAL header, end) ranges.
fn nal_units(data: &[u8]) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(k, &s)| {
            let mut end = starts.get(k + 1).map_or(data.len(), |&n| n - 3);
            // A four-byte start code leaves a zero byte before the next one.
            while end > s && data[end - 1] == 0 && k + 1 < starts.len() {
                end -= 1;
            }
            (s, end)
        })
        .collect()
}

/// Sets `level_idc` in every SPS of an Annex B access unit. Returns how many SPS it changed.
///
/// `gpu-video` 0.5 writes level 4.1 whatever the size, which makes browsers misjudge (or refuse)
/// 1440p60 and 4K streams. `level_idc` is a plain byte right after `profile_idc` and the
/// constraint flags, so it can be overwritten in place: `profile_idc` is never zero, so the three
/// bytes never take part in an emulation-prevention sequence.
pub fn patch_sps_level(data: &mut [u8], level: u8) -> usize {
    let mut patched = 0;
    for (start, end) in nal_units(data) {
        if end >= start + 4 && data[start] & 0x1f == 7 {
            data[start + 3] = level;
            patched += 1;
        }
    }
    patched
}

/// One rendered frame for the encoder.
pub struct Job {
    pub rgba: Vec<u8>,
    pub width: u16,
    pub height: u16,
    pub fps: u8,
    pub bitrate_bps: u64,
    pub tick: u32,
    pub layout: FrameLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum State {
    /// Opening the video device.
    Starting = 0,
    Ready = 1,
    /// No H.264 encoder on this GPU, or it failed. Viewers get JPEG.
    Unavailable = 2,
}

#[derive(Default)]
struct Slot {
    /// Only the newest frame waits; an older one was never encoded, so dropping it is harmless.
    job: Option<Job>,
    shutdown: bool,
}

/// Handle to one GPU worker's encoder thread. Cheap to share between WebSocket sessions.
pub struct H264Encoder {
    state: AtomicU8,
    slot: Mutex<Slot>,
    wake: Condvar,
    keyframe_wanted: AtomicBool,
    /// Average bitrate of the running encoder, in kbit/s (0 while none runs).
    bitrate_kbps: AtomicU32,
}

impl H264Encoder {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: AtomicU8::new(State::Starting as u8),
            slot: Mutex::default(),
            wake: Condvar::new(),
            keyframe_wanted: AtomicBool::new(false),
            bitrate_kbps: AtomicU32::new(0),
        })
    }

    /// Opens the encoder thread for the GPU the simulation runs on. `adapters` is the list the
    /// simulation picked its GPU from (`GpuContext::list_adapters`).
    pub fn start(
        self: &Arc<Self>,
        gpu_id: usize,
        adapters: &[GpuAdapterInfo],
        frame_tx: broadcast::Sender<Arc<EncodedFrame>>,
    ) {
        if std::env::var_os("FLUTTERFLY_NO_H264").is_some() {
            info!(gpu = gpu_id, "H.264 stream off (FLUTTERFLY_NO_H264)");
            self.set_state(State::Unavailable);
            return;
        }
        let target = adapters.iter().find(|a| a.index == gpu_id).cloned();
        // Identical GPUs (say three RX 7900) are told apart by their order.
        let occurrence = target.as_ref().map_or(0, |t| {
            adapters
                .iter()
                .filter(|a| {
                    a.index < t.index && a.vendor == t.vendor && a.device == t.device && a.backend == t.backend
                })
                .count()
        });
        let this = self.clone();
        let spawned = thread::Builder::new()
            .name(format!("flutterfly-h264-{gpu_id}"))
            .spawn(move || {
                let Some(target) = target else {
                    warn!(gpu = gpu_id, "H.264 stream off: GPU not in the adapter list");
                    this.set_state(State::Unavailable);
                    return;
                };
                this.run(gpu_id, &target, occurrence, frame_tx);
            });
        if let Err(e) = spawned {
            warn!(gpu = gpu_id, "H.264 stream off: {e}");
            self.set_state(State::Unavailable);
        }
    }

    pub fn available(&self) -> bool {
        self.state.load(Ordering::Relaxed) == State::Ready as u8
    }

    /// Average bitrate of the running encoder in kbit/s, or 0.
    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps.load(Ordering::Relaxed)
    }

    /// Asks for a keyframe soon, for a viewer that joined or fell behind.
    pub fn request_keyframe(&self) {
        self.keyframe_wanted.store(true, Ordering::Relaxed);
    }

    /// Queues a frame, replacing one that still waits.
    pub fn submit(&self, job: Job) {
        if !self.available() {
            return;
        }
        let mut slot = self.slot.lock().unwrap();
        slot.job = Some(job);
        self.wake.notify_one();
    }

    pub fn shutdown(&self) {
        self.slot.lock().unwrap().shutdown = true;
        self.wake.notify_one();
    }

    fn set_state(&self, state: State) {
        self.state.store(state as u8, Ordering::Relaxed);
    }

    fn run(
        &self,
        gpu_id: usize,
        target: &GpuAdapterInfo,
        occurrence: usize,
        frame_tx: broadcast::Sender<Arc<EncodedFrame>>,
    ) {
        let gpu = match VideoGpu::open(target, occurrence) {
            Ok(gpu) => gpu,
            Err(e) => {
                info!(gpu = gpu_id, "H.264 stream off: {e:#}");
                self.set_state(State::Unavailable);
                return;
            }
        };
        info!(gpu = gpu_id, adapter = %gpu.name, "H.264 encoder ready");
        self.set_state(State::Ready);

        let mut session: Option<Session> = None;
        let mut last_job = Instant::now();
        let mut failures = 0;
        loop {
            let job = {
                let mut slot = self.slot.lock().unwrap();
                while slot.job.is_none() && !slot.shutdown {
                    let (s, timeout) = self.wake.wait_timeout(slot, Duration::from_secs(1)).unwrap();
                    slot = s;
                    if timeout.timed_out() {
                        break;
                    }
                }
                if slot.shutdown {
                    break;
                }
                slot.job.take()
            };
            let Some(job) = job else {
                if session.is_some() && last_job.elapsed() >= IDLE_CLOSE {
                    if let Some(old) = session.take() {
                        old.finish();
                    }
                    self.bitrate_kbps.store(0, Ordering::Relaxed);
                }
                continue;
            };
            last_job = Instant::now();
            match self.encode(&gpu, &mut session, job, &frame_tx) {
                Ok(()) => failures = 0,
                Err(e) => {
                    warn!(gpu = gpu_id, "H.264 encode failed: {e:#}");
                    session = None;
                    failures += 1;
                    if failures >= 3 {
                        warn!(gpu = gpu_id, "H.264 stream off after repeated failures; viewers get JPEG");
                        self.set_state(State::Unavailable);
                        self.bitrate_kbps.store(0, Ordering::Relaxed);
                        return;
                    }
                }
            }
        }
        if let Some(old) = session {
            old.finish();
        }
    }

    fn encode(
        &self,
        gpu: &VideoGpu,
        session: &mut Option<Session>,
        job: Job,
        frame_tx: &broadcast::Sender<Arc<EncodedFrame>>,
    ) -> Result<()> {
        let size = (job.width, job.height, job.fps);
        let wanted = self.keyframe_wanted.load(Ordering::Relaxed);
        let rebuild = match session.as_ref() {
            None => true,
            Some(s) if (s.width, s.height, s.fps) != size => true,
            Some(s) if s.bitrate_bps != job.bitrate_bps => {
                // Rebuilding starts with a keyframe, so it waits until one is due anyway.
                let since = s.last_keyframe.elapsed();
                let lower = job.bitrate_bps * 5 < s.bitrate_bps * 4;
                since >= KEYFRAME_PERIOD
                    || (wanted && since >= KEYFRAME_MIN_GAP)
                    || (lower && since >= BITRATE_DROP_MIN_GAP)
            }
            Some(_) => false,
        };
        if rebuild {
            if let Some(old) = session.take() {
                old.finish();
            }
            *session = Some(Session::new(gpu, &job, frame_tx.clone())?);
            self.bitrate_kbps.store((job.bitrate_bps / 1000) as u32, Ordering::Relaxed);
        }
        let s = session.as_mut().expect("session exists");
        let since = s.last_keyframe.elapsed();
        let keyframe = rebuild || since >= KEYFRAME_PERIOD || (wanted && since >= KEYFRAME_MIN_GAP);
        if keyframe {
            self.keyframe_wanted.store(false, Ordering::Relaxed);
            s.last_keyframe = Instant::now();
        }
        s.encode(gpu, job, keyframe && !rebuild)
    }
}

/// The wgpu 30 device with video support, on the simulation's GPU.
struct VideoGpu {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    video: VideoDevice,
    converter: WgpuRgbaToNv12Converter,
}

impl VideoGpu {
    fn open(target: &GpuAdapterInfo, occurrence: usize) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let same_kind: Vec<_> = adapters
            .into_iter()
            .filter(|a| {
                let info = a.get_info();
                info.vendor == target.vendor && info.device == target.device
            })
            .collect();
        let count = same_kind.len();
        let adapter = same_kind
            .into_iter()
            .nth(occurrence.min(count.saturating_sub(1)))
            .ok_or_else(|| anyhow!("no Vulkan adapter matches {}", target.name))?;
        let name = adapter.get_info().name;
        let encodes = adapter
            .video_adapter_info()
            .is_some_and(|v| v.encode_capabilities.h264.is_some());
        if !encodes {
            bail!("{name} has no Vulkan Video H.264 encoder");
        }
        let (device, queue) = adapter
            .request_device_with_video_support(&VideoDeviceDescriptor::default())
            .with_context(|| format!("opening a video device on {name}"))?;
        let video = device.video().context("video device without video support")?;
        let converter = WgpuRgbaToNv12Converter::new(
            &device,
            WgpuConverterParameters {
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
            },
        )
        .context("creating the RGBA to NV12 converter")?;
        Ok(Self { name, device, queue, video, converter })
    }
}

/// What the encoder's callback needs to label a chunk.
struct FrameMeta {
    pts: u64,
    tick: u32,
    layout: FrameLayout,
}

/// One encoder at one size, frame rate and bitrate.
struct Session {
    encoder: WgpuTexturesEncoderH264,
    rgba: wgpu::Texture,
    bind: wgpu::BindGroup,
    width: u16,
    height: u16,
    fps: u8,
    bitrate_bps: u64,
    last_keyframe: Instant,
    next_pts: u64,
    pending: Arc<Mutex<VecDeque<FrameMeta>>>,
}

impl Session {
    fn new(gpu: &VideoGpu, job: &Job, frame_tx: broadcast::Sender<Arc<EncodedFrame>>) -> Result<Self> {
        let (width, height) = (u32::from(job.width), u32::from(job.height));
        let max_bitrate = job.bitrate_bps * 3 / 2;
        let rate_control = RateControl::VariableBitrate {
            average_bitrate: job.bitrate_bps,
            max_bitrate,
            virtual_buffer_size: Duration::from_millis(500),
        };
        let mut output = gpu
            .video
            .encoder_output_parameters_h264_low_latency(rate_control)
            .context("H.264 encoder parameters")?;
        // Keyframes come when asked for and every few seconds (see `KEYFRAME_PERIOD`).
        output.idr_period = NonZeroU32::new(u32::MAX);
        output.color_space = Some(ColorSpace::BT709);
        output.color_range = Some(ColorRange::Limited);
        // Every keyframe carries SPS and PPS, so a viewer can start from any of them.
        output.inline_stream_params = Some(true);
        let parameters = EncoderParametersH264 {
            input_parameters: VideoParameters {
                width: NonZeroU32::new(width).context("zero width")?,
                height: NonZeroU32::new(height).context("zero height")?,
                target_framerate: u32::from(job.fps.max(1)).into(),
            },
            output_parameters: output,
            max_in_flight_submissions: None,
        };

        let level = level_idc(width, height, u32::from(job.fps), max_bitrate);
        let pending: Arc<Mutex<VecDeque<FrameMeta>>> = Arc::default();
        let pending_cb = pending.clone();
        let (w16, h16) = (job.width, job.height);
        let on_chunk = move |chunk: gpu_video::EncodedOutputChunk<Vec<u8>>| {
            // Chunks come in order, one per frame.
            let meta = {
                let mut pending = pending_cb.lock().unwrap();
                let mut found = None;
                while let Some(m) = pending.pop_front() {
                    if Some(m.pts) == chunk.pts {
                        found = Some(m);
                        break;
                    }
                }
                found
            };
            let Some(meta) = meta else { return };
            let mut data = chunk.data;
            if chunk.is_keyframe {
                patch_sps_level(&mut data, level);
            }
            let _ = frame_tx.send(Arc::new(EncodedFrame {
                tick: meta.tick,
                width: w16,
                height: h16,
                layout: meta.layout,
                codec: StreamCodec::H264,
                keyframe: chunk.is_keyframe,
                data,
            }));
        };
        let encoder = gpu
            .video
            .create_wgpu_textures_encoder_h264(&gpu.queue, parameters, on_chunk)
            .with_context(|| format!("creating a {width}x{height} H.264 encoder"))?;
        let rgba = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("h264 input rgba"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let bind = gpu.converter.create_input_bind_group(&rgba);
        info!(
            width,
            height,
            fps = job.fps,
            mbit = job.bitrate_bps as f64 / 1e6,
            level = f32::from(level) / 10.0,
            "H.264 encoder (re)built"
        );
        Ok(Self {
            encoder,
            rgba,
            bind,
            width: job.width,
            height: job.height,
            fps: job.fps,
            bitrate_bps: job.bitrate_bps,
            last_keyframe: Instant::now(),
            next_pts: 0,
            pending,
        })
    }

    fn encode(&mut self, gpu: &VideoGpu, job: Job, force_keyframe: bool) -> Result<()> {
        let (width, height) = (u32::from(self.width), u32::from(self.height));
        anyhow::ensure!(job.rgba.len() == (width * height * 4) as usize, "frame size mismatch");
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.rgba,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &job.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let input = self.encoder.input_texture().context("encoder input texture")?;
        let mut commands = gpu.device.create_command_encoder(&Default::default());
        gpu.converter.convert(&mut commands, &self.bind, input.texture());
        gpu.queue.submit([commands.finish()]);

        let pts = self.next_pts;
        self.next_pts += 1;
        self.pending.lock().unwrap().push_back(FrameMeta { pts, tick: job.tick, layout: job.layout });
        self.encoder
            .encode(InputFrame { data: input, pts: Some(pts) }, force_keyframe)
            .context("submitting a frame")?;
        Ok(())
    }

    /// Sends what the encoder still holds, then drops it.
    fn finish(mut self) {
        if let Err(e) = self.encoder.flush() {
            warn!("H.264 flush failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_follow_size_rate_and_bitrate() {
        assert_eq!(level_idc(1280, 720, 30, 15_000_000), 31);
        assert_eq!(level_idc(1280, 720, 30, 20_000_000), 32);
        assert_eq!(level_idc(1920, 1080, 30, 60_000_000), 41);
        assert_eq!(level_idc(1920, 1080, 60, 60_000_000), 42);
        assert_eq!(level_idc(1920, 1080, 30, 100_000_000), 50);
        assert_eq!(level_idc(2560, 1440, 60, 100_000_000), 51);
        assert_eq!(level_idc(3840, 2160, 30, 150_000_000), 51);
        assert_eq!(level_idc(3840, 2160, 60, 250_000_000), 52);
        // Square 4K needs more macroblocks per frame than level 5.2 allows.
        assert_eq!(level_idc(3840, 3840, 30, 150_000_000), 60);
    }

    #[test]
    fn bitrate_scales_with_load_and_quality() {
        assert_eq!(bitrate_bps(1920, 1080, 30, 88), 45_000_000);
        assert_eq!(bitrate_bps(1920, 1080, 30, 92), 90_000_000);
        assert!(bitrate_bps(1280, 720, 30, 88) < 30_000_000);
        assert_eq!(bitrate_bps(256, 256, 5, 70), 2_000_000);
        assert_eq!(bitrate_bps(3840, 3840, 60, 96), 200_000_000);
    }

    #[test]
    fn patches_level_of_every_sps() {
        // AUD, SPS (High, level 4.1), PPS, slice; four- and three-byte start codes.
        let mut au = vec![
            0, 0, 0, 1, 0x09, 0xf0, //
            0, 0, 0, 1, 0x67, 0x64, 0x00, 0x29, 0xac, 0x2b, //
            0, 0, 1, 0x68, 0xee, 0x3c, 0x80, //
            0, 0, 1, 0x65, 0x88, 0x84, 0x00,
        ];
        let before = au.clone();
        assert_eq!(patch_sps_level(&mut au, 52), 1);
        assert_eq!(au[13], 52);
        au[13] = 0x29;
        assert_eq!(au, before);
        assert_eq!(patch_sps_level(&mut [0, 0, 1, 0x41, 1, 2, 3], 52), 0);
    }

    #[test]
    fn splits_nal_units() {
        let data = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3];
        assert_eq!(nal_units(&data), vec![(4, 7), (10, 12)]);
    }

    /// Encodes a few frames on the first GPU with a Vulkan Video encoder; skipped without one.
    #[test]
    fn encodes_frames_when_hardware_allows() {
        let adapters = sim_core::GpuContext::list_adapters();
        let Some(gpu) = adapters
            .iter()
            .find_map(|a| VideoGpu::open(a, 0).ok().map(|g| (a.clone(), g)))
        else {
            eprintln!("skipped: no Vulkan Video H.264 encoder");
            return;
        };
        let (_info, gpu) = gpu;
        let (tx, mut rx) = broadcast::channel(16);
        let job = |tick: u32| Job {
            rgba: (0..640 * 360 * 4).map(|i| ((i as u32 + tick * 7) % 251) as u8).collect(),
            width: 640,
            height: 360,
            fps: 30,
            bitrate_bps: 4_000_000,
            tick,
            layout: FrameLayout::Main,
        };
        let mut session = Session::new(&gpu, &job(0), tx).unwrap();
        for tick in 0..5 {
            session.encode(&gpu, job(tick), tick == 3).unwrap();
        }
        session.finish();
        let frames: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(frames.len(), 5);
        assert_eq!(frames.iter().map(|f| f.tick).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
        assert!(frames[0].keyframe && frames[3].keyframe && !frames[1].keyframe);
        let sps = nal_units(&frames[0].data)
            .into_iter()
            .find(|&(s, _)| frames[0].data[s] & 0x1f == 7)
            .expect("keyframe carries an SPS");
        assert_eq!(frames[0].data[sps.0 + 3], level_idc(640, 360, 30, 6_000_000));
    }
}
