# v0.37: Viewport and video export

## Scope

Based on v0.36 and the supplied peer video implementation specification (`evidence/v037/peer_video_spec.txt`). This is one FLUTTER simulation engine, not another simulator. A video uses a second process of the same executable. All production simulation WGSL, Cargo dependencies, configuration schema and presets are unchanged. Rust host recording and capture logic are new. Native compile/replay is an outstanding acceptance gate.

## Canvas and fields

- A single-world canvas uses 100dvh desktop height, constrained by available width (square geometry), with the statistics stack to its right. Narrow screens retain a responsive layout. Configuration follows the template and run controls in a disclosure, before the display settings and canvas. Existing controls, named setup storage, playback shortcuts and explicit analysis remain.
- View > Fields: independent signal checkboxes, adaptive/fixed contour toggle, mutually exclusive background toggles (click again to clear). No prerequisite legacy dropdown. Legacy field values are still parsed for saved setups. This changes presentation only; Sim still controls the actual physics mask.
- v0.36's contour context was created without preservation of its drawing buffer. A transparent layer redrawn only at field cadence can disappear at compositing boundaries. The v0.37 layer preserves its drawing buffer and caches the last paint key (packet, world, selection, camera, fixed/adaptive, dimensions). Browser fallback remains available. The layer uses the subset of selected channels available while a new projection is in flight. CPU contour geometry remains cached per source plane and threshold. Field-only redraws do not rebuild particles or require FLA1.
- FLF1: independent selected-plane float stream, projected on GPU to at most 128x128. Up to 20 Hz, bounded by the existing 12 MB/s target, one pending sample; zero requested planes means no ongoing projection/transport. Polling is latest-only with bounded long polls. The selected background also updates from FLF1. At 128x128 one float plane is 64 KiB, around 1.31 MB/s at 20 Hz; 13 planes at once reduce the cadence under the bandwidth cap. These are size/rate calculations, not measured GPU FPS.
- Peer `yannik_singlecell` renders contours from resident textures via `field_contours.wgsl` in its native renderer, including cubic interpolation and log-space anti-aliased contours. Remote viewers receive rendered imagery; FLUTTER instead transports selected planes and draws them with WebGL2. FLUTTER uses bilinear samples and four adaptive/fixed levels, not pixel-equivalent peer contour shading. Native direct rendering is still the architectural route to eliminate GPU-to-browser transfers.

## Video export

Install ffmpeg with libx264 on PATH, launch FLUTTER, start an experiment, expand Video export, choose source, resolution, FPS, duration, ticks per frame, quality and follow mode, then Render MP4. Keep that tab open; the engine and encoding worker are independent of normal live frame cadence. Ordinary exploration does not create the video directory or record video.

- From start: use the resolved configuration, seeds, adapter set and existing resume checkpoint if applicable. One selected world per output; A/B/C replay reconstructs all worlds if needed for the intervention. From now: only active single-world runs, including paused runs; request a committed checkpoint at the next control boundary. The capture may briefly block for GPU readback, but no pause command is sent. No arbitrary destination path from HTTP: random hexadecimal token, capture inside current run folder. Live field interventions invalidate current replay support; refuse rather than silently produce a different trajectory.
- Frames at `start + k*ticks_per_frame`, including frame zero; `frames = fps*seconds`; terminal tick `start+(frames-1)*ticks_per_frame`. Video mode never uses latest-only live scheduling or skips frames. `src/video_feed.rs` and `field_view.rs` send FLR1 (magic, live packet byte length, FLV2/3, optional same-tick FLF1) as packet kind **5**. Kind 4 already belongs to FLF1. No periodic analysis or normal diagnostics in render process. Long stream write timeout (300 s) permits backpressure.
- `tools/videos.py` handles one worker, queue of four jobs, ordered authenticated receive queue capped at eight frames and 64 MiB combined (one larger packet can be admitted alone, hard per-packet cap 512 MiB). Exactly one frame upload at a time; reject duplicates, wrong sequence and length. Cancel/timeout releases producer, encoder and temporary data. First frame allowed 120 s for initialization; subsequent uploads have a 20 s inactivity watchdog. A renderer may be claimed by another tab before frame zero only; do not resume halfway through a job with missing color smoothing history. Crash cleanup uses dead PID on Linux or age >24h on Windows. Local-only authenticated writes and filename validation; MP4 HTTP Range support.
- `web/videos.js` freezes camera, appearance, selected cell, background and signal mask. Uses `buildInstances` shared with live render; rectangular 16:9 viewport extends toroidal copies horizontally without stretching geometry. Frame rendering uses 2x supersampling. Draws selected background, world bounds, particles and signal contours, then linear-light 2x box downsample (GPU pass, CPU fallback) to tightly packed top-first RGBA. No interpolation between exact-tick frames. Private color smoothing and follow state; selected cell follows slot+birth, local group follow uses density-squared spatial bins and shortest wrapped delta. Video style is frozen but smoothing starts fresh and adaptive levels use current frame peaks; first frame may differ from the live display's temporal history. Exact live framebuffer parity is not claimed for rectangular export or across different hardware/renderer fallbacks.
- FFmpeg raw RGBA -> H.264 yuv420p limited-range BT.709, CRF 24/20/16, medium preset, faststart. The supplied ffmpeg command did not preserve transfer and primaries metadata with FFmpeg 7.1.5 in the test environment. Added explicit `-x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709` and `-movflags +faststart+write_colr`; ffprobe confirms all four tags. Finished filename contains preset, seed, tick span, resolution/FPS; unique suffix. Sidecar contains resolved config, frozen style, exact timing and selected world. Download/play/delete from UI. Live run competes for GPU resources and may slow down. At 4K, 2x supersampling and RGBA transport can be demanding; start with 1080p30.

## Decisions and limits

D1: strict checkpoint fingerprints retained. `main.rs` changed so older checkpoints require their creating build; do not weaken validation. Recording resumes runtime-field-enabled state with matching specialized shader flag. Native equivalence must be verified.
D2: browser render (keep the tab open); no native renderer port, storyboard, WebCodecs or unattended CLI in this release. Minimized windows may throttle JS. RGBA uploads are sizable; 1080p frames are 8.29 MB before H.264 compression. No wall-rate guarantee.
D3: single selected world per MP4; From now supports active single-world only. Live field edits are rejected for both source modes until logged intervention replay / masked checkpoint compatibility is available. The existing scientific A/B/C engine semantics remain.
D4: selected field backgrounds/contours and bounds implemented. Tracked-group color, cluster and retained-neighbor overlays are rejected explicitly; intervention markers are not part of recording. Not all transient live annotations are reproduced. Video does not provide an interactive recording of manually moving the live camera.

## Validation performed

See logs under evidence/v037. Chromium headless used Canvas2D fallback. It prohibits localhost navigation here, so the browser recording test bridges fetch through real Python HTTP requests; real manager/FFmpeg execution, not a native simulation producer. Direct HTTP route tests exercised real loopback independently. Synthetic FLV/FLF packets were used; no hardware GPU run. Separate software Mesa GLES contour test compiled, linked and rendered actual pixels.

- Layout/defaults/playback/history legend, persistent signals, independent backgrounds, resize, mask zero, no full snapshot, visible weak-field pixels: passed.
- Software contour shader: 8240 nontransparent pixels; zero mask transparent.
- Shared live geometry: 18 matching v0.36 cases with exact instance data and Canvas2D pixels; wide viewport two copies then one at increased zoom; seam-crossing centroid follow.
- Real encoder/HTTP: 4 tests passed, including frame sequence and bounded queue, mock checkpoint capture, queued jobs, color tags, duration, byte range, unauthorized/duplicate/wrong-length uploads, cancel and cleanup. 10 frames in each test clip, mean RGBA error 1.214/255 on a two-color fixture (not general PSNR or color fidelity for all content).
- Browser-driven synthetic recording: 10 frames with exact tick span 36, field mask 5, linear-light downsample test returns 188 for half black/half white, H.264 tags correct.
- Named setups, seed controls, seven performance harness tests and targeted field/ecology checks passed. Historical complete regression suite not rerun.

## Native acceptance commands (not executed here)

```powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo test --locked --release
cargo test --locked --release native_field_controls_and_projection -- --ignored --nocapture
py -3 tests/native_video.py --engine target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --adapter 0
```

Adjust executable path to your actual build output. Native script compares final state/lifecycle/genome signatures with and without midrun capture, replays all 97 ordered frames twice, and compares the resumed sequence against uninterrupted frames. Use a short real 1080p video from start and from now after the native tests. Verify `ffprobe -count_frames -show_streams <file>` and the JSON sidecar. A 10 s/60 FPS clip with tpf=1 should have 600 frames, duration 10 s, tick span 599. The native MP4 determinism, real hardware rendering, full HD/4K performance and exact checkpoint continuation gates are outstanding.
