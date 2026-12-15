# Native observation backend

Native observation is integrated into FLUTTER's primary observatory. It uses the GPU-resident simulation projection to render and stream finished images while keeping the simulation state and rules authoritative and unchanged. See [NATIVE_OBSERVATION_VALIDATION.md](NATIVE_OBSERVATION_VALIDATION.md) for the release checkpoint, deterministic evidence, GPU results, and measurements. That validation report describes the previous build; v0.45 changes and tests are summarized below.

## Architecture

- `src/native/mod.rs` owns wgpu render pipelines, offscreen targets, macro/micro LOD, Voronoi splats and shading, bloom/composite, field contours, picking, and staging/readback lifetimes. `src/native/jpeg.rs` owns the bounded JPEG worker.
- `src/main.rs` refreshes the existing live projection, adapts its records for rendering, schedules frames at simulation boundaries, applies run-scoped presentation controls, and publishes completed images. The native adapter reads authoritative GPU cell and field buffers; it does not write them.
- `tools/launch.py` owns session lifecycle, loopback transport, per-run viewer leases, per-world latest-frame caches, typed control/pick requests and acknowledgements, and authenticated local HTTP access.
- `web/native-protocol.js` validates the image envelope. `web/native-runtime.js` maintains viewer leases, polls per-world frames, presents images, and sends camera, color, optics, field and pick controls. It is loaded by the normal observatory UI.

Rendering only runs while a viewer lease is active, when forced for an explicit benchmark, or at pause/terminal boundaries. Viewer leases expire after missed heartbeats. Each world has its own latest frame; old run data cannot be returned through a request for a new run. The bounded staging ring and encoder queues drop stale work when saturated.

FLUTTER's existing live projection is packed on the GPU without image readback. A small GPU adapter produces the renderer's cell representation and reads output word 17 for exchange coloration without changing the legacy FLV record. Field contours sample the selected GPU field through a read-only periodic adapter. The legacy renderer remains available as a regression fallback.

## Presentation

### v0.45 optical styles and startup

- **Run renderer** chooses the backend for the next Start/Restart: Native GPU (default), or Browser (original). The active backend is shown separately. Backend allocation is intentionally not hot-swapped mid-run.
- **Native optics** switches live between **FLUTTER glass & cores** and **Peer soft microscopy**, on the same GPU backend and without restarting simulation. FLUTTER uses energy-scaled cores, locally colored finite halos, antialiased fading seams and direct display-color compositing. Halos are drawn before cores; global Gaussian density mapping, full-image bloom and ACES are bypassed. Peer optics retain the earlier rendering path. Both use the bounded FLN2 image stream.
- The native FLUTTER pass approximates the original browser nearest-two Voronoi edges using depth-tested site IDs and a bounded neighborhood search. The seam detail fades in at resolvable screen spacing; sparse/dense edge geometry, neural contrast (first eight hidden activations), and interpolation are not pixel-identical to the browser. No physical bonds or simulation rules are added. Native neural/identity color projections no longer overwrite one another.
- Default stream: square 1080 × 1080, JPEG quality 95 (encoder uses 4:4:4 at quality ≥ 90), with square 640 and wide alternatives. RGBA remains available to separate codec artifacts from rendering. Higher quality/resolution and the additional native optical passes can increase presentation cost; no new GPU speed claim is made.
- The viewport is constructed from active-run metadata immediately; image polling and viewer leases do not wait for FLA/FLV. The browser uses the active world geometry even if next-run settings are edited. Completed runs attempt to retrieve their final cached image. Explicitly enabled scientific snapshot recording is retained. Browser-only controls are disabled while native mode is active, rather than implying unsupported effects.


Founder/lineage coloration is the default. Other supported modes are neural activation, developmental identity, energy, generation, and heading. Camera pan/zoom, world-boundary display, optics, resolution, quality, FPS, field overlays, and picking are presentation controls. They do not mutate simulation state and can be changed while paused.

Picking carries the displayed run, world, and frame sequence and resolves to stable cell identity (born tick, generation, founder), rather than treating an allocated slot as a durable identity. A pick is rejected if the renderer has already advanced beyond the requested projection; it never silently substitutes a cell from a newer frame.

## FLN2 image frame

The manager removes the generic five-byte stream envelope (`u8 kind=6`, `u32` little-endian payload length). The remaining payload begins with a 46-byte little-endian metadata header:

| Offset | Field |
|---:|---|
| 0 | 4-byte magic `FLN2` |
| 4 | sequence (`u32`) |
| 8 | frame tick (`u32`) |
| 12 | committed simulation tick (`u32`) |
| 16 | width and height (`u16`, `u16`) |
| 20 | format (`u8`: 0 RGBA, 1 JPEG), quality (`u8`) |
| 22 | GPU render time in ms (`f32`; NaN if timestamp queries are unavailable) |
| 26 | host submit time in ms (`f32`) |
| 30 | readback time in ms (`f32`) |
| 34 | encode time in ms (`f32`) |
| 38 | dropped-frame count (`u32`) |
| 42 | world index (`u32`) |
| 46 | raw RGBA bytes or JPEG image |

The image header is bound to a run by the manager's local stream and HTTP request; it does not contain a run identifier. RGBA length is checked against dimensions. JPEG transport checks its SOI/EOI markers; actual image encoding is performed by the native JPEG encoder. Delivery and browser presentation timing are tracked separately from GPU render timing.

Presentation controls are validated, sequenced, scoped to the active run, and acknowledged. The loopback manager uses a per-run bearer token; native viewer lease and frame requests include the active run. Scientific observation, checkpoints, and explicit analysis remain separate from the image stream.

## Reuse and compatibility

The native LOD, Voronoi, bloom, composite, and field-contour shaders derive from the MIT-licensed `yannik_singlecell` renderer. The renderer layout and JPEG worker were adapted from that project; FLUTTER-specific projection, field adaptation, stream lifecycle, and controls remain local. `yannik_singlecell` simulation rules, genome layout, RNG, and lifecycle code were not imported. Preserve upstream attribution and the IJG notice for the JPEG encoder when redistributing.

The early handoff's separate `native.html`, FLN1 protocol, unwired contour shader, and short tick-6/12 comparisons are historical and superseded by the integrated UI, FLN2, GPU field adapter, and the expanded validation record. The temporary viewer is not part of the supported startup path.

Checkpoint compatibility remains conservative: the current provenance fingerprint includes `main.rs` and authoritative simulation inputs. Same-build checkpoint continuation is verified; compatibility across observation-only source changes has not been established. Browser visual acceptance and cross-vendor GPU behavior remain unverified.

## v0.45 verification boundary

This overlay was edited from the supplied v0.44 source snapshot. Portable validation: all 13 manager tests passed, the FLN2 Node wire test passed, and a new real Chromium/ mocked-manager startup regression verifies first-frame presentation without snapshots or a pause, live optical settings and next-run backend selection. Rust compilation, WGSL validation in Naga, real GPU rendering, performance and pixel-level aesthetic acceptance are **not** established for this overlay. The authoring environment has no Rust toolchain or usable WebGPU adapter. The historical `tests/observatory036_browser_checks.py` also still refers to `#renderStyle`, which was already absent from the supplied v0.44 markup; it is not evidence of a new v0.45 regression. Preserve the previous executable for existing checkpoints: the strict provenance fingerprint still hashes `main.rs`, which changed in this patch. Do not bypass the checkpoint check.

Local smoke: run `Start-FLUTTER.cmd` after applying the overlay (Cargo builds the changed sources). Start a small run without pausing, switch both native optical styles, test zoom and fields, then choose Browser and restart. Use `cargo test --locked native_shaders_parse_with_naga` to validate WGSL and `python tests/native_integration.py --engine target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --timeout 45` for the existing release-engine integration. Previous Windows ignored-GPU-suite aborts remain an unresolved historical issue; no claim that this patch fixes them.

## Encoder follow-up

The tested host is an NVIDIA GeForce RTX 4070 SUPER (driver 621.01; Vulkan and Direct3D 12 adapters). NVIDIA lists this model with one 8th-generation NVENC and AV1 encoding support ([RTX 4070 family specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/)). `ffmpeg` and `ffprobe` are not installed here, and no NVENC session was exercised. Hardware encoding is not implemented. A future backend can fit behind the bounded encoder worker; keep JPEG as fallback and probe browser decode support at runtime. WebCodecs exposes `VideoDecoder` but codec support varies by browser and device, so check the exact codec configuration before selecting it ([MDN WebCodecs API](https://developer.mozilla.org/en-US/docs/Web/API/WebCodecs_API)). Inter-frame H.264/AV1 will also need explicit keyframe, timestamp, and reconnect behavior; independent-frame JPEG remains the portable path.
