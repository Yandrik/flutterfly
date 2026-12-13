# FLUTTER 0.39.1: Native test isolation

## Evidence from the Windows v0.39 run

- Setup and locked release build passed. Both ordinary Rust test invocations reported 29 passed, 0 failed, 7 explicitly ignored GPU tests.
- Native feeding capacity/zero-yield and conflicts/seam both passed.
- Native telemetry comparison failed at Queue::submit: QueueId is invalid.
- Native food projection failed at Queue::write_buffer: QueueId is invalid.
- PowerShell displayed NativeCommandError for stderr progress; successful exit status and test summaries are authoritative.

## Source finding and correction

The telemetry matrix requested seven devices using the same enumerated adapter object. The food projection matrix did the same for two devices, also using a temporary instance. The periodic seam and paired field-control fixtures used similar repeated-device patterns. WebGPU specifies one device request per adapter object (https://www.w3.org/TR/2024/CR-webgpu-20241219/). Native wgpu behavior can differ, but reusing the adapter and dropping GPU handles between cases is an avoidable lifetime hazard. The exact failing case and backend were not printed in the original log, so this is a strong source-based hypothesis, not a reproduced native root cause.

Each matrix iteration now retains its own instance, adapter list and GPU Arc until world and reduction/projection resources have been dropped. The paired field-control test independently enumerates the two instances and asserts the selected adapter information agrees. Case identifiers and adapter information are printed before operations. All previous numerical assertions and cases are retained. The successful feeding tests are untouched. Production already creates one device per distinct selected adapter and shares it between worlds. No change to production code, shaders, data formats, dependency versions or checkpoint fingerprint inputs. v0.39 checkpoints remain compatible under the existing checks.

## Rerun on the same target used by the launcher

```powershell
$env:RUST_BACKTRACE = '1'
cargo test --locked --release --target x86_64-pc-windows-msvc native_telemetry_matches_snapshot -- --ignored --nocapture
cargo test --locked --release --target x86_64-pc-windows-msvc native_food_projection_matches_state -- --ignored --nocapture
```

Then, if both pass, run all seven opt-in GPU tests sequentially:

```powershell
cargo test --locked --release --target x86_64-pc-windows-msvc -- --ignored --nocapture --test-threads=1
```

Use FLUTTER_TEST_ADAPTER to select the same physical GPU/backend if necessary. List adapters with `target\x86_64-pc-windows-msvc\release\flutter-wgpu.exe --list-adapters`. Stop active simulations first. No need to rerun SetupOnly just to test the patch. If the error persists, return the case label, adapter information and backtrace.

## Local validation

Targeted Python tests passed: feeding (5), analysis wire (3), performance (7). The full portable suite timed out after initial passing groups; not counted as complete. No Cargo or hardware GPU is available here, so native compilation and the corrected tests remain pending. The user’s supplied v0.39 transcript is archived below. No numerical assertions removed.
