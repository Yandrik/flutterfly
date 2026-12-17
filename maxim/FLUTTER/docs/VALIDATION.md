# Validation record — FLUTTER v0.40 synchronization

This is a historical v0.40 record. Its `repo_cleanup_checks.py` result referred to a one-off cleanup helper removed on 2026-12-17; that command is not part of current validation.

## Environment

- Windows x64, MSVC Build Tools 2022 and Windows SDK.
- Rust stable MSVC toolchain: rustc 1.100.1, Cargo 1.100.1; target `x86_64-pc-windows-msvc`.
- Python 3.14.
- NVIDIA GeForce RTX 4050 Laptop GPU, NVIDIA driver 591.59, wgpu Vulkan backend.
- FFmpeg was not found on PATH.

## Results

| Check | Result |
|---|---|
| `Start-FLUTTER.cmd -SetupOnly` | Passed; existing prerequisites reused, locked release executable present; Cargo finished fresh in 0.41 s |
| `Start-FLUTTER.cmd -Validate` portable reference suite | Passed (launcher returned exit code 0) |
| Rust release unit tests | 29 passed, 0 failed, 7 GPU tests ignored for the native phase |
| Serialized native GPU suite | 7 passed, 0 failed, 0 ignored; 80.02 s on RTX 4050 / Vulkan |
| `python tests/repo_cleanup_checks.py` | Passed |
| `python -m py_compile tools/launch.py tools/kernel_lab.py` | Passed |
| `node --check web/app.js` | Passed |
| Manager version source | Python manager reports `0.40`, sourced from Cargo package metadata |
| Normal launcher | Built/checked the locked MSVC release target and reached manager startup; the app process was stopped after this CLI smoke |
| Browser interaction/render smoke | Not rerun in this synchronization; see the manual checklist in [Known issues](OPERATIONS.md) |

The seven native tests covered evaluation maps; feeding conflicts, capacity and zero-yield protection; native field controls and projection; food-field projection; periodic boundary indexing at G24/G96/G128; and telemetry comparisons over seven configurations. The former `QueueId is invalid` native observation failures did not recur. No assertion was removed or weakened.

## Exact commands

```powershell
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd -Validate
python tests/repo_cleanup_checks.py
python -m py_compile tools/launch.py tools/kernel_lab.py
node --check web/app.js
```

`-Validate` invokes the portable reference script, then `cargo test --locked --release --target x86_64-pc-windows-msvc -- --nocapture`, then the native suite:

```powershell
cargo test --locked --release --target x86_64-pc-windows-msvc -- --ignored --nocapture --test-threads=1
```

Cargo is selected through the stable MSVC toolchain, and `.cargo/config.toml` selects the same Windows target and `target` directory for direct commands that omit `--target`. `Cargo.lock` was preserved. Full logs and before/after inventories are in the external `FLUTTER_SYNC_EVIDENCE.zip` produced for this handoff.

## Scope limits

This is a maintenance validation, not a new performance study or complete browser acceptance run. The one-trial benchmark used to smoke-test `-Rebuild` measured 478.87 ticks/s over 96 ticks; its sample is too small to compare performance. No video export was run because FFmpeg is unavailable. Signal rendering and browser UI controls require a manual smoke pass in the actual browser.
