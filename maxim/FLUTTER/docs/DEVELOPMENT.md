# Development and startup

## Toolchain and build cache

The shared toolchain is Rust `stable` with the native `x86_64-pc-windows-msvc` target, the release profile and Cargo target directory `target`. `rust-toolchain.toml` and `.cargo/config.toml` make these the direct Cargo defaults. The Windows launcher invokes the stable MSVC toolchain explicitly and passes the same target. Candidate builds and current application launchers should use this same target/profile; standalone peer comparison workspaces are separate projects.

All engine builds use `--locked`. Normal startup does not update Rust or dependencies, reinstall present prerequisites, or run tests. It checks prerequisites without installing them and invokes Cargo's real fingerprint/freshness build for `flutter-wgpu`. Cargo decides whether source, embedded WGSL, manifests, build scripts or dependencies require compilation. HTML, CSS, JavaScript, Python and runtime configuration are not Rust compiler inputs. A Rust or included shader change rebuilds the application package as needed; unchanged dependencies remain reusable. Generated kernel candidates intentionally use their own target directory so a candidate executable cannot replace the production launcher binary; the candidate workspace copies the same toolchain and target configuration.

The cache unification fixes the previous split between `target/release` (commands that used Cargo's implicit host target) and `target/x86_64-pc-windows-msvc/release` (launcher commands with an explicit target). The old launcher also ran the portable reference suite and Rust tests on every normal start before building. Those suites now run only under `-Validate`.

Archive overlays can refresh modification times even when bytes are identical. There is no v0.40 archive available in this checkout to compare its timestamps. Cargo fingerprints, rather than a hand-maintained timestamp cache, remain the authority; the unchanged warm build verified here reports its packages fresh.

## Launcher modes

```powershell
.\Start-FLUTTER.cmd                 # checks, freshness build, manager and observatory
.\Start-FLUTTER.cmd -SetupOnly      # install only missing setup prerequisites; release build
.\Start-FLUTTER.cmd -Validate       # portable, ordinary Rust and serialized native GPU tests
.\Start-FLUTTER.cmd -Rebuild        # clean only the flutter-wgpu release package, then build
```

Study, discovery and benchmark task options remain available through `-Task Study`, `-Task Discover` and `-Task Benchmark`. `-Rebuild` retains reusable dependencies. The normal manager chooses a random 31-bit seed unless `-Seed <integer>` is explicitly supplied. A full `cargo clean` is an explicit manual cache-destruction action and is not part of routine startup or repository cleanup.

## Change impact

| Change | Rust build expected? |
|---|---|
| `web/*.html`, `*.css`, `*.js` | No |
| `tools/*.py`, test inputs, local run config | No |
| Rust source in `src/` | Rebuild affected package; Cargo reuses fresh dependencies |
| Rust-embedded WGSL shader | Rebuild package because it is included by Rust |
| `Cargo.toml` or `Cargo.lock` | Cargo reevaluates package/dependency metadata; `--locked` blocks lockfile drift |

Keep build artifacts under the ignored repository `target/` directory. Do not delete `target` through cleanup scripts. To diagnose a suspected rebuild, retain verbose Cargo output (`cargo build --locked --release -vv`) and inspect which packages say `Fresh` or `Compiling`.
