# FLUTTER source handoff

This folder mirrors the current FLUTTER working tree's tracked and nonignored files for source review. It includes Rust and WGSL source, browser UI, tests, tools, configuration, lockfiles, documentation, and the existing reference project. It excludes compiled outputs, target/, run and checkpoint data in runs/, VCS metadata, and ignored caches/generated output.

The existing reference/ directory is retained source, not a temporary packaging remnant. Its runner supports optional offline reference and comparison workflows. It is not required to build or run the primary FLUTTER flutter-wgpu application.

The optional reference runner's Cargo manifest points into a pinned Yannik source snapshot at Git revision cb3da3b3f79be24d49d949da92ba81cbe825b712. In the full checkout, tools/prepare_reference.py materializes that snapshot from Git objects under ignored target/. This source mirror omits both .git and compiled target/, so that optional runner needs the pinned upstream source supplied separately to build from this folder. The primary FLUTTER application does not depend on that path.

This is a source bundle, not an installable build. The normal launcher requires the Windows Rust/MSVC toolchain and builds the application on the recipient's machine.
