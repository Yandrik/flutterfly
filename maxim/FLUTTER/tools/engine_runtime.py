"""Shared native executable paths; never assume a Windows build target."""
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def cargo_paths(cargo='cargo', rustc='rustc', run=subprocess.check_output):
    info = run([rustc, '-vV'], cwd=ROOT, text=True)
    match = re.search(r'^host: ([\w.-]+)$', info, re.M)
    if not match:
        raise RuntimeError('Could not identify the native Rust target')
    host = match.group(1)
    metadata = json.loads(run([cargo, 'metadata', '--no-deps', '--format-version', '1', '--locked'], cwd=ROOT, text=True))
    name = 'flutter-wgpu.exe' if 'windows' in host else 'flutter-wgpu'
    return host, Path(metadata['target_directory']) / host / 'release' / name


def default_engine():
    """Resolve conventional native and direct-Cargo outputs without launching Cargo.
    The bootstrap passes the exact cargo-metadata path for custom configurations.
    """
    override = os.environ.get('FLUTTER_ENGINE')
    if override: return Path(override).expanduser().resolve()
    target = Path(os.environ.get('CARGO_TARGET_DIR', 'target')).expanduser()
    if not target.is_absolute(): target = ROOT / target
    arch = {'amd64':'x86_64','arm64':'aarch64'}.get(platform.machine().lower(),platform.machine().lower())
    suffix = ('pc-windows-msvc' if sys.platform=='win32' else 'apple-darwin' if sys.platform=='darwin' else 'unknown-linux-gnu')
    host = os.environ.get('CARGO_BUILD_TARGET') or f'{arch}-{suffix}'
    name = 'flutter-wgpu.exe' if sys.platform=='win32' else 'flutter-wgpu'
    candidates = (target/host/'release'/name, target/'release'/name)
    return next((p for p in candidates if p.is_file()),candidates[0])
