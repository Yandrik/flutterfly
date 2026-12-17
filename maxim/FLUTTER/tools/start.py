"""Native-host launcher for Linux/macOS (also usable on configured Windows hosts).
The platform entrypoint provisions missing tools; this layer only builds and launches.
"""
import argparse
import shutil
import subprocess
import sys

from engine_runtime import ROOT, cargo_paths
from foundation_lock import prepare as prepare_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--setup-only', action='store_true')
    modes.add_argument('--validate', action='store_true')
    modes.add_argument('--rebuild', action='store_true')
    parser.add_argument('--no-provision', action='store_true', help='Skip prerequisite installation in the shell entrypoint')
    parser.add_argument('--task', choices=('observatory', 'study', 'discover', 'benchmark'), default='observatory')
    args, forward = parser.parse_known_args(argv)
    if sys.version_info < (3, 9):
        parser.error('Python 3.9+ required')
    if (args.setup_only or args.validate) and forward:
        parser.error('No manager arguments allowed in setup/validation mode')
    if any(x == '--engine' or x.startswith('--engine=') for x in forward):
        parser.error('The launcher owns the engine path')
    cargo, rustc = shutil.which('cargo'), shutil.which('rustc')
    if not cargo or not rustc:
        parser.error('Native Rust toolchain not found; use the platform start script')
    try:
        prepare_lock((cargo,))
        host, engine = cargo_paths(cargo, rustc)
        def checked(*cmd):
            subprocess.run(cmd, cwd=ROOT, check=True)
        print(f'FLUTTER native target: {host}', flush=True)
        if args.validate:
            checked(sys.executable, 'tests/run_reference.py')
            checked(cargo, 'test', '--workspace', '--locked', '--release', '--target', host, '--', '--nocapture')
            checked(cargo, 'test', '--workspace', '--locked', '--release', '--target', host, '--', '--ignored', '--nocapture', '--test-threads=1')
            return 0
        if args.rebuild:
            checked(cargo, 'clean', '--package', 'flutter-wgpu', '--profile', 'release')
        checked(cargo, 'build', '--locked', '--release', '--workspace', '--bins', '--target', host)
        if not engine.is_file():
            raise RuntimeError(f'Expected executable missing: {engine}')
        if args.setup_only:
            return 0
        task = {'observatory': 'launch', 'study': 'study', 'discover': 'discover', 'benchmark': 'benchmark'}[args.task]
        return subprocess.call([sys.executable, str(ROOT / 'tools' / (task + '.py')), '--engine', str(engine), *forward], cwd=ROOT)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'FLUTTER: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
