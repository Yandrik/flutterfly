"""Resolve the peer-derived lock seed once, then use normal locked builds.
No blanket dependency update: Cargo retains compatible versions from Yannik's lock.
"""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = '87e5f10502fe7884c5e5e486744facc2c8f82f8f3e421955a7e01c0f52835084'


def prepare(cargo=('cargo',), root=ROOT, run=subprocess.run):
    lock = root / 'Cargo.lock'
    if hashlib.sha256(lock.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != SEED_SHA256:
        return False
    print('Resolving v0.65 workspace from the archived peer lock (one-time migration).', flush=True)
    run([*cargo, 'update', '--workspace'], cwd=root, check=True)
    if hashlib.sha256(lock.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == SEED_SHA256:
        raise RuntimeError('Cargo did not resolve the v0.65 workspace lock')
    return True


if __name__ == '__main__':
    prepare(tuple(sys.argv[1:]) or ('cargo',))
