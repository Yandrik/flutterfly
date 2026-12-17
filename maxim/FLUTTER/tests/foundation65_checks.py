"""Portable migration checks. No native compilation claims."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import foundation_lock
import launch
import observatory_edge


class FoundationChecks(unittest.TestCase):
    def test_lock_migration_only_once(self):
        seed = b'peer lock\r\n'
        digest = hashlib.sha256(seed.replace(b'\r\n', b'\n')).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(foundation_lock, 'SEED_SHA256', digest):
            root = Path(tmp)
            lock = root / 'Cargo.lock'
            lock.write_bytes(seed)
            calls = []
            def resolve(args, **kwargs):
                calls.append((args, kwargs))
                lock.write_bytes(b'resolved workspace\n')
            self.assertTrue(foundation_lock.prepare(('cargo',), root, resolve))
            self.assertFalse(foundation_lock.prepare(('cargo',), root, resolve))
            self.assertEqual(calls, [(['cargo', 'update', '--workspace'], {'cwd': root, 'check': True})])

    def test_no_false_lock_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = b'seed'
            (root / 'Cargo.lock').write_bytes(seed)
            with patch.object(foundation_lock, 'SEED_SHA256', hashlib.sha256(seed).hexdigest()):
                with self.assertRaises(RuntimeError):
                    foundation_lock.prepare(root=root, run=lambda *a, **k: None)

    def test_core_and_wire_contract(self):
        manifest = (ROOT / 'Cargo.toml').read_text()
        self.assertIn('edition = "2024"', manifest)
        self.assertIn('wgpu = "=24.0.5"', manifest)
        self.assertIn('naga = { version = "=24.0.0"', manifest)
        self.assertIn('path = "src/engine.rs"', manifest)
        self.assertIn('flutter_core::run_cli()', (ROOT / 'src/main.rs').read_text())
        self.assertEqual(launch.APP_VERSION, '0.67')
        self.assertTrue((ROOT / 'crates/observatory-server/Cargo.toml').is_file())

    def test_missing_edge_fails_without_spawn(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(observatory_edge.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, 'edge missing'):
                observatory_edge.ObservatoryEdge(Path(tmp) / 'flutter-wgpu', 12345, 8000, ROOT / 'web')
            spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
