"""Real native HTTP edge integration; requires a compiled flutter-observatory.
Uses a deterministic local Python upstream, not GPU hardware.
"""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOKEN = 'fixture-token'
RELEASE = threading.Event()


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args): pass

    def reply(self, status, data, **headers):
        self.send_response(status)
        self.send_header('Content-Length', str(len(data)))
        for key, value in headers.items(): self.send_header(key.replace('_', '-'), value)
        self.end_headers()
        if data: self.wfile.write(data)

    def do_GET(self):
        expected = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != expected:
            return self.reply(403, b'host')
        if self.path == '/api/native/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-flutter-video')
            self.end_headers()
            self.wfile.write(b'FIRST'); self.wfile.flush()
            # A full-body proxy deadlocks before the client can read the first chunk.
            if RELEASE.wait(4):
                self.wfile.write(b'LAST'); self.wfile.flush()
            return
        if self.path == '/api/videos/file/sample.mp4':
            if self.headers.get('Range') != 'bytes=1-2': return self.reply(400, b'')
            return self.reply(206, b'bc', Content_Range='bytes 1-2/4', Accept_Ranges='bytes')
        if self.path == '/api/status': return self.reply(200, b'{"ok":true}', ETag='sample')
        if self.path == '/api/empty': return self.reply(204, b'')
        self.reply(404, b'')

    def do_POST(self):
        expected = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != expected or self.headers.get('Origin') != f'http://{expected}' or self.headers.get('X-Flutter-Token') != TOKEN:
            return self.reply(403, b'')
        n = int(self.headers['Content-Length'])
        self.reply(200, self.rfile.read(n))


class EdgeIntegration(unittest.TestCase):
    binary = None

    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        cls.thread = threading.Thread(target=cls.upstream.serve_forever, daemon=True)
        cls.thread.start()
        cls.proc = subprocess.Popen([str(cls.binary), str(cls.upstream.server_port), '0', str(ROOT / 'web')], stdout=subprocess.PIPE, text=True)
        try:
            # Readiness bounded even if the compiled process fails to announce.
            import queue
            result = queue.Queue()
            threading.Thread(target=lambda: result.put(cls.proc.stdout.readline()), daemon=True).start()
            line = result.get(timeout=10).strip()
            if not line.startswith('FLUTTER_HTTP_PORT='): raise RuntimeError(f'Unexpected readiness: {line!r}')
            cls.port = int(line.split('=')[1])
        except BaseException:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        RELEASE.set()
        cls.proc.terminate()
        try: cls.proc.wait(timeout=3)
        except subprocess.TimeoutExpired: cls.proc.kill(); cls.proc.wait()
        cls.proc.stdout.close()
        cls.upstream.shutdown(); cls.upstream.server_close(); cls.thread.join(timeout=3)

    def request(self, path, method='GET', headers=None, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            r = conn.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally: conn.close()

    def test_static_allowlist_and_host(self):
        self.assertEqual(self.request('/')[0], 200)
        self.assertEqual(self.request('/native-decode-worker.js')[0], 200)
        self.assertEqual(self.request('/Cargo.toml')[0], 404)
        self.assertEqual(self.request('/api/status', headers={'Host': 'evil.test'})[0], 403)
        self.assertEqual(self.request('/api/status', headers={'Origin': 'http://evil.test'})[0], 403)

    def test_api_token_origin_and_range(self):
        self.assertEqual(self.request('/api/status')[2], b'{"ok":true}')
        self.assertEqual(self.request('/api/empty')[0], 204)
        headers = {'Origin': f'http://127.0.0.1:{self.port}', 'X-Flutter-Token': TOKEN, 'Content-Type': 'application/json'}
        self.assertEqual(self.request('/api/control', 'POST', headers, b'{"x":1}')[2], b'{"x":1}')
        self.assertEqual(self.request('/api/control', 'POST', {**headers, 'X-Flutter-Token': 'bad'}, b'{}')[0], 403)
        self.assertEqual(self.request('/api/control', 'POST', {**headers, 'Connection': 'content-length'}, b'{}')[0], 400)
        status, _, data = self.request('/api/videos/file/sample.mp4', headers={'Range': 'bytes=1-2'})
        self.assertEqual((status, data), (206, b'bc'))

    def test_explicit_public_port_conflict(self):
        proc=subprocess.run([str(self.binary),str(self.upstream.server_port),str(self.port),str(ROOT/'web')],capture_output=True,text=True,timeout=5)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('Cannot bind public port',proc.stderr)
        self.assertNotIn('FLUTTER_HTTP_PORT=',proc.stdout)

    def test_stream_is_not_buffered(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=2)
        RELEASE.clear()
        try:
            conn.request('GET', '/api/native/stream')
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.read(5), b'FIRST')
            RELEASE.set()
            self.assertEqual(r.read(), b'LAST')
        finally: RELEASE.set(); conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', required=True, type=Path)
    args, rest = parser.parse_known_args()
    EdgeIntegration.binary = args.binary.resolve(strict=True)
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
