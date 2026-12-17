"""Optional native HTTP edge. The manager remains the authoritative state owner.
No manual dependency installation, no public network binding, no protocol change.
"""
from pathlib import Path
import queue
import subprocess
import threading
from urllib.request import build_opener, ProxyHandler


class ObservatoryEdge:
    def __init__(self, engine, upstream, port, web):
        engine = Path(engine)
        binary = engine.with_name('flutter-observatory' + engine.suffix)
        self.process = None
        self.port = None
        if not binary.is_file():
            raise RuntimeError('Rust HTTP edge missing; rebuild the workspace')
        self.process = subprocess.Popen([str(binary), str(upstream), str(port), str(web)],
                                        stdout=subprocess.PIPE, text=True, encoding='utf-8')
        result = queue.Queue(maxsize=1)
        def ready():
            try: result.put_nowait(self.process.stdout.readline())
            except Exception: result.put_nowait('')
        threading.Thread(target=ready, daemon=True).start()
        try:
            line = result.get(timeout=10).strip()
            if not line.startswith('FLUTTER_HTTP_PORT='):
                raise RuntimeError('Rust HTTP edge did not announce readiness')
            self.port = int(line.split('=', 1)[1])
            if not 1 <= self.port <= 65535:
                raise RuntimeError('Invalid Rust HTTP edge port')
            if port and self.port != port:
                raise RuntimeError('Unexpected Rust HTTP edge port')
            with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{self.port}/_flutter_edge_health', timeout=3) as response:
                if response.read(128) != b'flutter-observatory':
                    raise RuntimeError('Rust HTTP edge health check failed')
        except Exception:
            self.close()
            raise

    def close(self):
        if self.process is None: return
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        if self.process.stdout: self.process.stdout.close()
