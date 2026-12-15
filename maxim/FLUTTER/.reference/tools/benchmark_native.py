"""Comparative observation-mode benchmark for maxim/FLUTTER.

Runs the same initial state and settings through headless, native offscreen, native RGBA/JPEG
streaming and the legacy per-cell live path. Runs are strictly sequential: never benchmark two
modes concurrently on the same GPU. Results are written as CSV plus per-run performance.json.

Python standard library only. Example:
  py -3 tools/benchmark_native.py --ticks 300 --capacity 25000 --repeat 2 --out target/native_bench
"""

import argparse, csv, json, os, random, secrets, socket, struct, subprocess, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class FrameSink:
    """Bounded loopback sink for the engine's kind-tagged frame stream."""

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(('127.0.0.1', 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.token = secrets.token_hex(32)
        self.counts = {}
        self.bytes = {}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _exact(self, conn, n):
        buf = bytearray(n)
        view = memoryview(buf)
        at = 0
        while at < n:
            got = conn.recv_into(view[at:])
            if not got:
                raise EOFError()
            at += got
        return buf

    def _run(self):
        try:
            conn, _ = self.listener.accept()
            with conn:
                if bytes(self._exact(conn, 64)) != self.token.encode():
                    return
                while not self.done.is_set():
                    kind, n = struct.unpack('<BI', bytes(self._exact(conn, 5)))
                    if n > 128 * 1024 * 1024:
                        return
                    self._exact(conn, n)
                    self.counts[kind] = self.counts.get(kind, 0) + 1
                    self.bytes[kind] = self.bytes.get(kind, 0) + n + 5
        except (EOFError, OSError):
            pass
        finally:
            self.listener.close()

    def close(self):
        self.done.set()
        self.thread.join(2)


def run_mode(engine, args, mode, ticks, repeat_index, dest, width, height, fps):
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f'rep{repeat_index}'
    out.mkdir(exist_ok=True)
    view_hz = 0 if mode in ('headless', 'telemetry') else fps
    (out / 'view.settings').write_text(f'{view_hz} 0', encoding='ascii')
    sink = None
    env = os.environ.copy()
    # Native mode disables routine analytical publication; a fair baseline must not perform
    # those full-cell readbacks either.
    every = 100000 if mode == 'headless' else args.every
    cmd = [str(engine), '--adapters', str(args.adapter), '--grid', str(args.grid),
           '--initial', str(args.initial), '--capacity', str(args.capacity),
           '--seed', str(args.seed), '--ticks', str(ticks), '--every', str(every),
           '--experiment-mode', '1', '--perturb', 'none', '--out', str(out)]
    if mode.startswith('native_'):
        cmd += ['--native-observation', '--native-force', '--native-width', str(width),
                '--native-height', str(height), '--native-fps', str(fps)]
    if mode in ('telemetry', 'native_rgba', 'native_jpeg', 'legacy_live'):
        sink = FrameSink()
        cmd += ['--stream-port', str(sink.port), '--live-telemetry']
        env['FLUTTER_STREAM_TOKEN'] = sink.token
    if mode == 'telemetry':
        cmd += ['--analysis-on-demand']
    if mode in ('native_offscreen', 'native_rgba', 'native_jpeg'):
        native_format = {'native_offscreen': 'offscreen', 'native_rgba': 'rgba', 'native_jpeg': 'jpeg'}[mode]
        cmd += ['--native-format', native_format]
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, encoding='utf-8', errors='replace')
    wall = time.perf_counter() - started
    if sink:
        sink.close()
    perf_path = out / 'performance.json'
    perf = json.loads(perf_path.read_text(encoding='utf-8')) if perf_path.exists() else {}
    if proc.returncode:
        raise RuntimeError(f'{mode} failed ({proc.returncode}): {proc.stderr[-800:]}')
    return {
        'mode': mode,
        'repeat': repeat_index,
        'ticks': ticks,
        'wall_seconds': round(wall, 3),
        'tps': round(perf.get('wall_ticks_per_second', 0.0), 2),
        'gpu_buffer_bytes': perf.get('gpu_buffer_bytes', ''),
        'gpu_staging_bytes': perf.get('gpu_staging_bytes_allocated', ''),
        'native_frames_attempted': perf.get('native_frames_attempted', 0),
        'native_stream_bytes': perf.get('native_stream_bytes', 0),
        'native_delivered_fps': round(perf.get('native_delivered_fps', 0.0), 2),
        'stream_bytes': perf.get('stream_bytes', 0),
        'frame_counts': json.dumps(sink.counts if sink else {}),
        'frame_bytes': json.dumps(sink.bytes if sink else {}),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path,
                   default=ROOT / 'target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe')
    p.add_argument('--adapter', type=int, default=0)
    p.add_argument('--grid', type=int, default=64)
    p.add_argument('--initial', type=int, default=2048)
    p.add_argument('--capacity', type=int, default=25000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--every', type=int, default=200)
    p.add_argument('--ticks', type=int, default=400)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=540)
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--warmup-ticks', type=int, default=100)
    p.add_argument('--out', type=Path, default=ROOT / 'target/native_bench')
    p.add_argument('--modes', default='headless,telemetry,native_offscreen,native_rgba,native_jpeg,legacy_live')
    a = p.parse_args()
    if not a.engine.is_file():
        p.error(f'engine not found: {a.engine} (build with cargo build --release first)')
    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    rows = []
    a.out.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        run_mode(a.engine, a, mode, min(a.warmup_ticks, a.ticks), 0,
                 a.out / '_warmup' / mode, a.width, a.height, a.fps)
    order_rng = random.Random(a.seed)
    for rep in range(a.repeat):
        order = list(modes)
        order_rng.shuffle(order)
        for mode in order:
            row = run_mode(a.engine, a, mode, a.ticks, rep,
                           a.out / mode, a.width, a.height, a.fps)
            rows.append(row)
            print(f"{mode:18s} rep {rep}: {row['tps']:8.1f} TPS  "
                  f"{row['native_stream_bytes']:>12} native bytes  {row['frame_counts']}", flush=True)
    fields = list(rows[0].keys())
    with (a.out / 'benchmark.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print('CSV:', a.out / 'benchmark.csv')


if __name__ == '__main__':
    main()
