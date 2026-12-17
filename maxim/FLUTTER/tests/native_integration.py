"""Bounded no-browser integration check for the FLUTTER native observer.

This exercises the real manager and release engine through localhost HTTP.  It
does not open a browser and deliberately keeps the run small enough for a
repeatable release smoke test.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "tools" / "launch.py"
HEADER = struct.Struct("<4sIIIHHBBffffII")


class IntegrationFailure(RuntimeError):
    pass


class ManagerProcess:
    def __init__(self, engine: Path, timeout: float):
        self.engine = engine.resolve(strict=True)
        self.timeout = timeout
        self.lines: list[str] = []
        self._queue: queue.Queue[str | None] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.base = ""
        self.token = ""

    def start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, str(LAUNCHER), "--engine", str(self.engine), "--no-browser", "--port", "0"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def pump() -> None:
            assert self.process and self.process.stdout
            for line in self.process.stdout:
                self._queue.put(line.rstrip())
            self._queue.put(None)

        threading.Thread(target=pump, name="flutter-manager-output", daemon=True).start()
        deadline = time.monotonic() + self.timeout
        pattern = re.compile(r"FLUTTER manager:\s+(http://127\.0\.0\.1:\d+/?)")
        while time.monotonic() < deadline:
            try:
                line = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self.process.poll() is not None:
                    break
                continue
            if line is None:
                break
            self.lines.append(line)
            match = pattern.search(line)
            if match:
                self.base = match.group(1).rstrip("/")
                return
        raise IntegrationFailure("manager did not announce a port: " + " | ".join(self.lines[-8:]))

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def request(self, path: str, body: object | None = None, timeout: float = 3.0):
        if not self.base:
            raise IntegrationFailure("manager URL is not available")
        headers = {"Cache-Control": "no-store"}
        data = None
        if body is not None:
            data = json.dumps(body, separators=(",", ":")).encode()
            headers.update({"Content-Type": "application/json", "X-Flutter-Token": self.token})
        request = Request(self.base + path, data=data, headers=headers)
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = response.read()
                status = response.status
                response_headers = response.headers
        except HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:400]
            raise IntegrationFailure(f"HTTP {error.code} {path}: {detail}") from error
        except (URLError, OSError) as error:
            raise IntegrationFailure(f"request failed for {path}: {error}") from error
        if status == 204:
            return None, response_headers
        content_type = response_headers.get_content_type()
        if content_type == "application/json":
            try:
                return json.loads(payload), response_headers
            except json.JSONDecodeError as error:
                raise IntegrationFailure(f"invalid JSON from {path}: {error}") from error
        return payload, response_headers

    def get_json(self, path: str):
        value, _ = self.request(path)
        if not isinstance(value, dict):
            raise IntegrationFailure(f"expected JSON object from {path}")
        return value

    def post_json(self, path: str, body: object):
        value, _ = self.request(path, body)
        if not isinstance(value, dict):
            raise IntegrationFailure(f"expected JSON object from {path}")
        return value


def wait_until(manager: ManagerProcess, predicate, description: str, timeout: float):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = manager.get_json("/api/status")
        if predicate(last):
            return last
        if last.get("phase") == "failed":
            raise IntegrationFailure(f"{description}: manager failed: {last.get('error_log', last)}")
        time.sleep(0.05)
    raise IntegrationFailure(f"timed out waiting for {description}: {last}")


def parse_native(data: bytes) -> dict:
    if len(data) < HEADER.size:
        raise IntegrationFailure(f"native frame is shorter than FLN2 header ({len(data)} bytes)")
    magic, sequence, tick, committed, width, height, fmt, quality, render, submit, readback, encode, dropped, world = HEADER.unpack_from(data)
    if magic not in (b"FLN2",b"FLN3") or not (1 <= width <= 4096 and 1 <= height <= 4096):
        raise IntegrationFailure("invalid FLN2 magic or dimensions")
    if fmt not in (0, 1) or not (1 <= quality <= 100) or world > 2:
        raise IntegrationFailure("invalid FLN2 metadata")
    offset = HEADER.size
    if magic == b"FLN3":
        if len(data)<offset+12:raise IntegrationFailure("Truncated FLN3 camera")
        cx,cy,z=struct.unpack_from("<fff",data,offset)
        if not all(map(math.isfinite,(cx,cy,z))) or not .5<=z<=250:raise IntegrationFailure("Invalid FLN3 camera")
        offset+=12
    payload = data[offset:]
    if fmt == 0 and len(payload) != width * height * 4:
        raise IntegrationFailure("native RGBA payload length does not match dimensions")
    if fmt == 1 and (len(payload) < 4 or payload[:2] != b"\xff\xd8" or payload[-2:] != b"\xff\xd9"):
        raise IntegrationFailure("native JPEG payload is not a complete JPEG stream")
    if not all(math.isfinite(value) for value in (submit, readback, encode)):
        raise IntegrationFailure("native host/readback/encode telemetry is not finite")
    return {
        "sequence": sequence,
        "tick": tick,
        "committed": committed,
        "width": width,
        "height": height,
        "format": fmt,
        "quality": quality,
        "render_ms": render if math.isfinite(render) else None,
        "host_submit_ms": submit,
        "readback_ms": readback,
        "encode_ms": encode,
        "dropped": dropped,
        "world": world,
        "payload": payload,
    }


def keep_lease(manager: ManagerProcess, run: str, viewer: str, active: bool = True):
    result = manager.post_json("/api/native/viewer", {"run": run, "viewer": viewer, "active": active})
    if result.get("run") != run or (active and result.get("viewers", 0) < 1):
        raise IntegrationFailure(f"unexpected native viewer lease response: {result}")
    return result


def wait_native_frame(manager: ManagerProcess, run: str, viewer: str, after: str = "", timeout: float = 10.0) -> tuple[dict, str]:
    return wait_native_frame_matching(manager, run, viewer, after, lambda frame: True, timeout)


def wait_native_frame_matching(manager: ManagerProcess, run: str, viewer: str, after: str, predicate, timeout: float) -> tuple[dict, str]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        keep_lease(manager, run, viewer)
        query = urlencode({"run": run, "world": 0, "wait": 1, "after": after})
        value, headers = manager.request("/api/native?" + query, timeout=min(3.0, max(0.5, deadline - time.monotonic())))
        if isinstance(value, bytes) and value:
            frame = parse_native(value)
            if frame["world"] != 0:
                raise IntegrationFailure(f"native frame returned wrong world: {frame['world']}")
            tag = headers.get("ETag") or str(frame["sequence"])
            after = tag
            if predicate(frame):
                return frame, tag
        time.sleep(0.05)
    raise IntegrationFailure(f"timed out waiting for native frame after {after!r}")


def frame_summary(frame: dict) -> dict:
    return {key: value for key, value in frame.items() if key != "payload"}


def wait_control(manager: ManagerProcess, run: str, sequence: int, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value, _ = manager.request("/api/native/control?" + urlencode({"run": run, "sequence": sequence}))
        if isinstance(value, dict):
            if value.get("run") != run or value.get("sequence") != sequence or not value.get("ok"):
                raise IntegrationFailure(f"native control rejected: {value}")
            return value
        time.sleep(0.05)
    raise IntegrationFailure(f"timed out waiting for native control acknowledgement {sequence}")


def pick_once(manager: ManagerProcess, run: str, frame: dict, x: int, y: int, timeout: float = 4.0) -> dict:
    request = manager.post_json("/api/native/pick", {"run": run, "value": f"0 {x} {y} {frame['sequence']}"})
    request_id = request.get("request_id")
    if not isinstance(request_id, int):
        raise IntegrationFailure(f"invalid native pick request response: {request}")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value, _ = manager.request("/api/native/pick?" + urlencode({"run": run, "id": request_id}))
        if isinstance(value, dict):
            if value.get("request_id") != request_id:
                raise IntegrationFailure(f"native pick acknowledgement has wrong request id: {value}")
            if value.get("error"):
                return value
            if value.get("sequence") != frame["sequence"]:
                raise IntegrationFailure(f"native pick was resolved against another frame: {value}")
            return value
        time.sleep(0.05)
    raise IntegrationFailure(f"timed out waiting for native pick acknowledgement {request_id}")


def run(engine: Path, timeout: float) -> dict:
    manager = ManagerProcess(engine, timeout)
    run_id = None
    viewer = "0123456789abcdef0123456789abcdef"
    result: dict = {}
    try:
        manager.start()
        meta = manager.get_json("/api/meta")
        manager.token = str(meta.get("token", ""))
        if not manager.token:
            raise IntegrationFailure("manager did not expose a local API token")
        config = dict(meta["initial"])
        config.update({
            "grid": 32,
            "initial": 16,
            "capacity": 32,
            "ticks": 0,
            "every": 32,
            "seed": 1234567,
            "experiment_mode": 1,
            "perturb": "none",
            "native_presentation": {
                "backend": "native",
                "width": 160,
                "height": 120,
                "format": "rgba",
                "quality": 85,
            },
        })
        started = manager.post_json("/api/start", config)
        run_id = started.get("run")
        if not isinstance(run_id, str) or not run_id:
            raise IntegrationFailure(f"invalid start response: {started}")
        keep_lease(manager, run_id, viewer)
        wait_until(manager, lambda state: state.get("phase") == "running", "native run startup", timeout)
        rgba, tag = wait_native_frame(manager, run_id, viewer, timeout=timeout)
        if rgba["format"] != 0 or (rgba["width"], rgba["height"]) != (160, 120):
            raise IntegrationFailure(f"unexpected initial RGBA frame: {rgba}")

        control = manager.post_json("/api/native/control", {"run": run_id, "format": "jpeg", "quality": 82})
        wait_control(manager, run_id, control["sequence"])
        jpeg, jpeg_tag = wait_native_frame(manager, run_id, viewer, tag, timeout=timeout)
        if jpeg["format"] != 1 or jpeg["quality"] != 82:
            raise IntegrationFailure(f"presentation control did not produce JPEG q82: {frame_summary(jpeg)}")

        manager.post_json("/api/pause", {})
        wait_until(manager, lambda state: state.get("phase") == "paused", "pause", timeout)
        detail = manager.get_json("/api/frame?" + urlencode({"run": run_id}))
        worlds = detail.get("worlds")
        points = worlds[0].get("points") if isinstance(worlds, list) and worlds else None
        if not isinstance(points, list) or not points:
            raise IntegrationFailure(f"paused scientific frame has no pick target: {detail}")
        target = points[0]
        camera = [float(target["x"]), float(target["y"]), 20.0]
        paused_control = manager.post_json("/api/native/control", {"run": run_id, "camera": camera})
        wait_control(manager, run_id, paused_control["sequence"])
        pick_deadline = time.monotonic() + min(timeout, 12.0)
        after = jpeg_tag
        successful_pick = None
        paused_frame = None
        while time.monotonic() < pick_deadline:
            paused_frame, after = wait_native_frame(manager, run_id, viewer, after, timeout=min(2.0, pick_deadline - time.monotonic()))
            if paused_frame["format"] != 1:
                continue
            candidate = pick_once(manager, run_id, paused_frame, paused_frame["width"] // 2, paused_frame["height"] // 2,
                                  timeout=min(2.0, max(0.5, pick_deadline - time.monotonic())))
            if not candidate.get("error"):
                successful_pick = candidate
                break
            if candidate["error"] != "stale_frame":
                raise IntegrationFailure(
                    f"pick at known cell center failed: {candidate}; target={target}; "
                    f"frame={frame_summary(paused_frame)}"
                )
        if successful_pick is None or paused_frame is None:
            raise IntegrationFailure(f"timed out waiting for a pickable paused frame: target={target}; after={after}")
        if not all(isinstance(successful_pick.get(key), int) for key in ("slot", "born", "founder", "generation")):
            raise IntegrationFailure(f"native pick did not return stable identity fields: {successful_pick}")
        expected_identity = {key: target[key] for key in ("slot", "born", "founder", "generation")}
        picked_identity = {key: successful_pick[key] for key in expected_identity}
        if picked_identity != expected_identity:
            raise IntegrationFailure(f"picked identity {picked_identity} differs from paused sample {expected_identity}")

        manager.post_json("/api/resume", {})
        wait_until(manager, lambda state: state.get("phase") == "running", "resume", timeout)
        manager.post_json("/api/stop", {})
        stopped = wait_until(manager, lambda state: state.get("phase") == "stopped", "stop", timeout)
        result = {
            "run": run_id,
            "rgba": {key: value for key, value in rgba.items() if key != "payload"},
            "jpeg": {key: value for key, value in jpeg.items() if key != "payload"},
            "paused": {key: value for key, value in paused_frame.items() if key != "payload"},
            "pick": successful_pick,
            "final_phase": stopped.get("phase"),
        }
        return result
    finally:
        if run_id:
            try:
                keep_lease(manager, run_id, viewer, False)
            except Exception:
                pass
            try:
                manager.post_json("/api/stop", {})
            except Exception:
                pass
            try:
                wait_until(manager, lambda state: state.get("phase") == "stopped", "cleanup stop", min(timeout, 10.0))
            except Exception:
                pass
        manager.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="release flutter-wgpu executable")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-operation timeout in seconds")
    args = parser.parse_args()
    try:
        result = run(args.engine, max(5.0, args.timeout))
    except (IntegrationFailure, OSError, ValueError) as error:
        print(f"native integration FAILED: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    print("native integration OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
