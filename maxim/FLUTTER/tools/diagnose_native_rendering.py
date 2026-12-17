"""Launch FLUTTER and capture a repeatable native-rendering diagnostic bundle.

Uses only Python's standard library and the system default browser. Firefox is
controlled through WebDriver BiDi; Chromium browsers use DevTools Protocol.
The browser is launched in a temporary profile with loopback-only automation.
Captures are written below target/diagnostics/native-rendering/ (ignored).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
OUT_ROOT = ROOT / "target" / "diagnostics" / "native-rendering"
DEFAULT_SEED = 1364185042
DEFAULT_GRID = 128
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_FPS = 120
CHROME_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class DiagnosticError(RuntimeError):
    pass


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))]


def read_json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class ProcessLog:
    """Keep a child process's output on disk while allowing readiness polling."""

    def __init__(self, command: list[str], cwd: Path, log_path: Path, env: dict[str, str] | None = None):
        self.log_path = log_path
        self.log = log_path.open("w", encoding="utf-8", errors="replace")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
            start_new_session=os.name != "nt",
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._pump, name=f"log-{self.proc.pid}", daemon=True)
        self.reader.start()

    def _pump(self) -> None:
        assert self.proc.stdout
        for line in self.proc.stdout:
            value = line.rstrip("\r\n")
            self.log.write(value + "\n")
            self.log.flush()
            self.lines.put(value)
        self.lines.put(None)

    def wait_for(self, pattern: re.Pattern[str], timeout: float, description: str) -> re.Match[str]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                # GUI launchers can exit after spawning a browser child that
                # still owns the inherited output pipe and has not printed
                # its automation endpoint yet.
                if self.proc.poll() is not None and not self.reader.is_alive() and self.lines.empty():
                    break
                continue
            if line is None:
                break
            match = pattern.search(line)
            if match:
                return match
        tail = self.tail()
        raise DiagnosticError(f"Timed out waiting for {description}. Recent output: {tail}")

    def tail(self, count: int = 12) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])
        except OSError:
            return ""

    def close(self, graceful: bool = True) -> None:
        if self.proc.poll() is None:
            try:
                if graceful:
                    if os.name == "nt":
                        self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(self.proc.pid, signal.SIGINT)
                    self.proc.wait(timeout=8)
                else:
                    self.proc.terminate()
                    self.proc.wait(timeout=4)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=4)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        self.reader.join(timeout=4)
        self.log.flush()
        self.log.close()


def prepare_engine(output: Path) -> Path:
    """Run the maintained setup-only path, then resolve its release executable."""
    command = [sys.executable, str(TOOLS / "start.py"), "--no-provision", "--setup-only"]
    print("Checking prerequisites and building the release executable if needed...", flush=True)
    build = ProcessLog(command, ROOT, output / "build.log")
    try:
        build.proc.wait(timeout=1200)
    except subprocess.TimeoutExpired as error:
        build.close(graceful=False)
        raise DiagnosticError("Release build/setup exceeded 20 minutes; see build.log.") from error
    build.close(graceful=False)
    if build.proc.returncode:
        raise DiagnosticError(f"Release build/setup failed with exit code {build.proc.returncode}; see build.log.")
    sys.path.insert(0, str(TOOLS))
    try:
        from engine_runtime import cargo_paths
        cargo, rustc = shutil.which("cargo"), shutil.which("rustc")
        if not cargo or not rustc:
            raise DiagnosticError("Cargo or rustc is not on PATH after the setup-only build.")
        _, engine = cargo_paths(cargo, rustc)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise DiagnosticError(f"Could not resolve the release executable: {error}") from error
    if not engine.is_file():
        raise DiagnosticError(f"Release executable was not created: {engine}")
    return engine.resolve()


def diagnostic_environment() -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    # Keep this run independent of legacy, inherited presentation overrides.
    removed = [name for name in ("FLUTTER_GPU_NV12", "FLUTTER_GPU_COMPACT", "FLUTTER_VERBOSE") if name in env]
    for name in ("FLUTTER_GPU_NV12", "FLUTTER_GPU_COMPACT", "FLUTTER_VERBOSE"):
        env.pop(name, None)
    return env, removed


def http_json(base: str, path: str, body: dict | None = None, token: str | None = None, timeout: float = 8.0):
    parsed = urlsplit(base)
    if parsed.hostname != "127.0.0.1" or not parsed.port:
        raise DiagnosticError("Diagnostic manager must be bound to loopback.")
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)
    headers = {"Cache-Control": "no-store"}
    data = None
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
        if token:
            headers["X-Flutter-Token"] = token
    try:
        connection.request("POST" if body is not None else "GET", path, body=data, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        if response.status == 204:
            return None
        if response.status < 200 or response.status >= 300:
            raise DiagnosticError(f"Manager returned HTTP {response.status} for {path}: {payload[:300]!r}")
        if response.getheader("Content-Type", "").split(";", 1)[0] != "application/json":
            raise DiagnosticError(f"Manager returned a non-JSON response for {path}.")
        return json.loads(payload.decode("utf-8"))
    finally:
        connection.close()


def launch_manager(engine: Path, output: Path, args: argparse.Namespace, env: dict[str, str]) -> tuple[ProcessLog, str]:
    command = [
        sys.executable, str(TOOLS / "launch.py"), "--engine", str(engine),
        "--server", "python", "--port", "0", "--no-browser", "--native-observation",
        "--native-width", str(args.width), "--native-height", str(args.height),
        "--native-fps", str(args.fps), "--native-format", "jpeg",
    ]
    print("Starting the local simulation manager...", flush=True)
    process = ProcessLog(command, ROOT, output / "manager.log", env)
    try:
        match = process.wait_for(re.compile(r"FLUTTER manager:\s+(http://127\.0\.0\.1:\d+/?)"), 120, "the local manager")
    except Exception:
        process.close(graceful=False)
        raise
    return process, match.group(1).rstrip("/")


def diagnostic_run_configuration(base: str, args: argparse.Namespace) -> tuple[str, dict, str | None]:
    meta = http_json(base, "/api/meta")
    token = str(meta.get("token") or "")
    initial = meta.get("initial")
    if not token or not isinstance(initial, dict):
        raise DiagnosticError("Manager metadata did not include the local token and initial configuration.")
    config = dict(initial)
    config.update({
        "grid": args.grid,
        "seed": args.seed,
        "ticks": 0,
        "every": 100,
        "experiment_mode": 1,
        "perturb": "none",
        "intervention_tick": 0,
        "native_presentation": {
            **(config.get("native_presentation") or {}),
            "backend": "native",
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "format": "jpeg",
            "quality": 95,
        },
    })
    return token, config, meta.get("version")


def start_run(base: str, token: str, config: dict) -> str:
    started = http_json(base, "/api/start", config, token)
    run_id = str((started or {}).get("run") or "")
    if not run_id:
        raise DiagnosticError(f"Manager returned no run identifier: {started}")
    return run_id


def wait_run(base: str, run_id: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = http_json(base, "/api/status")
        if last.get("run") == run_id and last.get("phase") == "running":
            return last
        if last.get("phase") == "failed":
            raise DiagnosticError(f"Diagnostic simulation failed to start: {last.get('error_log', last)}")
        time.sleep(0.2)
    raise DiagnosticError(f"Timed out starting the diagnostic simulation: {last}")


def pause_run(base: str, token: str, run_id: str) -> dict:
    http_json(base, "/api/pause", {}, token)
    deadline = time.monotonic() + 20
    last = None
    while time.monotonic() < deadline:
        last = http_json(base, "/api/status")
        if last.get("run") != run_id:
            raise DiagnosticError("The diagnostic run changed before it could be paused.")
        if last.get("phase") == "paused":
            return last
        if last.get("phase") == "failed":
            raise DiagnosticError(f"The diagnostic run failed while pausing: {last.get('error_log', last)}")
        time.sleep(0.1)
    raise DiagnosticError(f"Timed out waiting for the fixed diagnostic snapshot: {last}")


def find_browser(explicit: str | None) -> Path:
    def family(path: Path) -> str:
        name = path.name.lower()
        if name in {"firefox.exe", "firefox"}:
            return "firefox"
        if name in {"msedge.exe", "chrome.exe", "chromium.exe", "brave.exe", "vivaldi.exe", "opera.exe"}:
            return "chromium"
        raise DiagnosticError(f"Unsupported browser executable for automated diagnostics: {path}")

    def windows_default_executable() -> Path | None:
        if os.name != "nt":
            return None
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice") as key:
                prog_id = winreg.QueryValueEx(key, "ProgId")[0]
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, prog_id + r"\shell\open\command") as key:
                command = winreg.QueryValueEx(key, None)[0]
        except (ImportError, OSError):
            return None
        match = re.match(r'\s*(?:"([^\"]+?\.exe)"|([^\s"]+?\.exe))', command, re.IGNORECASE)
        if not match:
            return None
        executable = Path(os.path.expandvars(match.group(1) or match.group(2))).expanduser()
        return executable.resolve() if executable.is_file() else None

    def candidates_for(alias: str) -> list[Path]:
        if alias == "firefox":
            roots = [
                Path(os.environ.get("PROGRAMFILES", "C:/Program Files")),
                Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")),
                Path(os.environ.get("LOCALAPPDATA", "")),
            ]
            return [root / "Mozilla Firefox/firefox.exe" for root in roots] + [roots[2] / "Programs/Mozilla Firefox/firefox.exe"]
        if os.name == "nt":
            roots = [
                Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")),
                Path(os.environ.get("PROGRAMFILES", "C:/Program Files")),
                Path(os.environ.get("LOCALAPPDATA", "")),
            ]
            names = ["Microsoft/Edge/Application/msedge.exe"] if alias == "edge" else ["Google/Chrome/Application/chrome.exe"]
            return [root / name for root in roots for name in names]
        names = {"edge": ("microsoft-edge",), "chrome": ("google-chrome", "chromium", "chromium-browser"), "default": ("firefox", "microsoft-edge", "google-chrome", "chromium", "chromium-browser")}[alias]
        return [Path(p) for name in names if (p := shutil.which(name))]

    choice = explicit.strip().lower() if explicit else "default"
    if choice in {"default", "auto", "system"}:
        path = windows_default_executable()
        if path:
            family(path)
            return path
        if os.name == "nt":
            raise DiagnosticError("Could not resolve the Windows default browser executable. Pass --browser firefox, --browser edge, --browser chrome, or an executable path.")
        aliases = ["default"]
    elif choice in {"firefox", "edge", "chrome"}:
        aliases = [choice]
    else:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise DiagnosticError(f"Browser executable does not exist: {path}")
        family(path)
        return path

    for alias in aliases:
        for path in candidates_for(alias):
            if path.is_file():
                family(path)
                return path.resolve()
    raise DiagnosticError(f"Could not find the requested browser ({choice}). Pass its executable path with --browser.")


def http_get_json(host: str, port: int, path: str, timeout: float = 4.0):
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        payload = response.read()
        if response.status != 200:
            raise DiagnosticError(f"Browser DevTools HTTP {response.status} for {path}.")
        return json.loads(payload.decode("utf-8"))
    finally:
        connection.close()


def recv_exact(sock: socket.socket, count: int) -> bytes:
    result = bytearray()
    while len(result) < count:
        chunk = sock.recv(count - len(result))
        if not chunk:
            raise DiagnosticError("Browser DevTools WebSocket closed.")
        result.extend(chunk)
    return bytes(result)


class DevTools:
    """Small local Chrome DevTools Protocol client; avoids a Python package install."""

    def __init__(self, websocket_url: str, origin: str | None = "http://127.0.0.1"):
        parsed = urlsplit(websocket_url)
        if parsed.hostname not in ("127.0.0.1", "localhost"):
            raise DiagnosticError("Refusing a non-loopback DevTools WebSocket.")
        self.sock = socket.create_connection((parsed.hostname, parsed.port or 80), timeout=10)
        self.sock.settimeout(1.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        origin_header = f"Origin: {origin}\r\n" if origin else ""
        request = (
            f"GET {target} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            f"{origin_header}\r\n"
        ).encode("ascii")
        self.sock.sendall(request)
        response = bytearray()
        while not response.endswith(b"\r\n\r\n"):
            response.extend(recv_exact(self.sock, 1))
            if len(response) > 8192:
                raise DiagnosticError("Invalid DevTools WebSocket handshake.")
        headers = response.decode("latin1").split("\r\n")
        if " 101 " not in headers[0]:
            raise DiagnosticError(f"DevTools WebSocket handshake failed: {headers[0]}")
        values = {}
        for line in headers[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                values[name.strip().lower()] = value.strip()
        expected = base64.b64encode(hashlib.sha1((key + CHROME_WS_GUID).encode("ascii")).digest()).decode("ascii")
        if values.get("sec-websocket-accept") != expected:
            raise DiagnosticError("DevTools WebSocket accept key did not match.")
        self.next_id = 0
        self.events: list[dict] = []
        self.fragments = bytearray()

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        first = bytes((0x80 | opcode,))
        mask = os.urandom(4)
        length = len(payload)
        if length < 126:
            header = first + bytes((0x80 | length,))
        elif length < 65536:
            header = first + bytes((0x80 | 126,)) + struct.pack("!H", length)
        else:
            header = first + bytes((0x80 | 127,)) + struct.pack("!Q", length)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def _read_message(self, deadline: float) -> dict | None:
        while time.monotonic() < deadline:
            try:
                first, second = recv_exact(self.sock, 2)
            except socket.timeout:
                continue
            opcode = first & 0x0F
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", recv_exact(self.sock, 2))[0]
            elif length == 127:
                length = struct.unpack("!Q", recv_exact(self.sock, 8))[0]
            mask = recv_exact(self.sock, 4) if second & 0x80 else None
            payload = recv_exact(self.sock, length)
            if mask:
                payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
            if opcode == 0x8:
                raise DiagnosticError("Browser DevTools WebSocket closed.")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x0:
                self.fragments.extend(payload)
                if first & 0x80:
                    try:
                        return json.loads(self.fragments.decode("utf-8"))
                    finally:
                        self.fragments.clear()
                continue
            if opcode == 0x1:
                self.fragments = bytearray(payload)
                if first & 0x80:
                    try:
                        return json.loads(self.fragments.decode("utf-8"))
                    finally:
                        self.fragments.clear()
        return None

    def call(self, method: str, params: dict | None = None, timeout: float = 15.0) -> dict:
        self.next_id += 1
        call_id = self.next_id
        request = json.dumps({"id": call_id, "method": method, "params": params or {}}, separators=(",", ":")).encode("utf-8")
        self._send_frame(0x1, request)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            message = self._read_message(deadline)
            if not message:
                continue
            if message.get("id") == call_id:
                if "error" in message:
                    raise DiagnosticError(f"DevTools {method} failed: {message['error']}")
                return message.get("result") or {}
            if "method" in message:
                self.events.append(message)
        raise DiagnosticError(f"Timed out waiting for DevTools response to {method}.")

    def evaluate(self, expression: str, await_promise: bool = False, timeout: float = 15.0):
        response = self.call("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": await_promise,
            "userGesture": True,
        }, timeout)
        if response.get("exceptionDetails"):
            detail = response["exceptionDetails"].get("text") or response["exceptionDetails"]
            raise DiagnosticError(f"Browser evaluation failed: {detail}")
        return (response.get("result") or {}).get("value")

    def evaluate_json(self, expression: str, await_promise: bool = False, timeout: float = 15.0):
        wrapped = f"(async()=>JSON.stringify(await ({expression})))()" if await_promise else "JSON.stringify(" + expression + ")"
        raw = self.evaluate(wrapped, await_promise, timeout)
        if not isinstance(raw, str):
            return raw
        return json.loads(raw)

    def screenshot(self, path: Path, clip: dict | None = None) -> None:
        params = {"format": "png", "captureBeyondViewport": False}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        result = self.call("Page.captureScreenshot", params, timeout=30)
        path.write_bytes(base64.b64decode(result["data"]))

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class FirefoxBiDi(DevTools):
    """Small WebDriver BiDi adapter for the Firefox operations used below."""

    def __init__(self, websocket_url: str, page_url: str):
        super().__init__(websocket_url, origin=None)
        session = super().call("session.new", {"capabilities": {}}, timeout=20)
        self.capabilities = session.get("capabilities") or {}
        self.context_id = None
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not self.context_id:
            tree = super().call("browsingContext.getTree", {}, timeout=5)
            contexts = tree.get("contexts") or []
            target = next((item for item in contexts if str(item.get("url", "")).startswith(page_url)), None)
            if not target and contexts:
                target = contexts[0]
            if target:
                self.context_id = target.get("context")
                if self.context_id and not str(target.get("url", "")).startswith(page_url):
                    super().call("browsingContext.navigate", {"context": self.context_id, "url": page_url, "wait": "complete"}, timeout=30)
            else:
                time.sleep(0.1)
        if not self.context_id:
            raise DiagnosticError("Firefox did not expose a browser tab over WebDriver BiDi.")
        self.logs_subscribed = False

    def call(self, method: str, params: dict | None = None, timeout: float = 15.0) -> dict:
        params = params or {}
        if method in ("Page.enable", "Runtime.enable"):
            return {}
        if method == "Log.enable":
            if not self.logs_subscribed:
                super().call("session.subscribe", {"events": ["log.entryAdded"], "contexts": [self.context_id]}, timeout)
                self.logs_subscribed = True
            return {}
        if method == "Page.bringToFront":
            return super().call("browsingContext.activate", {"context": self.context_id}, timeout)
        if method == "Emulation.setDeviceMetricsOverride":
            return super().call("browsingContext.setViewport", {
                "context": self.context_id,
                "viewport": {"width": params["width"], "height": params["height"]},
                "devicePixelRatio": params.get("deviceScaleFactor", 1),
            }, timeout)
        if method == "Page.navigate":
            return super().call("browsingContext.navigate", {
                "context": self.context_id, "url": params["url"], "wait": "complete",
            }, timeout)
        if method == "Input.dispatchMouseEvent":
            kind = params.get("type")
            actions = [{"type": "pointerMove", "x": params.get("x", 0), "y": params.get("y", 0), "duration": 0, "origin": "viewport"}]
            if kind == "mousePressed":
                actions.append({"type": "pointerDown", "button": 0})
            elif kind == "mouseReleased":
                actions.append({"type": "pointerUp", "button": 0})
            return super().call("input.performActions", {
                "context": self.context_id,
                "actions": [{"type": "pointer", "id": "flutter-diagnostic-pointer", "parameters": {"pointerType": "mouse"}, "actions": actions}],
            }, timeout)
        if method == "Page.captureScreenshot":
            request = {"context": self.context_id, "origin": "viewport", "format": {"type": "image/png"}}
            if params.get("clip"):
                clip = params["clip"]
                request["clip"] = {"type": "box", **{key: clip[key] for key in ("x", "y", "width", "height")}}
            return super().call("browsingContext.captureScreenshot", request, timeout)
        if method == "SystemInfo.getInfo":
            raise DiagnosticError("Firefox WebDriver BiDi does not expose Chromium SystemInfo.getInfo.")
        return super().call(method, params, timeout)

    def evaluate(self, expression: str, await_promise: bool = False, timeout: float = 15.0):
        response = super().call("script.evaluate", {
            "expression": expression,
            "target": {"context": self.context_id},
            "awaitPromise": await_promise,
            "resultOwnership": "none",
            "userActivation": True,
        }, timeout)
        value = response.get("result") or {}
        if value.get("type") == "exception":
            details = value.get("exceptionDetails") or {}
            raise DiagnosticError(f"Firefox script evaluation failed: {details.get('text', details)}")
        return value.get("value")


def open_browser(browser_path: Path, url: str, profile: Path, log_path: Path) -> tuple[ProcessLog, int, dict]:
    command = [
        str(browser_path),
        f"--user-data-dir={profile}",
        "--remote-debugging-port=0",
        "--remote-allow-origins=*",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        "--window-size=1600,1000",
        url,
    ]
    process = ProcessLog(command, ROOT, log_path)
    active = profile / "DevToolsActivePort"
    deadline = time.monotonic() + 20
    try:
        while time.monotonic() < deadline:
            if active.is_file():
                lines = active.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines and lines[0].isdigit():
                    port = int(lines[0])
                    try:
                        version = http_get_json("127.0.0.1", port, "/json/version")
                        return process, port, version
                    except (OSError, DiagnosticError):
                        pass
            if process.proc.poll() is not None:
                raise DiagnosticError(f"Browser exited during startup: {process.tail()}")
            time.sleep(0.1)
        raise DiagnosticError("Browser did not create its local DevTools endpoint.")
    except Exception:
        process.close(graceful=False)
        raise


def open_firefox(browser_path: Path, url: str, profile: Path, log_path: Path, width: int, height: int) -> tuple[ProcessLog, str]:
    command = [
        str(browser_path), "--no-remote", "--profile", str(profile),
        "--remote-debugging-port=0", "-wait-for-browser",
        "-width", str(width), "-height", str(height), url,
    ]
    process = ProcessLog(command, ROOT, log_path)
    try:
        match = process.wait_for(re.compile(r"WebDriver BiDi listening on ws://127\.0\.0\.1:(\d+)", re.IGNORECASE), 30, "Firefox WebDriver BiDi")
        return process, f"ws://127.0.0.1:{match.group(1)}/session"
    except Exception:
        process.close(graceful=False)
        raise


def page_target(port: int) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        for target in http_get_json("127.0.0.1", port, "/json/list"):
            if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                return target
        time.sleep(0.1)
    raise DiagnosticError("Browser did not expose a page target.")


def wait_page(devtools: DevTools, timeout: float = 45) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = devtools.evaluate_json(
                "({ready:document.readyState,native:!!window.FlutterNative,"
                "context:!!(window.flutterNativeContext&&window.flutterNativeContext()),"
                "phase:(window.flutterNativeContext&&window.flutterNativeContext())?.currentStatus?.phase,"
                "frame:!!window.FlutterNative?.frame(0)})"
            )
            if state and state.get("native") and state.get("frame"):
                return
        except (DiagnosticError, ValueError):
            pass
        time.sleep(0.2)
    raise DiagnosticError("The observatory did not produce a native frame in the browser.")


def wait_app_ready(devtools: DevTools, timeout: float = 45) -> None:
    """Wait until the page can poll run status and register its native viewer lease."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = devtools.evaluate_json(
                "(()=>{const ctx=window.flutterNativeContext?.();return {ready:document.readyState,"
                "native:!!window.FlutterNative,context:!!ctx,token:!!ctx?.meta?.token,"
                "status:ctx?.currentStatus?.phase??null}})()"
            )
            if (last and last.get("ready") == "complete" and last.get("native")
                    and last.get("context") and last.get("token") and last.get("status")):
                return
        except (DiagnosticError, ValueError):
            pass
        time.sleep(0.2)
    raise DiagnosticError(f"The observatory page did not become ready to register a native viewer: {last}")


def browser_capabilities(devtools: DevTools) -> dict:
    expression = """(async()=>{
      const out={userAgent:navigator.userAgent,platform:navigator.platform,hardwareConcurrency:navigator.hardwareConcurrency,
        devicePixelRatio,viewport:{width:innerWidth,height:innerHeight}};
      try{if(navigator.gpu){const a=await navigator.gpu.requestAdapter();out.webgpu=a?{info:a.info||null,features:[...a.features]}:null;}}
      catch(e){out.webgpuError=String(e);}
      const ctx=window.flutterNativeContext?.(),meta=ctx?.meta||{};
      out.nativeVideo=meta.native_video||{};
      out.videoEncoderChecks=meta.video_hardware?.checks||{};
      out.hardwareAccelerationRequested='prefer-hardware';
      out.actualDecoderDeviceExposed=false;
      if(window.VideoDecoder){out.decoderChecks={};for(const [name,encoder] of Object.entries(out.nativeVideo)){
        const codec=out.videoEncoderChecks[encoder]?.codec||({h264:'avc1.640033',av1:'av01.0.08M.08'})[name];
        try{out.decoderChecks[name]={codec,...await VideoDecoder.isConfigSupported({codec,hardwareAcceleration:'prefer-hardware',optimizeForLatency:true})};}
        catch(e){out.decoderChecks[name]={codec,error:String(e)};}
      }}
      return out;
    })()"""
    try:
        return devtools.evaluate_json(expression, await_promise=True, timeout=20) or {}
    except (DiagnosticError, ValueError) as error:
        return {"probeError": str(error)}


def browser_system_info(version: dict) -> dict:
    if isinstance(version, FirefoxBiDi):
        return {
            "probeError": "Firefox WebDriver BiDi has no Chromium SystemInfo.getInfo endpoint.",
            "webDriverBiDiCapabilities": version.capabilities,
        }
    websocket_url = version.get("webSocketDebuggerUrl")
    if not websocket_url:
        return {"probeError": "Browser DevTools did not expose its browser endpoint."}
    devtools = None
    try:
        devtools = DevTools(websocket_url)
        return devtools.call("SystemInfo.getInfo", timeout=20)
    except (DiagnosticError, OSError) as error:
        return {"probeError": str(error)}
    finally:
        if devtools:
            if isinstance(devtools, FirefoxBiDi):
                try:
                    devtools.call("browser.close", {}, timeout=5)
                except (DiagnosticError, OSError):
                    pass
            devtools.close()


def set_scenario_controls(devtools: DevTools, zoom: float, size: str = "1920x1080", fps: int = 60) -> dict:
    expression = f"""(()=>{{
      const ctx=window.flutterNativeContext?.();if(!ctx)return {{error:'native context unavailable'}};
      const pick=(id,value)=>{{const el=document.getElementById(id);if(!el)return false;
        if([...el.options].some(o=>o.value===String(value)))el.value=String(value);
        el.dispatchEvent(new Event('change',{{bubbles:true}}));return el.value===String(value)}};
      const sizeSet=pick('nativeSize','{size}'),fpsSet=pick('nativeFps','{fps}'),streamSet=pick('streamPreference','auto');
      ctx.view.x=.5;ctx.view.y=.5;ctx.view.z={zoom};
      window.FlutterNative?.sync();window.FlutterNative?.cameraFrame();
      return {{sizeSet,fpsSet,streamSet,view:{{...ctx.view}},run:ctx.run}};
    }})()"""
    return devtools.evaluate_json(expression) or {}


def wait_diagnostics(devtools: DevTools, timeout: float = 20, short_side: int | None = None, fps: int | None = None, mode: str | None = None, zoom: float | None = None) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = devtools.evaluate_json("window.FlutterNative?.diagnostics?.()")
        except (DiagnosticError, ValueError):
            last = None
        worlds = (last or {}).get("worlds") or []
        if worlds:
            world = worlds[0]
            size = world.get("size") or []
            size_ok = short_side is None or (len(size) == 2 and min(size) == short_side)
            fps_ok = fps is None or world.get("cap") == fps
            mode_ok = mode is None or world.get("mode") == mode
            zoom_ok = zoom is None or (isinstance(world.get("zoom"), (int, float)) and abs(world["zoom"] - zoom) < 0.02)
            if size_ok and fps_ok and mode_ok and zoom_ok:
                return last
        time.sleep(0.2)
    observed = [
        {key: world.get(key) for key in ("tick", "size", "zoom", "mode", "cap")}
        for world in ((last or {}).get("worlds") or [])
    ]
    expected = {"shortSide": short_side, "fps": fps, "mode": mode, "zoom": zoom}
    raise DiagnosticError(f"Timed out waiting for browser diagnostics; expected {expected}, last observed {observed or 'no world data'}.")


def begin_camera_sampling(devtools: DevTools) -> None:
    devtools.evaluate("""(()=>{
      const cap=2048;
      const state=window.__flutterRenderDiag={active:true,samples:[],inputs:[],transforms:[],controls:[],frames:[]};
      const push=(bucket,value)=>{const rows=state[bucket];if(rows.length>=cap)rows.shift();rows.push(value);};
      const cameraFor=(c,v)=>{const grid=c?.currentStatus?.config?.grid||c?.last?.grid;return v&&grid?[v.x*grid,v.y*grid,v.z]:null;};
      state.onPointerMove=e=>{
        if(!state.active||!e.target?.closest?.('#worlds article[data-world="0"] .canvas-stack'))return;
        const row={at:performance.now(),x:e.clientX,y:e.clientY,buttons:e.buttons};
        push('inputs',row);
        queueMicrotask(()=>{
          if(!state.active)return;
          const c=window.flutterNativeContext?.(),v=c?.view;
          row.handledAt=performance.now();
          row.view=v?[v.x,v.y,v.z]:null;
          row.targetCamera=cameraFor(c,v);
        });
      };
      document.addEventListener('pointermove',state.onPointerMove,true);
      const tick=t=>{
        if(!state.active)return;
        const c=window.flutterNativeContext?.(),v=c?.view,f=window.FlutterNative?.frame(0),canvas=c?.panels?.[0]?.nativeCanvas;
        if(v){
          const protocol=f?.protocol,grid=c?.currentStatus?.config?.grid||c?.last?.grid,target=cameraFor(c,v),source=protocol?.camera;
          let warp=null,uncoveredFraction=null;
          if(canvas&&source&&target&&grid){
            warp=window.NativeProtocol?.reproject(source,target,grid,Math.min(canvas.offsetWidth,canvas.offsetHeight))||null;
            const stack=canvas.parentElement,box=stack?.getBoundingClientRect(),width=canvas.offsetWidth||(box?.width||0),height=canvas.offsetHeight||(box?.height||0),rect=canvas.getBoundingClientRect();
            if(box&&width>0&&height>0){
              const left=box.left+(box.width-width)/2,top=box.top+(box.height-height)/2;
              const overlapW=Math.max(0,Math.min(rect.right,left+width)-Math.max(rect.left,left));
              const overlapH=Math.max(0,Math.min(rect.bottom,top+height)-Math.max(rect.top,top));
              uncoveredFraction=Math.max(0,Math.min(1,1-overlapW*overlapH/(width*height)));
            }
          }
          push('samples',{at:t,view:[v.x,v.y,v.z],targetCamera:target,frameSeq:protocol?.seq??null,frameTick:protocol?.tick??null,
            sourceCamera:Array.isArray(source)?[...source]:null,frameAgeMs:Number.isFinite(f?.receivedAt)?Math.max(0,t-f.receivedAt):null,
            transform:canvas?.style?.transform||'',sourceOffsetPx:warp?Math.hypot(warp.x,warp.y):null,warpScale:warp?.scale??null,uncoveredFraction});
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);return true;
    })()""")


def end_camera_sampling(devtools: DevTools) -> dict:
    result = devtools.evaluate_json("""(()=>{
      const s=window.__flutterRenderDiag;if(!s)return {};
      s.active=false;s.stoppedAt=performance.now();
      document.removeEventListener('pointermove',s.onPointerMove,true);
      return {startedAt:s.samples[0]?.at??null,stoppedAt:s.stoppedAt,samples:s.samples,inputs:s.inputs,
        transforms:s.transforms,controls:s.controls,frames:s.frames};
    })()""")
    return result if isinstance(result, dict) else {}


def summarize_camera_samples(trace: dict, mouse_dispatches: list[dict] | None = None, frame_period_ms: float = 1000 / 60) -> dict:
    trace = trace if isinstance(trace, dict) else {}
    valid = [row for row in trace.get("samples", []) if isinstance(row, dict) and isinstance(row.get("at"), (int, float))]
    times = [float(row["at"]) for row in valid]
    intervals = [times[i] - times[i - 1] for i in range(1, len(times))]
    cameras = [tuple(round(float(v), 6) for v in row["view"]) if isinstance(row.get("view"), list) else None for row in valid]
    camera_times = [times[i] for i in range(1, len(valid)) if cameras[i] is not None and cameras[i] != cameras[i - 1]]
    camera_intervals = [camera_times[i] - camera_times[i - 1] for i in range(1, len(camera_times))]
    transforms = [row.get("transform") for row in valid]
    sequences = [row.get("frameSeq") for row in valid if row.get("frameSeq") is not None]
    transform_events = [row for row in trace.get("transforms", []) if isinstance(row, dict)]
    controls = [row for row in trace.get("controls", []) if isinstance(row, dict)]
    frames = [row for row in trace.get("frames", []) if isinstance(row, dict)]
    inputs = [row for row in trace.get("inputs", []) if isinstance(row, dict)]
    numeric = lambda rows, key: [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]

    def distribution(values: list[float], compare_to_frame_period: bool = False) -> dict:
        result = {"count": len(values), "p50": percentile(values, .50), "p95": percentile(values, .95), "max": max(values) if values else None}
        if compare_to_frame_period:
            result["referenceFramePeriodMs"] = round(frame_period_ms, 2)
            result["overOneFramePeriodCount"] = sum(value > frame_period_ms for value in values)
            result["overTwoFramePeriodsCount"] = sum(value > 2 * frame_period_ms for value in values)
        return result

    def event_intervals(rows: list[dict], phase: str) -> list[float]:
        phase_times = [float(row["at"]) for row in rows if row.get("phase") == phase and isinstance(row.get("at"), (int, float))]
        return [phase_times[i] - phase_times[i - 1] for i in range(1, len(phase_times))]

    def next_event_delays(source_rows: list[dict], source_key: str, target_rows: list[dict], phases: set[str] | None = None) -> list[float]:
        targets = [float(row["at"]) for row in target_rows
                   if isinstance(row.get("at"), (int, float)) and (phases is None or row.get("phase") in phases)]
        targets.sort()
        delays = []
        for row in source_rows:
            start = row.get(source_key)
            if not isinstance(start, (int, float)):
                continue
            following = next((at for at in targets if at >= float(start)), None)
            if following is not None:
                delays.append(following - float(start))
        return delays

    def camera_matches(a: object, b: object) -> bool:
        return (isinstance(a, list) and isinstance(b, list) and len(a) == 3 and len(b) == 3
                and all(isinstance(x, (int, float)) and isinstance(y, (int, float)) for x, y in zip(a, b))
                and abs(float(a[0]) - float(b[0])) <= .05
                and abs(float(a[1]) - float(b[1])) <= .05
                and abs(float(a[2]) - float(b[2])) <= .002)

    frame_changes = []
    last_seq = object()
    for row in valid:
        seq = row.get("frameSeq")
        if seq is not None and seq != last_seq:
            frame_changes.append(float(row["at"]))
            last_seq = seq
    frame_change_intervals = [frame_changes[i] - frame_changes[i - 1] for i in range(1, len(frame_changes))]
    presented = [row for row in frames if row.get("phase") == "presented"]
    ready_queue = [row.get("queueDepth", 0) for row in frames if row.get("phase") in {"ready-enqueue", "ready-dequeue"}]
    dropped_ready = [row for row in frames if row.get("phase") == "ready-enqueue" and row.get("dropped")]
    accepted = [row for row in controls if row.get("phase") == "manager-accepted"]
    acknowledged = [row for row in controls if row.get("phase") == "engine-ack-observed"]
    handled_inputs = sorted((row for row in inputs if isinstance(row.get("handledAt"), (int, float))), key=lambda row: row["handledAt"])
    input_times = [float(row["handledAt"]) for row in handled_inputs]
    input_intervals = [input_times[i] - input_times[i - 1] for i in range(1, len(input_times))]
    for collection in (valid, presented):
        prior = 0
        for row in sorted(collection, key=lambda item: item["at"]):
            while prior + 1 < len(handled_inputs) and handled_inputs[prior + 1]["handledAt"] <= row["at"]:
                prior += 1
            if handled_inputs and handled_inputs[prior]["handledAt"] <= row["at"]:
                row["ageSinceViewChangeMs"] = max(0, float(row["at"]) - float(handled_inputs[prior]["handledAt"]))
            else:
                row["ageSinceViewChangeMs"] = None
    control_frame_delays = []
    send_to_frame_delays = []
    next_present_delays = []
    late_camera_recurrences = 0
    match_window_ms = 100.0
    for control in accepted:
        at, camera = control.get("at"), control.get("sentCamera")
        if not isinstance(at, (int, float)) or not isinstance(camera, list):
            continue
        ordered_presented = sorted(presented, key=lambda row: row.get("at", 0))
        next_present = next((frame for frame in ordered_presented
                             if isinstance(frame.get("at"), (int, float)) and frame["at"] >= at), None)
        if next_present:
            next_present_delays.append(float(next_present["at"]) - float(at))
        match = next((frame for frame in ordered_presented
                      if isinstance(frame.get("at"), (int, float)) and at <= frame["at"] <= at + match_window_ms
                      and camera_matches(frame.get("sourceCamera"), camera)), None)
        if not match:
            if any(isinstance(frame.get("at"), (int, float)) and frame["at"] > at + match_window_ms
                   and camera_matches(frame.get("sourceCamera"), camera) for frame in ordered_presented):
                late_camera_recurrences += 1
            continue
        control_frame_delays.append(float(match["at"]) - float(at))
        send = next((row for row in reversed(controls) if row.get("phase") == "send"
                     and isinstance(row.get("at"), (int, float)) and row["at"] <= at
                     and camera_matches(row.get("sentCamera"), camera)), None)
        if send:
            send_to_frame_delays.append(float(match["at"]) - float(send["at"]))
    source_offset_coverage_settle = None
    source_scale_settle = None
    exact_source_settle = None
    if handled_inputs:
        stopped_input_at = float(handled_inputs[-1]["handledAt"])
        for sample in sorted(valid, key=lambda row: row["at"]):
            scale = sample.get("warpScale")
            offset = sample.get("sourceOffsetPx")
            uncovered = sample.get("uncoveredFraction")
            after_stop = sample["at"] >= stopped_input_at
            if after_stop and source_offset_coverage_settle is None and isinstance(offset, (int, float)) and offset <= 1 \
                    and isinstance(uncovered, (int, float)) and uncovered <= .01:
                source_offset_coverage_settle = float(sample["at"]) - stopped_input_at
            if after_stop and source_scale_settle is None and isinstance(scale, (int, float)) and abs(scale - 1) <= .02:
                source_scale_settle = float(sample["at"]) - stopped_input_at
            if (after_stop and isinstance(scale, (int, float)) and abs(scale - 1) <= .02
                    and isinstance(offset, (int, float)) and offset <= 1
                    and isinstance(uncovered, (int, float)) and uncovered <= .01):
                exact_source_settle = float(sample["at"]) - stopped_input_at
                break
    stage_p95 = trace.get("frameStageAfter") or {}
    matched_control_count = len(control_frame_delays)
    eligible_control_count = sum(isinstance(row.get("sentCamera"), list) for row in accepted)
    return {
        "samples": len(valid),
        "traceWindowMs": (float(trace["stoppedAt"]) - float(trace["startedAt"])) if isinstance(trace.get("stoppedAt"), (int, float)) and isinstance(trace.get("startedAt"), (int, float)) else None,
        "rafIntervalMs": distribution(intervals),
        "cameraChanges": len(camera_times),
        "cameraUpdateIntervalMs": distribution(camera_intervals, True),
        "cssTransformChanges": sum(transforms[i] != transforms[i - 1] for i in range(1, len(transforms))),
        "distinctPresentedFrames": len(set(sequences)),
        "firstPresentedSequence": sequences[0] if sequences else None,
        "lastPresentedSequence": sequences[-1] if sequences else None,
        "pointerMoves": len(inputs),
        "browserInputIntervalMs": distribution(input_intervals),
        "mouseDispatchMs": distribution(numeric(mouse_dispatches or trace.get("mouseDispatches", []), "dispatchMs")),
        "inputHandlerDelayMs": distribution([
            float(row["handledAt"]) - float(row["at"]) for row in inputs
            if isinstance(row.get("at"), (int, float)) and isinstance(row.get("handledAt"), (int, float))
        ]),
        "inputToCssTransformMs": distribution(next_event_delays(inputs, "handledAt", transform_events, {"css-transform-set"})),
        "inputToControlQueueMs": distribution(next_event_delays(inputs, "handledAt", controls, {"queued"})),
        "controlEvents": {phase: sum(row.get("phase") == phase for row in controls)
                          for phase in ("queued", "send", "manager-accepted", "engine-ack-observed")},
        "managerAcceptLatencyMs": distribution(numeric(accepted, "managerLatencyMs")),
        "engineAckObservedLatencyMs": distribution(numeric(acknowledged, "ackObservedMs")),
        "engineAckPollResolutionMs": max(numeric(acknowledged, "ackPollResolutionMs"), default=None),
        "controlToMatchingFrameMs": distribution(control_frame_delays, True),
        "controlSendToMatchingFrameMs": distribution(send_to_frame_delays, True),
        "controlToNextPresentedFrameMs": distribution(next_present_delays, True),
        "matchingControlSnapshots": matched_control_count,
        "eligibleControlSnapshots": eligible_control_count,
        "controlSnapshotMatchRate": matched_control_count / eligible_control_count if eligible_control_count else None,
        "lateCameraRecurrencesOutsideMatchWindow": late_camera_recurrences,
        "presentedFrameIntervalMs": distribution(event_intervals(presented, "presented"), True),
        "visibleFrameChangeIntervalMs": distribution(frame_change_intervals, True),
        "displayedFrameAgeMs": distribution(numeric(valid, "frameAgeMs")),
        "ageSinceLatestViewChangeMs": distribution(numeric(valid, "ageSinceViewChangeMs")),
        "presentedImageAgeSinceLatestViewChangeMs": distribution(numeric(presented, "ageSinceViewChangeMs")),
        "sourceOffsetPx": distribution(numeric(valid, "sourceOffsetPx")),
        "uncoveredViewportFraction": distribution(numeric(valid, "uncoveredFraction")),
        "sourceOffsetCoverageSettleAfterLastInputMs": source_offset_coverage_settle,
        "sourceScaleSettleAfterLastInputMs": source_scale_settle,
        "exactSourceSettleAfterLastInputMs": exact_source_settle,
        "frameStageP95Ms": stage_p95,
        "readyQueueDepthMax": max(ready_queue, default=0),
        "readyQueueDropEvents": len(dropped_ready),
        "eventCounts": {"inputs": len(inputs), "transforms": len(transform_events), "controls": len(controls), "frames": len(frames)},
    }


def canvas_rect(devtools: DevTools) -> dict:
    result = devtools.evaluate_json("""(()=>{
      const c=document.querySelector('#worlds article[data-world="0"] .canvas-stack');
      if(!c)return null;const r=c.getBoundingClientRect();
      return {x:r.x,y:r.y,width:r.width,height:r.height,centerX:r.x+r.width/2,centerY:r.y+r.height/2};
    })()""")
    if not result or result.get("width", 0) < 100 or result.get("height", 0) < 100:
        raise DiagnosticError(f"Could not find the visible native canvas: {result}")
    return result


def read_ui_diagnostics(devtools: DevTools) -> dict:
    return devtools.evaluate_json("""(()=>{
      const rows={},dl=document.getElementById('renderRows');
      if(dl)for(let i=0;i+1<dl.children.length;i+=2){
        const key=dl.children[i].textContent.trim(),value=dl.children[i+1];
        rows[key]={value:value.textContent.trim(),detail:value.title||dl.children[i].title||''};
      }
      const text=id=>document.getElementById(id)?.textContent?.trim()||null;
      return {renderRows:rows,nativeStatus:text('nativeStats'),viewInfo:text('viewInfo'),
        stream:{gpu:text('streamGPU'),format:text('streamFormat'),encoder:text('streamEncoder'),decoder:text('streamDecoder'),
          presenter:text('streamPresenter'),server:text('streamServer'),transport:text('streamTransport'),
          gpuDraw:text('streamDraw'),encoderInput:text('streamInput'),colorSampling:text('streamChroma'),
          rateControl:text('streamRate'),reason:text('streamReason')}};
    })()""") or {}


def dispatch_mouse(devtools: DevTools, kind: str, x: float, y: float, buttons: int = 0, records: list[dict] | None = None, host_origin: float | None = None) -> None:
    started = time.perf_counter()
    try:
        devtools.call("Input.dispatchMouseEvent", {
            "type": kind,
            "x": x,
            "y": y,
            "button": "left" if buttons else "none",
            "buttons": buttons,
            "clickCount": 1 if kind == "mousePressed" else 0,
            "pointerType": "mouse",
        }, timeout=5)
    finally:
        if records is not None:
            records.append({"kind": kind, "x": x, "y": y, "buttons": buttons,
                            "hostStartOffsetMs": (started - host_origin) * 1000 if host_origin is not None else None,
                            "hostEndOffsetMs": (time.perf_counter() - host_origin) * 1000 if host_origin is not None else None,
                            "dispatchMs": (time.perf_counter() - started) * 1000})


def run_pan(devtools: DevTools, seconds: float) -> tuple[dict, dict, dict]:
    rect = canvas_rect(devtools)
    x0, y0 = rect["centerX"], rect["centerY"]
    dx = min(rect["width"] * 0.18, 220)
    requested_input_hz = 100
    samples_per_cycle = max(1, round(seconds * requested_input_hz))
    interval = seconds / samples_per_cycle
    cycles = max(1, round(seconds))
    mouse_dispatches: list[dict] = []
    host_origin = time.perf_counter()
    dispatch_mouse(devtools, "mouseMoved", x0, y0, records=mouse_dispatches, host_origin=host_origin)
    dispatch_mouse(devtools, "mousePressed", x0, y0, buttons=1, records=mouse_dispatches, host_origin=host_origin)
    begin_camera_sampling(devtools)
    before = devtools.evaluate_json("window.FlutterNative?.diagnostics?.()") or {}
    last_x, last_y = x0, y0
    next_sample = time.perf_counter()
    try:
        for i in range(1, samples_per_cycle + 1):
            progress = (i - 1) / max(1, samples_per_cycle - 1)
            phase = (progress * cycles) % 1.0
            sweep = phase * 2 if phase <= .5 else (1 - phase) * 2
            x = x0 + dx * sweep
            y = y0
            last_x, last_y = x, y
            dispatch_mouse(devtools, "mouseMoved", x, y, buttons=1, records=mouse_dispatches, host_origin=host_origin)
            next_sample += interval
            remaining = next_sample - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    finally:
        dispatch_mouse(devtools, "mouseReleased", last_x, last_y, records=mouse_dispatches, host_origin=host_origin)
    time.sleep(0.15)
    after = devtools.evaluate_json("window.FlutterNative?.diagnostics?.()") or {}
    trace = end_camera_sampling(devtools)
    trace["mouseDispatches"] = mouse_dispatches
    world = ((after.get("worlds") or [{}])[0])
    stage = world.get("ms") or {}
    trace["frameStageAfter"] = {name: (stage.get(name) or {}).get("p95") for name in
                                 ("wait", "wire", "age", "readback", "encode", "decode", "handoff", "ready", "canvas")}
    trace["stimulus"] = {"pattern": "alternating horizontal drag sweeps", "cycles": cycles,
                         "sweepDistancePx": round(dx, 1), "approxSpeedPxPerSecond": round(2 * dx * cycles / seconds, 1),
                         "durationSeconds": seconds, "requestedInputUpdatesPerSecond": round(samples_per_cycle / seconds, 1),
                         "mouseDispatchClock": "Python monotonic offsets; do not compare directly with browser timestamps"}
    return before, after, trace


def page_errors(devtools: DevTools) -> list[str]:
    result = []
    for event in devtools.events:
        method = event.get("method")
        params = event.get("params") or {}
        if method == "Runtime.exceptionThrown":
            detail = params.get("exceptionDetails") or {}
            result.append(str(detail.get("text") or detail.get("exception", {}).get("description") or detail))
        elif method == "Log.entryAdded":
            entry = params.get("entry") or params
            if entry.get("level") == "error":
                result.append(str(entry.get("text", "browser console error")))
    return result[-40:]


def capture_scenario(devtools: DevTools, base: str, scenario: dict, output: Path, pan_seconds: float) -> dict:
    url = base + "/" + scenario["query"]
    devtools.events.clear()
    devtools.call("Page.navigate", {"url": url})
    print(f"Capturing {scenario['name']}...", flush=True)
    wait_page(devtools)
    setting = set_scenario_controls(devtools, scenario["zoom"], scenario.get("size", "1920x1080"), scenario.get("fps", 60))
    target_fps = int(scenario.get("fps", 60))
    target_short_side = min(int(value) for value in scenario.get("size", "1920x1080").split("x"))
    before = wait_diagnostics(
        devtools, short_side=target_short_side, fps=target_fps,
        mode=scenario.get("expectedMode"), zoom=scenario["zoom"],
    )
    time.sleep(1.5)
    captures = output / "captures"
    captures.mkdir(parents=True, exist_ok=True)
    label = scenario["name"]
    stationary_ui = read_ui_diagnostics(devtools)
    devtools.screenshot(captures / f"{label}-stationary.png")
    pan_before, pan_after, trace = run_pan(devtools, pan_seconds)
    pan_ui = read_ui_diagnostics(devtools)
    devtools.screenshot(captures / f"{label}-after-pan.png")
    trace_path = captures / f"{label}-camera-trace.json"
    trace_path.write_text(json.dumps(trace, separators=(",", ":")), encoding="utf-8")
    return {
        "name": label,
        "urlQuery": scenario["query"],
        "zoom": scenario["zoom"],
        "requestedSize": scenario.get("size", "1920x1080"),
        "requestedFps": target_fps,
        "controls": setting,
        "stationary": before,
        "stationaryUi": stationary_ui,
        "panStart": pan_before,
        "panEnd": pan_after,
        "panUi": pan_ui,
        "panStimulus": trace.get("stimulus"),
        "cameraTraceSummary": summarize_camera_samples(trace, frame_period_ms=1000 / max(1, target_fps)),
        "cameraTrace": str(trace_path.relative_to(output)),
        "browserErrors": page_errors(devtools),
    }


def capture_matched_visual(devtools: DevTools, base: str, scenario: dict, output: Path) -> dict:
    devtools.events.clear()
    devtools.call("Page.navigate", {"url": base + "/" + scenario["query"]})
    wait_page(devtools)
    controls = set_scenario_controls(devtools, 1.0, "1920x1080", 15)
    diagnostics = wait_diagnostics(devtools, short_side=1080, fps=15, mode=scenario["expectedMode"], zoom=1.0)
    time.sleep(0.25)
    world = ((diagnostics.get("worlds") or [{}])[0])
    rect = canvas_rect(devtools)
    screenshot = output / "captures" / scenario["screenshot"]
    screenshot.parent.mkdir(parents=True, exist_ok=True)
    devtools.screenshot(screenshot, {key: rect[key] for key in ("x", "y", "width", "height")})
    return {
        "name": scenario["name"],
        "mode": world.get("mode"),
        "tick": world.get("tick"),
        "size": world.get("size"),
        "zoom": world.get("zoom"),
        "controls": controls,
        "diagnostics": diagnostics,
        "ui": read_ui_diagnostics(devtools),
        "canvasScreenshot": str(screenshot.relative_to(output)),
        "browserErrors": page_errors(devtools),
    }


def diagnosis(report: dict) -> dict:
    rows = []
    for scenario in report.get("scenarios", []):
        after = scenario.get("panEnd") or {}
        world = ((after.get("worlds") or [{}])[0])
        rings = world.get("ms") or {}
        cap = world.get("cap") or 60
        render_p95 = (rings.get("render") or {}).get("p95")
        decode_p95 = (rings.get("decode") or {}).get("p95")
        ready_p95 = (rings.get("ready") or {}).get("p95")
        receive = world.get("receiveFPS")
        present = world.get("presentFPS")
        frame_gap = (scenario.get("panUi", {}).get("renderRows") or {}).get("Frame gap p95", {}).get("value")
        pan = scenario.get("cameraTraceSummary", {})
        stages = pan.get("frameStageP95Ms") or {}
        presented_intervals = pan.get("presentedFrameIntervalMs") or {}
        rows.append({
            "scenario": scenario.get("name"),
            "mode": world.get("mode"),
            "decoder": world.get("decoder"),
            "presenter": world.get("presenter"),
            "receiveFPS": receive,
            "presentFPS": present,
            "recentSkips": world.get("skips2s"),
            "readyDropCount": (world.get("browserSkips") or {}).get("ready"),
            "frameBudgetMs": round(1000 / cap, 2),
            "decodeP95Ms": decode_p95,
            "readyP95Ms": ready_p95,
            "renderP95Ms": render_p95,
            "frameGapP95Ui": frame_gap,
            "panStimulus": scenario.get("panStimulus"),
            "cameraUpdateP95Ms": (pan.get("cameraUpdateIntervalMs") or {}).get("p95"),
            "mouseDispatchP95Ms": (pan.get("mouseDispatchMs") or {}).get("p95"),
            "browserInputIntervalP95Ms": (pan.get("browserInputIntervalMs") or {}).get("p95"),
            "inputHandlerP95Ms": (pan.get("inputHandlerDelayMs") or {}).get("p95"),
            "inputToTransformP95Ms": (pan.get("inputToCssTransformMs") or {}).get("p95"),
            "inputToControlP95Ms": (pan.get("inputToControlQueueMs") or {}).get("p95"),
            "managerAcceptP95Ms": (pan.get("managerAcceptLatencyMs") or {}).get("p95"),
            "ackObservedP95Ms": (pan.get("engineAckObservedLatencyMs") or {}).get("p95"),
            "controlToMatchingFrameP95Ms": (pan.get("controlToMatchingFrameMs") or {}).get("p95"),
            "controlToNextPresentedFrameP95Ms": (pan.get("controlToNextPresentedFrameMs") or {}).get("p95"),
            "controlSnapshotMatchRate": pan.get("controlSnapshotMatchRate"),
            "lateCameraRecurrences": pan.get("lateCameraRecurrencesOutsideMatchWindow"),
            "framePresentP95Ms": presented_intervals.get("p95"),
            "framePresentMaxMs": presented_intervals.get("max"),
            "frameGapsOverOnePeriod": presented_intervals.get("overOneFramePeriodCount"),
            "frameGapsOverTwoPeriods": presented_intervals.get("overTwoFramePeriodsCount"),
            "displayedFrameAgeP95Ms": (pan.get("displayedFrameAgeMs") or {}).get("p95"),
            "viewChangeAgeP95Ms": (pan.get("presentedImageAgeSinceLatestViewChangeMs") or {}).get("p95"),
            "sourceOffsetP95Px": (pan.get("sourceOffsetPx") or {}).get("p95"),
            "uncoveredViewportP95": (pan.get("uncoveredViewportFraction") or {}).get("p95"),
            "offsetCoverageSettleMs": pan.get("sourceOffsetCoverageSettleAfterLastInputMs"),
            "sourceScaleSettleMs": pan.get("sourceScaleSettleAfterLastInputMs"),
            "exactSourceSettleMs": pan.get("exactSourceSettleAfterLastInputMs"),
            "frameWaitP95Ms": stages.get("wait"),
            "wireP95Ms": stages.get("wire"),
            "readyWaitP95Ms": stages.get("ready"),
            "readyQueueDepthMax": pan.get("readyQueueDepthMax"),
            "readyQueueDropEvents": pan.get("readyQueueDropEvents"),
        })
    return {
        "stageInterpretation": (
            "Pan traces correlate browser pointer handling, CSS reprojection, control queue/send/accept/acknowledgement, "
            "and frame presentation. High pointer-handler or RAF gaps point to browser scheduling; high input-to-transform "
            "latency points to local camera presentation; low transform latency with growing displayed-frame age, source "
            "offset, uncovered viewport, or control/ack delay points to upstream freshness. The browser counts a ready-stage "
            "skip when the two-frame decoded queue is full; it drops the oldest queued frame to keep the newest image and "
            "cap presentation delay. Frame-wait timing includes waiting for the next frame and receiving it, not just network "
            "latency. Exact control-camera matches are accepted only within 100 ms after acceptance so a later repeated pan "
            "position cannot masquerade as the first matching frame. Python input-dispatch times and browser timestamps are "
            "separate clocks and are not subtracted. "
            "The 100 ms acknowledgement polling interval limits ack timing precision. "
            "WebCodecs reports support and a hardware preference, not which physical decoder actually handled frames."
        ),
        "scenarios": rows,
    }


def write_bundle(report: dict, output: Path) -> Path:
    report["interpretation"] = diagnosis(report)
    archive = output / "native-render-diagnostic.zip"
    included = sorted(
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file() and path != archive
    )
    report["files"] = sorted(set(included + ["report.json", "summary.txt"]))
    report["archive"] = archive.name
    summary = [
        "FLUTTER native-rendering diagnostic",
        f"Created: {report.get('createdAt')}",
        f"Run: {report.get('runId')}",
        f"App version: {report.get('applicationVersion')}",
        f"Browser: {report.get('browser', {}).get('product') or report.get('browser', {}).get('Browser') or 'Unknown'}",
        f"Output: {output}",
        "",
        "Pan comparison (rolling UI metrics):",
    ]
    for row in report["interpretation"]["scenarios"]:
        stimulus = row.get("panStimulus") or {}
        summary.append(
            f"- {row['scenario']}: {row['mode']} / {row['decoder']} / {row['presenter']}; "
            f"receive={row['receiveFPS']} FPS, present={row['presentFPS']} FPS, "
            f"recent skips={row['recentSkips']}, decode p95={row['decodeP95Ms']} ms, "
            f"ready p95={row['readyP95Ms']} ms, render p95={row['renderP95Ms']} ms, "
            f"UI frame gap={row['frameGapP95Ui']}"
        )
        summary.append(
            f"  pan stimulus: {stimulus.get('cycles')} alternating sweeps, {stimulus.get('sweepDistancePx')} px each, "
            f"about {stimulus.get('approxSpeedPxPerSecond')} px/s at {stimulus.get('requestedInputUpdatesPerSecond')} input Hz; "
            f"dispatch p95={row['mouseDispatchP95Ms']} ms, browser input interval p95={row['browserInputIntervalP95Ms']} ms, "
            f"input→transform p95={row['inputToTransformP95Ms']} ms, input→control p95={row['inputToControlP95Ms']} ms, "
            f"control accept p95={row['managerAcceptP95Ms']} ms, control→next image p95={row['controlToNextPresentedFrameP95Ms']} ms, "
            f"control→matching image p95={row['controlToMatchingFrameP95Ms']} ms "
            f"({row['controlSnapshotMatchRate']} matched within 100 ms; {row['lateCameraRecurrences']} later repeats excluded)"
        )
        summary.append(
            f"  frame interval p95/max={row['framePresentP95Ms']}/{row['framePresentMaxMs']} ms "
            f"(over 1/2 periods={row['frameGapsOverOnePeriod']}/{row['frameGapsOverTwoPeriods']}), "
            f"frame-wait p95={row['frameWaitP95Ms']} ms, wire p95={row['wireP95Ms']} ms, ready-wait p95={row['readyWaitP95Ms']} ms, "
            f"view-change age p95={row['viewChangeAgeP95Ms']} ms"
        )
        summary.append(
            f"  source offset p95={row['sourceOffsetP95Px']} px, uncovered p95={row['uncoveredViewportP95']}, "
            f"offset/coverage settle={row['offsetCoverageSettleMs']} ms, source-scale settle={row['sourceScaleSettleMs']} ms, "
            f"fully settled={row['exactSourceSettleMs']} ms, ready queue max/drops={row['readyQueueDepthMax']}/{row['readyQueueDropEvents']}"
        )
    for failure in report.get("scenarioFailures", []):
        summary.append(f"- {failure['name']}: FAILED · {failure['error']}")
    if report.get("matchedVisuals"):
        state = report.get("matchedVisualState", {})
        summary += [
            "",
            f"Paused same-state visual pair: same simulation tick = {state.get('sameSimulationTick')}; ticks = {state.get('ticks')}.",
        ]
        for visual in report["matchedVisuals"]:
            summary.append(f"- {visual['name']}: tick={visual['tick']}, {visual['size']}, {visual['canvasScreenshot']}")
    if report.get("matchedVisualFailure"):
        summary.append(f"Matched visual capture: FAILED · {report['matchedVisualFailure']}")
    summary += [
        "",
        report["interpretation"]["stageInterpretation"],
        "",
        "Upload native-render-diagnostic.zip. It contains report.json, browser screenshots, camera traces and startup logs.",
    ]
    (output / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in output.rglob("*"):
            if path.is_file() and path != archive:
                bundle.write(path, path.relative_to(output))
    return archive


def run(args: argparse.Namespace, output: Path) -> dict:
    report = {
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "applicationVersion": None,
        "output": str(output),
        "host": {"platform": sys.platform, "python": sys.version, "cwd": str(ROOT)},
        "startup": {"seed": args.seed, "grid": args.grid, "width": args.width, "height": args.height, "fps": args.fps},
        "scenarios": [],
        "scenarioFailures": [],
        "files": [],
    }
    manager = None
    browser = None
    devtools = None
    run_id = None
    token = None
    base = None
    profile_context = tempfile.TemporaryDirectory(prefix="flutter-diagnostic-profile-")
    try:
        engine = prepare_engine(output)
        report["engine"] = str(engine)
        env, removed = diagnostic_environment()
        report["startup"]["legacyOverridesRemovedFromChildEnvironment"] = removed
        manager, base = launch_manager(engine, output, args, env)
        report["managerUrl"] = base
        token, config, app_version = diagnostic_run_configuration(base, args)
        report["applicationVersion"] = app_version

        browser_path = find_browser(args.browser)
        report["browserExecutable"] = str(browser_path)
        print("Opening the local observatory in an isolated browser profile...", flush=True)
        if browser_path.name.lower().startswith("firefox"):
            browser, websocket_url = open_firefox(
                browser_path, base + "/", Path(profile_context.name), output / "browser.log",
                args.viewport_width, args.viewport_height,
            )
            devtools = FirefoxBiDi(websocket_url, base + "/")
            version = devtools.capabilities.get("browserVersion")
            report["browser"] = {
                "Browser": f"Firefox/{version}" if version else "Firefox",
                "product": f"Firefox {version}" if version else "Firefox",
                "Protocol": "WebDriver BiDi",
                "webSocketDebuggerUrl": websocket_url,
                "User-Agent": devtools.capabilities.get("userAgent"),
            }
        else:
            browser, debug_port, browser_info = open_browser(browser_path, base + "/", Path(profile_context.name), output / "browser.log")
            browser_info["product"] = browser_info.get("Browser") or "Chromium"
            report["browser"] = browser_info
            target = page_target(debug_port)
            devtools = DevTools(target["webSocketDebuggerUrl"])
        devtools.call("Page.enable")
        devtools.call("Runtime.enable")
        devtools.call("Log.enable")
        devtools.call("Page.bringToFront")
        devtools.call("Emulation.setDeviceMetricsOverride", {
            "width": args.viewport_width, "height": args.viewport_height,
            "deviceScaleFactor": 1, "mobile": False,
        })
        wait_app_ready(devtools)
        print("Starting the diagnostic run with the browser viewer attached...", flush=True)
        run_id = start_run(base, token, config)
        report["runId"] = run_id
        status = wait_run(base, run_id)
        report["configuration"] = status.get("config")
        wait_page(devtools)
        report["browserCapabilities"] = browser_capabilities(devtools)
        report["browserSystemInfo"] = browser_system_info(devtools if isinstance(devtools, FirefoxBiDi) else browser_info)

        scenarios = [
            {"name": "default-zoom-min", "query": "", "zoom": 0.5},
            {"name": "default-zoom-1x", "query": "", "zoom": 1.0},
            {"name": "high-refresh-120fps-zoom-1x", "query": "", "zoom": 1.0, "fps": 120},
            {"name": "overscan-off-zoom-1x", "query": "?overscan=0", "zoom": 1.0},
            {"name": "main-thread-video-decode", "query": "?decode=main", "zoom": 0.5},
            {"name": "canvas2d-presenter", "query": "?present=2d", "zoom": 0.5},
            {"name": "jpeg-low-load", "query": "?stream=jpeg", "zoom": 0.5, "size": "1280x720", "fps": 15, "expectedMode": "jpeg"},
            {"name": "raw-rgba-low-load", "query": "?stream=rgba", "zoom": 0.5, "size": "1280x720", "fps": 15, "expectedMode": "rgba"},
        ]
        for scenario in scenarios:
            try:
                report["scenarios"].append(capture_scenario(devtools, base, scenario, output, args.pan_seconds))
            except Exception as error:
                report["scenarioFailures"].append({
                    "name": scenario["name"],
                    "error": f"{type(error).__name__}: {error}",
                    "browserErrors": page_errors(devtools),
                })
        try:
            paused_status = pause_run(base, token, run_id)
            report["pausedSimulation"] = {"phase": paused_status.get("phase"), "tick": paused_status.get("tick")}
            visual_scenarios = [
                {"name": "matched-video", "query": "", "expectedMode": None, "screenshot": "matched-video-canvas.png"},
                {"name": "matched-rgba", "query": "?stream=rgba", "expectedMode": "rgba", "screenshot": "matched-rgba-canvas.png"},
            ]
            active_video_mode = next((
                world.get("mode")
                for item in report["scenarios"]
                for world in ((item.get("panEnd") or {}).get("worlds") or [])
                if world.get("mode") in ("h264", "av1")
            ), None)
            if active_video_mode is None:
                raise DiagnosticError("No active H.264/AV1 path was captured for a matched visual comparison.")
            visual_scenarios[0]["expectedMode"] = active_video_mode
            report["matchedVisuals"] = []
            for scenario in visual_scenarios:
                print(f"Capturing fixed-state {scenario['name']} reference...", flush=True)
                report["matchedVisuals"].append(capture_matched_visual(devtools, base, scenario, output))
            ticks = [visual.get("tick") for visual in report["matchedVisuals"]]
            report["matchedVisualState"] = {"sameSimulationTick": len(ticks) == 2 and ticks[0] == ticks[1], "ticks": ticks}
        except Exception as error:
            report["matchedVisualFailure"] = f"{type(error).__name__}: {error}"
        errors = [
            error
            for scenario in report["scenarios"] + report["scenarioFailures"] + report.get("matchedVisuals", [])
            for error in scenario.get("browserErrors", [])
        ]
        report["browserErrors"] = sorted(set(errors))
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        if manager:
            report["managerLogTail"] = manager.tail(30)
        if browser:
            report["browserLogTail"] = browser.tail(20)
    finally:
        if devtools:
            devtools.close()
        if browser:
            try:
                browser.close(graceful=False)
            except Exception:
                pass
        if browser and browser.proc.poll() is None:
            try:
                browser.proc.terminate()
                browser.proc.wait(timeout=4)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    browser.proc.kill()
                except OSError:
                    pass
        try:
            profile_context.cleanup()
        except OSError as error:
            report["cleanupWarning"] = f"Temporary browser profile cleanup failed: {error}"
        if manager:
            if base and token:
                try:
                    http_json(base, "/api/stop", {}, token, timeout=3)
                except Exception:
                    pass
            manager.close()
        report["finishedAt"] = datetime.now(timezone.utc).isoformat()
        if not report["scenarios"] and report.get("scenarioFailures") and not report.get("error"):
            report["error"] = "No diagnostic scenarios completed."
        write_bundle(report, output)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="System default when omitted; optionally firefox, edge, chrome, or an executable path.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--grid", type=int, default=DEFAULT_GRID)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--pan-seconds", type=float, default=3.0)
    parser.add_argument("--viewport-width", type=int, default=1600)
    parser.add_argument("--viewport-height", type=int, default=960)
    args = parser.parse_args()
    if not (1 <= args.grid <= 8192 and 320 <= args.width <= 4096 and 320 <= args.height <= 4096):
        parser.error("Grid and native image dimensions are out of bounds.")
    if not (0.5 <= args.pan_seconds <= 10 and 800 <= args.viewport_width <= 2400 and 600 <= args.viewport_height <= 1600):
        parser.error("Pan duration or browser viewport is out of bounds.")
    if not 1 <= args.fps <= 120:
        parser.error("Native FPS must be in 1..120.")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = OUT_ROOT / f"run-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    report = run(args, output)
    print(f"Diagnostic output: {output}")
    print(f"Upload: {output / 'native-render-diagnostic.zip'}")
    if report.get("error"):
        print(f"Diagnostic incomplete: {report['error']}", file=sys.stderr)
        return 1
    print(f"Captured {len(report.get('scenarios', []))} controlled native-rendering scenarios.")
    if report.get("scenarioFailures"):
        print(f"{len(report['scenarioFailures'])} scenario(s) failed; see report.json.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
