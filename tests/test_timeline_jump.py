"""Browser-based continuity test across `today` in Sample Earth's Timeline.

Starts a temporary local GeoMaker server (`geomaker.py --no-browser`), opens Sample Earth's
Timeline in a real headless Chromium browser (Playwright if installed, else Chrome DevTools
Protocol against an installed Chromium/Chrome/Edge binary), steps the real rendered movie
canvas across `today`, and checks that there is no jump/morph at `today` and that Earth's
continents remain recognizable across adjacent steps.
"""
import base64
import glob
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

# Relative offsets (in Gyr) around `today` to capture: 13 equal 0.02 Gyr (20 Myr) steps from -0.12 to +0.12.
OFFSETS_GYR = [round(-0.12 + 0.02 * i, 6) for i in range(13)]
SAMPLE_W, SAMPLE_H = 180, 90


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_http(url, timeout=15.0):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)
    raise RuntimeError(f"Server at {url} did not become ready in {timeout}s: {last_err}")


def _find_chromium():
    """Return path to an installed Chromium/Chrome/Edge executable, or None."""
    candidates = []
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        candidates.extend(sorted(glob.glob(os.path.join(local, "ms-playwright", "chromium-*", "chrome-win*", "chrome.exe")), reverse=True))
    candidates.extend([
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ])
    for name in ("chromium", "chromium-browser", "google-chrome", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class _CDPWebSocket:
    """Minimal stdlib RFC 6455 WebSocket client for localhost Chrome DevTools Protocol."""

    def __init__(self, ws_url, timeout=30.0):
        assert ws_url.startswith("ws://"), ws_url
        rest = ws_url[len("ws://"):]
        host_port, path = rest.split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed")
            buf += chunk
        header, self._buf = buf.split(b"\r\n\r\n", 1)
        expected = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        if b"101 " not in header or expected.encode() not in header:
            raise ConnectionError(f"WebSocket handshake failed: {header!r}")
        self._id = 0

    def _read_exact(self, n):
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("WebSocket closed while reading")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def send_text(self, text):
        data = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self):
        chunks = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            payload = self._read_exact(length)
            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by peer")
            if opcode == 0x9:
                # Pong
                self.sock.sendall(bytes([0x8A, 0x80]) + b"\x00\x00\x00\x00")
                continue
            if opcode in (0x1, 0x0):
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode("utf-8")

    def call(self, method, params=None):
        self._id += 1
        req_id = self._id
        self.send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.recv_text())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# Browser-side async script: loads Sample Earth, opens Timeline, waits for the movie frames
# around `today`, captures the paused `today` canvas, then steps the real movie canvas across
# `today + offsets` and returns base64 RGBA pixel data for each frame.
_CAPTURE_JS = f"""(async () => {{
  const offsets = {json.dumps(OFFSETS_GYR)};
  const W_OUT = {SAMPLE_W}, H_OUT = {SAMPLE_H};

  const waitFor = async (fn, ms = 25000, label = "condition") => {{
    const end = performance.now() + ms;
    while (performance.now() < end) {{
      if (fn()) return;
      await new Promise((r) => setTimeout(r, 50));
    }}
    throw new Error("Timed out waiting for " + label);
  }};

  // 1. Load Sample Earth
  document.querySelector("#earth").click();
  await waitFor(() => !document.querySelector("#tlBtn").disabled && !!world && !!W, 20000, "Sample Earth");

  // 2. Open Timeline (starts paused at `today`)
  document.querySelector("#tlBtn").click();
  await waitFor(() => !!tl && !!tl.m && !document.querySelector("#tlBar").hidden, 40000, "Timeline open");

  // 3. Ensure movie renderer & key moments covering [today - 0.15, today + 0.15] are loaded.
  // Point tl.want at the earliest unloaded offset so filmLoad() fetches our window first.
  const firstUnloaded = () => offsets.find((d) => !filmReady(tl.now + d));
  tl.want = +(tl.now + offsets[0]).toFixed(4);
  filmLoad().catch((e) => {{ window.__filmErr = String(e); }});
  await waitFor(() => {{
    if (window.__filmErr) throw new Error(window.__filmErr);
    if (!tl.film.head || !tl.film.draw) return false;
    const miss = firstUnloaded();
    if (miss === undefined) return true;
    tl.want = +(tl.now + miss).toFixed(4);
    return false;
  }}, 35000, "movie keys around today");

  const scratch = document.createElement("canvas");
  scratch.width = W_OUT;
  scratch.height = H_OUT;
  const sctx = scratch.getContext("2d", {{ willReadFrequently: true }});

  const grab = () => {{
    // Crop the rendered map region from the visible #over canvas (where drawOver() blits the movie)
    const vw = Math.min(sw, W * scale);
    const x0 = round() ? (sw - vw) / 2 : Math.max(0, ox);
    const x1 = round() ? x0 + vw : Math.min(sw, ox + W * scale);
    const sx = Math.round(x0 * dpr), sy = Math.round(oy * dpr);
    const swPx = Math.max(1, Math.round((x1 - x0) * dpr));
    const shPx = Math.max(1, Math.round(H * scale * dpr));
    sctx.clearRect(0, 0, W_OUT, H_OUT);
    sctx.drawImage(over, sx, sy, swPx, shPx, 0, 0, W_OUT, H_OUT);
    const bytes = sctx.getImageData(0, 0, W_OUT, H_OUT).data;
    let bin = "";
    for (let i = 0; i < bytes.length; i += 8192) {{
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    }}
    return btoa(bin);
  }};

  // Capture paused `today` frame (Earth's real map before stepping the movie)
  drawNow();
  const pausedToday = grab();

  // Step the real rendered movie canvas across `today` (drawNow flushes draw()'s rAF synchronously)
  const frames = [];
  for (const d of offsets) {{
    const t = +(tl.now + d).toFixed(4);
    tlPreview(t);
    drawNow();
    frames.push({{ offset: d, t, rgba: grab() }});
  }}

  return {{ now: tl.now, end: tl.end, w: W_OUT, h: H_OUT, pausedToday, frames }};
}})()"""


def _capture_with_playwright(url):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--enable-webgl", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(url, wait_until="domcontentloaded")
            return page.evaluate(_CAPTURE_JS)
        finally:
            browser.close()


def _capture_with_cdp(url, exe):
    cdp_port = _free_port()
    profile_dir = tempfile.mkdtemp(prefix="geomaker-cdp-")
    cmd = [
        exe,
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--enable-webgl",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--window-size=1280,800",
        f"--remote-debugging-port={cdp_port}",
        f"--user-data-dir={profile_dir}",
        "about:blank",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    ws = None
    try:
        # Wait for the page target on CDP
        deadline = time.monotonic() + 15.0
        ws_url = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Headless browser exited early ({proc.returncode}): {err[:400]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if page_targets:
                    ws_url = page_targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Could not connect to headless browser CDP endpoint")

        ws = _CDPWebSocket(ws_url, timeout=60.0)
        ws.call("Page.enable")
        ws.call("Runtime.enable")
        ws.call("Page.navigate", {"url": url})
        # Poll until the page DOM and #earth button are ready
        ready_deadline = time.monotonic() + 15.0
        while time.monotonic() < ready_deadline:
            chk = ws.call(
                "Runtime.evaluate",
                {
                    "expression": "document.readyState === 'complete' && !!document.querySelector('#earth')",
                    "returnByValue": True,
                },
            )
            if chk.get("result", {}).get("value") is True:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"Page at {url} did not finish loading")
        res = ws.call(
            "Runtime.evaluate",
            {"expression": _CAPTURE_JS, "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in res:
            desc = res["exceptionDetails"].get("exception", {}).get("description") or str(res["exceptionDetails"])
            raise RuntimeError(f"Browser script failed: {desc}")
        return res["result"]["value"]
    finally:
        if ws is not None:
            ws.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)


def _decode_rgb(b64_rgba, w, h):
    arr = np.frombuffer(base64.b64decode(b64_rgba), dtype=np.uint8).reshape(h, w, 4)
    return arr[:, :, :3].astype(np.float32)


def _land_mask(rgb):
    """Separate land from ocean in the satellite view (ocean is distinctly blue-dominant)."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # Ocean pixels in GeoMaker's satellite ramp have B clearly above R and low R.
    is_ocean = (b > r + 15.0) & (b > g + 5.0)
    return ~is_ocean


def _iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def _corr(a, b):
    af = a.ravel() - a.mean()
    bf = b.ravel() - b.mean()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 1e-9 else 0.0


def test_timeline_browser_continuity_across_today():
    has_pw = False
    try:
        import playwright.sync_api  # noqa: F401
        has_pw = True
    except ImportError:
        pass
    chromium_exe = None if has_pw else _find_chromium()
    if not has_pw and not chromium_exe:
        pytest.skip("No headless browser available (install playwright or Chromium/Chrome/Edge)")

    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "geomaker.py"), "--no-browser", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_http(url, timeout=15.0)
        try:
            data = _capture_with_playwright(url) if has_pw else _capture_with_cdp(url, chromium_exe)
        except RuntimeError as exc:
            if "WebGL 2" in str(exc):
                pytest.skip(f"Headless browser lacks WebGL 2: {exc}")
            raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

    w, h = data["w"], data["h"]
    paused_rgb = _decode_rgb(data["pausedToday"], w, h)
    frames = [(f["offset"], f["t"], _decode_rgb(f["rgba"], w, h)) for f in data["frames"]]
    assert len(frames) == len(OFFSETS_GYR)

    today_idx = next(i for i, (off, _, _) in enumerate(frames) if off == 0.0)
    masks = [_land_mask(rgb) for _, _, rgb in frames]

    # Sanity: every captured frame has realistic Earth land share (~20%-45%), not blank/solid.
    for off, _, mask in zip(OFFSETS_GYR, frames, masks):
        land_frac = float(mask.mean())
        assert 0.15 <= land_frac <= 0.55, f"Unexpected land fraction at {off:+.3f} Gyr: {land_frac:.3f}"

    # Adjacent step metrics: mean absolute RGB diff (0..255), land-mask flip rate, IoU, correlation.
    rgb_diffs = [float(np.abs(frames[i + 1][2] - frames[i][2]).mean()) for i in range(len(frames) - 1)]
    mask_diffs = [float(np.mean(masks[i + 1] != masks[i])) for i in range(len(frames) - 1)]
    ious = [_iou(masks[i], masks[i + 1]) for i in range(len(frames) - 1)]
    corrs = [_corr(frames[i][2], frames[i + 1][2]) for i in range(len(frames) - 1)]

    # Sanity: the movie canvas actually advances across the 0.30 Gyr span (not a frozen frame).
    end_to_end_rgb = float(np.abs(frames[-1][2] - frames[0][2]).mean())
    end_to_end_iou = _iou(masks[0], masks[-1])
    assert end_to_end_rgb > 1.0 and end_to_end_iou < 0.98, (
        f"Movie canvas appears frozen across 0.30 Gyr: end_to_end_rgb={end_to_end_rgb:.2f}, iou={end_to_end_iou:.3f}"
    )

    # 1) No sudden jump/morph at `today`:
    # Steps immediately before and after `today` must be smooth and comparable to neighboring steps.
    before_idx = today_idx - 1
    after_idx = today_idx
    neighbor_rgb = float(np.median([rgb_diffs[i] for i in range(len(rgb_diffs)) if i not in (before_idx, after_idx)]))
    neighbor_mask = float(np.median([mask_diffs[i] for i in range(len(mask_diffs)) if i not in (before_idx, after_idx)]))

    for label, idx in (("before->today", before_idx), ("today->after", after_idx)):
        assert rgb_diffs[idx] <= max(neighbor_rgb * 2.2, 16.0), (
            f"Jump in RGB at {label}: {rgb_diffs[idx]:.2f} vs neighbor median {neighbor_rgb:.2f} (all={rgb_diffs})"
        )
        assert mask_diffs[idx] <= max(neighbor_mask * 2.2, 0.15), (
            f"Jump in land mask at {label}: {mask_diffs[idx]:.4f} vs neighbor median {neighbor_mask:.4f} (all={mask_diffs})"
        )

    # Also verify the movie at `today` matches the paused `today` Earth map (no jump on Play/Pause).
    paused_mask = _land_mask(paused_rgb)
    today_vs_paused_iou = _iou(masks[today_idx], paused_mask)
    today_vs_paused_corr = _corr(frames[today_idx][2], paused_rgb)
    assert today_vs_paused_iou >= 0.85, f"Movie at today diverges from paused Earth map: IoU={today_vs_paused_iou:.3f}"
    assert today_vs_paused_corr >= 0.85, f"Movie at today RGB diverges from paused Earth map: r={today_vs_paused_corr:.3f}"

    # 2) Continents stay visibly recognizable as Earth's continents across `today`:
    # High pixel correlation and land-mask overlap across adjacent 20 Myr steps.
    assert min(corrs) >= 0.85, f"Low RGB correlation between adjacent steps: {corrs}"
    assert min(ious) >= 0.45, f"Low land-mask IoU between adjacent steps: {ious}"
    assert ious[before_idx] >= 0.65 and ious[after_idx] >= 0.65, (
        f"Low continuity across today: before={ious[before_idx]:.3f}, after={ious[after_idx]:.3f}"
    )
    assert corrs[before_idx] >= 0.90 and corrs[after_idx] >= 0.90, (
        f"Low RGB correlation across today: before={corrs[before_idx]:.3f}, after={corrs[after_idx]:.3f}"
    )
