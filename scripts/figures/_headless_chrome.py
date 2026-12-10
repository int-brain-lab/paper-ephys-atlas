"""Screenshots of web pages with a headless Chrome, driven through the DevTools protocol.

Only the standard library: Chrome is started with a remote-debugging port and this module talks
to it over a minimal WebSocket client, so no browser-automation package is needed.

    with HeadlessChrome() as chrome:
        chrome.open(url, width=1600, height=1000, scale=2)
        chrome.wait_until("document.readyState === 'complete'")
        png = chrome.screenshot(clip=chrome.rect("section.view-frame"))
"""

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

CHROME_PATHS = [
    Path(os.environ.get("PROGRAMFILES", "C:/Program Files"), "Google/Chrome/Application/chrome.exe"),
    Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"), "Google/Chrome/Application/chrome.exe"),
    Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"), "Microsoft/Edge/Application/msedge.exe"),
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
]


def find_chrome() -> Path:
    """The first Chrome (or Edge) found on this machine; ``CHROME`` in the environment wins."""
    if os.environ.get("CHROME"):
        return Path(os.environ["CHROME"])
    for path in CHROME_PATHS:
        if path.exists():
            return path
    raise FileNotFoundError("no Chrome found: set the CHROME environment variable to its executable")


class _WebSocket:
    """Just enough of RFC 6455 for the DevTools protocol: text frames, client-side masking."""

    def __init__(self, url: str):
        assert url.startswith("ws://"), url
        host_port, path = url[len("ws://") :].split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode())
        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(4096)
        header, rest = response.split(b"\r\n\r\n", 1)
        if b" 101 " not in header.split(b"\r\n")[0]:
            raise ConnectionError(header.decode(errors="replace"))
        self.buffer = bytearray(rest)

    def send(self, text: str):
        data = text.encode()
        mask = os.urandom(4)
        n = len(data)
        if n < 126:
            header = struct.pack("!BB", 0x81, 0x80 | n)
        elif n < 1 << 16:
            header = struct.pack("!BBH", 0x81, 0x80 | 126, n)
        else:
            header = struct.pack("!BBQ", 0x81, 0x80 | 127, n)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(header + mask + masked)

    def _read(self, n: int) -> bytes:
        while len(self.buffer) < n:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("DevTools connection closed")
            self.buffer += chunk
        out = bytes(self.buffer[:n])
        del self.buffer[:n]
        return out

    def receive(self) -> str:
        parts = []
        while True:
            b0, b1 = self._read(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 8:
                raise ConnectionError("DevTools connection closed")
            if opcode in (9, 10):  # ping / pong: nothing to answer for the protocol's use
                continue
            parts.append(payload)
            if b0 & 0x80:
                return b"".join(parts).decode()

    def close(self):
        self.sock.close()


class HeadlessChrome:
    """A headless Chrome with one page, closed (and its profile deleted) on exit."""

    def __init__(self, port: int = 9333, chrome: Path | None = None, block_urls=("*cloud.umami.is*",)):
        self.port = port
        self.chrome = chrome or find_chrome()
        self.block_urls = list(block_urls)  # analytics: these visits are not readers
        self._id = 0

    def __enter__(self):
        self.profile = tempfile.mkdtemp(prefix="headless_chrome_")
        args = [
            str(self.chrome),
            "--headless=new",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile}",
            "--enable-unsafe-swiftshader",  # WebGL without a GPU
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--mute-audio",
            "about:blank",
        ]
        self.process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=2) as r:
                    pages = [t for t in json.load(r) if t["type"] == "page"]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except OSError:
                pass
            time.sleep(0.2)
        if ws_url is None:
            self.__exit__(None, None, None)
            raise RuntimeError("headless Chrome did not start")
        self.ws = _WebSocket(ws_url)
        self.call("Page.enable")
        self.call("Network.enable")
        if self.block_urls:
            self.call("Network.setBlockedURLs", urls=self.block_urls)
        return self

    def __exit__(self, *exc):
        if hasattr(self, "ws"):
            self.ws.close()
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        shutil.rmtree(self.profile, ignore_errors=True)

    def call(self, method: str, **params):
        """Send one DevTools command and return its result (events in between are dropped)."""
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.receive())
            if message.get("id") == self._id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})

    def evaluate(self, expression: str):
        """The value of a JavaScript expression in the page (promises are awaited)."""
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(f"{expression[:80]}: {result['exceptionDetails']}")
        return result["result"].get("value")

    def on_new_document(self, script: str):
        """Run ``script`` in every page loaded from now on, before the page's own scripts."""
        self.call("Page.addScriptToEvaluateOnNewDocument", source=script)

    def open(self, url: str, *, width: int, height: int, scale: float = 1.0):
        """Load ``url`` in a ``width`` x ``height`` CSS-pixel window, ``scale`` device pixels per CSS pixel."""
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=scale,
                  mobile=False)
        self.call("Page.navigate", url=url)
        self.wait_until("document.readyState === 'complete'")

    def wait_until(self, condition: str, timeout: float = 120.0, poll: float = 0.5):
        """Wait until the JavaScript ``condition`` is true."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.evaluate(condition):
                    return
            except RuntimeError:
                pass  # the page is being replaced
            time.sleep(poll)
        raise TimeoutError(condition)

    def rect(self, selector: str, pad: float = 0.0) -> dict:
        """The CSS-pixel rectangle of the first element matching ``selector``, grown by ``pad``."""
        r = self.evaluate(
            f"(() => {{ const b = document.querySelector({json.dumps(selector)}).getBoundingClientRect();"
            " return [b.x, b.y, b.width, b.height]; })()"
        )
        return {"x": r[0] - pad, "y": r[1] - pad, "width": r[2] + 2 * pad, "height": r[3] + 2 * pad}

    def screenshot(self, clip: dict | None = None) -> bytes:
        """A PNG of the window, or of ``clip`` (CSS pixels), at the device scale of :meth:`open`."""
        params = {"format": "png"}
        if clip is not None:
            params["clip"] = {**clip, "scale": 1}
        return base64.b64decode(self.call("Page.captureScreenshot", **params)["data"])

    def stable_screenshot(self, clip: dict | None = None, interval: float = 1.5, tries: int = 20) -> bytes:
        """A screenshot taken once two in a row, ``interval`` s apart, are the same (rendering has settled)."""
        previous = self.screenshot(clip)
        for _ in range(tries):
            time.sleep(interval)
            current = self.screenshot(clip)
            if current == previous:
                return current
            previous = current
        return previous
