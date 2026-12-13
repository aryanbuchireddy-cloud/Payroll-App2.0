"""Explicitly authorized graphical browser support for Linux test deployments.

No browser fingerprint modifications; normal authentication and MFA remain in
the existing runner. No automatic fallback on authentication failure.
"""
import asyncio
import os
import secrets
import select
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager, contextmanager, suppress

from playwright.async_api import async_playwright


def _mode():
    mode = os.getenv("PAYROLL_BROWSER_MODE", "headless").strip().lower()
    if mode not in {"headless", "xvfb"}:
        raise RuntimeError("Unsupported PAYROLL_BROWSER_MODE")
    if mode == "xvfb" and os.getenv("PAYROLL_XVFB_AUTHORIZED", "") != "1":
        raise RuntimeError("Xvfb requires vendor authorization for this deployment.")
    return mode


@contextmanager
def _virtual_display():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Xvfb requires Linux.")
    xvfb, xauth = shutil.which("Xvfb"), shutil.which("xauth")
    if not xvfb or not xauth:
        raise RuntimeError("Xvfb and xauth must be installed.")
    with tempfile.TemporaryDirectory(prefix="payroll-display-") as tmp:
        auth = os.path.join(tmp, "Xauthority")
        cookie = secrets.token_hex(16)
        # Server reads the cookie from this file. Add the assigned display
        # name for the client after Xvfb reports its ready display number.
        with open(auth, "wb"):
            pass
        os.chmod(auth, 0o600)
        subprocess.run([xauth, "-f", auth, "add", ":0",
                        "MIT-MAGIC-COOKIE-1", cookie],
                       check=True, capture_output=True, timeout=10)
        read_fd, write_fd = os.pipe()
        proc = None
        try:
            try:
                proc = subprocess.Popen(
                    [xvfb, "-displayfd", str(write_fd), "-screen", "0",
                     "1280x900x24", "-nolisten", "tcp", "-auth", auth],
                    pass_fds=(write_fd,), stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                os.close(write_fd)
            if not select.select([read_fd], [], [], 15)[0]:
                raise RuntimeError("Xvfb startup timed out.")
            number = os.read(read_fd, 64).decode("ascii").strip()
            if not number.isdigit() or proc.poll() is not None:
                raise RuntimeError("Xvfb did not report a ready display.")
            display = ":" + number
            subprocess.run([xauth, "-f", auth, "add", display,
                            "MIT-MAGIC-COOKIE-1", cookie],
                           check=True, capture_output=True, timeout=10)
            yield {**os.environ, "DISPLAY": display, "XAUTHORITY": auth}
        finally:
            os.close(read_fd)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


@asynccontextmanager
async def payroll_browser(*, system_browser=False):
    mode = _mode()
    async with async_playwright() as p:
        if mode == "headless":
            binary = (shutil.which("chromium") or shutil.which("chromium-browser")) if system_browser else None
            kwargs = {"executable_path": binary} if binary else {}
            browser = await p.chromium.launch(headless=True, slow_mo=50, **kwargs)
            try:
                yield browser
            finally:
                with suppress(Exception):
                    await browser.close()
        else:
            binary = shutil.which("chromium") or shutil.which("chromium-browser")
            if not binary:
                raise RuntimeError("System Chromium is not installed.")
            # Start and stop a private display for each browser, rather than
            # modifying process-wide DISPLAY in the shared Streamlit server.
            with _virtual_display() as env:
                browser = await p.chromium.launch(
                    executable_path=binary, headless=False, slow_mo=50, env=env,
                )
                try:
                    yield browser
                finally:
                    with suppress(Exception):
                        await browser.close()
