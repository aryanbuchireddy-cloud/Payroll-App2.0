import asyncio
from pathlib import Path

import pytest
import payroll_browser


def test_default_is_headless(monkeypatch):
    monkeypatch.delenv("PAYROLL_BROWSER_MODE", raising=False)
    monkeypatch.delenv("PAYROLL_XVFB_AUTHORIZED", raising=False)
    assert payroll_browser._mode() == "headless"


def test_graphical_mode_requires_authorization(monkeypatch):
    monkeypatch.setenv("PAYROLL_BROWSER_MODE", "xvfb")
    monkeypatch.delenv("PAYROLL_XVFB_AUTHORIZED", raising=False)
    with pytest.raises(RuntimeError, match="authorization"):
        payroll_browser._mode()


def test_graphical_mode_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("PAYROLL_BROWSER_MODE", "xvfb")
    monkeypatch.setenv("PAYROLL_XVFB_AUTHORIZED", "1")
    assert payroll_browser._mode() == "xvfb"


def test_unknown_mode_fails_closed(monkeypatch):
    monkeypatch.setenv("PAYROLL_BROWSER_MODE", "other")
    with pytest.raises(RuntimeError, match="Unsupported"):
        payroll_browser._mode()


def test_runner_wires_both_paths_and_stops_before_import():
    source = (Path(__file__).resolve().parents[1] / "payrollrunner_dbkeys_handyman.py").read_text()
    assert "async with payroll_browser(system_browser=True) as browser:" in source
    assert "async with payroll_browser() as browser:" in source
    upload = source.split("async def upload_to_heartland(", 1)[1].split("# ---------- Readiness check", 1)[0]
    assert upload.index("AUTHENTICATION VERIFIED") < upload.index("await page.set_input_files")
    assert "raise RuntimeError(\"AUTHENTICATION VERIFIED" in upload
