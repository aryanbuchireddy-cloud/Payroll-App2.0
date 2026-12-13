import asyncio
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import payroll_browser


def test_graphical_launch_without_configuration(monkeypatch):
    browser = SimpleNamespace(close=AsyncMock())
    launch = AsyncMock(return_value=browser)

    @asynccontextmanager
    async def playwright():
        yield SimpleNamespace(chromium=SimpleNamespace(launch=launch))

    @contextmanager
    def display():
        yield {"DISPLAY": ":99", "XAUTHORITY": "/tmp/test-xauth"}

    monkeypatch.delenv("PAYROLL_BROWSER_MODE", raising=False)
    monkeypatch.delenv("PAYROLL_XVFB_AUTHORIZED", raising=False)
    monkeypatch.setattr(payroll_browser, "async_playwright", playwright)
    monkeypatch.setattr(payroll_browser, "_virtual_display", display)
    monkeypatch.setattr(payroll_browser.shutil, "which", lambda name: "/usr/bin/chromium")

    async def run():
        async with payroll_browser.payroll_browser() as result:
            assert result is browser

    asyncio.run(run())
    launch.assert_awaited_once_with(
        executable_path="/usr/bin/chromium", headless=False, slow_mo=50,
        env={"DISPLAY": ":99", "XAUTHORITY": "/tmp/test-xauth"},
    )
    browser.close.assert_awaited_once()


def test_runner_wires_both_paths():
    source = (Path(__file__).resolve().parents[1] / "payrollrunner_dbkeys_handyman.py").read_text()
    assert "async with payroll_browser(system_browser=True) as browser:" in source
    assert "async with payroll_browser() as browser:" in source
