# Xvfb browser integration

The payroll runner and employee-key refresh use system Chromium with a private
Xvfb display on Linux. SalonData-only readiness remains headless.
No additional Streamlit secrets or browser-mode settings are required.
The existing login, manual MFA, and payroll import workflow is unchanged.

Use only in deployments authorized by the service provider. Keep credentials
and session data out of Git. A test branch is not an isolated payroll tenant.

## Verification

Run `pytest -q tests/test_payroll_browser.py` for offline browser wiring tests.
The tests mock browser startup and do not contact external services.
Verify production deployment separately after review.
