# Xvfb cloud diagnostic — isolated branch

This branch contains the real Payroll-App2.0 application, with a configurable
Linux graphical browser launcher for the employee-key refresh and payroll
runner. The existing login and manual MFA flow is unchanged. SalonData-only
readiness remains headless.

Only use graphical cloud automation if Auris authorizes the configuration.
Never use this branch to circumvent a vendor security restriction.

## Deploy safely

- Deploy a separate **private** Streamlit app from this branch using
  `tester8_admin_handyman.py`. Keep the production app on main.
- Use an isolated test database, authorized test tenant, and unique non-default
  admin credentials. Existing workflow can write readiness/status/key records.
- No credentials or session data in Git.
- After obtaining vendor authorization, configure these root-level secrets
  (or environment variables):
  ```toml
  PAYROLL_BROWSER_MODE = "xvfb"
  PAYROLL_XVFB_AUTHORIZED = "1"
  ```
  The default mode is headless; the graphical mode is deliberately opt-in.
- Exercise the existing login and human MFA prompt. An explicit
  "AUTHENTICATION VERIFIED" message after the payroll login means the login
  returned successfully; the branch deliberately stops before upload/import.
  The current UI may show this as a failed run because it is not a completed
  payroll. Check the app log for the exact message. No payroll was submitted.
- Do not merge this diagnostic branch as-is. The stop guard is intentionally
  unconditional. Complete acceptance testing and review before production.

## Offline tests

`pytest -q tests/test_payroll_browser.py` exercises configuration and the
no-import guard without requesting MFA or contacting external systems.
