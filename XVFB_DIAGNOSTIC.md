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
  The default mode is Xvfb on this branch. Vendor authorization is still required;
  an explicit headless setting overrides the default.
- Exercise the existing login and human MFA prompt using an authorized test
  tenant. The original payroll workflow is preserved, including file import.
  A Git branch is not a sandbox: production credentials can modify real payroll
  records. Do not use production credentials for acceptance testing.
- Complete acceptance testing and review before merging into main.

## Offline tests

`pytest -q tests/test_payroll_browser.py` exercises configuration and browser integration without requesting MFA or contacting external systems.
