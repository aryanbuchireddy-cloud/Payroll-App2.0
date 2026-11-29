import os
import threading
import time
import hashlib
import pandas as pd
import uuid
import html
import importlib

import streamlit as st
from cryptography.fernet import Fernet
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None
from pymongo import MongoClient, ReturnDocument
import gridfs
from bson import ObjectId
from pymongo.errors import DuplicateKeyError, ConnectionFailure
from tenant_admin_ui import render_tenant_profile_admin
from crypto_utils import encrypt_str, decrypt_str
from payrollrunner_dbkeys_handyman import run_payroll_for_user, check_payroll_ready_for_user
import subprocess, sys


# ── Playwright ────────────────────────────────────────────────────────────────
def ensure_chromium():
    if os.environ.get("PLAYWRIGHT_BROWSERS_INSTALLED") == "1":
        return
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    if local_appdata:
        ms_playwright = os.path.join(local_appdata, "ms-playwright")
        try:
            if os.path.isdir(ms_playwright):
                for name in os.listdir(ms_playwright):
                    candidate = os.path.join(ms_playwright, name, "chrome-win", "chrome.exe")
                    if name.startswith("chromium-") and os.path.exists(candidate):
                        os.environ["PLAYWRIGHT_BROWSERS_INSTALLED"] = "1"
                        return
        except Exception:
            pass
    try:
        subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])
        os.environ["PLAYWRIGHT_BROWSERS_INSTALLED"] = "1"
    except Exception as e:
        os.environ["PLAYWRIGHT_BROWSER_INSTALL_ERROR"] = str(e)
        print(f"Playwright browser install skipped/failed at startup: {e}")

ensure_chromium()


# ── Secrets / settings helpers ───────────────────────────────────────────────
def _get_secret_or_env(name: str, default: str = "") -> str:
    try:
        v = st.secrets.get(name, None)
        if v not in (None, ""):
            return str(v).strip()
    except Exception:
        pass
    v = os.getenv(name, "").strip()
    if v:
        return v
    return default

# ── Encryption ────────────────────────────────────────────────────────────────
def _get_payroll_enc_key() -> str:
    k = _get_secret_or_env("PAYROLL_ENC_KEY", "")
    if k:
        return k
    raise RuntimeError(
        "PAYROLL_ENC_KEY is missing. Add it to Streamlit secrets or set it as an environment variable."
    )

PAYROLL_ENC_KEY = _get_payroll_enc_key()

try:
    Fernet(PAYROLL_ENC_KEY.encode("utf-8"))
except Exception:
    raise RuntimeError(
        "PAYROLL_ENC_KEY is invalid. Must be a valid Fernet base64 key "
        "(generate one with cryptography.fernet.Fernet.generate_key())."
    )

_fernet = Fernet(PAYROLL_ENC_KEY.encode("utf-8"))

def encrypt_str(s: str) -> str:
    return _fernet.encrypt((s or "").encode("utf-8")).decode("utf-8")

def decrypt_str(token: str) -> str:
    return _fernet.decrypt((token or "").encode("utf-8")).decode("utf-8")


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Payroll Portal", page_icon="💈", layout="centered")

if os.environ.get("PLAYWRIGHT_BROWSER_INSTALL_ERROR"):
    st.warning(
        "Playwright Chromium is not installed yet, so Heartland/SalonData automation may fail. "
        "Run `.venv\\Scripts\\python.exe -m playwright install chromium` in the terminal, then restart the app."
    )


# ── Settings ──────────────────────────────────────────────────────────────────
SEED_DEFAULT_ADMIN = True
DEFAULT_ADMIN      = {"username": "owner@example.com", "password": "changeme"}
ALLOW_SELF_SIGNUP  = False
DEFAULT_ORG_ID     = "default"


# ── MongoDB ───────────────────────────────────────────────────────────────────
def _get_mongo_uri() -> str:
    return _get_secret_or_env("MONGO_URI", "mongodb://localhost:27017")

MONGO_URI  = _get_mongo_uri()
MONGO_DB   = _get_secret_or_env("MONGO_DB", "payrollapp")
MONGO_USERS   = "userInfo"
LOGIN_EVENTS  = "loginEvents"

@st.cache_resource
def _get_mongo_client_cached():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8000)
    client.admin.command("ping")
    return client

@st.cache_resource
def get_mongo_client():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000, uuidRepresentation="standard")
    try:
        client.admin.command("ping")
    except ConnectionFailure as e:
        raise RuntimeError(f"MongoDB not reachable at {MONGO_URI}. Start MongoDB locally.") from e
    return client

def _get_mongo_client():
    return get_mongo_client()

_MONGO_DBNAME = MONGO_DB

mongo_client = _get_mongo_client_cached()
db = mongo_client[MONGO_DB]


# ── Session state ─────────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("auth_user",               None)
ss.setdefault("onboarding_mode",         False)
ss.setdefault("payroll_thread_started",  False)
ss.setdefault("payroll_thread",          None)
ss.setdefault("payroll_thread_user",     None)
ss.setdefault("readiness_thread_started", False)
ss.setdefault("readiness_thread",        None)
ss.setdefault("readiness_thread_user",   None)
ss.setdefault("last_login_ts",           0)     # guards against component replaying last value
ss.setdefault("portal_session_id",       uuid.uuid4().hex)
ss.setdefault("readiness_run_id",        None)
ss.setdefault("payroll_run_id",          None)

DEFAULT_NOTIFY_MSG = ("info", "Click Check Payroll Readiness first, then Execute Payroll.", "")


def _reset_local_run_state() -> None:
    """Clear browser-session workflow state when switching users or signing out."""
    ss.payroll_thread_started = False
    ss.payroll_thread = None
    ss.payroll_thread_user = None
    ss.readiness_thread_started = False
    ss.readiness_thread = None
    ss.readiness_thread_user = None
    ss.readiness_run_id = None
    ss.payroll_run_id = None
    ss.mfa_active = False
    ss.mfa_submitted = False
    ss.mfa_thank_you = False
    ss.payroll_done = False
    ss.pop("notify_msg", None)
    ss["_last_bg_running"] = False
    ss["mfa_code_input"] = ""
    ss.pop("__pdf_cache", None)


def _reset_user_backend_state(users_col, username: str | None) -> None:
    """Reset per-user run state stored in Mongo when a browser session changes user."""
    uname = _norm_username(username or "")
    if users_col is None or not uname:
        return
    users_col.update_one(
        {"username": uname},
        {
            "$set": {
                "payroll.state": "idle",
                "payroll.error": None,
                "payroll.cancel_requested": True,
                "payroll.updated_at": _now(),
            },
            "$unset": {
                "mfa": "",
                "readiness_status": "",
            },
        },
    )


# ── Date helpers ──────────────────────────────────────────────────────────────
from datetime import date, datetime, timedelta

def _is_friday(d: date) -> bool:
    return isinstance(d, date) and d.weekday() == 4

def _prev_friday(from_day: date) -> date:
    offset = (from_day.weekday() - 4) % 7
    return from_day - timedelta(days=offset)

def _default_payroll_friday(today: date | None = None) -> date:
    return _prev_friday(today or date.today())

def _now() -> float:
    return time.time()


def _regenerate_validation_pdf_for_user(username: str, run_id: str | None = None) -> dict:
    # Streamlit keeps imported modules alive between script reruns; reload here
    # so a running local server sees the newly added regenerate function.
    import payrollrunner_dbkeys_handyman as payrollrunner

    payrollrunner = importlib.reload(payrollrunner)
    return payrollrunner.regenerate_validation_pdf_for_user(username, run_id=run_id)


def _period_key(period_end) -> str:
    """Return YYYY-MM-DD for period strings stored as MM/DD/YYYY or YYYY-MM-DD."""
    if isinstance(period_end, datetime):
        return period_end.date().isoformat()
    if isinstance(period_end, date):
        return period_end.isoformat()

    s = str(period_end or "").strip()
    if not s:
        return ""

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass

    return s.replace("/", "-")


def _latest_pdf_items(user_doc: dict) -> list[dict]:
    last_pdf = (user_doc or {}).get("last_pdf")
    if isinstance(last_pdf, dict) and (last_pdf.get("gridfs_id") or last_pdf.get("path")):
        return [last_pdf]
    return []


def _latest_pdf_matches_period(user_doc: dict, period_end) -> bool:
    latest = _latest_pdf_items(user_doc)
    if not latest:
        return False
    return _period_key(latest[0].get("period_end")) == _period_key(period_end)


# ── PDF name helpers ──────────────────────────────────────────────────────────
def _validation_display_name(period_end: str) -> str:
    """
    Converts any stored period_end string into the display label:
      '03/06/2026' or '03-06-2026' or '2026-03-06'  →  'Payroll Validation File-03/06/2026'
    """
    s = (period_end or "").strip()
    # Normalise separators to slashes
    s = s.replace("-", "/")
    parts = s.split("/")
    # Handle YYYY/MM/DD → MM/DD/YYYY
    if len(parts) == 3 and len(parts[0]) == 4:
        s = f"{parts[1]}/{parts[2]}/{parts[0]}"
    return f"Payroll Validation File-{s}" if s else "Payroll Validation File"


def _validation_download_name(period_end: str) -> str:
    """
    Filesystem-safe download filename:
      '03/06/2026' → 'Payroll Validation File-03-06-2026.pdf'
    """
    s = (period_end or "").strip().replace("/", "-")
    parts = s.split("-")
    # YYYY-MM-DD → MM-DD-YYYY
    if len(parts) == 3 and len(parts[0]) == 4:
        s = f"{parts[1]}-{parts[2]}-{parts[0]}"
    return f"Payroll Validation File-{s}.pdf" if s else "Payroll Validation File.pdf"


# ── Misc helpers ──────────────────────────────────────────────────────────────
def _norm_username(u: str) -> str:
    return (u or "").strip().lower()

def _hash_pw(pw: str) -> str:
    return hashlib.sha256((pw or "").encode("utf-8")).hexdigest()

def _fmt_ts(x):
    try:
        if x is None or x == "":
            return ""
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(x)))
    except Exception:
        return ""

def _friendly_error(err: str | None) -> str:
    if not err:
        return "Something went wrong. Please try again."
    msg        = str(err).strip()
    first_line = msg.splitlines()[0].strip()
    low        = msg.lower()

    if "salondata_login_bad_password" in low:
        return "SalonData login failed. The saved password looks wrong. Update your SalonData password and try again."
    if "salondata_login_bad_username" in low:
        return "SalonData login failed. Ask an admin to confirm the SalonData username for this account."
    if "heartland_login_bad_password" in low or "heartland_login_failed" in low:
        return "Heartland login failed. Update your Heartland password and try again."
    if "heartland_login_bad_username" in low:
        return "Heartland login failed. Ask an admin to confirm the Heartland username for this account."

    if "winerror 5" in low or "access is denied" in low or "permissionerror" in low:
        return (
            "Windows blocked access to a local browser or payroll file. "
            "Close extra Streamlit/Python windows and try again. If it keeps happening, restart the app."
        )
    if "traceback" in low or "file \"" in low or "playwright" in low or "locator" in low:
        if "salondata" in low:
            return "SalonData could not complete the request. Update your SalonData password and try again."
        if "heartland" in low:
            return "Heartland could not complete the request. Update your Heartland password or complete MFA and try again."
        return "The automation hit a website error. Please try again."
    if "timeout" in low or "timed out" in low:
        return "The website took too long to respond. Try again in a few minutes."
    if "cancelled because the user signed out" in low:
        return "The run was stopped because the account changed. Start a fresh run."
    if first_line.lower().startswith(("runtimeerror", "exception", "error refreshing", "calledprocesserror")):
        return "Something went wrong during payroll processing. Please try again."

    if "missing salondata credentials" in low:
        return "SalonData is not connected. Complete Setup with your SalonData username and password."
    if "missing heartland credentials" in low:
        return "Heartland is not connected. Complete Setup with your Heartland username and password."
    if "salondata" in low and ("invalid" in low or "incorrect" in low) and "password" in low:
        return "SalonData login failed — incorrect password. Update your SalonData password and try again."
    if "heartland" in low and ("invalid" in low or "incorrect" in low) and "password" in low:
        return "Heartland login failed — incorrect password. Update your Heartland password and try again."
    if "heartland mfa code was rejected" in low:
        return "Heartland MFA code was rejected. Start a fresh run and enter a new 6-digit code from your authenticator app."
    if "mfa" in low and ("code" in low or "otp" in low):
        return "Waiting for Heartland MFA. Enter the code below and click Submit MFA."
    if "employee" in low and "report" in low:
        return "Could not download the Heartland Employee ID report. Contact admin to confirm the report selection."
    if "pdf" in low and ("not found" in low or "missing" in low or "load" in low):
        return "A required PDF/report could not be loaded. Try again or contact admin."

    return first_line[:220]


def derive_status_view(
    *,
    payroll_stale: bool = False,
    readiness_stale: bool = False,
    payroll_running: bool = False,
    readiness_running: bool = False,
    payroll_done: bool = False,
    p_state: str = "",
    p_error: str | None = None,
    pdf_error: str | None = None,
    r_state: str = "",
    r_error: str | None = None,
    r_missing=None,
    r_csv: str | None = None,
    mfa_status: str = "",
    mfa_flow: str = "",
    mfa_error: str | None = None,
    readiness_substate: str = "",
    mfa_thank_you: bool = False,
    mfa_submitted_local: bool = False,
) -> tuple[str, str, str]:
    p_state = str(p_state or "").strip().lower()
    r_state = str(r_state or "").strip().lower()
    mfa_status = str(mfa_status or "").strip().lower()
    mfa_flow = str(mfa_flow or "").strip().lower()
    readiness_substate = str(readiness_substate or "").strip().lower()
    r_missing = r_missing or []
    payroll_mfa = mfa_flow == "payroll"
    readiness_mfa = mfa_flow == "readiness"

    if payroll_stale:
        return ("error", "Payroll timed out. Start a fresh run or sign out and back in.", "")
    if readiness_stale:
        return ("error", "Readiness check timed out. Click Check Payroll Readiness to start fresh.", "")
    if p_state == "failed" or (p_error and p_state != "completed"):
        return ("error", f"Payroll failed: {_friendly_error(p_error)}", "")
    if r_state == "failed":
        return ("error", _friendly_error(r_error) or "Readiness check failed.", "")

    payroll_active_states = {"running", "awaiting_mfa", "mfa_submitted", "mfa_accepted", "post_mfa_running", "generating_pdf"}
    if payroll_running or p_state in payroll_active_states:
        if p_state == "generating_pdf":
            return ("info", "Payroll uploaded. Creating validation PDF...", "")
        if payroll_mfa and mfa_status == "rejected":
            return ("error", _friendly_error(mfa_error) or "Heartland rejected that code. Request a fresh code and try again.", "")
        if payroll_mfa and mfa_status == "submitted":
            return ("info", "MFA submitted. Waiting for Heartland to verify it.", "")
        if payroll_mfa and mfa_status == "accepted":
            return ("success", "MFA accepted. Loading Heartland account.", "")
        if payroll_mfa and mfa_status == "post_mfa_running":
            return ("info", "Heartland opened. Finishing payroll setup.", "")
        if (payroll_mfa and mfa_status == "awaiting_mfa") or p_state == "awaiting_mfa":
            return ("warning", "Enter your Heartland MFA code.", "")
        if mfa_thank_you:
            return ("success", "Thank you - MFA received. Finishing up...", "")
        if mfa_submitted_local:
            return ("info", "Finishing execution - uploading to Heartland...", "")
        return ("info", "Executing payroll...", "")

    if readiness_running or r_state in {"running", "syncing_keys"}:
        if readiness_mfa and mfa_status == "rejected":
            return ("error", _friendly_error(mfa_error) or "Heartland rejected that code. Request a fresh code and try again.", "")
        if r_state == "running":
            return ("info", "Checking payroll readiness...", "")
        if r_state == "syncing_keys":
            caption = ("New employees: " + ", ".join(r_missing)) if r_missing else ""
            if mfa_thank_you:
                return ("success", "Thank you - MFA received. Finishing sync...", caption)
            if mfa_submitted_local:
                return ("info", "Finishing sync - importing keys from Heartland...", caption)
            if readiness_mfa and mfa_status in {"awaiting_mfa", "submitted", "accepted", "post_mfa_running"}:
                if mfa_status == "submitted":
                    return ("info", "MFA submitted. Waiting for Heartland to verify it.", caption)
                if mfa_status == "accepted":
                    return ("success", "MFA accepted. Loading Heartland account.", caption)
                if mfa_status == "post_mfa_running":
                    return ("info", "Heartland opened. Finishing readiness check.", caption)
                return ("warning", "Enter your Heartland MFA code.", caption)
            if readiness_substate == "awaiting_mfa":
                return ("warning", "Enter your Heartland MFA code.", caption)
            n = len(r_missing or [])
            return ("warning", f"Found {n} new employee{'s' if n != 1 else ''} - heading to Heartland to fetch IDs...", caption)

    if r_state == "ready":
        return ("success", "Your payroll is ready to run.", f"Payroll CSV: {r_csv}" if r_csv else "")
    if r_state == "not_ready":
        return ("error", _friendly_error(r_error) or "Payroll is not ready.", ("Missing keys: " + ", ".join(r_missing)) if r_missing else "")

    if payroll_done:
        if p_state == "failed" or (p_error and p_state != "completed"):
            return ("error", f"Payroll failed: {_friendly_error(p_error)}", "")
        if pdf_error:
            return ("warning", "Payroll uploaded successfully. Validation PDF needs attention.", "")
        return ("success", "Payroll successfully executed.", "")

    return ("info", "Click Check Payroll Readiness first, then Execute Payroll.", "")


def _safe_check_payroll_ready(username: str, *, dry_run: bool) -> dict:
    try:
        out = check_payroll_ready_for_user(username, dry_run=dry_run) or {}
        if out.get("error"):
            out["error"] = _friendly_error(out.get("error"))
        return out
    except Exception as e:
        return {"ready": False, "missing_keys": [], "csv_path": None, "needs_sync": None, "error": _friendly_error(str(e))}


# ── Mongo helpers ─────────────────────────────────────────────────────────────
def _get_collection(client, name: str):
    col = client[MONGO_DB][name]
    if name == MONGO_USERS:
        try:
            col.create_index("username", unique=True)
        except Exception:
            pass
    return col

def _mongo_get_user(col, username: str):
    return col.find_one({"username": _norm_username(username)})

def _mongo_upsert_username_only(col, username: str):
    u = _norm_username(username)
    return col.find_one_and_update(
        {"username": u},
        {"$setOnInsert": {
            "username": u,
            "created_at": _now(),
            "last_login_at": None,
            "profile_completed": False,
            "enabled": True,
            "role": "user",
            "org_id": DEFAULT_ORG_ID,
            "integrations": {"salondata": {}, "heartland": {}},
            "must_change_password": False,
        }},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )

def _mongo_set_password_if_empty(col, username: str, password: str):
    u   = _norm_username(username)
    res = col.update_one(
        {"username": u, "password_hash": {"$exists": False}},
        {"$set": {"password_hash": _hash_pw(password)}},
    )
    return res.modified_count == 1

def _mongo_verify_password(col, username: str, password: str):
    user = _mongo_get_user(col, username)
    if not user or "password_hash" not in user:
        return False, user
    return (user["password_hash"] == _hash_pw(password), user)

def _must_change_password(user_doc: dict | None) -> bool:
    return bool((user_doc or {}).get("must_change_password", False))

def _mongo_set_password_force(col, username: str, new_password: str):
    col.update_one(
        {"username": _norm_username(username)},
        {"$set": {
            "password_hash": _hash_pw(new_password),
            "must_change_password": False,
            "password_changed_at": _now(),
        }},
    )

def _is_disabled(user_doc: dict | None) -> bool:
    if not user_doc:
        return True
    if user_doc.get("deleted_at"):
        return True
    return not bool(user_doc.get("enabled", True))

def _is_admin(user_doc: dict | None) -> bool:
    return str((user_doc or {}).get("role") or "").lower().strip() == "admin"

def _mongo_admin_create_user(users_col, username: str, *, role: str = "user", enabled: bool = True, temp_password: str | None = None):
    u = _norm_username(username)
    if not u:
        raise ValueError("username is required")
    doc = {
        "username": u,
        "created_at": _now(),
        "last_login_at": None,
        "profile_completed": False,
        "enabled": bool(enabled),
        "role": (role or "user").lower().strip(),
        "org_id": DEFAULT_ORG_ID,
        "integrations": {"salondata": {}, "heartland": {}},
        "must_change_password": bool(temp_password),
        "temp_password_set_at": _now() if temp_password else None,
    }
    if temp_password:
        doc["password_hash"] = _hash_pw(temp_password)
    users_col.update_one({"username": u}, {"$setOnInsert": doc}, upsert=True)
    sets = {"enabled": bool(enabled), "role": (role or "user").lower().strip()}
    if temp_password:
        sets.update({"password_hash": _hash_pw(temp_password), "must_change_password": True, "temp_password_set_at": _now()})
    users_col.update_one({"username": u}, {"$set": sets})

def _mongo_admin_set_enabled(users_col, username: str, enabled: bool, reason: str | None = None):
    users_col.update_one(
        {"username": _norm_username(username)},
        {"$set": {
            "enabled": bool(enabled),
            "disabled_reason": (reason or "").strip() if not enabled else None,
            "disabled_at":  _now() if not enabled else None,
            "enabled_at":   _now() if enabled else None,
        }},
    )

def _mongo_admin_soft_delete(users_col, username: str):
    users_col.update_one(
        {"username": _norm_username(username)},
        {"$set": {"enabled": False, "deleted_at": _now()}},
    )

def _mongo_admin_reset_portal_password(users_col, username: str):
    users_col.update_one({"username": _norm_username(username)}, {"$unset": {"password_hash": ""}})

def _mongo_seed_admin_if_needed(col):
    if not SEED_DEFAULT_ADMIN:
        return
    if col.estimated_document_count() == 0:
        try:
            col.insert_one({
                "username":      _norm_username(DEFAULT_ADMIN["username"]),
                "password_hash": _hash_pw(DEFAULT_ADMIN["password"]),
                "created_at":    _now(),
                "last_login_at": None,
                "profile_completed": False,
                "enabled": True,
                "role": "admin",
                "org_id": DEFAULT_ORG_ID,
                "integrations": {"salondata": {}, "heartland": {}},
                "must_change_password": False,
            })
        except DuplicateKeyError:
            pass

def _mongo_log_login_attempt(login_events_col, username: str, password: str | None, success: bool):
    try:
        login_events_col.insert_one({
            "username":               _norm_username(username),
            "password_hash_provided": _hash_pw(password) if password else None,
            "success": bool(success),
            "ts":      _now(),
            "app":     "Payroll Portal",
        })
    except Exception:
        pass

def _has_integration_creds(u: dict, key: str) -> bool:
    integ = (u or {}).get("integrations", {}).get(key, {}) or {}
    return bool((integ.get("username") or "").strip()) and bool((integ.get("password_enc") or "").strip())


def _integration_creds_for_display(u: dict, key: str) -> tuple[str, str]:
    integ = (u or {}).get("integrations", {}).get(key, {}) or {}
    if not isinstance(integ, dict):
        integ = {}
    vendor_username = str(integ.get("username") or "").strip()
    username_token = str(integ.get("username_enc") or "").strip()
    token = str(integ.get("password_enc") or "").strip()

    if not (vendor_username or username_token or token):
        vendor_block = (u or {}).get("vendors", {}).get(key, {}) or {}
        if isinstance(vendor_block, dict):
            vendor_username = str(vendor_block.get("username") or "").strip()
            username_token = str(vendor_block.get("username_enc") or "").strip()
            token = str(vendor_block.get("password_enc") or "").strip()

    if not vendor_username and username_token:
        try:
            vendor_username = decrypt_str(username_token)
        except Exception:
            vendor_username = ""
    if not token:
        return vendor_username, ""
    try:
        return vendor_username, decrypt_str(token)
    except Exception:
        return vendor_username, ""


def _save_creds_once(col, username: str, provider: str, u: str, p: str) -> bool:
    uname = _norm_username(username)
    res   = col.update_one(
        {"username": uname, "$or": [
            {f"integrations.{provider}.username":     {"$in": [None, ""]}},
            {f"integrations.{provider}.password_enc": {"$in": [None, ""]}},
        ]},
        {"$set": {
            f"integrations.{provider}.username":     (u or "").strip(),
            f"integrations.{provider}.password_enc": encrypt_str(p or ""),
            f"integrations.{provider}.saved_at":     _now(),
        }},
    )
    return res.modified_count == 1

def _update_integration_password(col, username: str, provider: str, new_password: str) -> bool:
    uname = _norm_username(username)
    new_password = (new_password or "").strip()
    if not new_password:
        return False
    existing = col.find_one({"username": uname}, {f"integrations.{provider}.username": 1, "_id": 0}) or {}
    integ    = (existing.get("integrations") or {}).get(provider) or {}
    if not (integ.get("username") or "").strip():
        return False
    res = col.update_one(
        {"username": uname},
        {"$set": {
            f"integrations.{provider}.password_enc":        encrypt_str(new_password),
            f"integrations.{provider}.password_updated_at": _now(),
        }},
    )
    return res.modified_count == 1


# ── Readiness state ───────────────────────────────────────────────────────────
def _set_readiness_status(users_col, username: str, state: str, *, error=None, missing_keys=None, csv_path=None, needs_sync=None, run_id=None):
    users_col.update_one(
        {"username": _norm_username(username)},
        {"$set": {"readiness_status": {
            "state":        state,
            "run_id":       run_id,
            "session_id":   ss.get("portal_session_id"),
            "error":        error,
            "missing_keys": missing_keys or [],
            "csv_path":     csv_path,
            "needs_sync":   needs_sync,
            "updated_at":   _now(),
        }}},
    )

def _clear_readiness_state(users_col=None, username: str | None = None):
    ss.readiness_thread_started = False
    ss.readiness_thread         = None
    ss.readiness_thread_user    = None
    if users_col is not None and username:
        users_col.update_one({"username": _norm_username(username)}, {"$unset": {"readiness_status": ""}})

def _start_readiness_thread(users_col, username: str, period_end_date, run_id: str):
    """
    Phase 1: dry_run=True (fast, no browser)
    Phase 2: if keys missing → dry_run=False (Heartland sync, waits for MFA in Mongo)
    """
    users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})

    def _worker():
        try:
            _set_readiness_status(users_col, username, "running", run_id=run_id)

            pre = check_payroll_ready_for_user(username, dry_run=True, period_end_date=period_end_date, run_id=run_id)

            if pre.get("ready") and not (pre.get("missing_keys") or []):
                _set_readiness_status(users_col, username, "ready",
                                      run_id=run_id,
                                      csv_path=pre.get("csv_path"), needs_sync=False)
                users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})
                return

            missing = pre.get("missing_keys") or []
            _set_readiness_status(users_col, username, "syncing_keys",
                                  run_id=run_id,
                                  missing_keys=missing, csv_path=pre.get("csv_path"), needs_sync=True)

            users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})

            full = check_payroll_ready_for_user(username, dry_run=False, period_end_date=period_end_date, run_id=run_id)

            if full.get("ready") and not (full.get("missing_keys") or []):
                _set_readiness_status(users_col, username, "ready",
                                      run_id=run_id,
                                      csv_path=full.get("csv_path"), needs_sync=bool(full.get("needs_sync")))
                users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})
                return

            missing2 = full.get("missing_keys") or []
            _set_readiness_status(users_col, username, "not_ready",
                                  run_id=run_id,
                                  error=_friendly_error(full.get("error") or "Payroll is not ready."),
                                  missing_keys=missing2, csv_path=full.get("csv_path"), needs_sync=True)
            users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})

        except Exception as e:
            _set_readiness_status(users_col, username, "failed", error=_friendly_error(str(e)), run_id=run_id)
            users_col.update_one({"username": _norm_username(username)}, {"$unset": {"mfa": ""}})

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    ss.readiness_thread         = t
    ss.readiness_thread_user    = _norm_username(username)
    ss.readiness_run_id         = run_id
    ss.readiness_thread_started = True


# ── Connect Mongo ─────────────────────────────────────────────────────────────
try:
    client       = get_mongo_client()
    users        = _get_collection(client, MONGO_USERS)
    login_events = _get_collection(client, LOGIN_EVENTS)
    _mongo_seed_admin_if_needed(users)
except Exception as e:
    st.error(f"❌ Could not connect to MongoDB: {e}")
    st.stop()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE HEADER
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("<h2 style='margin-top:0'>💈 Payroll Portal</h2>", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    if ss.auth_user:
        st.write(f"Signed in as **{ss.auth_user}**")
        if st.button("Sign out", use_container_width=True, key="btn_signout"):
            old_user = ss.auth_user
            _reset_user_backend_state(users, old_user)
            ss.auth_user              = None
            ss.onboarding_mode        = False
            _reset_local_run_state()
            st.rerun()
    else:
        st.caption("Sign in to continue.")


# ═════════════════════════════════════════════════════════════════════════════
#  LOGIN  — native HTML form so Chrome shows credential picker on username click
# ═════════════════════════════════════════════════════════════════════════════
if not ss.auth_user:
    st.subheader("Sign in")
    ss.setdefault("login_error", "")

    if ss.login_error:
        st.error(ss.login_error)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input(
            "Username",
            placeholder="you@example.com",
            autocomplete="username",
            key="login_username",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your portal password",
            autocomplete="current-password",
            key="login_password",
        )
        submitted = st.form_submit_button("Continue", use_container_width=True)

    if submitted:
        username = username.strip()
        ss.login_error = ""

        if not username:
            ss.login_error = "Please enter your username."
            st.rerun()

        if not password:
            ss.login_error = "Please enter your password."
            st.rerun()

        user = _mongo_get_user(users, username)

        if not user:
            if not ALLOW_SELF_SIGNUP:
                _mongo_log_login_attempt(login_events, username, password, success=False)
                ss.login_error = "Account not found. Contact your admin to request access."
                st.rerun()
            user = _mongo_upsert_username_only(users, username)

        if _is_disabled(user):
            _mongo_log_login_attempt(login_events, username, password, success=False)
            ss.login_error = "Your account is disabled. Contact your admin."
            st.rerun()

        ok, _ = _mongo_verify_password(users, username, password)
        if not ok:
            _mongo_log_login_attempt(login_events, username, password, success=False)
            ss.login_error = "Incorrect password."
            st.rerun()

        ss.auth_user = user["username"]
        ss.login_error = ""
        _reset_user_backend_state(users, ss.auth_user)
        _reset_local_run_state()
        users.update_one({"username": ss.auth_user}, {"$set": {"last_login_at": _now()}})
        _mongo_log_login_attempt(login_events, username, password, success=True)
        st.rerun()

    st.stop()

    import os as _os, tempfile as _tempfile
    import streamlit.components.v1 as _cv1

    # A real <form> parsed at page-load is the only way Chrome shows the
    # credential picker on the username field (matching Auris Payroll behaviour).
    # st.components.v1.declare_component renders a full iframe with its own DOM
    # so Chrome treats it as a proper login form.
    _COMP_DIR = _os.path.join(_tempfile.gettempdir(), "payroll_login_comp_v4")
    _os.makedirs(_COMP_DIR, exist_ok=True)
    _COMP_HTML_PATH = _os.path.join(_COMP_DIR, "index.html")

    _COMP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }

  /* ── Light mode (Streamlit default) ── */
  html, body {
    background: #ffffff;
    color: #31333f;
    min-height: 260px;
  }
  form {
    width: min(100%, 520px);
  }
  label {
    display: block;
    font-size: 0.875rem;
    color: #31333f;
    margin: 18px 0 7px;
    font-weight: 600;
  }
  input {
    width: 100%;
    min-height: 44px;
    padding: 10px 12px;
    background: #ffffff;
    border: 1px solid #9ca3af;
    border-radius: 6px;
    color: #31333f;
    font-size: 1rem;
    outline: none;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  input::placeholder { color: #6b7280; }

  /* ── Dark mode ── */
  @media (prefers-color-scheme: dark) {
    html, body { background: #0e1117; color: #fafafa; }
    label { color: #fafafa; }
    input {
      background: #171b24;
      border-color: #6b7280;
      color: #fafafa;
    }
    input::placeholder { color: rgba(250,250,250,0.68); }
  }

  body {
    font-family: "Source Sans Pro", -apple-system, sans-serif;
    padding: 4px 2px 16px;
  }
  label:first-of-type { margin-top: 0; }
  input:focus {
    border-color: #ff4b4b;
    box-shadow: 0 0 0 2px rgba(255,75,75,0.25);
  }
  .err {
    color: #ff4b4b;
    font-size: 0.82rem;
    margin-top: 10px;
    padding: 6px 10px;
    background: rgba(255,75,75,0.12);
    border-radius: 4px;
    display: none;
  }
  .err.visible { display: block; }
  button {
    margin-top: 18px;
    width: 100%;
    min-height: 44px;
    padding: 10px;
    background: #ff4b4b;
    color: white;
    border: none;
    border-radius: 6px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s;
    letter-spacing: 0.01em;
  }
  button:hover:not(:disabled) { background: #e03c3c; }
  button:disabled { opacity: 0.55; cursor: default; }
</style>
</head>
<body>
<form id="f" method="post" action="#">
  <label for="u">Username</label>
  <input id="u" name="username" type="email"
         autocomplete="username"
         placeholder="you@example.com" required autofocus />
  <label for="p">Password</label>
  <input id="p" name="password" type="password"
         autocomplete="current-password"
         placeholder="Enter your portal password" required />
  <div class="err" id="err"></div>
  <button type="submit" id="btn">Continue</button>
</form>
<script>
  function post(msg) {
    window.parent.postMessage(Object.assign({isStreamlitMessage: true}, msg), "*");
  }

  function resize() {
    post({type: "streamlit:setFrameHeight", height: document.body.scrollHeight + 4});
  }

  post({type: "streamlit:componentReady", apiVersion: 1});
  resize();

  document.getElementById("f").addEventListener("submit", function(e) {
    e.preventDefault();
    var u = document.getElementById("u").value.trim();
    var p = document.getElementById("p").value;
    var errEl = document.getElementById("err");
    if (!u || !p) {
      errEl.textContent = "Please fill in both fields.";
      errEl.className = "err visible";
      resize();
      return;
    }
    errEl.className = "err";
    document.getElementById("btn").disabled = true;
    document.getElementById("btn").textContent = "Signing in…";
    post({type: "streamlit:setComponentValue", value: {username: u, password: p, ts: Date.now()}});
  });

  window.addEventListener("message", function(ev) {
    if (!ev.data || ev.data.type !== "streamlit:render") return;
    var args = ev.data.args || {};
    var errEl = document.getElementById("err");
    if (args.error) {
      errEl.textContent = args.error;
      errEl.className = "err visible";
      document.getElementById("btn").disabled = false;
      document.getElementById("btn").textContent = "Continue";
      resize();
    } else {
      errEl.className = "err";
    }
  });
</script>
</body>
</html>"""

    with open(_COMP_HTML_PATH, "w", encoding="utf-8") as _f:
        _f.write(_COMP_HTML)

    _login_component = _cv1.declare_component("payroll_login_v4", path=_COMP_DIR)

    st.subheader("Sign in")
    ss.setdefault("login_error", "")
    result = _login_component(error=ss.login_error, key="login_comp", height=320)

    # The component persists its last submitted value across every rerun, so we
    # guard with a timestamp: only process a submission we haven't seen before.
    _result_ts = int((result or {}).get("ts") or 0)
    if result and result.get("username") and _result_ts > ss.last_login_ts:
        ss.last_login_ts = _result_ts   # mark as handled immediately — prevents replay loop

        username = result["username"].strip()
        password = result.get("password") or ""
        ss.login_error = ""

        user = _mongo_get_user(users, username)

        if not user:
            if not ALLOW_SELF_SIGNUP:
                _mongo_log_login_attempt(login_events, username, password, success=False)
                ss.login_error = "Account not found. Contact your admin to request access."
                st.rerun()
            user = _mongo_upsert_username_only(users, username)

        if _is_disabled(user):
            _mongo_log_login_attempt(login_events, username, password, success=False)
            ss.login_error = "Your account is disabled. Contact your admin."
            st.rerun()

        if not password:
            ss.login_error = "Please enter your password."
            st.rerun()

        ok, _ = _mongo_verify_password(users, username, password)
        if not ok:
            _mongo_log_login_attempt(login_events, username, password, success=False)
            ss.login_error = "Incorrect password."
            st.rerun()

        ss.auth_user = user["username"]
        ss.login_error = ""
        users.update_one({"username": ss.auth_user}, {"$set": {"last_login_at": _now()}})
        _clear_readiness_state(users, ss.auth_user)
        _mongo_log_login_attempt(login_events, username, password, success=True)
        st.rerun()

    st.stop()

# ── Load user record ──────────────────────────────────────────────────────────
user_rec = _mongo_get_user(users, ss.auth_user)
if not user_rec:
    st.error("Your account record could not be found. Please contact your admin.")
    st.stop()

if _is_disabled(user_rec):
    st.error("Your account is disabled. Please contact your admin.")
    st.stop()


# ── Navigation ────────────────────────────────────────────────────────────────
menu = "Payroll"
with st.sidebar:
    if _is_admin(user_rec):
        menu = st.radio("Menu", ["Payroll", "Admin"], index=0, key="nav_menu")


# ═════════════════════════════════════════════════════════════════════════════
#  ADMIN PAGE
# ═════════════════════════════════════════════════════════════════════════════
if menu == "Admin":
    st.subheader("🔐 Admin")
    render_tenant_profile_admin(users)

    # ── Account list ──────────────────────────────────────────────────────────
    st.markdown("### Accounts")
    docs = list(users.find({}, {"_id": 0, "password_hash": 0, "integrations": 0}))
    if docs:
        dfu = pd.DataFrame(docs)
        ts_cols = ["created_at", "last_login_at", "disabled_at", "enabled_at", "temp_password_set_at", "password_changed_at"]
        for c in ts_cols:
            if c in dfu.columns:
                dfu[c] = dfu[c].apply(_fmt_ts)

        q = st.text_input("Filter by username", placeholder="type to filter…", key="adm_list_search")
        if q.strip() and "username" in dfu.columns:
            dfu = dfu[dfu["username"].astype(str).str.contains(q.strip().lower(), case=False, na=False)]

        show_cols = [c for c in [
            "username", "enabled", "role", "profile_completed", "must_change_password",
            "disabled_reason", "created_at", "last_login_at",
        ] if c in dfu.columns]
        st.dataframe(dfu[show_cols] if show_cols else dfu, use_container_width=True, hide_index=True)
    else:
        st.info("No accounts found.")

    st.divider()

    # ── Create user ───────────────────────────────────────────────────────────
    st.markdown("### Create user")
    with st.form("admin_create"):
        new_u    = st.text_input("Username",          placeholder="user@example.com", key="adm_create_user")
        new_role = st.selectbox("Role", ["user", "admin"], index=0,                   key="adm_create_role")
        enabled  = st.checkbox("Enabled", value=True,                                 key="adm_create_enabled")
        temp_pw  = st.text_input("Temporary password (user must change on first login)",
                                 type="password",                                     key="adm_create_temp_pw")
        create   = st.form_submit_button("Create / Update", type="primary", use_container_width=True)

    if create:
        if not new_u.strip():
            st.error("Username is required.")
        elif not temp_pw.strip():
            st.error("A temporary password is required.")
        else:
            _mongo_admin_create_user(users, new_u, role=new_role, enabled=enabled, temp_password=temp_pw)
            st.success("User created. They'll be prompted to set a new password on first login.")
            st.rerun()

    st.divider()

    # ── Enable / Disable / Delete ─────────────────────────────────────────────
    st.markdown("### Manage account")
    usernames_all = sorted([d.get("username", "") for d in docs if (d.get("username") or "").strip()])
    find_user = st.text_input("Search", placeholder="type part of username…", key="adm_target_search")
    filtered  = [u for u in usernames_all if find_user.strip().lower() in u.lower()] if find_user.strip() else usernames_all

    target = st.selectbox("Select account", [""] + filtered, index=0, key="adm_target_select")
    reason = st.text_input("Disable reason (optional)", placeholder="e.g. Non-payment", key="adm_disable_reason")

    c1, c2 = st.columns(2)
    if c1.button("Enable",  use_container_width=True, key="adm_enable_btn"):
        if not target:
            st.error("Select an account first.")
        else:
            _mongo_admin_set_enabled(users, target, True)
            st.success(f"Enabled: {target}")
            st.rerun()

    if c2.button("Disable", use_container_width=True, key="adm_disable_btn"):
        if not target:
            st.error("Select an account first.")
        else:
            _mongo_admin_set_enabled(users, target, False, reason=reason)
            st.warning(f"Disabled: {target}")
            st.rerun()

    c3, c4 = st.columns(2)
    if c3.button("Soft delete", use_container_width=True, key="adm_soft_delete_btn"):
        if not target:
            st.error("Select an account first.")
        elif target == ss.auth_user:
            st.error("You cannot delete your own admin account.")
        else:
            _mongo_admin_soft_delete(users, target)
            st.success(f"Deleted: {target}")
            st.rerun()

    if c4.button("Reset portal password", use_container_width=True, key="adm_reset_pw_btn"):
        if not target:
            st.error("Select an account first.")
        else:
            _mongo_admin_reset_portal_password(users, target)
            st.success("Portal password cleared. User will set a new one on next login.")
            st.rerun()

    st.divider()
    st.info(
        "Employee keys are synced automatically from Heartland during the readiness check — "
        "no manual management needed."
    )
    st.stop()


# ═════════════════════════════════════════════════════════════════════════════
#  SETUP / ONBOARDING
# ═════════════════════════════════════════════════════════════════════════════
user_rec     = _mongo_get_user(users, ss.auth_user) or {}
sd_missing   = not _has_integration_creds(user_rec, "salondata")
hl_missing   = not _has_integration_creds(user_rec, "heartland")
must_change_pw = _must_change_password(user_rec)
needs_setup  = sd_missing or hl_missing or must_change_pw

if ss.onboarding_mode or not user_rec.get("profile_completed") or needs_setup:
    if must_change_pw:
        st.warning("⚠️ Your account was set up with a temporary password. Please choose a new password before continuing.")
    else:
        st.info("Connect your external accounts below. Credentials are saved once and never overwritten.")

    with st.form("setup"):
        new_pw1 = new_pw2 = ""
        if must_change_pw:
            st.subheader("Set new portal password")
            new_pw1 = st.text_input("New password",     type="password", key="setup_new_pw1")
            new_pw2 = st.text_input("Confirm password", type="password", key="setup_new_pw2")
            st.caption("Your admin will not be able to see this password.")
            st.divider()

        c1, c2 = st.columns(2)

        with c1:
            st.subheader("SalonData")
            if sd_missing:
                sd_user = st.text_input("Username", key="setup_sd_user")
                sd_pass = st.text_input("Password", type="password", key="setup_sd_pass")
            else:
                st.success("Connected ✅")
                sd_user = sd_pass = ""

        with c2:
            st.subheader("Heartland")
            if hl_missing:
                hl_user = st.text_input("Username", key="setup_hl_user")
                hl_pass = st.text_input("Password", type="password", key="setup_hl_pass")
            else:
                st.success("Connected ✅")
                hl_user = hl_pass = ""

        agree = st.checkbox("I confirm the credentials above are correct.", value=False, key="setup_agree")
        done  = st.form_submit_button("Save & Continue", type="primary", use_container_width=True)

    if done:
        if must_change_pw:
            if not new_pw1.strip() or not new_pw2.strip():
                st.error("Please enter and confirm your new portal password.")
                st.stop()
            if new_pw1 != new_pw2:
                st.error("Passwords do not match.")
                st.stop()
            if len(new_pw1.strip()) < 8:
                st.error("Password must be at least 8 characters.")
                st.stop()

        creds_incomplete = (
            (sd_missing and (not sd_user.strip() or not sd_pass.strip())) or
            (hl_missing and (not hl_user.strip() or not hl_pass.strip()))
        )
        if creds_incomplete or ((sd_missing or hl_missing) and not agree):
            st.error("Please fill in all required fields and check the confirmation box.")
            st.stop()

        if must_change_pw:
            _mongo_set_password_force(users, ss.auth_user, new_pw1.strip())
        if sd_missing:
            _save_creds_once(users, ss.auth_user, "salondata", sd_user, sd_pass)
        if hl_missing:
            _save_creds_once(users, ss.auth_user, "heartland", hl_user, hl_pass)

        updated = _mongo_get_user(users, ss.auth_user) or {}
        if _has_integration_creds(updated, "salondata") and _has_integration_creds(updated, "heartland") \
                and not _must_change_password(updated) and not updated.get("profile_completed"):
            users.update_one({"username": ss.auth_user}, {"$set": {"profile_completed": True}})

        ss.onboarding_mode = False
        st.success("Setup complete!")
        st.rerun()

    st.stop()


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN PAYROLL PAGE
# ═════════════════════════════════════════════════════════════════════════════
user_rec = _mongo_get_user(users, ss.auth_user) or {}

st.markdown(
    """
    <style>
      .payroll-shell{border:1px solid rgba(128,132,149,.22);border-radius:8px;padding:16px 18px;margin:0 0 16px;background:rgba(128,132,149,.055)}
      .payroll-topline{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
      .payroll-title{font-size:1.35rem;font-weight:720;line-height:1.2}
      .payroll-subtle{color:rgba(128,132,149,.96);font-size:.92rem;margin-top:4px}
      .payroll-badges{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}
      .payroll-badge{border:1px solid rgba(128,132,149,.25);border-radius:999px;padding:5px 9px;font-size:.82rem;font-weight:650;white-space:nowrap}
      .payroll-badge.ok{color:#0f7a3d;background:rgba(16,185,129,.12)}
      .payroll-badge.bad{color:#b42318;background:rgba(244,63,94,.12)}
      .status-card{border:1px solid rgba(128,132,149,.24);border-left-width:5px;border-radius:8px;padding:14px 16px;margin:10px 0 14px;background:rgba(128,132,149,.06)}
      .status-card.info{border-left-color:#2563eb}.status-card.success{border-left-color:#16a34a}.status-card.warning{border-left-color:#d97706}.status-card.error{border-left-color:#dc2626}
      .status-title{font-size:1.02rem;font-weight:720}.status-caption{color:rgba(128,132,149,.98);font-size:.9rem;margin-top:6px}
      .workflow-panel{border:1px solid rgba(128,132,149,.22);border-radius:8px;padding:10px 12px;margin:8px 0 14px;background:rgba(128,132,149,.035)}
      .workflow-panel-title{font-size:.78rem;font-weight:760;color:rgba(88,93,112,.92);margin-bottom:8px;text-transform:uppercase;letter-spacing:.02em}
      .workflow-tracker{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap}
      .workflow-step{display:flex;align-items:center;gap:8px;min-height:34px;padding:7px 10px;border:1px solid rgba(128,132,149,.22);border-radius:8px;background:#fff;color:#3f4352;flex:1 1 145px}
      .workflow-step.done{border-color:rgba(22,163,74,.28);background:rgba(22,163,74,.08);color:#166534}
      .workflow-step.active{border-color:rgba(37,99,235,.35);background:rgba(37,99,235,.08);color:#1d4ed8}
      .workflow-step.error{border-color:rgba(220,38,38,.3);background:rgba(220,38,38,.08);color:#b91c1c}
      .workflow-dot{width:10px;height:10px;border-radius:999px;background:rgba(128,132,149,.45);flex:0 0 10px}
      .workflow-step.done .workflow-dot{background:#16a34a}.workflow-step.error .workflow-dot{background:#dc2626}
      .workflow-step.active .workflow-dot{width:14px;height:14px;background:transparent;border:2px solid rgba(37,99,235,.22);border-top-color:#2563eb;animation:workflow-spin .8s linear infinite}
      .workflow-label{font-size:.9rem;font-weight:680;line-height:1.15}
      @keyframes workflow-spin{to{transform:rotate(360deg)}}
      .step-kicker{color:rgba(128,132,149,.95);font-size:.72rem;font-weight:760;text-transform:uppercase}
      .step-label{font-size:.9rem;font-weight:680;margin-top:2px}
      .mfa-helper{border:1px solid rgba(128,132,149,.22);border-radius:8px;padding:12px 14px;margin-bottom:10px;background:rgba(128,132,149,.045)}
      @media(max-width:760px){.payroll-badges{justify-content:flex-start}.workflow-step{flex-basis:100%}}
    </style>
    """,
    unsafe_allow_html=True,
)

_sd_ok = _has_integration_creds(user_rec, "salondata")
_hl_ok = _has_integration_creds(user_rec, "heartland")
st.markdown(
    f"""
    <div class="payroll-shell">
      <div class="payroll-topline">
        <div>
          <div class="payroll-title">Payroll Portal</div>
          <div class="payroll-subtle">Signed in as {html.escape(str(ss.auth_user))}</div>
        </div>
        <div class="payroll-badges">
          <span class="payroll-badge {'ok' if _sd_ok else 'bad'}">SalonData {'connected' if _sd_ok else 'missing'}</span>
          <span class="payroll-badge {'ok' if _hl_ok else 'bad'}">Heartland {'connected' if _hl_ok else 'missing'}</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Release notes ────────────────────────────────────────────────────────────
with st.expander("📣 What's new — Auris Payroll update", expanded=False):
    st.caption("Latest update")
    st.markdown(
        """
- **Auris Payroll integration:** Updated to the new Auris Payroll website for direct navigation.
- **Improved payroll error handling:** Clearer messages when verification fails, so you know what to do next.
- **Improved MFA entry:** Verification codes replace existing input instead of being appended.
- **Updated account and client navigation:** Improved detection of account selection, client selection and authenticated payroll pages.
- **Updated report and import links:** Employee ID reports and time card imports now use the new Auris URLs.

Your payroll workflow and calculations remain unchanged.
        """
    )


# ── Extra session state flags ─────────────────────────────────────────────────
# mfa_active:      True only while payroll is actively running (enables MFA section)
# mfa_submitted:   True after Submit MFA clicked; stays True until payroll ends
# payroll_done:    True after payroll completes/fails this session (locks Execute button)
ss.setdefault("mfa_active",    False)
ss.setdefault("mfa_submitted", False)
ss.setdefault("payroll_done",  False)
ss.setdefault("mfa_thank_you", False)   # True for one render after Submit MFA
ss.pop("notify_msg", None)


# ═════════════════════════════════════════════════════════════════════════════
#  1 ▸ PERIOD END DATE
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("📅 Period End Date")
st.caption("Pick the payroll Friday before checking readiness or running payroll.")

default_friday        = _default_payroll_friday(date.today())
selected_payroll_date = st.date_input(
    "Select a Friday",
    value=default_friday,
    key="selected_payroll_date",
)
is_valid_friday = _is_friday(selected_payroll_date)

if not is_valid_friday:
    st.warning("⚠️ Please select a Friday to enable payroll actions.")

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
#  READ LIVE STATE FROM MONGO (single read, used everywhere below)
# ═════════════════════════════════════════════════════════════════════════════
latest_user      = _mongo_get_user(users, ss.auth_user) or {}
latest_pdf_items = _latest_pdf_items(latest_user)
latest_pdf_is_current = _latest_pdf_matches_period(latest_user, selected_payroll_date)
readiness_status = latest_user.get("readiness_status") or {}
r_state          = str(readiness_status.get("state") or "").strip().lower()
r_missing        = readiness_status.get("missing_keys") or []
r_error          = readiness_status.get("error")
r_csv            = readiness_status.get("csv_path")
r_updated        = float(readiness_status.get("updated_at") or readiness_status.get("ts") or 0)

payroll_doc = latest_user.get("payroll") or {}
p_state     = str(payroll_doc.get("state") or "").strip().lower()
p_err       = payroll_doc.get("error")
pdf_error   = payroll_doc.get("pdf_error")
p_updated   = float(payroll_doc.get("updated_at") or 0)
mfa_doc     = latest_user.get("mfa") if isinstance(latest_user.get("mfa"), dict) else {}
mfa_status  = str(mfa_doc.get("status") or "").strip().lower()
mfa_flow    = str(mfa_doc.get("flow") or "").strip().lower()
mfa_error   = mfa_doc.get("error")

readiness_thread = ss.get("readiness_thread", None)
payroll_thread   = ss.get("payroll_thread",   None)
current_user = _norm_username(ss.auth_user)
readiness_thread_owned = ss.get("readiness_thread_user") == current_user
payroll_thread_owned = ss.get("payroll_thread_user") == current_user
readiness_thread_alive = bool(readiness_thread_owned and readiness_thread and readiness_thread.is_alive())
payroll_thread_alive = bool(payroll_thread_owned and payroll_thread and payroll_thread.is_alive())
readiness_running = readiness_thread_alive or r_state in ("running", "syncing_keys")
payroll_running = payroll_thread_alive or p_state in ("running", "awaiting_mfa", "mfa_submitted", "mfa_accepted", "post_mfa_running", "generating_pdf")
now_ts = _now()
readiness_stale = r_state in ("running", "syncing_keys") and r_updated and (now_ts - r_updated > 900)
payroll_stale = p_state in ("running", "awaiting_mfa", "mfa_submitted", "mfa_accepted", "post_mfa_running", "generating_pdf") and p_updated and (now_ts - p_updated > 900)

# ── Auto-clear stale "running" readiness when no live thread owns it ──────────
if False and r_state in ("running", "syncing_keys") and not readiness_running:
    try:
        _clear_readiness_state(users, ss.auth_user)
    except Exception:
        pass
    r_state = ""

# ── Detect payroll thread finishing this render cycle ─────────────────────────
payroll_just_finished = (
    ss.payroll_thread_started
    and not payroll_running
    and not payroll_thread  # thread object cleaned up below
)

# Clear stale payroll "running" in Mongo when thread is gone
if False and p_state == "running" and not payroll_running:
    try:
        users.update_one(
            {"username": ss.auth_user},
            {"$set": {"payroll.state": "idle", "payroll.error": None, "payroll.updated_at": _now()}},
        )
    except Exception:
        pass
    p_state = "idle"

# When the payroll thread finishes, lock the Execute button and reset MFA state
if ss.payroll_thread_started and payroll_thread_owned and not payroll_thread_alive:
    ss.payroll_thread_started = False
    ss.payroll_thread         = None
    ss.payroll_thread_user    = None
    ss.mfa_active             = False
    ss.mfa_submitted          = False
    ss.payroll_done           = True   # locks Execute Payroll for this session


# ═════════════════════════════════════════════════════════════════════════════
#  2 ▸ ACTIONS — Check Readiness | Execute Payroll
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("▶️ Actions")
st.caption("Start with readiness. Execute Payroll unlocks only after the latest readiness check passes.")

# Button disable rules:
#   Check Readiness  → disabled only while readiness check is actively running
#   Execute Payroll  → disabled if: not ready, payroll running, OR already done this session
is_ready        = (r_state == "ready")
check_disabled  = (readiness_running or payroll_running or not is_valid_friday)
run_disabled    = (
    not is_ready
    or payroll_running
    or readiness_running
    or ss.payroll_done
    or not is_valid_friday
)

c1, c2 = st.columns(2)
check_clicked = c1.button(
    "🔍 Check Payroll Readiness",
    use_container_width=True,
    disabled=check_disabled,
    key="btn_check_ready",
)
run_clicked = c2.button(
    "▶️ Execute Payroll",
    use_container_width=True,
    disabled=run_disabled,
    key="btn_run_payroll",
)

# ── Notification: render immediately from session state (no blank-frame blink) ─
_current_notify = DEFAULT_NOTIFY_MSG

def _notify(kind: str, msg: str, caption: str = ""):
    """Store message — rendered at top of NEXT render cycle with no blank gap."""
    global _current_notify
    _current_notify = (kind, msg, caption)

def _render_notify():
    _nm = _current_notify
    kind, msg, caption = _nm
    safe_kind = kind if kind in {"info", "success", "warning", "error"} else "info"
    safe_msg = html.escape(str(msg or ""))
    safe_caption = html.escape(str(caption or ""))
    caption_html = f'<div class="status-caption">{safe_caption}</div>' if safe_caption else ""
    st.markdown(
        f"""
        <div class="status-card {safe_kind}">
          <div class="status-title">{safe_msg}</div>
          {caption_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_compact_tracker(title: str, steps: list[tuple[str, str]]) -> None:
    items = []
    for label, status in steps:
        safe_status = status if status in {"pending", "active", "done", "error"} else "pending"
        items.append(
            f'<div class="workflow-step {safe_status}">'
            '<span class="workflow-dot"></span>'
            f'<span class="workflow-label">{html.escape(str(label))}</span>'
            '</div>'
        )
    tracker_html = (
        '<div class="workflow-panel">'
        f'<div class="workflow-panel-title">{html.escape(str(title))}</div>'
        f'<div class="workflow-tracker">{"".join(items)}</div>'
        '</div>'
    )
    st.markdown(
        tracker_html,
        unsafe_allow_html=True,
    )


def _render_workflow_steps():
    payroll_mfa = mfa_flow == "payroll"
    readiness_mfa = mfa_flow == "readiness"
    show_readiness_progress = (
        readiness_running
        or r_state in ("running", "syncing_keys", "ready", "not_ready", "failed")
        or (readiness_mfa and _rs_sub in ("awaiting_mfa", "mfa_accepted", "post_mfa_running"))
    )
    if show_readiness_progress:
        readiness_steps = [
            ("SalonData CSV", "active" if r_state == "running" else "done" if r_csv or r_state in ("syncing_keys", "ready", "not_ready") else "error" if r_state == "failed" else "pending"),
            ("Employee keys", "active" if r_state == "syncing_keys" or (readiness_mfa and _rs_sub in ("awaiting_mfa", "mfa_accepted", "post_mfa_running")) else "done" if r_state == "ready" else "error" if r_state in ("not_ready", "failed") else "pending"),
            ("Readiness", "done" if r_state == "ready" else "error" if r_state in ("not_ready", "failed") else "active" if readiness_running else "pending"),
        ]
        _render_compact_tracker("Readiness tracker", readiness_steps)

    show_payroll_progress = (
        payroll_running
        or p_state in ("running", "awaiting_mfa", "mfa_submitted", "mfa_accepted", "post_mfa_running", "generating_pdf", "completed", "failed")
        or ss.mfa_active
        or latest_pdf_is_current
    )
    if not show_payroll_progress:
        return

    mfa_step_active = (
        (payroll_mfa and mfa_status in ("awaiting_mfa", "submitted", "accepted", "post_mfa_running"))
        or _ps in ("awaiting_mfa", "mfa_submitted", "mfa_accepted", "post_mfa_running")
    )
    mfa_done = (
        (payroll_mfa and mfa_status in ("accepted", "post_mfa_running"))
        or _ps in ("mfa_accepted", "post_mfa_running", "completed")
    )
    upload_active = payroll_running and p_state not in ("awaiting_mfa", "mfa_submitted", "mfa_accepted", "generating_pdf")
    upload_done = p_state in ("generating_pdf", "completed")
    pdf_active = p_state == "generating_pdf"
    pdf_status = "active" if pdf_active else "error" if pdf_error else "done" if latest_pdf_is_current else "pending"

    steps = [
        ("Heartland MFA", "active" if mfa_step_active and not mfa_done else "done" if mfa_done else "pending"),
        ("Payroll upload", "active" if upload_active else "done" if upload_done else "pending"),
        ("Current PDF", pdf_status),
    ]
    _render_compact_tracker("Payroll tracker", steps)

# ── Handle Check Readiness click ──────────────────────────────────────────────
if check_clicked:
    ss.payroll_done  = False   # allow Execute again after a fresh readiness check
    ss.mfa_active    = False
    ss.mfa_submitted = False
    ss.mfa_thank_you = False
    _reset_user_backend_state(users, ss.auth_user)
    _clear_readiness_state(users, ss.auth_user)
    run_id = uuid.uuid4().hex
    ss.readiness_run_id = run_id
    users.update_one({"username": ss.auth_user}, {"$unset": {"mfa": ""}})
    _start_readiness_thread(users, ss.auth_user, selected_payroll_date, run_id)
    r_state = "running"
    readiness_running = True
    # Do NOT block or loop here — let the auto-refresh below pick up state changes

# ── Handle Execute Payroll click ──────────────────────────────────────────────
if run_clicked:
    _reset_user_backend_state(users, ss.auth_user)
    run_id = uuid.uuid4().hex
    ss.payroll_run_id = run_id
    users.update_one({"username": ss.auth_user}, {"$unset": {"mfa": ""}})
    users.update_one(
        {"username": ss.auth_user},
        {"$set": {
            "payroll.state": "running",
            "payroll.run_id": run_id,
            "payroll.session_id": ss.portal_session_id,
            "payroll.error": None,
            "payroll.cancel_requested": False,
            "payroll.updated_at": _now(),
        },
        "$unset": {"payroll.pdf_error": ""}},
    )
    _clear_readiness_state(users, ss.auth_user)
    ss.mfa_active    = True
    ss.mfa_submitted = False

    def _payroll_worker(username: str, _period: date, _run_id: str):
        try:
            run_payroll_for_user(username, period_end_date=_period, run_id=_run_id)
        except Exception as e:
            print("Background payroll error:", repr(e))

    t = threading.Thread(target=_payroll_worker, args=(ss.auth_user, selected_payroll_date, run_id), daemon=True)
    t.start()
    ss.payroll_thread         = t
    ss.payroll_thread_user    = _norm_username(ss.auth_user)
    ss.payroll_thread_started = True
    payroll_running           = True   # reflect immediately this render
    p_state                   = "running"

# ── Render the single status message ─────────────────────────────────────────
# Re-read payroll state for accurate display after any click above.
# The backend can optionally write payroll.state = "awaiting_mfa" just before
# calling _wait_for_mfa_code(), and readiness_status.state = "awaiting_mfa"
# just before waiting during a key sync — this unlocks the specific "Please
# enter your MFA code now" message.  All other states degrade gracefully.
_latest  = _mongo_get_user(users, ss.auth_user) or {}
_pd      = _latest.get("payroll") or {}
_ps      = str(_pd.get("state") or "").strip().lower()
_pe      = _pd.get("error")
_pdf_error = _pd.get("pdf_error")
_rlatest = _latest.get("readiness_status") or {}
_rs_sub  = str(_rlatest.get("substate") or "").strip().lower()   # "awaiting_mfa" if backend writes it

status_kind, status_msg, status_caption = derive_status_view(
    payroll_stale=bool(payroll_stale),
    readiness_stale=bool(readiness_stale),
    payroll_running=bool(payroll_running),
    readiness_running=bool(readiness_running),
    payroll_done=bool(ss.payroll_done),
    p_state=_ps,
    p_error=_pe,
    pdf_error=_pdf_error,
    r_state=r_state,
    r_error=r_error,
    r_missing=r_missing,
    r_csv=r_csv,
    mfa_status=mfa_status,
    mfa_flow=mfa_flow,
    mfa_error=mfa_error,
    readiness_substate=_rs_sub,
    mfa_thank_you=bool(ss.mfa_thank_you),
    mfa_submitted_local=bool(ss.mfa_submitted),
)
_notify(status_kind, status_msg, status_caption)
if ss.mfa_thank_you:
    ss.mfa_thank_you = False
_render_notify()
_render_workflow_steps()

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
#  3 ▸ PAYROLL VALIDATION FILE
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("📄 Latest Payroll Validation PDF")

mongo_client_pdf = _get_mongo_client()
selected = latest_pdf_items[0] if latest_pdf_items else {}

if pdf_error:
    st.warning("Payroll was uploaded, but the validation PDF could not be created.")
    st.caption("Creates the PDF only. Payroll will not be uploaded again.")
    regen_disabled = readiness_running or payroll_running or mfa_status in ("awaiting_mfa", "submitted", "accepted", "post_mfa_running")
    if st.button("Regenerate PDF", use_container_width=False, disabled=regen_disabled, key="btn_regenerate_pdf"):
        regen_run_id = uuid.uuid4().hex
        users.update_one(
            {"username": ss.auth_user},
            {
                "$set": {
                    "payroll.state": "generating_pdf",
                    "payroll.run_id": regen_run_id,
                    "payroll.updated_at": _now(),
                },
                "$unset": {"payroll.pdf_error": ""},
            },
        )

        def _pdf_regen_worker(username: str, _run_id: str):
            try:
                _regenerate_validation_pdf_for_user(username, run_id=_run_id)
            except Exception as e:
                print("Background PDF regeneration error:", repr(e))

        t = threading.Thread(target=_pdf_regen_worker, args=(ss.auth_user, regen_run_id), daemon=True)
        t.start()
        p_state = "generating_pdf"
        payroll_running = True
        st.rerun()

if selected:
    period_end_raw = (selected.get("period_end") or "").strip()
    st.caption(_validation_display_name(period_end_raw))
    if not latest_pdf_is_current:
        last_period = period_end_raw or "an older period"
        st.info(
            f"Last generated PDF is for {last_period}. "
            f"Run payroll for {selected_payroll_date.strftime('%m/%d/%Y')} to create the current validation file."
        )

    selected_gridfs_id = selected.get("gridfs_id")
    selected_path      = selected.get("path")
    download_name      = _validation_download_name(period_end_raw)
    sel_key            = str(selected_gridfs_id or selected_path or download_name or "")

    cache = st.session_state.get("__pdf_cache") or {}
    if cache.get("sel_key") != sel_key:
        with st.spinner("Loading file…"):
            pdf_bytes  = None
            source_msg = ""
            if selected_gridfs_id:
                try:
                    fs       = gridfs.GridFS(mongo_client_pdf[_MONGO_DBNAME], collection="payroll_pdfs")
                    grid_out = fs.get(ObjectId(str(selected_gridfs_id)))
                    pdf_bytes  = grid_out.read()
                    source_msg = f"GridFS ({selected_gridfs_id})"
                except Exception as e:
                    source_msg = f"GridFS error: {e}"
            elif selected_path and os.path.exists(selected_path):
                try:
                    with open(selected_path, "rb") as f:
                        pdf_bytes = f.read()
                    source_msg = f"Local file ({selected_path})"
                except Exception as e:
                    source_msg = f"File error: {e}"
            else:
                source_msg = "No source available."

        st.session_state["__pdf_cache"] = {
            "sel_key": sel_key, "bytes": pdf_bytes,
            "download_name": download_name, "source_msg": source_msg,
        }
        cache = st.session_state["__pdf_cache"]

    pdf_bytes = cache.get("bytes")
    if pdf_bytes:
        st.download_button(
            label="⬇️ Download PDF",
            data=pdf_bytes,
            file_name=download_name,
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.error(f"Could not load file. {cache.get('source_msg', '')}")
else:
    st.info("No Payroll Validation File yet. Run payroll above to generate one.")

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
#  4 ▸ HEARTLAND MFA
#  Only active after Execute Payroll is clicked; locked after Submit MFA
#  until the payroll run ends.
# ═════════════════════════════════════════════════════════════════════════════
active_mfa_prompt = (
    mfa_status in ("awaiting_mfa", "rejected")
    and (
        _ps == "awaiting_mfa"
        or _rs_sub == "awaiting_mfa"
        or mfa_flow in ("payroll", "readiness")
    )
)
mfa_locked = mfa_status in ("submitted", "accepted", "post_mfa_running")
mfa_input_disabled  = not active_mfa_prompt or mfa_locked
mfa_submit_disabled = not active_mfa_prompt or mfa_locked

st.subheader("🔐 Heartland MFA")

if mfa_status == "submitted":
    _mfa_helper_text = "Code submitted. The button is locked so the same code is not sent twice."
elif mfa_status == "accepted":
    _mfa_helper_text = "Heartland accepted the code. Loading the account now."
elif mfa_status == "post_mfa_running":
    _mfa_helper_text = "Heartland is open. The app is finishing the next payroll step."
elif mfa_status == "rejected":
    _mfa_helper_text = "Heartland rejected that code. Request a fresh code, enter it here, and submit once."
elif active_mfa_prompt:
    _mfa_helper_text = "Enter the 6-digit Heartland code once. After submit, this panel will lock and show progress."
else:
    _mfa_helper_text = "No Heartland code is needed right now."

st.markdown(
    f'<div class="mfa-helper">{html.escape(_mfa_helper_text)}</div>',
    unsafe_allow_html=True,
)

mfa_col1, mfa_col2 = st.columns([3, 1])
with mfa_col1:
    mfa_code_input = st.text_input(
        "MFA code", placeholder="Enter 6-digit code after clicking Execute Payroll",
        label_visibility="collapsed", key="mfa_code_input",
        disabled=mfa_input_disabled,
    )
with mfa_col2:
    if st.button(
        "Submitted" if mfa_locked else "Submit MFA",
        use_container_width=True,
        key="btn_submit_mfa",
        disabled=mfa_submit_disabled,
    ):
        if mfa_code_input.strip():
            active_run_id = mfa_doc.get("run_id") or ss.payroll_run_id or ss.readiness_run_id
            users.update_one(
                {"username": ss.auth_user},
                {"$set": {
                    "mfa.flow": mfa_flow or ("readiness" if r_state == "syncing_keys" else "payroll"),
                    "mfa.run_id": active_run_id,
                    "mfa.status": "submitted",
                    "mfa.code": mfa_code_input.strip(),
                    "mfa.submitted_at": _now(),
                    "mfa.updated_at": _now(),
                }},
            )
            ss.mfa_submitted = True
            ss.mfa_thank_you = True
            st.rerun()
        else:
            st.error("Please enter the MFA code.")

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
#  5 ▸ UPDATE PASSWORDS
# ═════════════════════════════════════════════════════════════════════════════
with st.expander("🔑 Update passwords", expanded=False):

    st.markdown("**Portal password**")
    st.caption("This is the password you use to log in to this portal.")
    pp_col1, pp_col2 = st.columns(2)
    with pp_col1:
        portal_cur = st.text_input("Current password",  type="password", key="pwupd_portal_cur")
        portal_pw1 = st.text_input("New password",      type="password", key="pwupd_portal_1")
        portal_pw2 = st.text_input("Confirm password",  type="password", key="pwupd_portal_2")
    with pp_col2:
        st.write("")
        st.write("")
        st.write("")
        if st.button("Update portal password", use_container_width=True, key="pwupd_portal_btn"):
            if not portal_cur.strip() or not portal_pw1.strip() or not portal_pw2.strip():
                st.error("Please fill in all three fields.")
            elif portal_pw1 != portal_pw2:
                st.error("New passwords do not match.")
            elif len(portal_pw1.strip()) < 8:
                st.error("New password must be at least 8 characters.")
            else:
                ok, _ = _mongo_verify_password(users, ss.auth_user, portal_cur)
                if not ok:
                    st.error("Current password is incorrect.")
                else:
                    _mongo_set_password_force(users, ss.auth_user, portal_pw1.strip())
                    st.success("✅ Portal password updated.")

    st.divider()

    st.caption("Use the fields below when SalonData or Heartland forces a password change. Only admins can change vendor usernames.")
    c_sd, c_hl = st.columns(2)
    sd_saved_username, sd_saved_password = _integration_creds_for_display(user_rec, "salondata")
    hl_saved_username, hl_saved_password = _integration_creds_for_display(user_rec, "heartland")

    with c_sd:
        st.markdown("**SalonData**")
        st.text_input("Saved SalonData username", value=sd_saved_username or "Not configured", disabled=True, key="pwupd_sd_username")
        if st.checkbox("Reveal saved SalonData password", value=False, key="pwupd_sd_reveal"):
            st.warning("Only reveal this on a private screen.")
            st.text_input(
                "Saved SalonData password",
                value=sd_saved_password or "Not configured",
                disabled=True,
                key="pwupd_sd_saved_password",
            )
        sd_pw1 = st.text_input("New password",     type="password", key="pwupd_sd_1")
        sd_pw2 = st.text_input("Confirm password", type="password", key="pwupd_sd_2")
        sd_update_busy = bool(ss.get("pwupd_sd_busy", False))
        if st.button("Update SalonData password", use_container_width=True, key="pwupd_sd_btn", disabled=sd_update_busy):
            if not sd_pw1.strip() or not sd_pw2.strip():
                st.error("Enter and confirm the new password.")
            elif sd_pw1 != sd_pw2:
                st.error("Passwords do not match.")
            else:
                if _update_integration_password(users, ss.auth_user, "salondata", sd_pw1):
                    _clear_readiness_state(users, ss.auth_user)
                    users.update_one({"username": ss.auth_user}, {"$unset": {"mfa": ""}})
                    st.success("✅ SalonData password updated.")
                else:
                    st.error("Update failed — SalonData must be configured first.")

    with c_hl:
        st.markdown("**Heartland**")
        st.text_input("Saved Heartland username", value=hl_saved_username or "Not configured", disabled=True, key="pwupd_hl_username")
        if st.checkbox("Reveal saved Heartland password", value=False, key="pwupd_hl_reveal"):
            st.warning("Only reveal this on a private screen.")
            st.text_input(
                "Saved Heartland password",
                value=hl_saved_password or "Not configured",
                disabled=True,
                key="pwupd_hl_saved_password",
            )
        hl_pw1 = st.text_input("New password",     type="password", key="pwupd_hl_1")
        hl_pw2 = st.text_input("Confirm password", type="password", key="pwupd_hl_2")
        hl_update_busy = bool(ss.get("pwupd_hl_busy", False))
        if st.button("Update Heartland password", use_container_width=True, key="pwupd_hl_btn", disabled=hl_update_busy):
            if not hl_pw1.strip() or not hl_pw2.strip():
                st.error("Enter and confirm the new password.")
            elif hl_pw1 != hl_pw2:
                st.error("Passwords do not match.")
            else:
                if _update_integration_password(users, ss.auth_user, "heartland", hl_pw1):
                    _clear_readiness_state(users, ss.auth_user)
                    users.update_one({"username": ss.auth_user}, {"$unset": {"mfa": ""}})
                    st.success("✅ Heartland password updated.")
                else:
                    st.error("Update failed — Heartland must be configured first.")


# ═════════════════════════════════════════════════════════════════════════════
#  AUTO-REFRESH (background polling — no layout shift)
#  Uses st_autorefresh which fires from the browser AFTER the page has fully
#  rendered, so buttons/layout never jump mid-draw.
#  Only active while a background thread is alive.
# ═════════════════════════════════════════════════════════════════════════════
_rt = ss.get("readiness_thread", None)
_pt = ss.get("payroll_thread", None)
_bg_running = (
    readiness_running
    or payroll_running
    or (_rt is not None and ss.get("readiness_thread_user") == current_user and _rt.is_alive())
    or (_pt is not None and ss.get("payroll_thread_user") == current_user and _pt.is_alive())
)

_thread_just_died = ss.get("_last_bg_running", False) and not _bg_running
ss["_last_bg_running"] = _bg_running

if _thread_just_died:
    st.rerun()
elif _bg_running:
    if st_autorefresh is not None:
        st_autorefresh(interval=2500, key="bg_status_refresh")
