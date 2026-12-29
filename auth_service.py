"""
Lightweight SQLite Authentication & Admin Analytics Service.
Uses Python standard library only (sqlite3, PBKDF2-SHA256, HMAC-SHA256 signed cookies)
to stay zero-dependency and low-memory on 512 MB cloud tiers.
"""

import base64
import csv
import hashlib
import hmac
import io
import os
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DATA_DIR = Path("./data").resolve()
DB_PATH = DATA_DIR / "dsce_app.db"
_SECRET_FILE = DATA_DIR / ".auth_secret"
_DB_LOCK = threading.Lock()

SESSION_COOKIE_NAME = "dsce_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _get_signing_secret() -> bytes:
    """Return HMAC signing key from env or persistent local secret file."""
    env_secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _SECRET_FILE.exists():
        return _SECRET_FILE.read_bytes().strip()
    generated = secrets.token_hex(32).encode("utf-8")
    _SECRET_FILE.write_bytes(generated)
    return generated


def _get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str) -> str:
    """Hash password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify plaintext password against stored salt:hash string."""
    try:
        salt_hex, hash_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_session_token(user: Dict[str, Any]) -> str:
    """Create an HMAC-SHA256 signed session token containing user claims."""
    import json

    payload = {
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
        "category": user.get("category", "Student"),
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_signing_secret(), b64_payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64_payload}.{sig}"


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Verify token signature & expiry; return claims dict or None."""
    import json

    if not token or "." not in token:
        return None
    try:
        b64_payload, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(_get_signing_secret(), b64_payload.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def init_auth_db() -> None:
    """Initialize SQLite tables and bootstrap admin user if configured via environment."""
    with _DB_LOCK, _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL DEFAULT 'Prospective Student',
                role TEXT NOT NULL DEFAULT 'user',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT NOT NULL,
                login_count INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                user_name TEXT NOT NULL,
                session_id TEXT NOT NULL,
                query TEXT NOT NULL,
                route TEXT NOT NULL,
                sources_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

        # Sync configured admin account from environment variables
        admin_email = os.getenv("ADMIN_EMAIL", "admin@dsce.edu.in").strip().lower()
        admin_password = os.getenv("ADMIN_PASSWORD", "").strip()
        if admin_email and admin_password:
            now = _utc_now_iso()
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (admin_email,)).fetchone()
            pw_hash = hash_password(admin_password)
            if existing:
                conn.execute(
                    "UPDATE users SET role = 'admin', password_hash = ? WHERE id = ?",
                    (pw_hash, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO users (name, email, category, role, password_hash, created_at, last_login, login_count)
                    VALUES (?, ?, ?, 'admin', ?, ?, ?, 0)
                    """,
                    ("DSCE Administrator", admin_email, "Administrator", pw_hash, now, now),
                )
            conn.commit()


def register_user(name: str, email: str, password: str, category: str = "Prospective Student") -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Register a new user account. Returns (user_dict, error_message)."""
    clean_name = name.strip()
    clean_email = email.strip().lower()
    clean_cat = (category or "Prospective Student").strip()

    if len(clean_name) < 2:
        return None, "Please enter your full name (at least 2 characters)."
    if not _EMAIL_RE.match(clean_email):
        return None, "Please enter a valid email address."
    if len(password) < 6:
        return None, "Password must be at least 6 characters long."

    admin_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    if admin_email and clean_email == admin_email:
        return None, "This email is reserved for the system administrator."

    now = _utc_now_iso()
    pw_hash = hash_password(password)

    with _DB_LOCK, _get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if existing:
            return None, "An account with this email already exists. Please sign in instead."

        conn.execute(
            """
            INSERT INTO users (name, email, category, role, password_hash, created_at, last_login, login_count)
            VALUES (?, ?, ?, 'user', ?, ?, ?, 1)
            """,
            (clean_name, clean_email, clean_cat, pw_hash, now, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, name, email, category, role, created_at, last_login, login_count FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        return dict(row), None


def authenticate_user(email: str, password: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Verify credentials and update login telemetry. Returns (user_dict, error_message)."""
    clean_email = email.strip().lower()
    if not clean_email or not password:
        return None, "Email and password are required."

    # Check if env-configured admin is signing in (even if env vars were set after first boot)
    admin_email = os.getenv("ADMIN_EMAIL", "admin@dsce.edu.in").strip().lower()
    admin_password = os.getenv("ADMIN_PASSWORD", "").strip()

    with _DB_LOCK, _get_conn() as conn:
        if admin_password and clean_email == admin_email:
            if not hmac.compare_digest(password, admin_password):
                return None, "Invalid email or password."
            now = _utc_now_iso()
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (admin_email,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE users SET role = 'admin', last_login = ?, login_count = login_count + 1 WHERE id = ?",
                    (now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO users (name, email, category, role, password_hash, created_at, last_login, login_count)
                    VALUES (?, ?, ?, 'admin', ?, ?, ?, 1)
                    """,
                    ("DSCE Administrator", admin_email, "Administrator", hash_password(admin_password), now, now),
                )
            conn.commit()
            row = conn.execute(
                "SELECT id, name, email, category, role, created_at, last_login, login_count FROM users WHERE email = ?",
                (admin_email,),
            ).fetchone()
            return dict(row), None

        row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None, "Invalid email or password."

        now = _utc_now_iso()
        conn.execute(
            "UPDATE users SET last_login = ?, login_count = login_count + 1 WHERE id = ?",
            (now, row["id"]),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT id, name, email, category, role, created_at, last_login, login_count FROM users WHERE id = ?",
            (row["id"],),
        ).fetchone()
        return dict(updated), None


def log_user_query(user: Optional[Dict[str, Any]], session_id: str, query: str, route: str, sources_count: int) -> None:
    """Record user question analytics for administrator visibility."""
    email = user["email"] if user else "guest@visitor"
    name = user["name"] if user else "Guest Visitor"
    now = _utc_now_iso()
    try:
        with _DB_LOCK, _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (user_email, user_name, session_id, query, route, sources_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (email, name, session_id, query[:500], route, sources_count, now),
            )
            conn.commit()
    except Exception as e:
        print(f"[Auth Analytics Notice] Could not log query: {e}")


def get_admin_overview(limit_users: int = 100, limit_queries: int = 100) -> Dict[str, Any]:
    """Return summary metrics, registered users, and recent query activity for admin dashboard."""
    with _DB_LOCK, _get_conn() as conn:
        total_users = conn.execute("SELECT COUNT(*) FROM users WHERE role != 'admin'").fetchone()[0]
        total_logins = conn.execute("SELECT COALESCE(SUM(login_count), 0) FROM users WHERE role != 'admin'").fetchone()[0]
        total_queries = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
        unique_sessions = conn.execute("SELECT COUNT(DISTINCT session_id) FROM query_logs").fetchone()[0]

        route_rows = conn.execute(
            "SELECT route, COUNT(*) AS cnt FROM query_logs GROUP BY route ORDER BY cnt DESC"
        ).fetchall()
        category_rows = conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM users WHERE role != 'admin' GROUP BY category ORDER BY cnt DESC"
        ).fetchall()

        users_rows = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.category, u.role, u.created_at, u.last_login, u.login_count,
                   (SELECT COUNT(*) FROM query_logs q WHERE q.user_email = u.email) AS query_count
            FROM users u
            ORDER BY u.id DESC
            LIMIT ?
            """,
            (limit_users,),
        ).fetchall()

        query_rows = conn.execute(
            """
            SELECT id, user_email, user_name, session_id, query, route, sources_count, created_at
            FROM query_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit_queries,),
        ).fetchall()

    return {
        "summary": {
            "total_registered_users": total_users,
            "total_user_logins": total_logins,
            "total_queries": total_queries,
            "unique_chat_sessions": unique_sessions,
            "route_breakdown": {r["route"]: r["cnt"] for r in route_rows},
            "category_breakdown": {r["category"]: r["cnt"] for r in category_rows},
        },
        "users": [dict(r) for r in users_rows],
        "recent_queries": [dict(r) for r in query_rows],
    }


def export_admin_csv(export_type: str) -> str:
    """Export registered users or query logs as UTF-8 CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)

    with _DB_LOCK, _get_conn() as conn:
        if export_type == "queries":
            writer.writerow(["ID", "Timestamp (UTC)", "User Name", "User Email", "Session ID", "Route", "Sources Count", "Query"])
            rows = conn.execute(
                "SELECT id, created_at, user_name, user_email, session_id, route, sources_count, query FROM query_logs ORDER BY id DESC"
            ).fetchall()
            for r in rows:
                writer.writerow([r["id"], r["created_at"], r["user_name"], r["user_email"], r["session_id"], r["route"], r["sources_count"], r["query"]])
        else:
            writer.writerow(["ID", "Name", "Email", "Category", "Role", "Signed Up (UTC)", "Last Login (UTC)", "Login Count"])
            rows = conn.execute(
                "SELECT id, name, email, category, role, created_at, last_login, login_count FROM users ORDER BY id DESC"
            ).fetchall()
            for r in rows:
                writer.writerow([r["id"], r["name"], r["email"], r["category"], r["role"], r["created_at"], r["last_login"], r["login_count"]])

    return output.getvalue()
