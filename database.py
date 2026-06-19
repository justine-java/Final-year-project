"""
database.py
============
Central database module for the Face Recognition System.
Handles all SQLite interactions: user management, person records,
recognition event logging, watchlist management, and SMS/alarm alerts.

"""

import sqlite3
import os
import threading
import time
from contextlib import contextmanager
import bcrypt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATABASE_NAME = os.environ.get("DB_PATH", "app_data.db")
"""
Read the database path from an environment variable so it can be changed
(e.g. for testing) without touching the source code.
Falls back to 'app_data.db' if the variable is not set.
"""

# ---------------------------------------------------------------------------
# Alert configuration
# ---------------------------------------------------------------------------

TWILIO_ACCOUNT_SID  = "AC59a4e07fb111c2f7dfa4716537a59554"
TWILIO_AUTH_TOKEN   = "913f8a5c35d6efe65586479254d53b8f"
TWILIO_FROM_NUMBER  = "+16592005834" # e.g. "+12345678901"
ALERT_TO_NUMBER     = "+256778287585"     # e.g "+256778287585"

ALARM_SOUND_PATH    = os.environ.get("ALARM_SOUND", "alarm.wav")

# Minimum seconds between SMS alerts for the same person.
# Prevents flooding your phone if someone stands in front of the camera.
ALERT_COOLDOWN_SECONDS = int(os.environ.get("ALERT_COOLDOWN", "60"))

# ---------------------------------------------------------------------------
# Database connection helper
# ---------------------------------------------------------------------------

@contextmanager
def get_db():
    """
    Context-manager that opens a SQLite connection, yields it, then either
    commits or rolls back and always closes the connection.

    Usage:
        with get_db() as conn:
            conn.execute(...)

    Ensures that PRAGMA foreign_keys is enabled for every session and
    provides automatic transaction management (Commit on success, Rollback on error)
    """
    conn = sqlite3.connect(DATABASE_NAME)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    conn.execute("PRAGMA foreign_keys = ON") # enforce FK constraints
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Password utilities
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """
    Hashes a plain-text password with bcrypt.

    bcrypt automatically:
      - generates a unique salt per hash (prevents rainbow-table attacks)
      - runs a slow key-derivation algorithm (makes brute-force expensive)

    Returns a UTF-8 string safe to store in the database.
    """
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, stored_hash: str) -> bool:
    """
    Safely compares a plain-text password against a stored bcrypt hash.
    Uses a constant-time comparison internally to prevent timing attacks.
    """
    return bcrypt.checkpw(password.encode(), stored_hash.encode())


# ---------------------------------------------------------------------------
# Database initialisation
# ---------------------------------------------------------------------------

def init_db():
    """
    Creates all tables and indexes if they don't already exist,
    then seeds a default admin account (credentials from env vars).
    """
    with get_db() as conn:

        # --- users table ---------------------------------------------------
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    UNIQUE NOT NULL,
                password_hash TEXT    NOT NULL,
                role          TEXT    NOT NULL DEFAULT "user"
                              CHECK(role IN ("admin", "user", "data_entry"))
            )
        ''')

        # --- persons table -------------------------------------------------
        conn.execute('''
            CREATE TABLE IF NOT EXISTS persons (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                name             TEXT    UNIQUE NOT NULL,
                age              INTEGER,
                place_of_birth   TEXT,
                address          TEXT,
                profile_pic_path TEXT,
                added_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL
            )
        ''')

        # --- recognition_logs table ----------------------------------------
        conn.execute('''
            CREATE TABLE IF NOT EXISTS recognition_logs (
                id                INTEGER  PRIMARY KEY AUTOINCREMENT,
                timestamp         DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                recognized_person TEXT,
                confidence        REAL,
                log_type          TEXT     NOT NULL,
                user_id           INTEGER  REFERENCES users(id) ON DELETE SET NULL
            )
        ''')

        # --- watchlist table -----------------------------------------------
        # Persons in this table trigger SMS and alarm alerts when recognised.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS watchlist (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT    UNIQUE NOT NULL,
                reason      TEXT,
                added_by    INTEGER REFERENCES users(id) ON DELETE SET NULL,
                added_at    DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
        ''')
        """
        person_name is UNIQUE so the same person cannot be added twice.
        reason stores why they are flagged (e.g. "Theft suspect", "VIP visitor").
        added_by records which admin added them for accountability.
        """

        # --- alert_log table ----------------------------------------------
        # Tracks when alerts were last sent to enforce ALERT_COOLDOWN_SECONDS.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS alert_log (
                id          INTEGER  PRIMARY KEY AUTOINCREMENT,
                person_name TEXT     NOT NULL,
                alert_type  TEXT     NOT NULL,
                sent_at     DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
        ''')

        """
        alert_type can be "sms" or "alarm".
        Before sending an alert, we check this table to see if one was sent
        recently for the same person — preventing alert flooding.
        """
        # --- indexes -------------------------------------------------------
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_logs_timestamp "
            "ON recognition_logs(timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_logs_person "
            "ON recognition_logs(recognized_person)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alert_log_person "
            "ON alert_log(person_name, sent_at)"
        )

        # --- default admin -------------------------------------------------
        row = conn.execute(
            "SELECT id FROM users WHERE username = ?", ("admin",)
        ).fetchone()

        if not row:
            admin_password = os.environ.get("ADMIN_PASSWORD", "changeme123!")
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                ("admin", hash_password(admin_password), "admin")
            )
            print("Default admin user created. "
                  "Set ADMIN_PASSWORD env var before deploying.")


# ---------------------------------------------------------------------------
# User management
# ---------------------------------------------------------------------------

def authenticate_user(username: str, password: str) -> dict | None:
    """
    Returns a user dict {id, username, role} on success, or None on failure.
    """
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, role FROM users WHERE username = ?",
            (username,)
        ).fetchone()

    if row and verify_password(password, row["password_hash"]):
        return {"id": row["id"], "username": row["username"], "role": row["role"]}
    return None


def register_user(username: str, password: str, role: str = "user") -> bool:
    """
    Registers a new user. Returns True on success, False if the username
    is already taken or another error occurs.
    """
    if not username or not username.strip():
        raise ValueError("Username cannot be empty.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if role not in ("admin", "user", "data_entry"):
        raise ValueError(f"Invalid role: {role}")

    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, hash_password(password), role)
            )
        return True
    except sqlite3.IntegrityError:
        return False


def get_all_users() -> list[dict]:
    """Returns every user (id, username, role) ordered alphabetically."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, username, role FROM users ORDER BY username"
        ).fetchall()
    return [dict(row) for row in rows]


def update_user_role(user_id: int, new_role: str) -> bool:
    """Updates a user's role. Returns True on success."""
    if new_role not in ("admin", "user", "data_entry"):
        raise ValueError(f"Invalid role: {new_role}")

    try:
        with get_db() as conn:
            conn.execute(
                "UPDATE users SET role = ? WHERE id = ?", (new_role, user_id)
            )
        return True
    except Exception as e:
        print(f"Error updating user role: {e}")
        return False


def delete_user(user_id: int) -> bool:
    """
    Deletes a user by ID. Recognition logs and persons added by this user
    retain their records but have their user_id set to NULL.
    """
    try:
        with get_db() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return True
    except Exception as e:
        print(f"Error deleting user: {e}")
        return False


# ---------------------------------------------------------------------------
# Person data management
# ---------------------------------------------------------------------------

def save_person_data(
    name: str,
    age: int | None,
    place_of_birth: str,
    address: str,
    profile_pic_path: str,
    added_by_user_id: int
) -> bool:
    """
    Inserts a new person or updates an existing record (matched by name).
    Uses an UPSERT so the caller does not need to know whether the record
    already exists; the record is updated with the new metadata while
    preserving the original Primary Key.

    """
    if not name or not name.strip():
        raise ValueError("Person name cannot be empty.")

    safe_pic_path = os.path.basename(profile_pic_path) if profile_pic_path else None

    try:
        with get_db() as conn:
            conn.execute('''
                INSERT INTO persons
                    (name, age, place_of_birth, address, profile_pic_path, added_by_user_id)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    age              = excluded.age,
                    place_of_birth   = excluded.place_of_birth,
                    address          = excluded.address,
                    profile_pic_path = excluded.profile_pic_path,
                    added_by_user_id = excluded.added_by_user_id
            ''', (name.strip(), age, place_of_birth, address, safe_pic_path, added_by_user_id))
        return True
    except Exception as e:
        print(f"Error saving person data: {e}")
        return False


def get_person_data(name: str) -> dict | None:
    """Retrieves a person's record by name, or None if not found."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT name, age, place_of_birth, address, profile_pic_path "
            "FROM persons WHERE name = ?",
            (name,)
        ).fetchone()
    return dict(row) if row else None


def get_all_person_names() -> list[str]:
    """Returns a sorted list of all person names in the database."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT name FROM persons ORDER BY name"
        ).fetchall()
    return [row["name"] for row in rows]


# ---------------------------------------------------------------------------
# Recognition event logging
# ---------------------------------------------------------------------------

def log_recognition_event(
    recognized_person: str,
    confidence: float | None,
    log_type: str,
    user_id: int | None
) -> None:
    """
    Records a face recognition event.

    Parameters
    ----------
    recognized_person : Name of the matched person, or "Unknown".
    confidence        : Match confidence score (0.0 – 1.0), or None.
    log_type          : Source of the event: "realtime", "uploaded_image",
                        "video_upload", or "data_capture".
    user_id           : ID of the logged-in user who triggered the event.
    """
    with get_db() as conn:
        conn.execute(
            '''
            INSERT INTO recognition_logs
                (recognized_person, confidence, log_type, user_id)
            VALUES (?, ?, ?, ?)
            ''',
            (recognized_person, confidence, log_type, user_id)
        )


def get_recognition_logs() -> list[dict]:
    """
    Returns all recognition events, newest first, with the triggering
    user's username joined in.
    """
    with get_db() as conn:
        rows = conn.execute('''
            SELECT
                rl.timestamp,
                rl.log_type,
                u.username,
                rl.recognized_person,
                rl.confidence
            FROM recognition_logs rl
            LEFT JOIN users u ON rl.user_id = u.id
            ORDER BY rl.timestamp DESC
        ''').fetchall()

    logs = []
    for row in rows:
        confidence = row["confidence"]
        logs.append({
            "timestamp":   row["timestamp"],
            "event_type":  row["log_type"],
            "username":    row["username"] or "N/A",
            "person_name": row["recognized_person"] or "Unknown",
            "details":     f"Confidence: {confidence:.2f}" if confidence is not None else "N/A"
        })
    return logs


# ---------------------------------------------------------------------------
# Watchlist management
# ---------------------------------------------------------------------------

def add_to_watchlist(person_name: str, reason: str, added_by: int) -> bool:
    """
    Adds a person to the watchlist so they trigger alerts when recognised.

    Parameters
    ----------
    person_name : Must match a name in the persons table exactly.
    reason      : Why this person is being watched (shown in alerts).
    added_by    : user_id of the admin who added them.

    Returns True on success, False if already on the watchlist.
    """
    if not person_name or not person_name.strip():
        raise ValueError("Person name cannot be empty.")

    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO watchlist (person_name, reason, added_by) VALUES (?, ?, ?)",
                (person_name.strip(), reason, added_by)
            )
        return True
    except sqlite3.IntegrityError:
        # UNIQUE constraint — person already on watchlist
        return False
    except Exception as e:
        print(f"Error adding to watchlist: {e}")
        return False


def remove_from_watchlist(person_name: str) -> bool:
    """Removes a person from the watchlist. Returns True on success."""
    try:
        with get_db() as conn:
            conn.execute(
                "DELETE FROM watchlist WHERE person_name = ?", (person_name,)
            )
        return True
    except Exception as e:
        print(f"Error removing from watchlist: {e}")
        return False


def is_on_watchlist(person_name: str) -> bool:
    """Returns True if the person is on the watchlist."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT id FROM watchlist WHERE person_name = ?", (person_name,)
        ).fetchone()
    return row is not None


def get_watchlist() -> list[dict]:
    """
    Returns all watchlist entries with person name, reason, who added them,
    and when. Ordered by most recently added first.
    """
    with get_db() as conn:
        rows = conn.execute('''
            SELECT
                w.person_name,
                w.reason,
                u.username  AS added_by_username,
                w.added_at
            FROM watchlist w
            LEFT JOIN users u ON w.added_by = u.id
            ORDER BY w.added_at DESC
        ''').fetchall()
    return [dict(row) for row in rows]


def get_watchlist_reason(person_name: str) -> str | None:
    """Returns the reason a person is on the watchlist, or None if not found."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT reason FROM watchlist WHERE person_name = ?", (person_name,)
        ).fetchone()
    return row["reason"] if row else None


# ---------------------------------------------------------------------------
# Alert cooldown tracking
# ---------------------------------------------------------------------------

def _was_alert_sent_recently(person_name: str, alert_type: str) -> bool:
    """
    Returns True if an alert of the given type was sent for this person
    within ALERT_COOLDOWN_SECONDS. Prevents alert flooding.

    This is an internal helper — call trigger_alerts() from outside.
    """
    cutoff = time.time() - ALERT_COOLDOWN_SECONDS
    cutoff_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cutoff))

    with get_db() as conn:
        row = conn.execute(
            '''
            SELECT id FROM alert_log
            WHERE person_name = ?
              AND alert_type  = ?
              AND sent_at     > ?
            LIMIT 1
            ''',
            (person_name, alert_type, cutoff_str)
        ).fetchone()
    return row is not None


def _record_alert_sent(person_name: str, alert_type: str) -> None:
    """Records that an alert was sent. Used by trigger_alerts()."""
    with get_db() as conn:
        conn.execute(
            "INSERT INTO alert_log (person_name, alert_type) VALUES (?, ?)",
            (person_name, alert_type)
        )


# ---------------------------------------------------------------------------
# SMS alert (Twilio)
# ---------------------------------------------------------------------------

def send_sms_alert(person_name: str, confidence: float, event_type: str) -> None:
    """
    Sends an SMS alert via Twilio when a watchlisted person is recognised.

    Requires environment variables:
        TWILIO_SID    — your Twilio Account SID
        TWILIO_TOKEN  — your Twilio Auth Token
        TWILIO_FROM   — your Twilio phone number  (e.g. +12345678901)
        ALERT_TO      — destination phone number  (e.g. +256700000000)

    If any variable is missing, the function logs a warning and returns.
    Does nothing if an SMS was already sent within ALERT_COOLDOWN_SECONDS.
    """
    # Check all credentials are present
    if not all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN,
                TWILIO_FROM_NUMBER, ALERT_TO_NUMBER]):
        print("SMS alert skipped: Twilio credentials not set in environment variables.")
        print("  Set: TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, ALERT_TO")
        return

    # Enforce cooldown
    if _was_alert_sent_recently(person_name, "sms"):
        print(f"SMS alert suppressed for '{person_name}' — cooldown active.")
        return

    reason = get_watchlist_reason(person_name) or "No reason recorded"

    try:
        from twilio.rest import Client
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        body = (
            f"SECURITY ALERT — Black_At_Face_Systems\n"
            f"Person:     {person_name}\n"
            f"Reason:     {reason}\n"
            f"Confidence: {confidence:.0%}\n"
            f"Source:     {event_type}\n"
            f"Time:       {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        message = client.messages.create(
            body=body,
            from_=TWILIO_FROM_NUMBER,
            to=ALERT_TO_NUMBER
        )
        _record_alert_sent(person_name, "sms")
        print(f"SMS alert sent for '{person_name}'. SID: {message.sid}")

    except ImportError:
        print("SMS alert failed: twilio package not installed. Run: pip install twilio")
    except Exception as e:
        print(f"SMS alert failed: {e}")


# ---------------------------------------------------------------------------
# Alarm alert (audio)
# ---------------------------------------------------------------------------

def play_alarm() -> None:
    """
    Plays an alarm sound using pygame.

    Requires:
        - pygame installed:  pip install pygame
        - An alarm sound file at ALARM_SOUND_PATH (default: alarm.wav)
          Place alarm.wav in the same folder as this script, or set the
          ALARM_SOUND environment variable to the full path of any .wav file.

    Does nothing (with a warning) if pygame is not installed or the file
    is missing — so the rest of the app keeps running.
    Does nothing if an alarm was already played within ALERT_COOLDOWN_SECONDS.
    """
    if not os.path.exists(ALARM_SOUND_PATH):
        print(f"Alarm skipped: sound file not found at '{ALARM_SOUND_PATH}'.")
        print("  Place an alarm.wav file in the project folder, or set ALARM_SOUND.")
        return

    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(ALARM_SOUND_PATH)
        pygame.mixer.music.play()
        print(f"Alarm played: {ALARM_SOUND_PATH}")
    except ImportError:
        print("Alarm failed: pygame not installed. Run: pip install pygame")
    except Exception as e:
        print(f"Alarm failed: {e}")


# ---------------------------------------------------------------------------
# Combined alert trigger — call this from main.py
# ---------------------------------------------------------------------------

def trigger_alerts(
    person_name: str,
    confidence: float,
    event_type: str,
    send_sms: bool = True,
    sound_alarm: bool = True
) -> None:
    """
    Master alert function. Call this from main.py whenever a recognised
    person needs to be checked against the watchlist.

    It:
      1. Checks if the person is on the watchlist
      2. Fires SMS and/or alarm alerts in separate threads
      3. Respects cooldown — won't flood if called every frame

    Parameters
    ----------
    person_name  : Name of the recognised person.
    confidence   : Recognition confidence score (0.0 – 1.0).
    event_type   : "realtime", "video_upload", or "uploaded_image".
    send_sms     : Whether to send an SMS alert (default True).
    sound_alarm  : Whether to play the alarm sound (default True).

    Example usage in main.py:
        trigger_alerts(predicted_name, confidence, "realtime")
    """
    if person_name in ("Unknown", "None", "No Face Detected"):
        return  # Never alert for unrecognised faces

    if not is_on_watchlist(person_name):
        return  # Not a person of interest

    if send_sms:
        threading.Thread(
            target=send_sms_alert,
            args=(person_name, confidence, event_type),
            daemon=True
        ).start()
        """
        Running in a daemon thread means the SMS call (1-3 seconds over network)
        does not stall the recognition loop or the UI.
        daemon=True means if the main app exits, this thread is killed automatically.
        """

    if sound_alarm:
        if not _was_alert_sent_recently(person_name, "alarm"):
            _record_alert_sent(person_name, "alarm")
            threading.Thread(target=play_alarm, daemon=True).start()


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.environ.setdefault("ADMIN_PASSWORD", "SecureAdmin1!")

    init_db()
    print("Database initialised.\n")

    # Register test users
    try:
        if register_user("testuser", "Testpass1", "user"):
            print("Test user registered.")
        else:
            print("Test user already exists.")
    except ValueError as e:
        print(f"Validation error: {e}")

    # Authenticate
    admin  = authenticate_user("admin",    "SecureAdmin1!")
    tester = authenticate_user("testuser", "Testpass1")
    print(f"Admin login:     {admin}")
    print(f"Test user login: {tester}\n")

    # Save persons
    if admin:
        save_person_data("Justine Onyango", 30, "Busia",  "123 Main St",    "justine.jpg", admin["id"])
    if tester:
        save_person_data("Brenda Hope",     25, "Lira",   "456 Obote Ave",  "Brenda.jpg",  tester["id"])

    print("All persons:", get_all_person_names())
    print("Justine data:", get_person_data("Justine Onyango"), "\n")

    # Watchlist test
    if admin:
        added = add_to_watchlist("Justine Onyango", "Testing watchlist feature", admin["id"])
        print(f"Added Justine to watchlist: {added}")
        print(f"Justine on watchlist: {is_on_watchlist('Justine Onyango')}")
        print(f"Brenda on watchlist:  {is_on_watchlist('Brenda Hope')}")
        print(f"Watchlist: {get_watchlist()}\n")

    # Log events
    if admin:
        log_recognition_event("Justine Onyango", 0.95, "realtime",       admin["id"])
        log_recognition_event("Unknown",          None, "realtime",       admin["id"])
    if tester:
        log_recognition_event("Brenda Hope",      0.88, "uploaded_image", tester["id"])

    print("--- Recognition Logs ---")
    for log in get_recognition_logs():
        print(log)

    # Alert test (will print warnings since Twilio creds not set)
    print("\n--- Alert Test (expects warnings, not errors) ---")
    trigger_alerts("Justine Onyango", 0.95, "realtime")
