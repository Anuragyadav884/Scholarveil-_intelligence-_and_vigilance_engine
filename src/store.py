"""
SQLite-backed session store -- replaces the earlier in-memory dict so
anomaly history actually survives a process restart. Swap for
Postgres/Redis at higher scale (this is a single-file WAL-mode SQLite DB,
fine for a single-instance deployment or local dev, not for multi-worker
horizontal scaling without a shared DB).
"""
import sqlite3
import json
import time
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "sessions.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    reference_signature BLOB,
    frames_analyzed INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    anomaly_type TEXT,
    confirmed INTEGER DEFAULT 0,
    ts REAL DEFAULT (strftime('%s','now')),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE TABLE IF NOT EXISTS anomaly_streaks (
    session_id TEXT,
    anomaly_type TEXT,
    streak INTEGER DEFAULT 0,
    PRIMARY KEY (session_id, anomaly_type)
);
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'student',
    department TEXT,
    section TEXT,
    phone TEXT,
    email TEXT,
    roll_no TEXT,
    created_at REAL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS exams (
    exam_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_by TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    is_published INTEGER DEFAULT 0,
    department TEXT,
    section TEXT,
    opens_at REAL,
    closes_at REAL,
    created_at REAL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS questions (
    question_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exam_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    qtype TEXT NOT NULL,
    choices TEXT,
    correct_answer TEXT,
    FOREIGN KEY(exam_id) REFERENCES exams(exam_id)
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exam_id INTEGER NOT NULL,
    student_id TEXT NOT NULL,
    started_at REAL DEFAULT (strftime('%s','now')),
    submitted_at REAL,
    score REAL,
    max_score REAL,
    frames_during_attempt INTEGER,
    UNIQUE(exam_id, student_id),
    FOREIGN KEY(exam_id) REFERENCES exams(exam_id)
);
CREATE TABLE IF NOT EXISTS answers (
    attempt_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,
    answer TEXT,
    is_correct INTEGER,
    PRIMARY KEY (attempt_id, question_id),
    FOREIGN KEY(attempt_id) REFERENCES attempts(attempt_id)
);
CREATE TABLE IF NOT EXISTS frame_log (
    session_id TEXT,
    ts REAL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_frame_log ON frame_log(session_id, ts);
CREATE TABLE IF NOT EXISTS liveness_state (
    session_id TEXT PRIMARY KEY,
    frames_since_blink INTEGER DEFAULT 0
);
"""

# No blink across this many consecutive analyzed frames (with a face
# present) suggests a static photo instead of a live person. At one frame
# every 2s this is ~1 minute; normal humans blink every 2-10 seconds.
LIVENESS_FRAME_WINDOW = 30

# Grace period (seconds) past the exam deadline during which a submit is
# still accepted, to absorb network/clock slop.
SUBMIT_GRACE_SECONDS = 30

# A raw per-frame anomaly only becomes a *confirmed* anomaly once it has
# been observed in this many consecutive analyzed frames. This suppresses
# single-frame noise (a blink, one bad landmark fit) without hiding real
# sustained behavior.
CONFIRMATION_STREAK = 3


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with _conn() as conn:
        conn.executescript(SCHEMA)
        # Migration for databases created before the temporal-anomaly feature.
        cols = [r[1] for r in conn.execute("PRAGMA table_info(anomalies)").fetchall()]
        if "confirmed" not in cols:
            conn.execute("ALTER TABLE anomalies ADD COLUMN confirmed INTEGER DEFAULT 0")
        # Migration: carry accounts from the pre-role 'proctors' table into
        # 'users' (they keep full proctor privileges).
        has_proctors = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proctors'"
        ).fetchone()
        if has_proctors:
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, password_hash, role, created_at) "
                "SELECT proctor_id, password_hash, 'proctor', created_at FROM proctors"
            )
            conn.execute("DROP TABLE proctors")
        # Migration: dept/section/scheduling columns for pre-existing DBs.
        user_cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        for col in ("department", "section", "phone", "email", "roll_no"):
            if col not in user_cols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT")
        # Phone must be unique so login-by-phone is unambiguous. Partial
        # index: legacy rows with NULL phone don't collide.
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_phone ON users(phone) WHERE phone IS NOT NULL"
        )
        exam_cols = [r[1] for r in conn.execute("PRAGMA table_info(exams)").fetchall()]
        for col, ctype in (("department", "TEXT"), ("section", "TEXT"),
                           ("opens_at", "REAL"), ("closes_at", "REAL")):
            if col not in exam_cols:
                conn.execute(f"ALTER TABLE exams ADD COLUMN {col} {ctype}")


def get_or_create_session(session_id: str):
    with _conn() as conn:
        conn.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (session_id,))


def set_reference(session_id: str, signature_bytes: bytes):
    with _conn() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, reference_signature) VALUES (?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET reference_signature=excluded.reference_signature",
            (session_id, signature_bytes),
        )


def get_reference(session_id: str) -> bytes | None:
    with _conn() as conn:
        row = conn.execute("SELECT reference_signature FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return row[0] if row else None


def record_frame(session_id: str, anomalies: list[str]) -> list[str]:
    """Record one analyzed frame. Returns the subset of anomalies that are
    *confirmed* (sustained for CONFIRMATION_STREAK consecutive frames)."""
    confirmed = []
    with _conn() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, frames_analyzed) VALUES (?, 1) "
            "ON CONFLICT(session_id) DO UPDATE SET frames_analyzed = frames_analyzed + 1",
            (session_id,),
        )
        # Per-frame timestamp, used to measure monitoring coverage during
        # an exam attempt window.
        conn.execute("INSERT INTO frame_log (session_id) VALUES (?)", (session_id,))
        # Reset streaks for anomaly types absent in this frame.
        if anomalies:
            placeholders = ",".join("?" * len(anomalies))
            conn.execute(
                f"DELETE FROM anomaly_streaks WHERE session_id=? AND anomaly_type NOT IN ({placeholders})",
                (session_id, *anomalies),
            )
        else:
            conn.execute("DELETE FROM anomaly_streaks WHERE session_id=?", (session_id,))

        for a in anomalies:
            conn.execute(
                "INSERT INTO anomaly_streaks (session_id, anomaly_type, streak) VALUES (?, ?, 1) "
                "ON CONFLICT(session_id, anomaly_type) DO UPDATE SET streak = streak + 1",
                (session_id, a),
            )
            streak = conn.execute(
                "SELECT streak FROM anomaly_streaks WHERE session_id=? AND anomaly_type=?",
                (session_id, a),
            ).fetchone()[0]
            is_confirmed = 1 if streak >= CONFIRMATION_STREAK else 0
            if is_confirmed:
                confirmed.append(a)
            conn.execute(
                "INSERT INTO anomalies (session_id, anomaly_type, confirmed) VALUES (?, ?, ?)",
                (session_id, a, is_confirmed),
            )
    return confirmed


def get_summary(session_id: str) -> dict:
    with _conn() as conn:
        row = conn.execute(
            "SELECT frames_analyzed, reference_signature FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        frames, ref = row if row else (0, None)
        counts = conn.execute(
            "SELECT anomaly_type, COUNT(*) FROM anomalies WHERE session_id=? GROUP BY anomaly_type",
            (session_id,),
        ).fetchall()
        confirmed_counts = conn.execute(
            "SELECT anomaly_type, COUNT(*) FROM anomalies WHERE session_id=? AND confirmed=1 GROUP BY anomaly_type",
            (session_id,),
        ).fetchall()
        return {
            "frames_analyzed": frames,
            "has_reference": ref is not None,
            "anomaly_counts": dict(counts),
            "confirmed_anomaly_counts": dict(confirmed_counts),
        }


def list_sessions() -> list[dict]:
    """All sessions with frame counts and confirmed-anomaly totals, for the
    teacher/proctor dashboard."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT s.session_id, s.frames_analyzed, s.reference_signature IS NOT NULL, "
            "  (SELECT COUNT(*) FROM anomalies a WHERE a.session_id = s.session_id AND a.confirmed = 1) "
            "FROM sessions s ORDER BY s.session_id"
        ).fetchall()
        return [
            {"session_id": sid, "frames_analyzed": frames,
             "has_reference": bool(has_ref), "confirmed_anomalies": confirmed}
            for sid, frames, has_ref, confirmed in rows
        ]


def get_anomaly_timeline(session_id: str) -> list[dict]:
    """Chronological anomaly events for the session report."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT anomaly_type, confirmed, ts FROM anomalies WHERE session_id=? ORDER BY ts, id",
            (session_id,),
        ).fetchall()
        return [{"type": t, "confirmed": bool(c), "ts": ts} for t, c, ts in rows]


def update_liveness(session_id: str, face_present: bool, is_blinking: bool) -> bool:
    """Track blink recency. Returns True when the no-blink window is
    exceeded (possible photo spoof -> 'liveness_check_failed')."""
    with _conn() as conn:
        if not face_present or is_blinking:
            conn.execute(
                "INSERT INTO liveness_state (session_id, frames_since_blink) VALUES (?, 0) "
                "ON CONFLICT(session_id) DO UPDATE SET frames_since_blink = 0",
                (session_id,),
            )
            return False
        conn.execute(
            "INSERT INTO liveness_state (session_id, frames_since_blink) VALUES (?, 1) "
            "ON CONFLICT(session_id) DO UPDATE SET frames_since_blink = frames_since_blink + 1",
            (session_id,),
        )
        count = conn.execute(
            "SELECT frames_since_blink FROM liveness_state WHERE session_id=?", (session_id,)
        ).fetchone()[0]
        return count >= LIVENESS_FRAME_WINDOW


# Browser-reported integrity events (tab switches etc.) are recorded as
# pre-confirmed anomalies: they are discrete facts, not noisy per-frame
# estimates, so the streak filter doesn't apply.
BROWSER_EVENT_TYPES = ("tab_switch", "fullscreen_exit", "copy_paste")


def record_integrity_event(session_id: str, event_type: str):
    with _conn() as conn:
        conn.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (session_id,))
        conn.execute(
            "INSERT INTO anomalies (session_id, anomaly_type, confirmed) VALUES (?, ?, 1)",
            (session_id, event_type),
        )


def get_confirmed_anomalies_since(last_id: int) -> list[dict]:
    """Confirmed anomalies newer than last_id, for the SSE live feed."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, session_id, anomaly_type, ts FROM anomalies "
            "WHERE confirmed=1 AND id > ? ORDER BY id LIMIT 100",
            (last_id,),
        ).fetchall()
        return [{"id": r[0], "session_id": r[1], "anomaly_type": r[2], "ts": r[3]} for r in rows]


def latest_anomaly_id() -> int:
    with _conn() as conn:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM anomalies").fetchone()
        return row[0]


# --- Exams / question papers ---

def create_exam(title: str, created_by: str, duration_minutes: int, questions: list[dict],
                department: str | None = None, section: str | None = None,
                opens_at: float | None = None, closes_at: float | None = None) -> int:
    """Create an exam with its questions. department/section NULL = all;
    opens_at/closes_at NULL = always available. Each question dict:
    {text, qtype: 'mcq'|'short_text', choices: list|None, correct_answer: str|None}"""
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO exams (title, created_by, duration_minutes, department, section, opens_at, closes_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, created_by, duration_minutes, department, section, opens_at, closes_at),
        )
        exam_id = cur.lastrowid
        for pos, q in enumerate(questions):
            conn.execute(
                "INSERT INTO questions (exam_id, position, text, qtype, choices, correct_answer) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (exam_id, pos, q["text"], q["qtype"],
                 json.dumps(q.get("choices")) if q.get("choices") else None,
                 q.get("correct_answer")),
            )
        return exam_id


_EXAM_COLS = ("e.exam_id, e.title, e.created_by, e.duration_minutes, e.is_published, "
              "e.department, e.section, e.opens_at, e.closes_at")


def _exam_row_to_dict(r, question_count=None) -> dict:
    d = {"exam_id": r[0], "title": r[1], "created_by": r[2], "duration_minutes": r[3],
         "is_published": bool(r[4]), "department": r[5], "section": r[6],
         "opens_at": r[7], "closes_at": r[8]}
    if question_count is not None:
        d["question_count"] = question_count
    return d


def get_exam(exam_id: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            f"SELECT {_EXAM_COLS} FROM exams e WHERE e.exam_id=?", (exam_id,)
        ).fetchone()
        return _exam_row_to_dict(row) if row else None


def list_exams(published_only: bool, created_by: str | None = None,
               for_department: str | None = None, for_section: str | None = None) -> list[dict]:
    """for_department/for_section: filter to exams targeting that student
    (an exam with NULL department/section matches everyone). Filtering is
    done in SQL so unpublished or other-section exams never leave the DB."""
    q = (f"SELECT {_EXAM_COLS}, "
         "(SELECT COUNT(*) FROM questions WHERE exam_id=e.exam_id) FROM exams e")
    conds, params = [], []
    if published_only:
        conds.append("e.is_published=1")
    if created_by:
        conds.append("e.created_by=?")
        params.append(created_by)
    if for_department is not None:
        conds.append("(e.department IS NULL OR e.department=?)")
        params.append(for_department)
    if for_section is not None:
        conds.append("(e.section IS NULL OR e.section=?)")
        params.append(for_section)
    if conds:
        q += " WHERE " + " AND ".join(conds)
    q += " ORDER BY e.exam_id DESC"
    with _conn() as conn:
        return [_exam_row_to_dict(r, question_count=r[9]) for r in conn.execute(q, params).fetchall()]


def exam_window_state(exam: dict, now: float) -> str:
    """'upcoming' | 'open' | 'closed' relative to the availability window."""
    if exam["opens_at"] is not None and now < exam["opens_at"]:
        return "upcoming"
    if exam["closes_at"] is not None and now > exam["closes_at"]:
        return "closed"
    return "open"


def publish_exam(exam_id: int):
    with _conn() as conn:
        conn.execute("UPDATE exams SET is_published=1 WHERE exam_id=?", (exam_id,))


def get_questions(exam_id: int, include_answers: bool) -> list[dict]:
    """Questions for an exam. include_answers=False strips correct_answer
    (what students receive)."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT question_id, position, text, qtype, choices, correct_answer "
            "FROM questions WHERE exam_id=? ORDER BY position",
            (exam_id,),
        ).fetchall()
    out = []
    for qid, pos, text, qtype, choices, correct in rows:
        q = {"question_id": qid, "position": pos, "text": text, "qtype": qtype,
             "choices": json.loads(choices) if choices else None}
        if include_answers:
            q["correct_answer"] = correct
        out.append(q)
    return out


# --- Exam attempts / answers ---

def start_attempt(exam_id: int, student_id: str, duration_minutes: int) -> dict | None:
    """Create an attempt; returns None if the student already has one."""
    with _conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO attempts (exam_id, student_id) VALUES (?, ?)", (exam_id, student_id)
            )
        except sqlite3.IntegrityError:
            return None
        attempt_id = cur.lastrowid
        started = conn.execute(
            "SELECT started_at FROM attempts WHERE attempt_id=?", (attempt_id,)
        ).fetchone()[0]
        return {"attempt_id": attempt_id, "started_at": started,
                "deadline": started + duration_minutes * 60}


def get_attempt(exam_id: int, student_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT attempt_id, started_at, submitted_at, score, max_score, frames_during_attempt "
            "FROM attempts WHERE exam_id=? AND student_id=?",
            (exam_id, student_id),
        ).fetchone()
        if not row:
            return None
        return {"attempt_id": row[0], "started_at": row[1], "submitted_at": row[2],
                "score": row[3], "max_score": row[4], "frames_during_attempt": row[5]}


def save_answer(attempt_id: int, question_id: int, answer: str):
    with _conn() as conn:
        conn.execute(
            "INSERT INTO answers (attempt_id, question_id, answer) VALUES (?, ?, ?) "
            "ON CONFLICT(attempt_id, question_id) DO UPDATE SET answer=excluded.answer",
            (attempt_id, question_id, answer),
        )


def submit_attempt(exam_id: int, student_id: str, session_frames_counter) -> dict | None:
    """Grade MCQs, stamp submitted_at, and record monitoring coverage.
    session_frames_counter(student_id, start_ts, end_ts) -> frames analyzed
    in the window. Returns the graded attempt, or None if no open attempt."""
    attempt = get_attempt(exam_id, student_id)
    if attempt is None or attempt["submitted_at"] is not None:
        return None
    now = time.time()
    with _conn() as conn:
        questions = {
            qid: (qtype, correct) for qid, qtype, correct in conn.execute(
                "SELECT question_id, qtype, correct_answer FROM questions WHERE exam_id=?", (exam_id,)
            ).fetchall()
        }
        answers = dict(conn.execute(
            "SELECT question_id, answer FROM answers WHERE attempt_id=?", (attempt["attempt_id"],)
        ).fetchall())

        score = 0.0
        max_score = 0.0
        for qid, (qtype, correct) in questions.items():
            if qtype != "mcq":
                continue  # short_text is teacher-reviewed, not auto-scored
            max_score += 1
            given = answers.get(qid)
            is_correct = 1 if (given is not None and str(given) == str(correct)) else 0
            score += is_correct
            conn.execute(
                "UPDATE answers SET is_correct=? WHERE attempt_id=? AND question_id=?",
                (is_correct, attempt["attempt_id"], qid),
            )

        frames = session_frames_counter(student_id, attempt["started_at"], now)
        conn.execute(
            "UPDATE attempts SET submitted_at=?, score=?, max_score=?, frames_during_attempt=? "
            "WHERE attempt_id=?",
            (now, score, max_score, frames, attempt["attempt_id"]),
        )
    return get_attempt(exam_id, student_id)


def count_frames_in_window(session_id: str, start_ts: float, end_ts: float) -> int:
    """Frames analyzed for a session between two timestamps (via frame_log)."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM frame_log WHERE session_id=? AND ts BETWEEN ? AND ?",
            (session_id, start_ts, end_ts),
        ).fetchone()
        return row[0] if row else 0


def exam_results(exam_id: int) -> list[dict]:
    """All attempts for an exam with scores, monitoring stats and the
    student's department/section."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT a.student_id, a.started_at, a.submitted_at, a.score, a.max_score, "
            "  a.frames_during_attempt, "
            "  (SELECT COUNT(*) FROM anomalies an WHERE an.session_id = a.student_id "
            "     AND an.confirmed = 1 AND an.ts BETWEEN a.started_at AND COALESCE(a.submitted_at, strftime('%s','now'))), "
            "  u.department, u.section "
            "FROM attempts a LEFT JOIN users u ON u.user_id = a.student_id "
            "WHERE a.exam_id=? ORDER BY a.started_at",
            (exam_id,),
        ).fetchall()
        return [
            {"student_id": r[0], "started_at": r[1], "submitted_at": r[2], "score": r[3],
             "max_score": r[4], "frames_during_attempt": r[5], "confirmed_anomalies_during_attempt": r[6],
             "department": r[7], "section": r[8]}
            for r in rows
        ]


def grade_short_text(exam_id: int, student_id: str, question_id: int, is_correct: bool) -> bool:
    """Teacher grades one short-text answer. Updates the answer's mark and
    recomputes the attempt's score/max_score to include graded short-text
    questions. Returns False if the attempt/answer doesn't exist."""
    attempt = get_attempt(exam_id, student_id)
    if attempt is None or attempt["submitted_at"] is None:
        return False
    with _conn() as conn:
        qtype = conn.execute(
            "SELECT qtype FROM questions WHERE question_id=? AND exam_id=?",
            (question_id, exam_id),
        ).fetchone()
        if not qtype or qtype[0] != "short_text":
            return False
        cur = conn.execute(
            "UPDATE answers SET is_correct=? WHERE attempt_id=? AND question_id=?",
            (1 if is_correct else 0, attempt["attempt_id"], question_id),
        )
        if cur.rowcount == 0:
            return False
        # Recompute: MCQs (all auto-graded) + graded short-text answers.
        score, max_score = conn.execute(
            "SELECT COALESCE(SUM(a.is_correct), 0), "
            "  (SELECT COUNT(*) FROM questions q2 WHERE q2.exam_id=? AND q2.qtype='mcq') + "
            "  (SELECT COUNT(*) FROM answers a2 JOIN questions q3 ON q3.question_id=a2.question_id "
            "     WHERE a2.attempt_id=? AND q3.qtype='short_text' AND a2.is_correct IS NOT NULL) "
            "FROM answers a WHERE a.attempt_id=? AND a.is_correct IS NOT NULL",
            (exam_id, attempt["attempt_id"], attempt["attempt_id"]),
        ).fetchone()
        conn.execute(
            "UPDATE attempts SET score=?, max_score=? WHERE attempt_id=?",
            (float(score), float(max_score), attempt["attempt_id"]),
        )
    return True


def get_answers_for_attempt(attempt_id: int) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT q.position, q.text, q.qtype, a.answer, a.is_correct, q.question_id "
            "FROM answers a JOIN questions q ON q.question_id = a.question_id "
            "WHERE a.attempt_id=? ORDER BY q.position",
            (attempt_id,),
        ).fetchall()
        return [{"position": r[0], "text": r[1], "qtype": r[2], "answer": r[3],
                 "is_correct": r[4], "question_id": r[5]}
                for r in rows]


# --- User credentials (student / teacher / proctor) ---

def create_user(user_id: str, password_hash: str, role: str,
                department: str | None = None, section: str | None = None,
                phone: str | None = None, email: str | None = None,
                roll_no: str | None = None) -> str | None:
    """Create a user account. Returns None on success, or an error reason
    ('user_id' | 'phone') when a uniqueness constraint is violated."""
    with _conn() as conn:
        if phone:
            # A phone that equals someone's user_id (or vice versa) would make
            # login-by-phone ambiguous -- reject at registration.
            clash = conn.execute("SELECT 1 FROM users WHERE user_id=?", (phone,)).fetchone()
            if clash:
                return "phone"
        if user_id.isdigit():
            clash = conn.execute("SELECT 1 FROM users WHERE phone=?", (user_id,)).fetchone()
            if clash:
                return "user_id"
        try:
            conn.execute(
                "INSERT INTO users (user_id, password_hash, role, department, section, phone, email, roll_no) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, password_hash, role, department, section, phone, email, roll_no),
            )
            return None
        except sqlite3.IntegrityError as e:
            return "phone" if "phone" in str(e) else "user_id"


def get_user(user_id: str) -> tuple[str, str] | None:
    """Return (password_hash, role) for a user, or None if unknown."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT password_hash, role FROM users WHERE user_id=?", (user_id,)
        ).fetchone()
        return (row[0], row[1]) if row else None


def resolve_login(identifier: str) -> tuple[str, str, str] | None:
    """Resolve a login identifier (user_id first, then phone) to
    (user_id, password_hash, role). user_id match always wins."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT user_id, password_hash, role FROM users WHERE user_id=?", (identifier,)
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT user_id, password_hash, role FROM users WHERE phone=?", (identifier,)
            ).fetchone()
        return (row[0], row[1], row[2]) if row else None


def get_user_profile(user_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT user_id, role, department, section, phone, email, roll_no "
            "FROM users WHERE user_id=?", (user_id,)
        ).fetchone()
        if not row:
            return None
        return {"user_id": row[0], "role": row[1], "department": row[2], "section": row[3],
                "phone": row[4], "email": row[5], "roll_no": row[6]}
