"""
Flask REST API for the exam monitoring platform.

UI pages (no auth to load; the pages themselves require login via the API):
  GET  /                              - login/register page
  GET  /exam                          - student exam page (webcam -> backend analysis)
  GET  /dashboard                     - teacher/proctor session review dashboard

API endpoints:
  GET  /api                           - API index (no auth)
  GET  /health                        - liveness check (no auth)
  POST /auth/register                 - create an account: student/teacher/proctor (no auth)
  POST /auth/login                    - verify credentials, issue a role-carrying JWT
  GET  /sessions                      - list all sessions with stats (teacher/proctor)
  POST /exams                         - create a question paper (teacher)
  GET  /exams                         - list exams (students: published only, with attempt status)
  POST /exams/<id>/publish            - publish an exam (creator only)
  POST /exams/<id>/start              - start/resume an attempt; returns questions w/o answers (student)
  POST /exams/<id>/answer             - save one answer, auto-save style (student)
  POST /exams/<id>/submit             - submit: server-side deadline check + MCQ auto-grade (student)
  GET  /exams/<id>/results            - attempts w/ scores, answers, monitoring coverage (creator/proctor)
  POST /sessions/<id>/register        - register reference face (student: own session; proctor: any)
  POST /sessions/<id>/analyze         - analyze one webcam frame (student: own session; proctor: any)
  GET  /sessions/<id>/summary         - aggregate anomaly summary (teacher/proctor)
  GET  /sessions/<id>/report          - HTML anomaly-timeline report (teacher/proctor)

Roles: students may only act on the session matching their own user_id;
teachers are read-only reviewers; proctors have full access.

Session state (reference signature, frame counts, anomaly history) is
persisted to SQLite via store.py, so it survives process restarts.
"""
import os
import re
import time
import logging

import numpy as np
import cv2
from flask import Flask, request, jsonify, send_from_directory, g
from werkzeug.security import generate_password_hash, check_password_hash

from vision import analyze_frame, register_reference, embedding_backend
from auth import issue_token, require_roles, ROLES
import store
from report import render_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exam-monitor")

app = Flask(__name__)
# Cap request bodies (webcam JPEG frames are well under this) to prevent
# memory-exhaustion via oversized uploads.
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB
store.init_db()

WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")


@app.get("/")
def login_page():
    return send_from_directory(WEBUI_DIR, "login.html")


@app.get("/exam")
def exam_page():
    return send_from_directory(WEBUI_DIR, "exam.html")


@app.get("/dashboard")
def dashboard_page():
    return send_from_directory(WEBUI_DIR, "dashboard.html")


def _read_image(file_storage) -> np.ndarray:
    data = np.frombuffer(file_storage.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@app.get("/api")
def index():
    return jsonify(
        name="Exam Monitoring API",
        identity_backend=embedding_backend(),
        roles=list(ROLES),
        ui_pages={"GET /": "login/register", "GET /exam": "student exam page", "GET /dashboard": "teacher/proctor dashboard"},
        endpoints={
            "GET /health": "liveness check (no auth)",
            "POST /auth/register": "create an account: student/teacher/proctor (no auth)",
            "POST /auth/login": "verify credentials, issue a role-carrying JWT",
            "GET /sessions": "list all sessions with stats (teacher/proctor)",
            "POST /exams": "create a question paper (teacher)",
            "GET /exams": "list exams (role-aware)",
            "POST /exams/<id>/publish": "publish an exam (creator)",
            "POST /exams/<id>/start": "start/resume attempt, get questions (student)",
            "POST /exams/<id>/answer": "save one answer (student)",
            "POST /exams/<id>/submit": "submit + auto-grade MCQs (student)",
            "GET /exams/<id>/results": "scores + monitoring coverage (creator/proctor)",
            "POST /sessions/<id>/register": "register reference face (student: own session; proctor: any)",
            "POST /sessions/<id>/analyze": "analyze one webcam frame (student: own session; proctor: any)",
            "GET /sessions/<id>/summary": "aggregate anomaly summary (teacher/proctor)",
            "GET /sessions/<id>/report": "HTML anomaly-timeline report (teacher/proctor)",
        },
    )


@app.get("/health")
def health():
    return jsonify(status="ok")


_PHONE_RE = re.compile(r"^\+?\d{7,15}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# user_id/department/section/roll_no are rendered in dashboards, reports,
# CSV exports and logs -- restrict to a safe charset (no HTML metacharacters,
# no leading formula triggers) as first-line XSS/CSV-injection defense.
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def _normalize_phone(raw: str) -> str:
    return re.sub(r"[\s\-()]", "", raw or "")


@app.post("/auth/register")
def register_user():
    """Create a student/teacher/proctor account. Students declare their
    department/section/roll number at registration (immutable afterwards --
    no edit endpoint). Phone and email are self-asserted contact metadata
    plus a login alias; there is no OTP/email verification (no SMS/mail
    infra -- demo scope). NOTE: open self-service role assignment is
    demo-scope only."""
    body = request.get_json(force=True, silent=True) or {}
    user_id = (body.get("user_id") or body.get("proctor_id") or "").strip()  # proctor_id = back-compat
    password = body.get("password")
    role = body.get("role", "student")
    department = (body.get("department") or "").strip() or None
    section = (body.get("section") or "").strip() or None
    phone = _normalize_phone(body.get("phone")) or None
    email = (body.get("email") or "").strip() or None
    roll_no = (body.get("roll_no") or "").strip() or None
    if not user_id or not password:
        return jsonify(error="user_id and password required"), 400
    if not _SAFE_ID_RE.match(user_id):
        return jsonify(error="user_id must be 1-64 chars: letters, digits, _ . - (must start alphanumeric)"), 400
    for label, val in (("department", department), ("section", section), ("roll_no", roll_no)):
        if val and not _SAFE_ID_RE.match(val):
            return jsonify(error=f"{label} must be 1-64 chars: letters, digits, _ . - (must start alphanumeric)"), 400
    if len(password) < 8:
        return jsonify(error="password must be at least 8 characters"), 400
    if role not in ROLES:
        return jsonify(error=f"role must be one of {list(ROLES)}"), 400
    # Privileged-role gate: when STAFF_SIGNUP_CODE is set, creating a
    # teacher/proctor account requires presenting it. Without the env var
    # (local dev/demo) registration stays open, as documented in README.
    staff_code = os.environ.get("STAFF_SIGNUP_CODE")
    if role in ("teacher", "proctor") and staff_code:
        if body.get("signup_code") != staff_code:
            return jsonify(error="teacher/proctor registration requires a valid signup_code"), 403
    if phone and not _PHONE_RE.match(phone):
        return jsonify(error="phone must be 7-15 digits (optional leading +)"), 400
    if email and not _EMAIL_RE.match(email):
        return jsonify(error="invalid email address"), 400
    if roll_no and len(roll_no) > 64:
        return jsonify(error="roll_no too long"), 400
    if role == "student" and (not department or not section):
        return jsonify(error="students must provide department and section"), 400
    err = store.create_user(user_id, generate_password_hash(password), role,
                            department, section, phone, email, roll_no)
    if err == "user_id":
        return jsonify(error="user_id already registered (or conflicts with a phone number)"), 409
    if err == "phone":
        return jsonify(error="phone number already registered (or conflicts with a user_id)"), 409
    log.info("Registered %s account %s (dept=%s section=%s)", role, user_id, department, section)
    return jsonify(status="registered", user_id=user_id, role=role,
                   department=department, section=section), 201


@app.post("/auth/login")
def login():
    """Login with user_id OR registered phone number. A user_id match
    always wins over a phone match; a single generic 401 avoids
    identifier enumeration."""
    body = request.get_json(force=True, silent=True) or {}
    identifier = (body.get("identifier") or body.get("user_id") or body.get("proctor_id") or "").strip()
    password = body.get("password")
    if not identifier or not password:
        return jsonify(error="identifier and password required"), 400
    resolved = store.resolve_login(identifier) or store.resolve_login(_normalize_phone(identifier))
    if resolved is None or not check_password_hash(resolved[1], password):
        return jsonify(error="invalid credentials"), 401
    user_id, _, role = resolved
    token = issue_token(user_id, role)
    profile = store.get_user_profile(user_id) or {}
    return jsonify(access_token=token, token_type="bearer", expires_in=3600, role=role,
                   user_id=user_id,
                   department=profile.get("department"), section=profile.get("section"))


def _student_session_guard(session_id: str):
    """Students may only act on the session matching their own user_id."""
    if g.auth["role"] == "student" and session_id != g.auth["sub"]:
        return jsonify(error="students may only access their own session"), 403
    return None


@app.post("/sessions/<session_id>/register")
@require_roles("student", "proctor")
def register(session_id):
    denied = _student_session_guard(session_id)
    if denied:
        return denied
    if "image" not in request.files:
        return jsonify(error="image file required"), 400
    image = _read_image(request.files["image"])
    if image is None:
        return jsonify(error="could not decode image"), 400

    signature = register_reference(image)
    if signature is None:
        return jsonify(error="no face detected in reference image"), 422

    store.get_or_create_session(session_id)
    store.set_reference(session_id, signature.tobytes())
    log.info("Registered reference face for session=%s", session_id)
    return jsonify(status="registered", session_id=session_id)


@app.post("/sessions/<session_id>/analyze")
@require_roles("student", "proctor")
def analyze(session_id):
    denied = _student_session_guard(session_id)
    if denied:
        return denied
    if "image" not in request.files:
        return jsonify(error="image file required"), 400
    image = _read_image(request.files["image"])
    if image is None:
        return jsonify(error="could not decode image"), 400

    t0 = time.time()
    ref_bytes = store.get_reference(session_id)
    ref_signature = np.frombuffer(ref_bytes, dtype=np.float32) if ref_bytes else None

    result = analyze_frame(image, reference_signature=ref_signature)
    latency_ms = round((time.time() - t0) * 1000, 1)

    anomalies = list(result.anomalies)
    # Photo-spoof check: a live person blinks; a static photo never does.
    if store.update_liveness(session_id, result.faces_detected > 0, result.is_blinking):
        anomalies.append("liveness_check_failed")

    confirmed = store.record_frame(session_id, anomalies)
    if confirmed:
        log.warning("session=%s confirmed_anomalies=%s latency_ms=%s", session_id, confirmed, latency_ms)

    return jsonify(
        faces_detected=result.faces_detected,
        identity_match=result.identity_match,
        head_pose_deviation_deg=result.head_pose_deviation_deg,
        gaze_ratio=result.gaze_ratio,
        eye_aspect_ratio=result.eye_aspect_ratio,
        anomalies=anomalies,
        confirmed_anomalies=confirmed,
        latency_ms=latency_ms,
    )


@app.post("/sessions/<session_id>/event")
@require_roles("student", "proctor")
def report_event(session_id):
    """Browser-reported integrity events from the exam page (tab switch,
    fullscreen exit, copy/paste). Recorded as pre-confirmed anomalies:
    discrete facts, not noisy per-frame estimates."""
    denied = _student_session_guard(session_id)
    if denied:
        return denied
    body = request.get_json(force=True, silent=True) or {}
    event_type = body.get("event_type")
    if event_type not in store.BROWSER_EVENT_TYPES:
        return jsonify(error=f"event_type must be one of {list(store.BROWSER_EVENT_TYPES)}"), 400
    store.record_integrity_event(session_id, event_type)
    log.warning("session=%s browser_event=%s", session_id, event_type)
    return jsonify(status="recorded")


# Short-lived, single-use tickets for the SSE stream. EventSource cannot
# set an Authorization header; putting the long-lived JWT in the URL would
# leak it into access logs and browser history, so the dashboard first
# exchanges its JWT for a 30-second ticket via an authenticated POST.
_STREAM_TICKETS: dict = {}
STREAM_TICKET_TTL = 30


@app.post("/events/ticket")
@require_roles("teacher", "proctor")
def events_ticket():
    import secrets as _secrets
    ticket = _secrets.token_urlsafe(32)
    _STREAM_TICKETS[ticket] = time.time() + STREAM_TICKET_TTL
    # opportunistic cleanup of expired tickets
    now = time.time()
    for t in [t for t, exp in _STREAM_TICKETS.items() if exp < now]:
        _STREAM_TICKETS.pop(t, None)
    return jsonify(ticket=ticket, expires_in=STREAM_TICKET_TTL)


@app.get("/events")
def events_feed():
    """Server-Sent Events stream of confirmed anomalies for the live
    proctor/teacher feed. Authenticated by a short-lived single-use ticket
    from POST /events/ticket (never the long-lived JWT in the URL)."""
    ticket = request.args.get("ticket", "")
    expiry = _STREAM_TICKETS.pop(ticket, None)  # single-use
    if expiry is None or expiry < time.time():
        return jsonify(error="invalid or expired stream ticket"), 401

    def stream():
        last_id = store.latest_anomaly_id()
        import json as _json
        yield "event: ready\ndata: {}\n\n"
        while True:
            events = store.get_confirmed_anomalies_since(last_id)
            for e in events:
                last_id = e["id"]
                yield f"data: {_json.dumps(e)}\n\n"
            if not events:
                yield ": keepalive\n\n"
            time.sleep(2)

    return app.response_class(stream(), mimetype="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/sessions")
@require_roles("teacher", "proctor")
def sessions_list():
    return jsonify(sessions=store.list_sessions())


# --- Exams / live tests ---

# Below this analyzed-frames-per-minute rate, a submitted attempt is
# flagged as insufficiently monitored on the teacher's results view.
MIN_FRAMES_PER_MINUTE = 10


@app.post("/exams")
@require_roles("teacher")
def create_exam():
    body = request.get_json(force=True, silent=True) or {}
    title = (body.get("title") or "").strip()
    duration = body.get("duration_minutes")
    questions = body.get("questions") or []
    if not title or not isinstance(duration, int) or duration < 1:
        return jsonify(error="title and positive integer duration_minutes required"), 400
    if not questions:
        return jsonify(error="at least one question required"), 400
    for i, q in enumerate(questions):
        if not (q.get("text") or "").strip() or q.get("qtype") not in ("mcq", "short_text"):
            return jsonify(error=f"question {i}: text and qtype (mcq|short_text) required"), 400
        if q["qtype"] == "mcq":
            choices = q.get("choices")
            if not isinstance(choices, list) or len(choices) < 2:
                return jsonify(error=f"question {i}: mcq needs >=2 choices"), 400
            correct = q.get("correct_answer")
            if correct is None or not str(correct).isdigit() or int(correct) >= len(choices):
                return jsonify(error=f"question {i}: correct_answer must be a valid choice index"), 400
    department = (body.get("department") or "").strip() or None
    section = (body.get("section") or "").strip() or None
    opens_at = body.get("opens_at")
    closes_at = body.get("closes_at")
    for name, val in (("opens_at", opens_at), ("closes_at", closes_at)):
        if val is not None and not isinstance(val, (int, float)):
            return jsonify(error=f"{name} must be a unix timestamp (seconds)"), 400
    if opens_at is not None and closes_at is not None and closes_at <= opens_at:
        return jsonify(error="closes_at must be after opens_at"), 400
    exam_id = store.create_exam(title, g.auth["sub"], duration, questions,
                                department=department, section=section,
                                opens_at=opens_at, closes_at=closes_at)
    log.info("Exam %s created by %s (%d questions, dept=%s section=%s)",
             exam_id, g.auth["sub"], len(questions), department, section)
    return jsonify(exam_id=exam_id, status="created"), 201


@app.get("/exams")
@require_roles("student", "teacher", "proctor")
def exams_list():
    now = time.time()
    if g.auth["role"] == "teacher":
        exams = store.list_exams(published_only=False, created_by=g.auth["sub"])
    elif g.auth["role"] == "proctor":
        exams = store.list_exams(published_only=False)
    else:
        profile = store.get_user_profile(g.auth["sub"]) or {}
        exams = store.list_exams(published_only=True,
                                 for_department=profile.get("department"),
                                 for_section=profile.get("section"))
        for e in exams:
            attempt = store.get_attempt(e["exam_id"], g.auth["sub"])
            e["attempt_status"] = ("submitted" if attempt and attempt["submitted_at"]
                                   else "in_progress" if attempt else "not_started")
    for e in exams:
        e["window_state"] = store.exam_window_state(e, now)
    return jsonify(exams=exams)


@app.post("/exams/<int:exam_id>/publish")
@require_roles("teacher")
def publish_exam(exam_id):
    exam = store.get_exam(exam_id)
    if exam is None:
        return jsonify(error="exam not found"), 404
    if exam["created_by"] != g.auth["sub"]:
        return jsonify(error="only the exam creator may publish it"), 403
    store.publish_exam(exam_id)
    return jsonify(status="published", exam_id=exam_id)


def _effective_deadline(exam: dict, started_at: float) -> float:
    """Duration deadline capped by the exam's closes_at window."""
    deadline = started_at + exam["duration_minutes"] * 60
    if exam["closes_at"] is not None:
        deadline = min(deadline, exam["closes_at"])
    return deadline


def _student_may_take(exam: dict, student_id: str):
    """Server-side targeting + window check. Returns an error response or None."""
    profile = store.get_user_profile(student_id) or {}
    if exam["department"] is not None and exam["department"] != profile.get("department"):
        return jsonify(error="this exam is not available for your department"), 403
    if exam["section"] is not None and exam["section"] != profile.get("section"):
        return jsonify(error="this exam is not available for your section"), 403
    state = store.exam_window_state(exam, time.time())
    if state == "upcoming":
        return jsonify(error="this exam has not opened yet"), 409
    if state == "closed":
        return jsonify(error="this exam has closed"), 409
    return None


@app.post("/exams/<int:exam_id>/start")
@require_roles("student")
def start_exam(exam_id):
    exam = store.get_exam(exam_id)
    if exam is None or not exam["is_published"]:
        return jsonify(error="exam not found or not published"), 404
    denied = _student_may_take(exam, g.auth["sub"])
    if denied:
        return denied
    attempt = store.start_attempt(exam_id, g.auth["sub"], exam["duration_minutes"])
    if attempt is None:
        existing = store.get_attempt(exam_id, g.auth["sub"])
        if existing["submitted_at"] is not None:
            return jsonify(error="you have already submitted this exam"), 409
        # Resume the open attempt (e.g. after a page refresh).
        attempt = {"attempt_id": existing["attempt_id"], "started_at": existing["started_at"]}
    attempt["deadline"] = _effective_deadline(exam, attempt["started_at"])
    # correct answers are stripped server-side for students
    questions = store.get_questions(exam_id, include_answers=False)
    return jsonify(exam_id=exam_id, title=exam["title"], questions=questions, **attempt)


@app.post("/exams/<int:exam_id>/answer")
@require_roles("student")
def answer_question(exam_id):
    body = request.get_json(force=True, silent=True) or {}
    question_id = body.get("question_id")
    answer = body.get("answer")
    if question_id is None or answer is None:
        return jsonify(error="question_id and answer required"), 400
    exam = store.get_exam(exam_id)
    attempt = store.get_attempt(exam_id, g.auth["sub"])
    if exam is None or attempt is None:
        return jsonify(error="no open attempt for this exam"), 404
    if attempt["submitted_at"] is not None:
        return jsonify(error="attempt already submitted"), 409
    if time.time() > _effective_deadline(exam, attempt["started_at"]) + store.SUBMIT_GRACE_SECONDS:
        return jsonify(error="time is up"), 409
    store.save_answer(attempt["attempt_id"], question_id, str(answer))
    return jsonify(status="saved")


@app.post("/exams/<int:exam_id>/submit")
@require_roles("student")
def submit_exam(exam_id):
    exam = store.get_exam(exam_id)
    attempt = store.get_attempt(exam_id, g.auth["sub"])
    if exam is None or attempt is None:
        return jsonify(error="no open attempt for this exam"), 404
    if attempt["submitted_at"] is not None:
        return jsonify(error="attempt already submitted"), 409
    if time.time() > _effective_deadline(exam, attempt["started_at"]) + store.SUBMIT_GRACE_SECONDS:
        return jsonify(error="time is up -- submission rejected"), 409
    graded = store.submit_attempt(exam_id, g.auth["sub"], store.count_frames_in_window)
    log.info("Exam %s submitted by %s: %s/%s", exam_id, g.auth["sub"], graded["score"], graded["max_score"])
    return jsonify(status="submitted", exam_id=exam_id)


@app.get("/exams/<int:exam_id>/results")
@require_roles("teacher", "proctor")
def exam_results(exam_id):
    exam = store.get_exam(exam_id)
    if exam is None:
        return jsonify(error="exam not found"), 404
    if g.auth["role"] == "teacher" and exam["created_by"] != g.auth["sub"]:
        return jsonify(error="only the exam creator may view results"), 403
    results = store.exam_results(exam_id)
    for r in results:
        if r["submitted_at"] and r["frames_during_attempt"] is not None:
            minutes = max((r["submitted_at"] - r["started_at"]) / 60, 1 / 60)
            r["sufficient_monitoring"] = (r["frames_during_attempt"] / minutes) >= MIN_FRAMES_PER_MINUTE
        else:
            r["sufficient_monitoring"] = None
        attempt = store.get_attempt(exam_id, r["student_id"])
        r["answers"] = store.get_answers_for_attempt(attempt["attempt_id"]) if attempt else []
    return jsonify(exam=exam, results=results)


@app.post("/exams/<int:exam_id>/grade")
@require_roles("teacher", "proctor")
def grade_answer(exam_id):
    """Teacher grades one short-text answer (correct/incorrect); the
    attempt's score is recomputed to include graded short-text questions."""
    exam = store.get_exam(exam_id)
    if exam is None:
        return jsonify(error="exam not found"), 404
    if g.auth["role"] == "teacher" and exam["created_by"] != g.auth["sub"]:
        return jsonify(error="only the exam creator may grade"), 403
    body = request.get_json(force=True, silent=True) or {}
    student_id = body.get("student_id")
    question_id = body.get("question_id")
    is_correct = body.get("is_correct")
    if not student_id or question_id is None or not isinstance(is_correct, bool):
        return jsonify(error="student_id, question_id and boolean is_correct required"), 400
    if not store.grade_short_text(exam_id, student_id, question_id, is_correct):
        return jsonify(error="no submitted short-text answer found for that student/question"), 404
    return jsonify(status="graded")


@app.get("/exams/<int:exam_id>/results.csv")
@require_roles("teacher", "proctor")
def exam_results_csv(exam_id):
    exam = store.get_exam(exam_id)
    if exam is None:
        return jsonify(error="exam not found"), 404
    if g.auth["role"] == "teacher" and exam["created_by"] != g.auth["sub"]:
        return jsonify(error="only the exam creator may export results"), 403
    import csv
    import io as _io

    def _csv_safe(v):
        """Neutralize spreadsheet formula injection (=, +, -, @, tab, CR)."""
        s = str(v)
        return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s

    results = store.exam_results(exam_id)
    buf = _io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["student_id", "department", "section", "score", "max_score",
                     "submitted_at", "frames_during_attempt", "confirmed_anomalies"])
    for r in results:
        writer.writerow([_csv_safe(r["student_id"]), _csv_safe(r["department"] or ""),
                         _csv_safe(r["section"] or ""),
                         r["score"] if r["score"] is not None else "",
                         r["max_score"] if r["max_score"] is not None else "",
                         r["submitted_at"] or "", r["frames_during_attempt"] or 0,
                         r["confirmed_anomalies_during_attempt"]])
    return buf.getvalue(), 200, {
        "Content-Type": "text/csv; charset=utf-8",
        "Content-Disposition": f"attachment; filename=exam_{exam_id}_results.csv",
    }


@app.get("/sessions/<session_id>/summary")
@require_roles("teacher", "proctor")
def summary(session_id):
    data = store.get_summary(session_id)
    return jsonify(session_id=session_id, **data)


@app.get("/sessions/<session_id>/report")
@require_roles("teacher", "proctor")
def report(session_id):
    summary_data = store.get_summary(session_id)
    timeline = store.get_anomaly_timeline(session_id)
    html = render_report(session_id, summary_data, timeline)
    return html, 200, {"Content-Type": "text/html; charset=utf-8"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)
