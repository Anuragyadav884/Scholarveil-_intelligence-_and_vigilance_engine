"""End-to-end tests for the credentialed auth flow and report endpoint,
using Flask's test client against a temp database."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import importlib
import pytest


@pytest.fixture()
def client(tmp_path):
    import store as store_module
    store_module.DB_PATH = tmp_path / "api_test.db"
    importlib.reload(store_module)
    store_module.DB_PATH = tmp_path / "api_test.db"

    import app as app_module
    importlib.reload(app_module)
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def _register_and_login(client, user_id="p1", password="secret-pass-123", role="proctor"):
    body = {"user_id": user_id, "password": password, "role": role}
    if role == "student":
        body.update(department="CSE", section="A")
    r = client.post("/auth/register", json=body)
    assert r.status_code == 201
    r = client.post("/auth/login", json={"user_id": user_id, "password": password})
    assert r.status_code == 200
    data = r.get_json()
    assert data["role"] == role
    return data["access_token"]


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_register_then_login_issues_token(client):
    token = _register_and_login(client)
    assert token


def test_login_wrong_password_rejected(client):
    client.post("/auth/register", json={"user_id": "p1", "password": "secret-pass-123"})
    r = client.post("/auth/login", json={"user_id": "p1", "password": "wrong-password"})
    assert r.status_code == 401


def test_login_unknown_user_rejected(client):
    r = client.post("/auth/login", json={"user_id": "ghost", "password": "whatever-123"})
    assert r.status_code == 401


def test_register_duplicate_rejected(client):
    body = {"user_id": "p1", "password": "secret-pass-123", "department": "CSE", "section": "A"}
    client.post("/auth/register", json=body)
    r = client.post("/auth/register", json=body)
    assert r.status_code == 409


def test_register_short_password_rejected(client):
    r = client.post("/auth/register", json={"user_id": "p1", "password": "short"})
    assert r.status_code == 400


def test_register_invalid_role_rejected(client):
    r = client.post("/auth/register", json={"user_id": "p1", "password": "secret-pass-123", "role": "admin"})
    assert r.status_code == 400


def test_register_defaults_to_student_role(client):
    r = client.post("/auth/register", json={"user_id": "s1", "password": "secret-pass-123",
                                            "department": "CSE", "section": "A"})
    assert r.status_code == 201
    assert r.get_json()["role"] == "student"


def test_login_by_phone(client):
    client.post("/auth/register", json={
        "user_id": "alice", "password": "secret-pass-123", "role": "student",
        "department": "CSE", "section": "A", "phone": "987-654 3210", "email": "a@x.edu",
        "roll_no": "CSE21B045"})
    # phone normalized at registration; login works with formatted variant too
    r = client.post("/auth/login", json={"identifier": "9876543210", "password": "secret-pass-123"})
    assert r.status_code == 200
    assert r.get_json()["user_id"] == "alice"
    r = client.post("/auth/login", json={"identifier": "987-654 3210", "password": "secret-pass-123"})
    assert r.status_code == 200
    # user_id login still works
    r = client.post("/auth/login", json={"identifier": "alice", "password": "secret-pass-123"})
    assert r.status_code == 200


def test_duplicate_phone_rejected(client):
    base = {"password": "secret-pass-123", "role": "teacher", "phone": "9876543210"}
    assert client.post("/auth/register", json={**base, "user_id": "t1"}).status_code == 201
    r = client.post("/auth/register", json={**base, "user_id": "t2"})
    assert r.status_code == 409
    assert "phone" in r.get_json()["error"]


def test_invalid_phone_and_email_rejected(client):
    r = client.post("/auth/register", json={
        "user_id": "t1", "password": "secret-pass-123", "role": "teacher", "phone": "12ab34"})
    assert r.status_code == 400
    r = client.post("/auth/register", json={
        "user_id": "t1", "password": "secret-pass-123", "role": "teacher", "email": "not-an-email"})
    assert r.status_code == 400


def test_phone_user_id_ambiguity_rejected(client):
    # a user_id that is all digits cannot collide with an existing phone
    client.post("/auth/register", json={
        "user_id": "t1", "password": "secret-pass-123", "role": "teacher", "phone": "9876543210"})
    r = client.post("/auth/register", json={
        "user_id": "9876543210", "password": "secret-pass-123", "role": "teacher"})
    assert r.status_code == 409
    # and a phone equal to an existing user_id is rejected
    r = client.post("/auth/register", json={
        "user_id": "t3", "password": "secret-pass-123", "role": "teacher", "phone": "9876543211"})
    assert r.status_code == 201
    r = client.post("/auth/register", json={
        "user_id": "t4", "password": "secret-pass-123", "role": "teacher", "phone": "t1"})
    assert r.status_code == 400  # fails phone format first (non-digits)


def test_profile_includes_contact_fields(client):
    import store
    client.post("/auth/register", json={
        "user_id": "alice", "password": "secret-pass-123", "role": "student",
        "department": "CSE", "section": "A", "phone": "9876543210",
        "email": "a@x.edu", "roll_no": "CSE21B045"})
    p = store.get_user_profile("alice")
    assert p["phone"] == "9876543210"
    assert p["email"] == "a@x.edu"
    assert p["roll_no"] == "CSE21B045"


def test_unsafe_user_id_rejected(client):
    # XSS payloads and formula triggers must not be accepted as identifiers
    for bad in ('<img src=x onerror=alert(1)>', '=HYPERLINK("x")', 'a b', '-dash-start', "x'y"):
        r = client.post("/auth/register", json={"user_id": bad, "password": "secret-pass-123", "role": "teacher"})
        assert r.status_code == 400, bad
    r = client.post("/auth/register", json={"user_id": "alice.cse-21_B", "password": "secret-pass-123", "role": "teacher"})
    assert r.status_code == 201


def test_staff_signup_code_gate(client, monkeypatch):
    monkeypatch.setenv("STAFF_SIGNUP_CODE", "sekrit")
    # teacher without code -> 403; with wrong code -> 403; with code -> 201
    base = {"user_id": "t1", "password": "secret-pass-123", "role": "teacher"}
    assert client.post("/auth/register", json=base).status_code == 403
    assert client.post("/auth/register", json={**base, "signup_code": "wrong"}).status_code == 403
    assert client.post("/auth/register", json={**base, "signup_code": "sekrit"}).status_code == 201
    # students unaffected by the gate
    r = client.post("/auth/register", json={"user_id": "s1", "password": "secret-pass-123",
                                            "department": "CSE", "section": "A"})
    assert r.status_code == 201


def test_register_student_requires_department_and_section(client):
    r = client.post("/auth/register", json={"user_id": "s1", "password": "secret-pass-123"})
    assert r.status_code == 400
    # teachers don't need dept/section
    r = client.post("/auth/register", json={"user_id": "t9", "password": "secret-pass-123", "role": "teacher"})
    assert r.status_code == 201


def test_report_requires_auth_and_renders_html(client):
    r = client.get("/sessions/s1/report")
    assert r.status_code == 401

    token = _register_and_login(client)
    r = client.get("/sessions/s1/report", headers=_auth(token))
    assert r.status_code == 200
    assert r.content_type.startswith("text/html")
    body = r.get_data(as_text=True)
    assert "Exam Session Report" in body
    assert "s1" in body


# --- Role enforcement ---

def test_student_cannot_view_summary_or_report(client):
    token = _register_and_login(client, user_id="alice", role="student")
    assert client.get("/sessions/alice/summary", headers=_auth(token)).status_code == 403
    assert client.get("/sessions/alice/report", headers=_auth(token)).status_code == 403


def test_student_cannot_analyze_another_students_session(client):
    token = _register_and_login(client, user_id="alice", role="student")
    r = client.post("/sessions/bob/analyze", headers=_auth(token))
    assert r.status_code == 403
    r = client.post("/sessions/bob/register", headers=_auth(token))
    assert r.status_code == 403


def test_student_can_submit_to_own_session(client):
    token = _register_and_login(client, user_id="alice", role="student")
    # No image attached -> passes the role/session guard, fails validation (400 not 403)
    r = client.post("/sessions/alice/analyze", headers=_auth(token))
    assert r.status_code == 400


def test_teacher_can_view_but_not_analyze(client):
    token = _register_and_login(client, user_id="t1", role="teacher")
    assert client.get("/sessions/any-session/summary", headers=_auth(token)).status_code == 200
    assert client.get("/sessions/any-session/report", headers=_auth(token)).status_code == 200
    assert client.post("/sessions/any-session/analyze", headers=_auth(token)).status_code == 403
    assert client.post("/sessions/any-session/register", headers=_auth(token)).status_code == 403


def test_proctor_has_full_access(client):
    token = _register_and_login(client, user_id="pr1", role="proctor")
    assert client.get("/sessions/any-session/summary", headers=_auth(token)).status_code == 200
    assert client.get("/sessions/any-session/report", headers=_auth(token)).status_code == 200
    # Role guard passes; fails only on missing image (400 not 403)
    assert client.post("/sessions/any-session/analyze", headers=_auth(token)).status_code == 400


def test_sessions_list_role_enforcement(client):
    student = _register_and_login(client, user_id="alice", role="student")
    teacher = _register_and_login(client, user_id="t1", role="teacher")
    assert client.get("/sessions").status_code == 401
    assert client.get("/sessions", headers=_auth(student)).status_code == 403
    r = client.get("/sessions", headers=_auth(teacher))
    assert r.status_code == 200
    assert "sessions" in r.get_json()


def test_sessions_list_contains_stats(client):
    import store
    teacher = _register_and_login(client, user_id="t1", role="teacher")
    store.get_or_create_session("examinee")
    for _ in range(3):
        store.record_frame("examinee", ["no_face_detected"])
    r = client.get("/sessions", headers=_auth(teacher))
    sessions = {s["session_id"]: s for s in r.get_json()["sessions"]}
    assert sessions["examinee"]["frames_analyzed"] == 3
    assert sessions["examinee"]["confirmed_anomalies"] == 1  # 3-frame streak confirms once


def test_browser_event_endpoint(client):
    token = _register_and_login(client, user_id="alice", role="student")
    # valid event on own session
    r = client.post("/sessions/alice/event", headers=_auth(token), json={"event_type": "tab_switch"})
    assert r.status_code == 200
    # invalid event type
    r = client.post("/sessions/alice/event", headers=_auth(token), json={"event_type": "made_up"})
    assert r.status_code == 400
    # other student's session forbidden
    r = client.post("/sessions/bob/event", headers=_auth(token), json={"event_type": "tab_switch"})
    assert r.status_code == 403


def test_sse_feed_ticket_auth(client):
    # no/garbage ticket rejected
    assert client.get("/events").status_code == 401
    assert client.get("/events?ticket=garbage").status_code == 401
    # students cannot obtain a stream ticket
    stoken = _register_and_login(client, user_id="alice", role="student")
    assert client.post("/events/ticket", headers=_auth(stoken)).status_code == 403
    # teachers can: ticket opens the stream exactly once
    ttoken = _register_and_login(client, user_id="t1", role="teacher")
    tr = client.post("/events/ticket", headers=_auth(ttoken))
    assert tr.status_code == 200
    ticket = tr.get_json()["ticket"]
    r = client.get(f"/events?ticket={ticket}")
    assert r.status_code == 200
    assert r.content_type.startswith("text/event-stream")
    r.close()  # don't consume the infinite stream
    # single-use: the same ticket is rejected on reuse
    assert client.get(f"/events?ticket={ticket}").status_code == 401


def test_ui_pages_served(client):
    for path in ("/", "/exam", "/dashboard"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.content_type.startswith("text/html")
    # API index moved to /api
    r = client.get("/api")
    assert r.status_code == 200
    assert "endpoints" in r.get_json()
