"""End-to-end tests for the live-test (question paper) flow via Flask's
test client against a temp database."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import importlib
import pytest


@pytest.fixture()
def client(tmp_path):
    import store as store_module
    store_module.DB_PATH = tmp_path / "exam_test.db"
    importlib.reload(store_module)
    store_module.DB_PATH = tmp_path / "exam_test.db"

    import app as app_module
    importlib.reload(app_module)
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def _login(client, user_id, role, department="CSE", section="A"):
    body = {"user_id": user_id, "password": "test-pass-123", "role": role}
    if role == "student":
        body.update(department=department, section=section)
    client.post("/auth/register", json=body)
    r = client.post("/auth/login", json={"user_id": user_id, "password": "test-pass-123"})
    return {"Authorization": "Bearer " + r.get_json()["access_token"]}


EXAM = {
    "title": "Physics quiz",
    "duration_minutes": 30,
    "questions": [
        {"text": "2+2?", "qtype": "mcq", "choices": ["3", "4", "5"], "correct_answer": "1"},
        {"text": "Capital of France?", "qtype": "mcq", "choices": ["Paris", "Rome"], "correct_answer": "0"},
        {"text": "Explain gravity.", "qtype": "short_text"},
    ],
}


def _create_published_exam(client, teacher):
    exam_id = client.post("/exams", json=EXAM, headers=teacher).get_json()["exam_id"]
    client.post(f"/exams/{exam_id}/publish", headers=teacher)
    return exam_id


def test_only_teacher_can_create_exam(client):
    student = _login(client, "alice", "student")
    teacher = _login(client, "t1", "teacher")
    assert client.post("/exams", json=EXAM, headers=student).status_code == 403
    r = client.post("/exams", json=EXAM, headers=teacher)
    assert r.status_code == 201


def test_exam_validation(client):
    teacher = _login(client, "t1", "teacher")
    bad = dict(EXAM, questions=[{"text": "q", "qtype": "mcq", "choices": ["only-one"], "correct_answer": "0"}])
    assert client.post("/exams", json=bad, headers=teacher).status_code == 400
    bad = dict(EXAM, questions=[{"text": "q", "qtype": "mcq", "choices": ["a", "b"], "correct_answer": "5"}])
    assert client.post("/exams", json=bad, headers=teacher).status_code == 400
    assert client.post("/exams", json=dict(EXAM, questions=[]), headers=teacher).status_code == 400


def test_student_sees_only_published_exams(client):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = client.post("/exams", json=EXAM, headers=teacher).get_json()["exam_id"]
    assert client.get("/exams", headers=student).get_json()["exams"] == []
    client.post(f"/exams/{exam_id}/publish", headers=teacher)
    exams = client.get("/exams", headers=student).get_json()["exams"]
    assert len(exams) == 1
    assert exams[0]["attempt_status"] == "not_started"


def test_start_strips_correct_answers(client):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    r = client.post(f"/exams/{exam_id}/start", headers=student)
    assert r.status_code == 200
    data = r.get_json()
    assert data["deadline"] > data["started_at"]
    assert len(data["questions"]) == 3
    for q in data["questions"]:
        assert "correct_answer" not in q


def test_unpublished_exam_cannot_start(client):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = client.post("/exams", json=EXAM, headers=teacher).get_json()["exam_id"]
    assert client.post(f"/exams/{exam_id}/start", headers=student).status_code == 404


def test_full_attempt_flow_with_autograde(client):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    qs = client.post(f"/exams/{exam_id}/start", headers=student).get_json()["questions"]

    # answer q1 correctly (index 1), q2 wrong (index 1), q3 free text
    client.post(f"/exams/{exam_id}/answer", headers=student,
                json={"question_id": qs[0]["question_id"], "answer": "1"})
    client.post(f"/exams/{exam_id}/answer", headers=student,
                json={"question_id": qs[1]["question_id"], "answer": "1"})
    client.post(f"/exams/{exam_id}/answer", headers=student,
                json={"question_id": qs[2]["question_id"], "answer": "mass attracts mass"})

    assert client.post(f"/exams/{exam_id}/submit", headers=student).status_code == 200
    # double submit rejected
    assert client.post(f"/exams/{exam_id}/submit", headers=student).status_code == 409
    # answering after submit rejected
    r = client.post(f"/exams/{exam_id}/answer", headers=student,
                    json={"question_id": qs[0]["question_id"], "answer": "2"})
    assert r.status_code == 409

    results = client.get(f"/exams/{exam_id}/results", headers=teacher).get_json()["results"]
    assert len(results) == 1
    assert results[0]["score"] == 1.0 and results[0]["max_score"] == 2.0  # 1 of 2 MCQs
    answers = {a["position"]: a for a in results[0]["answers"]}
    assert answers[0]["is_correct"] == 1
    assert answers[1]["is_correct"] == 0
    assert answers[2]["is_correct"] is None  # short_text pending review


def test_deadline_enforced_server_side(client, monkeypatch):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    client.post(f"/exams/{exam_id}/start", headers=student)

    import app as app_module
    real_time = app_module.time.time
    monkeypatch.setattr(app_module.time, "time", lambda: real_time() + 31 * 60)  # past 30min + grace
    assert client.post(f"/exams/{exam_id}/submit", headers=student).status_code == 409


def test_results_restricted_to_creator(client):
    teacher = _login(client, "t1", "teacher")
    other_teacher = _login(client, "t2", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    assert client.get(f"/exams/{exam_id}/results", headers=other_teacher).status_code == 403
    assert client.get(f"/exams/{exam_id}/results", headers=student).status_code == 403
    assert client.get(f"/exams/{exam_id}/results", headers=teacher).status_code == 200


def test_exam_targeting_by_department_and_section(client):
    teacher = _login(client, "t1", "teacher")
    cse_a = _login(client, "alice", "student", department="CSE", section="A")
    cse_b = _login(client, "bob", "student", department="CSE", section="B")
    ece_a = _login(client, "carol", "student", department="ECE", section="A")

    exam = dict(EXAM, title="CSE-A only", department="CSE", section="A")
    exam_id = client.post("/exams", json=exam, headers=teacher).get_json()["exam_id"]
    client.post(f"/exams/{exam_id}/publish", headers=teacher)

    assert len(client.get("/exams", headers=cse_a).get_json()["exams"]) == 1
    assert client.get("/exams", headers=cse_b).get_json()["exams"] == []
    assert client.get("/exams", headers=ece_a).get_json()["exams"] == []
    # server-side enforcement on start, not just list filtering
    assert client.post(f"/exams/{exam_id}/start", headers=cse_b).status_code == 403
    assert client.post(f"/exams/{exam_id}/start", headers=cse_a).status_code == 200


def test_exam_null_targeting_matches_everyone(client):
    teacher = _login(client, "t1", "teacher")
    ece_b = _login(client, "dave", "student", department="ECE", section="B")
    exam_id = _create_published_exam(client, teacher)  # no dept/section set
    assert len(client.get("/exams", headers=ece_b).get_json()["exams"]) == 1
    assert client.post(f"/exams/{exam_id}/start", headers=ece_b).status_code == 200


def test_exam_window_enforced(client):
    import time as _time
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    now = _time.time()
    # not yet open
    future = dict(EXAM, title="Future", opens_at=now + 3600, closes_at=now + 7200)
    fid = client.post("/exams", json=future, headers=teacher).get_json()["exam_id"]
    client.post(f"/exams/{fid}/publish", headers=teacher)
    r = client.post(f"/exams/{fid}/start", headers=student)
    assert r.status_code == 409
    # already closed
    past = dict(EXAM, title="Past", opens_at=now - 7200, closes_at=now - 3600)
    pid = client.post("/exams", json=past, headers=teacher).get_json()["exam_id"]
    client.post(f"/exams/{pid}/publish", headers=teacher)
    assert client.post(f"/exams/{pid}/start", headers=student).status_code == 409
    # window states visible in listing
    exams = {e["title"]: e for e in client.get("/exams", headers=student).get_json()["exams"]}
    assert exams["Future"]["window_state"] == "upcoming"
    assert exams["Past"]["window_state"] == "closed"


def test_closes_at_caps_effective_deadline(client):
    import time as _time
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    now = _time.time()
    # 30-min exam but window closes in ~5 minutes
    exam = dict(EXAM, title="Capped", closes_at=now + 300)
    eid = client.post("/exams", json=exam, headers=teacher).get_json()["exam_id"]
    client.post(f"/exams/{eid}/publish", headers=teacher)
    data = client.post(f"/exams/{eid}/start", headers=student).get_json()
    assert data["deadline"] <= now + 301  # capped by closes_at, not started_at+30min


def test_invalid_window_rejected(client):
    import time as _time
    teacher = _login(client, "t1", "teacher")
    now = _time.time()
    bad = dict(EXAM, opens_at=now + 100, closes_at=now + 50)
    assert client.post("/exams", json=bad, headers=teacher).status_code == 400


def test_short_text_grading_updates_score(client):
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    qs = client.post(f"/exams/{exam_id}/start", headers=student).get_json()["questions"]
    client.post(f"/exams/{exam_id}/answer", headers=student,
                json={"question_id": qs[0]["question_id"], "answer": "1"})  # correct MCQ
    client.post(f"/exams/{exam_id}/answer", headers=student,
                json={"question_id": qs[2]["question_id"], "answer": "mass attracts mass"})
    client.post(f"/exams/{exam_id}/submit", headers=student)

    # grade the short-text answer as correct
    r = client.post(f"/exams/{exam_id}/grade", headers=teacher,
                    json={"student_id": "alice", "question_id": qs[2]["question_id"], "is_correct": True})
    assert r.status_code == 200
    results = client.get(f"/exams/{exam_id}/results", headers=teacher).get_json()["results"]
    # score now includes MCQ (1 right of 2) + graded short text (1): 2.0 / 3.0
    assert results[0]["score"] == 2.0
    assert results[0]["max_score"] == 3.0
    # grading an MCQ question is rejected
    r = client.post(f"/exams/{exam_id}/grade", headers=teacher,
                    json={"student_id": "alice", "question_id": qs[0]["question_id"], "is_correct": True})
    assert r.status_code == 404


def test_csv_formula_injection_neutralized(client):
    import store as store_module
    teacher = _login(client, "t1", "teacher")
    exam_id = _create_published_exam(client, teacher)
    # user_id charset now blocks '=', so simulate a legacy/raw row directly
    store_module.create_user("evil", "h", "student", department="=CMD()", section="A")
    with store_module._conn() as conn:
        conn.execute("INSERT INTO attempts (exam_id, student_id, submitted_at, score, max_score) "
                     "VALUES (?, 'evil', strftime('%s','now'), 0, 0)", (exam_id,))
    r = client.get(f"/exams/{exam_id}/results.csv", headers=teacher)
    body = r.get_data(as_text=True)
    assert "'=CMD()" in body          # formula neutralized with leading quote
    assert ",=CMD()" not in body      # raw formula must not appear


def test_csv_export(client):
    teacher = _login(client, "t1", "teacher")
    other = _login(client, "t2", "teacher")
    student = _login(client, "alice", "student", department="CSE", section="A")
    exam_id = _create_published_exam(client, teacher)
    client.post(f"/exams/{exam_id}/start", headers=student)
    client.post(f"/exams/{exam_id}/submit", headers=student)
    # creator only
    assert client.get(f"/exams/{exam_id}/results.csv", headers=other).status_code == 403
    r = client.get(f"/exams/{exam_id}/results.csv", headers=teacher)
    assert r.status_code == 200
    assert r.content_type.startswith("text/csv")
    body = r.get_data(as_text=True)
    assert "student_id,department,section" in body
    assert "alice,CSE,A" in body


def test_monitoring_coverage_flagged(client):
    import store
    teacher = _login(client, "t1", "teacher")
    student = _login(client, "alice", "student")
    exam_id = _create_published_exam(client, teacher)
    qs = client.post(f"/exams/{exam_id}/start", headers=student).get_json()["questions"]
    # No frames analyzed during the attempt -> insufficient monitoring
    client.post(f"/exams/{exam_id}/submit", headers=student)
    results = client.get(f"/exams/{exam_id}/results", headers=teacher).get_json()["results"]
    assert results[0]["frames_during_attempt"] == 0
    assert results[0]["sufficient_monitoring"] is False
