# Real-Time AI Examination Monitoring System

![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)

A computer vision platform for identity verification, real 3D head-pose
tracking, and behavioral anomaly detection during online examinations,
exposed as an authenticated Flask REST API with persistent session state.

## Architecture

```
Proctor register/login (password hash + JWT)
        │
        ▼
/sessions/{id}/register ──▶ reference face signature (SFace embedding, SQLite)
                                                              │
Webcam frame ──▶ /sessions/{id}/analyze ──▶ vision.py         │
                    │                        ├─ Haar cascade face detection
                    │                        ├─ MediaPipe FaceMesh landmarks
                    │                        │    → solvePnP → calibrated
                    │                        │      head-pose deviation (deg)
                    │                        ├─ iris landmarks → gaze ratio
                    │                        └─ SFace embedding identity match
                    ▼
       raw anomaly flags ──▶ temporal confirmation (3-frame streak)
                    │
                    ▼
        SQLite (persisted) ──▶ /sessions/{id}/summary (JSON)
                           ──▶ /sessions/{id}/report  (HTML evidence page)
```

## What's real here (and what's a documented stand-in)

**Genuinely solved, not a toy:**
- **Head-pose estimation** uses real 3D geometry (MediaPipe FaceMesh landmarks
  + `cv2.solvePnP` against a canonical face model) — not a heuristic. While
  building this I found that raw yaw/pitch/roll decomposition from the
  rotation matrix is unreliable for this landmark set (axis coupling for
  near-frontal poses — confirmed across 3 different PnP solvers). Fixed with
  a calibration step (`pose_calibration.py`) and validated the **corrected
  rotation magnitude** against synthetic ground truth — reproducible with
  `python scripts/validate_pose_synthetic.py` (also covered by
  `tests/test_pose_synthetic.py`), which projects the same 3D model the
  production code uses at a precisely known rotation and measures recovery
  error, both noise-free (validates the math) and under injected landmark
  jitter (validates real-world-relevant sensitivity):

  | Applied rotation | Noise-free error | Mean error, σ=1.5px landmark noise | Worst case (200 trials) |
  |---|---|---|---|
  | 0°  | 0.00° | 0.92° | 2.60° |
  | 5°  | 0.00° | 0.48° | 2.07° |
  | 10° | 0.00° | 0.44° | 2.28° |
  | 20° | 0.00° | 0.46° | 2.46° |
  | 30° | 0.00° | 0.42° | 2.37° |

  (averaged across yaw/pitch/roll axes; full per-axis breakdown in the
  script's output). Mean error across all 3,000 trials: **0.54°**. Worst
  single-trial error: **2.60°**. The noise-free row proves the solvePnP +
  calibration math is exact; the noisy rows are a sensitivity analysis under
  a stated, not measured, pixel-jitter assumption — real MediaPipe
  localization error wasn't independently characterized against ground
  truth (would need real annotated photos, not synthetic ones).

  Known limitation, found during testing: the Haar cascade face detector
  loses the face entirely past ~20° rotation — a real constraint of that
  detector, not of the pose math. A production system would swap in
  MediaPipe's own face detector (more rotation-robust) ahead of the mesh
  step.
- **Identity verification**: SFace deep face embeddings
  (`cv2.FaceRecognizerSF`, ONNX model bundled in `src/models/`) with cosine
  similarity at the standard 0.363 acceptance threshold. Falls back
  automatically to the original intensity-histogram signature if the model
  file is absent, through the same `_face_signature()` /
  `compare_signatures()` seam.
- **Gaze tracking**: iris landmarks (FaceMesh `refine_landmarks`) give a
  horizontal gaze ratio; sustained off-center gaze raises a
  `gaze_off_screen` anomaly. The ratio math is factored out and unit-tested
  synthetically, like the pose math.
- **Temporal anomaly confirmation**: a raw per-frame flag only becomes a
  *confirmed* anomaly after 3 consecutive flagged frames, suppressing
  single-frame noise (a blink, one bad landmark fit). Raw and confirmed
  counts are tracked separately in SQLite and in the summary/report.
- **Role-based auth**: three roles — **student** (submits frames for their
  *own* exam session only), **teacher** (read-only review of any session's
  summary/report), **proctor** (full access). Accounts use salted password
  hashes (Werkzeug/scrypt) in SQLite, verified at `/auth/login` before a
  role-carrying JWT is issued (PyJWT, HS256); endpoints enforce roles via a
  `require_roles` decorator plus an own-session guard for students.
- **Blink-based liveness detection**: Eye Aspect Ratio from FaceMesh eyelid
  landmarks; a live person blinks every few seconds, a photo held to the
  camera never does. No blink across 30 consecutive face-present frames
  raises `liveness_check_failed` — photo-spoof resistance with zero extra
  models. The EAR math is factored out and unit-tested synthetically.
- **Camera-tamper detection**: whole-frame statistics (mean brightness,
  Laplacian variance) flag `camera_covered` / `camera_blurred` before any
  face analysis runs.
- **Browser integrity signals**: during an active exam attempt, the exam
  page reports tab switches, fullscreen exits, and copy/paste to
  `POST /sessions/<id>/event`; these are discrete facts, recorded as
  pre-confirmed anomalies in the same timeline (the exam enters fullscreen
  at start so fullscreen-exit is meaningful).
- **Live proctor feed (SSE)**: `GET /events` streams confirmed anomalies to
  teachers/proctors via Server-Sent Events (plain Flask generator, no extra
  dependencies); the dashboard shows a live ticker of who did what, when —
  no polling.
- **Session reports**: `GET /sessions/<id>/report` renders a self-contained
  HTML evidence page — summary cards, per-type raw/confirmed counts, and a
  chronological anomaly timeline.
- **Live tests (question papers)**: teachers author MCQ + short-text exams
  in the dashboard and publish them; students take them inside the
  monitored exam page (the paper unlocks only while webcam monitoring is
  active). Deadlines are enforced **server-side** (started_at + duration +
  grace), correct answers are stripped from student responses, MCQs are
  auto-graded on submit, and each attempt records **monitoring coverage**
  (frames analyzed during the attempt window) — attempts below ~10
  frames/min are flagged "insufficient monitoring" on the results view,
  tying exam validity to the proctoring pipeline.
- **Section/department targeting + scheduling**: students declare their
  department and section at registration (immutable — no edit endpoint, so
  students can't re-target themselves); teachers target exams at a
  department/section (blank = all) and set an availability window
  (`opens_at`/`closes_at`). Filtering happens in SQL and is re-enforced
  server-side at `start` — the effective exam deadline is
  min(started_at + duration, closes_at).
- **Short-text grading + CSV export**: teachers grade short-text answers
  (✓/✗) directly in the results view — the attempt score recomputes to
  include graded questions; per-exam results (with department/section and
  integrity columns) export as CSV.
- **Persistence**: SQLite (WAL mode) — anomaly history and session state
  survive a process restart, unlike an in-memory dict.
- **Tests**: 37 passing pytest cases (4 photo-dependent tests skip cleanly
  on a fresh clone; see `tests/fixtures/README.md`) covering pose math
  (synthetic), gaze-ratio math (synthetic), signature/embedding comparison,
  temporal confirmation logic, credentialed auth flow (register, login,
  wrong-password/duplicate rejection), JWT expiry/tamper-rejection, the
  report endpoint, and SQLite persistence.

**Explicitly not production-grade (by design, for portfolio scope):**
- Single-instance SQLite, not a shared DB — fine for local dev/demo, not for
  multi-worker horizontal scaling.
- SFace crops are resized, not 5-point aligned — adequate for near-frontal
  exam monitoring; alignment would further improve accuracy.

## Web UI
| Page | Who | What it does |
|------|-----|---------------|
| `/` | everyone | Landing page with separate **Sign in** and **Create account** popups. Login accepts user ID **or phone number** + password, with show/hide password and "keep me signed in". Registration has a Student/Teacher toggle — students enter user ID, phone, email, roll no., department, section; teachers enter user ID, phone, email, department — with inline validation, password strength meter, and confirm-password |
| `/exam` | students | Webcam exam page: register reference face, then live monitoring — every frame is sent to the **server-side** vision pipeline (SFace identity + solvePnP pose + iris gaze), with live metrics and raw/confirmed anomaly chips |
| `/dashboard` | teachers & proctors | Two tabs: **Monitoring sessions** (frame counts, confirmed-anomaly totals, per-type breakdown, HTML evidence report; auto-refreshes every 5s) and **Exams** (question-paper editor, publish, and per-student results: MCQ score, monitoring coverage, anomalies during the attempt, answers) |

## API
| Method | Endpoint                          | Roles allowed      | Description                        |
|--------|------------------------------------|--------------------|--------------------------------------|
| GET    | `/api`                             | public             | API index                           |
| GET    | `/health`                          | public             | Liveness check                      |
| POST   | `/auth/register`                   | public             | Create account (student/teacher/proctor) with phone/email/roll_no; phone is unique and validated |
| POST   | `/auth/login`                      | public             | Login by `identifier` (user_id or phone) + password, issue role JWT |
| GET    | `/sessions`                        | teacher, proctor   | List all sessions with stats        |
| POST   | `/sessions/<id>/event`             | student*, proctor  | Report browser integrity event (tab_switch/fullscreen_exit/copy_paste) |
| POST   | `/events/ticket`                   | teacher, proctor   | Get a 30s single-use ticket for the SSE stream |
| GET    | `/events`                          | ticket             | SSE live stream of confirmed anomalies |
| POST   | `/exams`                           | teacher            | Create a question paper (MCQ + short text) |
| GET    | `/exams`                           | any authenticated  | List exams (students: published only, with attempt status) |
| POST   | `/exams/<id>/publish`              | teacher (creator)  | Publish an exam                     |
| POST   | `/exams/<id>/start`                | student            | Start/resume attempt; questions returned **without** correct answers |
| POST   | `/exams/<id>/answer`               | student            | Auto-save one answer                |
| POST   | `/exams/<id>/submit`               | student            | Submit; server-side deadline check + MCQ auto-grade |
| GET    | `/exams/<id>/results`              | creator, proctor   | Scores, answers, monitoring coverage, anomalies during attempt |
| POST   | `/exams/<id>/grade`                | creator, proctor   | Grade one short-text answer; score recomputes |
| GET    | `/exams/<id>/results.csv`          | creator, proctor   | CSV export (dept/section/score/integrity)  |
| POST   | `/sessions/<id>/register`          | student*, proctor  | Register reference face (multipart) |
| POST   | `/sessions/<id>/analyze`           | student*, proctor  | Analyze one frame (multipart)       |
| GET    | `/sessions/<id>/summary`           | teacher, proctor   | Aggregate anomaly summary           |
| GET    | `/sessions/<id>/report`            | teacher, proctor   | HTML anomaly-timeline report        |

\* Students may only act on the session matching their own `user_id`.

> Open self-service role assignment is demo-scope only — a real deployment
> would restrict teacher/proctor creation (admin approval, invite codes, or SSO).

## Setup
```bash
pip install -r requirements.txt
cd src
# The app refuses to start without a JWT secret (no insecure fallback):
export JWT_SECRET="$(python3 -c 'import secrets;print(secrets.token_hex(32))')"
# (or: export SCHOLARVEIL_DEV=1 for a random per-process dev secret)
python app.py        # serves on http://localhost:5002
```

Optional hardening: set `STAFF_SIGNUP_CODE=<code>` to require that code when
registering teacher/proctor accounts (otherwise registration is open,
demo-scope). Identifiers (user_id, department, section, roll_no) are
restricted to a safe charset; all dashboard rendering HTML-escapes
user-controlled values; CSV exports neutralize spreadsheet formula
injection; the SSE live feed authenticates with short-lived single-use
tickets instead of putting the JWT in a URL.

Or with Docker:
```bash
docker build -t exam-monitor .
docker run -p 5002:5002 -e JWT_SECRET=your-secret exam-monitor
```

## Try it (browser)
1. Open `http://localhost:5002/` and create a **student** account → you land on
   the exam page; enable the camera, register your face, start monitoring.
2. In a second browser/incognito window, create a **teacher** account → the
   dashboard lists the student's session with live confirmed-anomaly counts
   and the full HTML report.

## Try it (curl)
Needs any real face photo of your own as `face.jpg` in your working directory
(not included in the repo — see `tests/fixtures/README.md` for why).
```bash
# one-time proctor account (role: student | teacher | proctor; default student)
curl -s -X POST -H "Content-Type: application/json" \
  -d '{"user_id":"proctor_1","password":"choose-a-password","role":"proctor"}' \
  http://localhost:5002/auth/register

TOKEN=$(curl -s -X POST -H "Content-Type: application/json" \
  -d '{"user_id":"proctor_1","password":"choose-a-password"}' \
  http://localhost:5002/auth/login \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

curl -F "image=@face.jpg" -H "Authorization: Bearer $TOKEN" \
  http://localhost:5002/sessions/demo1/register

curl -F "image=@face.jpg" -H "Authorization: Bearer $TOKEN" \
  http://localhost:5002/sessions/demo1/analyze

curl -H "Authorization: Bearer $TOKEN" http://localhost:5002/sessions/demo1/summary

# open the HTML evidence report in a browser (needs the Authorization header,
# so save it to a file)
curl -H "Authorization: Bearer $TOKEN" \
  http://localhost:5002/sessions/demo1/report > report.html && open report.html
```

## Tests
```bash
pip install -r requirements.txt
pytest tests/ -v      # 83 passing, 4 skipped (need a local face photo -- see tests/fixtures/README.md)
```

## Tech Stack
Python · OpenCV · MediaPipe · Flask · PyJWT · SQLite · REST APIs · Docker
