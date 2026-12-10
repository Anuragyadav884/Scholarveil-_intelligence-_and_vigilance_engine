import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import importlib


def _fresh_store(tmp_path):
    """Reload store.py pointed at a temp DB so tests don't touch the real one."""
    import store as store_module
    store_module.DB_PATH = tmp_path / "test_sessions.db"
    importlib.reload(store_module)
    store_module.DB_PATH = tmp_path / "test_sessions.db"
    store_module.init_db()
    return store_module


def test_session_persists_reference(tmp_path):
    store = _fresh_store(tmp_path)
    store.get_or_create_session("s1")
    store.set_reference("s1", b"fake-signature-bytes")
    assert store.get_reference("s1") == b"fake-signature-bytes"


def test_record_frame_and_summary(tmp_path):
    store = _fresh_store(tmp_path)
    store.get_or_create_session("s2")
    store.record_frame("s2", ["no_face_detected"])
    store.record_frame("s2", [])
    store.record_frame("s2", ["no_face_detected", "identity_mismatch"])

    summary = store.get_summary("s2")
    assert summary["frames_analyzed"] == 3
    assert summary["anomaly_counts"]["no_face_detected"] == 2
    assert summary["anomaly_counts"]["identity_mismatch"] == 1


def test_anomaly_confirmed_only_after_streak(tmp_path):
    store = _fresh_store(tmp_path)
    store.get_or_create_session("s3")
    # First two consecutive frames: raw but not confirmed
    assert store.record_frame("s3", ["gaze_off_screen"]) == []
    assert store.record_frame("s3", ["gaze_off_screen"]) == []
    # Third consecutive frame reaches CONFIRMATION_STREAK
    assert store.record_frame("s3", ["gaze_off_screen"]) == ["gaze_off_screen"]
    summary = store.get_summary("s3")
    assert summary["anomaly_counts"]["gaze_off_screen"] == 3
    assert summary["confirmed_anomaly_counts"]["gaze_off_screen"] == 1


def test_anomaly_streak_resets_on_clean_frame(tmp_path):
    store = _fresh_store(tmp_path)
    store.get_or_create_session("s4")
    store.record_frame("s4", ["head_pose_deviation"])
    store.record_frame("s4", ["head_pose_deviation"])
    store.record_frame("s4", [])  # clean frame breaks the streak
    assert store.record_frame("s4", ["head_pose_deviation"]) == []
    assert store.record_frame("s4", ["head_pose_deviation"]) == []
    assert store.record_frame("s4", ["head_pose_deviation"]) == ["head_pose_deviation"]


def test_anomaly_timeline_order_and_confirmed_flag(tmp_path):
    store = _fresh_store(tmp_path)
    store.get_or_create_session("s5")
    for _ in range(3):
        store.record_frame("s5", ["no_face_detected"])
    timeline = store.get_anomaly_timeline("s5")
    assert [e["type"] for e in timeline] == ["no_face_detected"] * 3
    assert [e["confirmed"] for e in timeline] == [False, False, True]


def test_user_credentials_roundtrip(tmp_path):
    store = _fresh_store(tmp_path)
    assert store.create_user("p1", "hash-abc", "proctor") is None  # success
    assert store.create_user("p1", "hash-other", "teacher") == "user_id"  # duplicate id
    assert store.get_user("p1") == ("hash-abc", "proctor")
    assert store.get_user("missing") is None


def test_resolve_login_by_user_id_and_phone(tmp_path):
    store = _fresh_store(tmp_path)
    store.create_user("alice", "h1", "student", phone="9876543210")
    assert store.resolve_login("alice") == ("alice", "h1", "student")
    assert store.resolve_login("9876543210") == ("alice", "h1", "student")
    assert store.resolve_login("unknown") is None
    # duplicate phone rejected by unique index
    assert store.create_user("bob", "h2", "student", phone="9876543210") == "phone"


def test_users_store_distinct_roles(tmp_path):
    store = _fresh_store(tmp_path)
    store.create_user("alice", "h1", "student")
    store.create_user("bob", "h2", "teacher")
    assert store.get_user("alice")[1] == "student"
    assert store.get_user("bob")[1] == "teacher"


def test_liveness_flags_after_no_blink_window(tmp_path):
    store = _fresh_store(tmp_path)
    for _ in range(store.LIVENESS_FRAME_WINDOW - 1):
        assert store.update_liveness("s1", face_present=True, is_blinking=False) is False
    assert store.update_liveness("s1", face_present=True, is_blinking=False) is True
    # a blink resets the window
    assert store.update_liveness("s1", face_present=True, is_blinking=True) is False
    assert store.update_liveness("s1", face_present=True, is_blinking=False) is False


def test_liveness_resets_when_face_absent(tmp_path):
    store = _fresh_store(tmp_path)
    for _ in range(store.LIVENESS_FRAME_WINDOW - 1):
        store.update_liveness("s1", face_present=True, is_blinking=False)
    store.update_liveness("s1", face_present=False, is_blinking=False)  # face lost -> reset
    assert store.update_liveness("s1", face_present=True, is_blinking=False) is False


def test_integrity_events_recorded_confirmed_and_feed_query(tmp_path):
    store = _fresh_store(tmp_path)
    baseline = store.latest_anomaly_id()
    store.record_integrity_event("alice", "tab_switch")
    store.record_integrity_event("alice", "copy_paste")
    events = store.get_confirmed_anomalies_since(baseline)
    assert [e["anomaly_type"] for e in events] == ["tab_switch", "copy_paste"]
    assert all(e["session_id"] == "alice" for e in events)
    # incremental cursor works
    assert store.get_confirmed_anomalies_since(events[-1]["id"]) == []
