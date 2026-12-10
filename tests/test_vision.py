import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2
import numpy as np
import pytest
from vision import (
    analyze_frame, register_reference, _face_signature, compare_signatures,
    gaze_ratio_from_landmarks, match_threshold, embedding_backend,
    GAZE_CENTER, GAZE_OFFSET_THRESHOLD, SFACE_MATCH_THRESHOLD, HIST_MATCH_THRESHOLD,
)

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "face.jpg")
HAS_FIXTURE = os.path.exists(FIXTURE_PATH)

# These 4 tests are integration tests: they need a real photo of a face for
# the Haar cascade + MediaPipe to detect anything meaningful. A real human
# face photo isn't committed to the repo (privacy/licensing), so on a fresh
# clone these are SKIPPED, not failed -- see tests/fixtures/README.md to run
# them locally with your own test photo. The deterministic logic these tests
# exercise (signature comparison math, pose math) is covered without a photo
# by test_signature_synthetic below and test_pose_synthetic.py.
requires_fixture = pytest.mark.skipif(not HAS_FIXTURE, reason="requires tests/fixtures/face.jpg, see tests/fixtures/README.md")


def test_signature_comparison_identical_patch_scores_high():
    rng = np.random.default_rng(0)
    patch = rng.integers(0, 256, (80, 80), dtype=np.uint8)
    sig_a = _face_signature(patch)
    sig_b = _face_signature(patch)
    assert compare_signatures(sig_a, sig_b) > 0.99


def test_signature_comparison_different_patches_score_lower():
    rng = np.random.default_rng(0)
    patch_a = rng.integers(0, 256, (80, 80), dtype=np.uint8)
    patch_b = rng.integers(0, 256, (80, 80), dtype=np.uint8)
    sig_a = _face_signature(patch_a)
    sig_b = _face_signature(patch_b)
    same = compare_signatures(sig_a, sig_a)
    different = compare_signatures(sig_a, sig_b)
    assert different < same


def test_gaze_ratio_centered_iris():
    # iris exactly midway between corners -> 0.5
    assert gaze_ratio_from_landmarks(0.5, 0.4, 0.6) == pytest.approx(0.5)


def test_gaze_ratio_offset_iris_detected_as_off_center():
    # iris at 80% toward one corner -> ratio deviates beyond threshold
    ratio = gaze_ratio_from_landmarks(0.58, 0.4, 0.6)
    assert ratio == pytest.approx(0.9)
    assert abs(ratio - GAZE_CENTER) > GAZE_OFFSET_THRESHOLD


def test_gaze_ratio_degenerate_eye_width_returns_none():
    assert gaze_ratio_from_landmarks(0.5, 0.5, 0.5) is None


def test_gaze_ratio_clipped_to_unit_range():
    assert gaze_ratio_from_landmarks(0.9, 0.4, 0.6) == 1.0
    assert gaze_ratio_from_landmarks(0.1, 0.4, 0.6) == 0.0


def test_compare_signatures_mismatched_backends_score_zero():
    hist_sig = np.ones(32, dtype=np.float32)
    sface_sig = np.ones(128, dtype=np.float32)
    assert compare_signatures(hist_sig, sface_sig) == 0.0


def test_match_threshold_selected_by_signature_size():
    assert match_threshold(np.ones(128, dtype=np.float32)) == SFACE_MATCH_THRESHOLD
    assert match_threshold(np.ones(32, dtype=np.float32)) == HIST_MATCH_THRESHOLD


def test_sface_cosine_similarity_identical_embeddings():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=128).astype(np.float32)
    assert compare_signatures(emb, emb) == pytest.approx(1.0, abs=1e-5)
    assert compare_signatures(emb, -emb) == pytest.approx(-1.0, abs=1e-5)


def test_embedding_backend_reports_valid_value():
    assert embedding_backend() in ("sface", "histogram")


def test_eye_aspect_ratio_open_vs_closed():
    from vision import eye_aspect_ratio, BLINK_EAR_THRESHOLD
    open_ear = eye_aspect_ratio(0.40, 0.43, 0.30, 0.40)   # lids 0.03 apart, eye 0.1 wide
    closed_ear = eye_aspect_ratio(0.415, 0.42, 0.30, 0.40)  # nearly shut
    assert open_ear > BLINK_EAR_THRESHOLD
    assert closed_ear < BLINK_EAR_THRESHOLD


def test_eye_aspect_ratio_degenerate_width_returns_none():
    from vision import eye_aspect_ratio
    assert eye_aspect_ratio(0.4, 0.45, 0.3, 0.3) is None


def test_camera_tamper_dark_and_blur():
    from vision import detect_camera_tamper
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detect_camera_tamper(dark) == "camera_covered"
    flat = np.full((100, 100, 3), 128, dtype=np.uint8)  # bright but featureless
    assert detect_camera_tamper(flat) == "camera_blurred"
    rng = np.random.default_rng(0)
    sharp = rng.integers(60, 256, (100, 100, 3), dtype=np.uint8)
    assert detect_camera_tamper(sharp) is None


@pytest.fixture(scope="module")
def face_image():
    img = cv2.imread(FIXTURE_PATH)
    assert img is not None, "test fixture image missing"
    return img


@requires_fixture
def test_register_reference_finds_face(face_image):
    sig = register_reference(face_image)
    assert sig is not None
    assert sig.shape == (32,)


def test_register_reference_no_face_returns_none():
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert register_reference(blank) is None


def test_analyze_frame_black_frame_flags_camera_covered():
    # An all-black frame is a covered/dead camera, not merely "no face".
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    result = analyze_frame(blank)
    assert result.faces_detected == 0
    assert result.anomalies == ["camera_covered"]


def test_analyze_frame_no_face_flags_anomaly():
    # Bright, sharp, textured frame without a face -> no_face_detected.
    rng = np.random.default_rng(0)
    noise = rng.integers(60, 256, (200, 200, 3), dtype=np.uint8)
    result = analyze_frame(noise)
    assert result.faces_detected == 0
    assert "no_face_detected" in result.anomalies


@requires_fixture
def test_analyze_frame_matching_identity(face_image):
    sig = register_reference(face_image)
    result = analyze_frame(face_image, reference_signature=sig)
    assert result.faces_detected == 1
    assert result.identity_match > 0.9
    assert "identity_mismatch" not in result.anomalies


@requires_fixture
def test_analyze_frame_frontal_pose_no_deviation(face_image):
    result = analyze_frame(face_image)
    assert result.head_pose_deviation_deg is not None
    assert result.head_pose_deviation_deg < 5.0
    assert "head_pose_deviation" not in result.anomalies


@requires_fixture
def test_analyze_frame_rotated_flags_pose_deviation(face_image):
    h, w = face_image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 30, 1.0)
    rotated = cv2.warpAffine(face_image, M, (w, h))
    result = analyze_frame(rotated)
    # At 30 deg the Haar cascade may lose the face entirely (documented
    # limitation) -- either outcome below is an acceptable, honest result.
    if result.faces_detected == 0:
        assert "no_face_detected" in result.anomalies
    else:
        assert result.head_pose_deviation_deg is None or result.head_pose_deviation_deg > 15
