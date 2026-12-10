"""
Computer vision pipeline for exam monitoring:

- Face detection: OpenCV Haar cascade (bundled, no extra download).
- Head-pose deviation: real 3D pose estimation via MediaPipe FaceMesh
  landmarks + cv2.solvePnP against a canonical 6-point face model,
  reporting a single calibrated rotation-magnitude (degrees) rather than
  raw yaw/pitch/roll. Decomposing solvePnP's rotation matrix into named
  yaw/pitch/roll was tested and found unreliable for this landmark set
  (axis coupling near-frontal) -- the corrected *total* rotation
  magnitude was validated with synthetic rotation tests (0-30 deg
  applied rotation -> <1 deg measurement error) and is what anomaly
  detection is based on. See `pose_calibration.py` and the README for
  the full validation writeup.
- Identity verification: SFace deep face embeddings (OpenCV FaceRecognizerSF,
  ONNX model in src/models/) when the model file is present, with an
  automatic fallback to the original intensity-histogram signature when it
  is not (e.g. fresh CI checkout). Both paths go through the same
  `_face_signature` / `compare_signatures` seam.
- Gaze tracking: iris landmarks (FaceMesh refine_landmarks=True) give a
  horizontal gaze ratio per eye; sustained off-center gaze raises a
  `gaze_off_screen` anomaly.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import mediapipe as mp

_BUNDLED_CASCADE = Path(__file__).parent / "haarcascade_frontalface_default.xml"
_PIP_CASCADE = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
_CASCADE_PATH = _BUNDLED_CASCADE if _BUNDLED_CASCADE.exists() else _PIP_CASCADE
FACE_CASCADE = cv2.CascadeClassifier(str(_CASCADE_PATH))
if FACE_CASCADE.empty():
    raise RuntimeError(
        f"Haar cascade failed to load from {_CASCADE_PATH} -- some opencv-python-headless "
        "builds ship without bundled cascade data (confirmed on 5.0.0.93). The cascade is "
        "bundled directly in this repo at src/haarcascade_frontalface_default.xml specifically "
        "to avoid depending on the pip package's data files."
    )

_mp_face_mesh = mp.solutions.face_mesh
_FACE_MESH = _mp_face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5,
    refine_landmarks=True,  # adds iris landmarks 468-477 used for gaze tracking
)

# --- SFace embedding backend (optional, falls back to histogram) ---
_SFACE_MODEL_PATH = Path(__file__).parent / "models" / "face_recognition_sface_2021dec.onnx"
_SFACE = None
if _SFACE_MODEL_PATH.exists():
    try:
        _SFACE = cv2.FaceRecognizerSF.create(str(_SFACE_MODEL_PATH), "")
    except cv2.error:
        _SFACE = None

# Embedding sizes distinguish the two signature backends when a stored
# reference is compared against a fresh frame.
_HIST_BINS = 32
_SFACE_DIM = 128
# Standard SFace cosine-similarity acceptance threshold (opencv_zoo docs).
SFACE_MATCH_THRESHOLD = 0.363
HIST_MATCH_THRESHOLD = 0.5

_IDX = [1, 152, 33, 263, 61, 291]
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0), (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0),
], dtype=np.float64)

_CALIBRATION_PATH = Path(__file__).parent / "pose_calibration.npy"
_R_FIX = np.load(_CALIBRATION_PATH) if _CALIBRATION_PATH.exists() else np.eye(3)


@dataclass
class FrameAnalysis:
    faces_detected: int
    identity_match: Optional[float]
    head_pose_deviation_deg: Optional[float]
    anomalies: list = field(default_factory=list)
    gaze_ratio: Optional[float] = None
    eye_aspect_ratio: Optional[float] = None
    is_blinking: bool = False


def embedding_backend() -> str:
    """Which identity backend is active: 'sface' (deep embeddings) or 'histogram'."""
    return "sface" if _SFACE is not None else "histogram"


def _histogram_signature(gray_face: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_face, (64, 64))
    hist = cv2.calcHist([resized], [0], None, [_HIST_BINS], [0, 256])
    return cv2.normalize(hist, hist).flatten()


def _sface_signature(bgr_face: np.ndarray) -> np.ndarray:
    # SFace expects a 112x112 aligned crop; we feed the detected face box
    # resized (no 5-point alignment -- acceptable for near-frontal exam
    # monitoring; alignment would further improve accuracy).
    aligned = cv2.resize(bgr_face, (112, 112))
    return _SFACE.feature(aligned).flatten().astype(np.float32)


def _face_signature(face_patch: np.ndarray) -> np.ndarray:
    """Signature for a face crop. Grayscale input always uses the histogram
    backend (kept for synthetic tests); BGR input uses SFace when available."""
    if face_patch.ndim == 2:
        return _histogram_signature(face_patch)
    if _SFACE is not None:
        return _sface_signature(face_patch)
    return _histogram_signature(cv2.cvtColor(face_patch, cv2.COLOR_BGR2GRAY))


def compare_signatures(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Similarity score between two signatures of the same backend.
    SFace embeddings (dim 128) -> cosine similarity; histograms (32 bins)
    -> correlation. Mismatched sizes return 0.0 (treat as no match)."""
    if sig_a.shape != sig_b.shape:
        return 0.0
    if sig_a.size == _SFACE_DIM:
        denom = float(np.linalg.norm(sig_a) * np.linalg.norm(sig_b))
        return float(np.dot(sig_a, sig_b) / denom) if denom > 0 else 0.0
    return float(cv2.compareHist(sig_a, sig_b, cv2.HISTCMP_CORREL))


def match_threshold(signature: np.ndarray) -> float:
    return SFACE_MATCH_THRESHOLD if signature.size == _SFACE_DIM else HIST_MATCH_THRESHOLD


def register_reference(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    if _SFACE is not None:
        return _face_signature(image_bgr[y:y + h, x:x + w])
    return _face_signature(gray[y:y + h, x:x + w])


def pose_deviation_from_image_points(image_points: np.ndarray, cam_matrix: np.ndarray) -> Optional[float]:
    """Core pose-estimation math, factored out from image/landmark extraction so it can be
    validated with synthetic (known-rotation) points independent of MediaPipe or a real photo.
    This is the exact function production code calls -- see _estimate_head_pose_deviation below
    and scripts/validate_pose_synthetic.py, which feeds this the same way with known ground truth.
    """
    ok, rvec, _ = cv2.solvePnP(
        _MODEL_POINTS, image_points, cam_matrix, np.zeros((4, 1)), flags=cv2.SOLVEPNP_SQPNP
    )
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    R_corrected = _R_FIX @ R
    rvec_corrected, _ = cv2.Rodrigues(R_corrected)
    return float(np.degrees(np.linalg.norm(rvec_corrected)))


# FaceMesh landmark indices for gaze: iris centers + horizontal eye corners.
_LEFT_IRIS, _RIGHT_IRIS = 468, 473
_LEFT_EYE_CORNERS = (33, 133)    # outer, inner
_RIGHT_EYE_CORNERS = (362, 263)  # inner, outer

# Eyelid landmarks for Eye Aspect Ratio (EAR): vertical pairs + horizontal corners.
# Standard FaceMesh indices: left eye top/bottom lids (159, 145), right (386, 374).
_LEFT_EYE_LIDS = (159, 145)
_RIGHT_EYE_LIDS = (386, 374)

# EAR below this means the eye is closed (blink). Typical open-eye EAR for
# this landmark pair is ~0.25-0.35; closed is <0.10.
BLINK_EAR_THRESHOLD = 0.15

# Camera-tamper thresholds: mean pixel value below DARK (lens covered /
# camera off) or Laplacian variance below BLUR (lens smeared / defocused).
TAMPER_DARK_THRESHOLD = 20.0
TAMPER_BLUR_THRESHOLD = 10.0


def eye_aspect_ratio(top_y: float, bottom_y: float, corner_a_x: float, corner_b_x: float) -> Optional[float]:
    """Vertical lid distance over horizontal eye width. Factored out so the
    math is testable without MediaPipe or a photo."""
    width = abs(corner_b_x - corner_a_x)
    if width <= 1e-9:
        return None
    return float(abs(bottom_y - top_y) / width)


def detect_camera_tamper(image_bgr: np.ndarray) -> Optional[str]:
    """Return a tamper reason ('camera_covered' | 'camera_blurred') or None.
    Cheap whole-frame statistics -- no model needed."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < TAMPER_DARK_THRESHOLD:
        return "camera_covered"
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < TAMPER_BLUR_THRESHOLD:
        return "camera_blurred"
    return None

# Gaze ratio is 0.5 when the iris is centered between the eye corners.
# Empirically ~0.42-0.58 covers normal on-screen reading; beyond that the
# subject is looking well off to one side.
GAZE_CENTER = 0.5
GAZE_OFFSET_THRESHOLD = 0.12


def gaze_ratio_from_landmarks(iris_x: float, corner_a_x: float, corner_b_x: float) -> Optional[float]:
    """Horizontal iris position normalized to [0, 1] between two eye corners.
    Factored out (like pose_deviation_from_image_points) so the math is
    testable without MediaPipe or a photo."""
    left, right = min(corner_a_x, corner_b_x), max(corner_a_x, corner_b_x)
    width = right - left
    if width <= 1e-9:
        return None
    return float(np.clip((iris_x - left) / width, 0.0, 1.0))


def _estimate_pose_gaze_ear(image_bgr: np.ndarray) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Run FaceMesh once; return (pose_deviation_deg, gaze_ratio, eye_aspect_ratio)."""
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = _FACE_MESH.process(rgb)
    if not result.multi_face_landmarks:
        return None, None, None

    landmarks = result.multi_face_landmarks[0].landmark
    image_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in _IDX], dtype=np.float64)
    cam_matrix = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    deviation = pose_deviation_from_image_points(image_points, cam_matrix)

    gaze = None
    if len(landmarks) > _RIGHT_IRIS:  # iris landmarks present (refine_landmarks=True)
        ratios = []
        for iris_idx, (ca, cb) in ((_LEFT_IRIS, _LEFT_EYE_CORNERS), (_RIGHT_IRIS, _RIGHT_EYE_CORNERS)):
            r = gaze_ratio_from_landmarks(landmarks[iris_idx].x, landmarks[ca].x, landmarks[cb].x)
            if r is not None:
                ratios.append(r)
        if ratios:
            gaze = float(np.mean(ratios))

    ears = []
    for (top, bottom), (ca, cb) in ((_LEFT_EYE_LIDS, _LEFT_EYE_CORNERS), (_RIGHT_EYE_LIDS, _RIGHT_EYE_CORNERS)):
        e = eye_aspect_ratio(landmarks[top].y, landmarks[bottom].y, landmarks[ca].x, landmarks[cb].x)
        if e is not None:
            ears.append(e)
    ear = float(np.mean(ears)) if ears else None
    return deviation, gaze, ear


def analyze_frame(
    image_bgr: np.ndarray,
    reference_signature: Optional[np.ndarray] = None,
    pose_deviation_threshold_deg: float = 20.0,
) -> FrameAnalysis:
    tamper = detect_camera_tamper(image_bgr)
    if tamper is not None:
        return FrameAnalysis(0, None, None, [tamper])

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5)
    anomalies = []

    if len(faces) == 0:
        anomalies.append("no_face_detected")
        return FrameAnalysis(0, None, None, anomalies)
    if len(faces) > 1:
        anomalies.append("multiple_faces_detected")

    x, y, w, h = faces[0]
    face_roi = gray[y:y + h, x:x + w]

    identity_match = None
    if reference_signature is not None:
        if reference_signature.size == _SFACE_DIM and _SFACE is not None:
            sig = _face_signature(image_bgr[y:y + h, x:x + w])
        else:
            sig = _histogram_signature(face_roi)
        identity_match = compare_signatures(reference_signature, sig)
        if identity_match < match_threshold(reference_signature):
            anomalies.append("identity_mismatch")

    deviation, gaze, ear = _estimate_pose_gaze_ear(image_bgr)
    if deviation is None:
        anomalies.append("landmarks_not_detected")
    elif deviation > pose_deviation_threshold_deg:
        anomalies.append("head_pose_deviation")

    if gaze is not None and abs(gaze - GAZE_CENTER) > GAZE_OFFSET_THRESHOLD:
        anomalies.append("gaze_off_screen")

    is_blinking = ear is not None and ear < BLINK_EAR_THRESHOLD
    return FrameAnalysis(len(faces), identity_match, deviation, anomalies,
                         gaze_ratio=gaze, eye_aspect_ratio=ear, is_blinking=is_blinking)
