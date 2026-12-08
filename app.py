"""RTSP Person Security Monitoring Web Application.

Uses Flask, OpenCV (FFmpeg TCP/UDP RTSP, YuNet face detection, SFace recognition),
NumPy, and Ultralytics YOLO for real-time authorized/unauthorized person monitoring.
"""

from collections import Counter, deque
import csv
import hashlib
import io
import json
import logging
import os
import pickle
import re
import shutil
import socket
import threading
import time
from datetime import datetime
from urllib.parse import quote, unquote, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Store Ultralytics config inside the project directory to avoid AppData permission issues
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, "data"))


def encode_rtsp_url(raw_url: str) -> str:
    """URL-encode special characters in the RTSP username/password userinfo."""
    if not raw_url or "://" not in raw_url:
        return raw_url
    scheme, rest = raw_url.split("://", 1)
    if "/" in rest:
        authority, path_part = rest.split("/", 1)
        path_part = "/" + path_part
    else:
        authority, path_part = rest, ""
    if "@" not in authority:
        return raw_url
    # Split from the right so literal '@' characters in the password are handled safely
    userinfo, hostport = authority.rsplit("@", 1)
    if ":" in userinfo:
        username, password = userinfo.split(":", 1)
        enc_user = quote(unquote(username), safe="")
        enc_pass = quote(unquote(password), safe="")
        return f"{scheme}://{enc_user}:{enc_pass}@{hostport}{path_part}"
    enc_user = quote(unquote(userinfo), safe="")
    return f"{scheme}://{enc_user}@{hostport}{path_part}"


def mask_rtsp_url(url: str) -> str:
    """Return an RTSP URL with any password masked for safe logging and UI display."""
    if not url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "/" in rest:
        authority, path_part = rest.split("/", 1)
        path_part = "/" + path_part
    else:
        authority, path_part = rest, ""
    if "@" not in authority:
        return url
    userinfo, hostport = authority.rsplit("@", 1)
    if ":" in userinfo:
        username, _ = userinfo.split(":", 1)
        return f"{scheme}://{username}:****@{hostport}{path_part}"
    return url


# =============================================================================
# CONFIG
# =============================================================================
DEFAULT_RTSP_URL = (
    "rtsp://admin:PASSWORD@192.168.1.47:554/video/live"
    "?channel=1&subtype=0&unicast=true&proto=Onvif"
)
RTSP_URL = encode_rtsp_url(os.environ.get("RTSP_URL", DEFAULT_RTSP_URL))
# Configurable RTSP transport: "tcp" or "udp" (verified working with both; TCP default)
RTSP_TRANSPORT = os.environ.get("RTSP_TRANSPORT", "tcp").strip().lower()
if RTSP_TRANSPORT not in ("tcp", "udp"):
    RTSP_TRANSPORT = "tcp"
RTSP_TIMEOUT_MSEC = 10000

HOST = "127.0.0.1"
PORT = 5000

PROCESS_WIDTH = 960
YOLO_IMGSZ = 480
YOLO_CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.45"))

# Pluggable face backend: "sface" (default, OpenCV YuNet+SFace) or "insightface" (buffalo_l ArcFace)
FACE_BACKEND = os.environ.get("FACE_BACKEND", "sface").strip().lower()
if FACE_BACKEND not in ("sface", "insightface"):
    FACE_BACKEND = "sface"

MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.363"))
MATCH_MARGIN = float(os.environ.get("MATCH_MARGIN", "0.05"))
YUNET_SCORE_THRESHOLD = float(os.environ.get("YUNET_SCORE_THRESHOLD", "0.65"))

# Registration quality & sampling thresholds
REGISTER_SAMPLE_COUNT = 30
REGISTER_SAMPLE_INTERVAL = 0.5
REG_MIN_FACE_WIDTH = 80
REG_MIN_FACE_SCORE = 0.90
REG_MIN_LAPLACIAN_VAR = float(os.environ.get("REG_MIN_LAPLACIAN_VAR", "45.0"))

# IoU tracker & majority voting parameters
RECOGNITION_INTERVAL_SECONDS = 1.0
TRACK_IOU_THRESHOLD = 0.30
TRACK_MAX_LOST_SECONDS = 2.0
TRACK_HISTORY_SIZE = 10
TRACK_MIN_VOTES = 3
TRACK_AUTH_HOLD_SECONDS = 10.0
TRACK_UNAUTH_GRACE_SECONDS = 3.0
TRACK_MIN_UNKNOWN_VOTES = 2

CONSECUTIVE_ALERT_FRAMES = 3
ALERT_COOLDOWN_SECONDS = 10.0
UNKNOWN_FACES_DIR = os.path.join(BASE_DIR, "unknown_faces")
SAVE_UNKNOWN_FACES = os.environ.get("SAVE_UNKNOWN_FACES", "true").strip().lower() in (
    "1",
    "true",
    "yes",
)

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

MODELS_DIR = os.path.join(BASE_DIR, "models")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
FACES_PKL_PATH = os.path.join(BASE_DIR, "faces.pkl")
ALERTS_LOG_PATH = os.path.join(SNAPSHOTS_DIR, "alerts.json")
PERSON_WEIGHTS_PATH = os.path.join(BASE_DIR, "person.pt")
FALLBACK_WEIGHTS_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

YUNET_MODEL_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
# =============================================================================

# Must be set before importing cv2 so OpenCV's FFmpeg backend uses the configured transport
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{RTSP_TRANSPORT}"
os.environ.setdefault("OPENCV_FFMPEG_DEBUG", "1")

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("person_security")


def _download_file(url: str, dest_path: str) -> None:
    """Download a model file atomically via a temporary file."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".tmp"
    logger.info("Downloading %s -> %s", url, dest_path)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, dest_path)
    logger.info("Downloaded %s", os.path.basename(dest_path))


def ensure_face_models() -> tuple[str, str]:
    """Ensure YuNet and SFace ONNX models exist locally, downloading if missing."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    for path, url in (
        (YUNET_MODEL_PATH, YUNET_MODEL_URL),
        (SFACE_MODEL_PATH, SFACE_MODEL_URL),
    ):
        if not os.path.exists(path) or os.path.getsize(path) < 50_000:
            _download_file(url, path)
    return YUNET_MODEL_PATH, SFACE_MODEL_PATH


def sanitize_person_folder(name: str) -> str:
    """Sanitize a person name for folder storage (letters, numbers, _, - only)."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "person"


def embedding_sha256(vec: np.ndarray) -> str:
    """Compute stable SHA-256 hex digest of a normalized float32 embedding."""
    arr = normalize_embedding(vec).astype(np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def crop_portrait_face(
    full_img: np.ndarray, full_bbox: tuple[int, int, int, int]
) -> np.ndarray:
    """Extract a full-quality padded portrait crop around a detected face."""
    h, w = full_img.shape[:2]
    fx1, fy1, fx2, fy2 = [int(v) for v in full_bbox]
    fw = max(1, fx2 - fx1)
    fh = max(1, fy2 - fy1)
    pad_x = int(0.35 * fw)
    pad_top = int(0.40 * fh)
    pad_bot = int(0.30 * fh)
    cx1 = max(0, fx1 - pad_x)
    cy1 = max(0, fy1 - pad_top)
    cx2 = min(w, fx2 + pad_x)
    cy2 = min(h, fy2 + pad_bot)
    crop = full_img[cy1:cy2, cx1:cx2]
    return crop.copy() if crop.size > 0 else full_img.copy()


def resolve_yolo_weights() -> str:
    """Return person.pt if present in the folder, otherwise yolov8n.pt."""
    if os.path.exists(PERSON_WEIGHTS_PATH):
        return PERSON_WEIGHTS_PATH
    return FALLBACK_WEIGHTS_PATH


def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized (1, D) float32 embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def load_faces_file(path: str = FACES_PKL_PATH) -> dict[str, list[np.ndarray]]:
    """Load registered face embeddings from faces.pkl (backward-compatible format)."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            return {}
        cleaned: dict[str, list[np.ndarray]] = {}
        for name, embs in data.items():
            if not isinstance(name, str):
                continue
            if isinstance(embs, np.ndarray):
                emb_list = [embs] if embs.ndim == 1 else [embs[i] for i in range(len(embs))]
            elif isinstance(embs, list):
                emb_list = embs
            else:
                continue
            valid = [normalize_embedding(e) for e in emb_list if e is not None]
            if valid:
                cleaned[name] = valid
        logger.info("Loaded %d registered person(s) from %s", len(cleaned), os.path.basename(path))
        return cleaned
    except Exception as exc:
        logger.warning("Failed to load %s (%s); starting empty.", path, exc)
        return {}


def compute_laplacian_variance(bgr_img: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Compute Laplacian variance sharpness metric inside the face bounding box."""
    h, w = bgr_img.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w, int(bbox[2])))
    y2 = max(y1 + 1, min(h, int(bbox[3])))
    crop = bgr_img[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_face_quality(
    full_img: np.ndarray, full_bbox: tuple[int, int, int, int], det_score: float
) -> tuple[bool, str]:
    """Validate face width (>=80px), detection score (>=0.9), and sharpness."""
    face_width = max(0, int(full_bbox[2]) - int(full_bbox[0]))
    if face_width < REG_MIN_FACE_WIDTH:
        return False, f"Move closer (face width {face_width}px < {REG_MIN_FACE_WIDTH}px)"
    if det_score < REG_MIN_FACE_SCORE:
        return False, f"Look straight at camera (score {det_score:.2f} < {REG_MIN_FACE_SCORE:.2f})"
    blur_var = compute_laplacian_variance(full_img, full_bbox)
    if blur_var < REG_MIN_LAPLACIAN_VAR:
        return False, f"Too blurry (sharpness {blur_var:.0f} < {REG_MIN_LAPLACIAN_VAR:.0f})"
    return True, "OK"


def score_embedding_per_person(
    embedding: np.ndarray, registered_faces: dict[str, list[np.ndarray]]
) -> list[tuple[str, float]]:
    """Compute average of top-3 cosine similarity scores against each registered person."""
    emb_vec = normalize_embedding(embedding).ravel()
    dim = emb_vec.shape[0]
    person_scores: list[tuple[str, float]] = []

    for name, ref_list in registered_faces.items():
        scores: list[float] = []
        for ref in ref_list:
            ref_vec = ref.ravel()
            if ref_vec.shape[0] != dim:
                continue
            r_norm = float(np.linalg.norm(ref_vec))
            if r_norm > 0.0:
                ref_vec = ref_vec / r_norm
            scores.append(float(np.dot(emb_vec, ref_vec)))
        if scores:
            top3 = sorted(scores, reverse=True)[:3]
            person_scores.append((name, sum(top3) / len(top3)))

    person_scores.sort(key=lambda item: item[1], reverse=True)
    return person_scores


def decide_match_from_scores(
    person_scores: list[tuple[str, float]],
    threshold: float = MATCH_THRESHOLD,
    margin: float = MATCH_MARGIN,
) -> tuple[str | None, float, float]:
    """Accept match only if best >= threshold and (best - second_best) >= margin."""
    if not person_scores:
        return None, -1.0, 0.0
    best_name, best_score = person_scores[0]
    second_score = person_scores[1][1] if len(person_scores) >= 2 else 0.0
    if best_score >= threshold and (len(person_scores) < 2 or (best_score - second_score) >= margin):
        return best_name, best_score, second_score
    return None, best_score, second_score


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union of two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 0 else 0.0


class SFaceBackend:
    """Default OpenCV YuNet face detector + SFace recognizer backend."""

    name = "sface"

    def __init__(self) -> None:
        yunet_path, sface_path = ensure_face_models()
        self.detector = cv2.FaceDetectorYN.create(
            yunet_path,
            "",
            (PROCESS_WIDTH, 540),
            YUNET_SCORE_THRESHOLD,
            0.3,
            5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

    def detect(self, bgr_img: np.ndarray, min_score: float = YUNET_SCORE_THRESHOLD) -> list[dict[str, object]]:
        if bgr_img is None or bgr_img.size == 0:
            return []
        h, w = bgr_img.shape[:2]
        if w < 16 or h < 16:
            return []
        self.detector.setInputSize((w, h))
        _, raw_faces = self.detector.detect(bgr_img)
        if raw_faces is None or len(raw_faces) == 0:
            return []
        out: list[dict[str, object]] = []
        for row in raw_faces:
            fx, fy, fw, fh = [float(v) for v in row[:4]]
            score = float(row[14])
            if fw < 12 or fh < 12 or score < min_score:
                continue
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w, int(round(fx + fw)))
            y2 = min(h, int(round(fy + fh)))
            if x2 > x1 and y2 > y1:
                out.append({"bbox": (x1, y1, x2, y2), "score": score, "raw": row})
        return out

    def get_aligned_face_crop(self, bgr_img: np.ndarray, face_item: dict[str, object]) -> np.ndarray:
        aligned = self.recognizer.alignCrop(bgr_img, face_item["raw"])
        if aligned is not None and aligned.size > 0:
            return aligned
        x1, y1, x2, y2 = face_item["bbox"]  # type: ignore[misc]
        return bgr_img[y1:y2, x1:x2].copy()

    def embed(self, bgr_img: np.ndarray, face_item: dict[str, object]) -> np.ndarray:
        aligned = self.recognizer.alignCrop(bgr_img, face_item["raw"])
        feat = self.recognizer.feature(aligned)
        return normalize_embedding(feat)

    def detect_and_embed(
        self, bgr_img: np.ndarray, min_score: float = YUNET_SCORE_THRESHOLD
    ) -> list[dict[str, object]]:
        faces = self.detect(bgr_img, min_score=min_score)
        for f in faces:
            f["embedding"] = self.embed(bgr_img, f)
        return faces


class InsightFaceBackend:
    """Optional InsightFace buffalo_l (RetinaFace + ArcFace) backend."""

    name = "insightface"

    def __init__(self) -> None:
        try:
            from insightface.app.face_analysis import FaceAnalysis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed in the active Python interpreter. "
                "Run with venv\\Scripts\\python.exe or install: pip install insightface onnxruntime"
            ) from exc

        root_dir = os.path.join(MODELS_DIR, "insightface")
        os.makedirs(root_dir, exist_ok=True)
        self.app = FaceAnalysis(
            name="buffalo_l",
            root=root_dir,
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

    def detect(self, bgr_img: np.ndarray, min_score: float = YUNET_SCORE_THRESHOLD) -> list[dict[str, object]]:
        if bgr_img is None or bgr_img.size == 0:
            return []
        h, w = bgr_img.shape[:2]
        if w < 16 or h < 16:
            return []
        faces = self.app.get(bgr_img)
        out: list[dict[str, object]] = []
        for f in faces:
            score = float(getattr(f, "det_score", 0.0))
            if score < min_score:
                continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in f.bbox[:4]]
            x1 = max(0, bx1)
            y1 = max(0, by1)
            x2 = min(w, bx2)
            y2 = min(h, by2)
            if x2 > x1 and y2 > y1:
                out.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "score": score,
                        "raw": f,
                        "embedding": normalize_embedding(f.normed_embedding),
                    }
                )
        return out

    def get_aligned_face_crop(self, bgr_img: np.ndarray, face_item: dict[str, object]) -> np.ndarray:
        raw_face = face_item.get("raw")
        kps = getattr(raw_face, "kps", None)
        if kps is not None:
            try:
                from insightface.utils import face_align  # type: ignore[import-not-found]

                aligned = face_align.norm_crop(bgr_img, kps, image_size=112)
                if aligned is not None and aligned.size > 0:
                    return aligned
            except Exception:
                pass
        x1, y1, x2, y2 = face_item["bbox"]  # type: ignore[misc]
        return bgr_img[y1:y2, x1:x2].copy()

    def embed(self, bgr_img: np.ndarray, face_item: dict[str, object]) -> np.ndarray:
        if "embedding" in face_item:
            return face_item["embedding"]  # type: ignore[return-value]
        return normalize_embedding(face_item["raw"].normed_embedding)  # type: ignore[union-attr]

    def detect_and_embed(
        self, bgr_img: np.ndarray, min_score: float = YUNET_SCORE_THRESHOLD
    ) -> list[dict[str, object]]:
        return self.detect(bgr_img, min_score=min_score)


def create_face_backend(backend_name: str = FACE_BACKEND):
    """Instantiate the configured pluggable face recognition backend."""
    name = (backend_name or "sface").strip().lower()
    if name == "insightface":
        logger.info("Initializing InsightFace (buffalo_l / ArcFace) backend")
        return InsightFaceBackend()
    logger.info("Initializing OpenCV YuNet + SFace backend")
    return SFaceBackend()


class PersonTrack:
    """Tracked YOLO person bounding box with rolling vote history and identity hold."""

    def __init__(self, track_id: int, bbox: tuple[int, int, int, int], now: float) -> None:
        self.track_id = track_id
        self.bbox = bbox
        self.created_at = now
        self.last_seen = now
        self.last_rec_time = 0.0
        self.votes: deque[tuple[str, float]] = deque(maxlen=TRACK_HISTORY_SIZE)
        self.confirmed_name: str | None = None
        self.confirmed_score: float = 0.0
        self.last_face_seen_at: float = 0.0
        self.last_face_full_box: tuple[int, int, int, int] | None = None
        self.has_any_reg_vote = False

    def record_vote(
        self,
        name: str | None,
        score: float,
        now: float,
        face_full_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        if face_full_box is not None:
            self.last_face_full_box = face_full_box
        if name is not None:
            self.votes.append((name, score))
            self.has_any_reg_vote = True
            self.last_face_seen_at = now
        else:
            self.votes.append(("__UNKNOWN__", score))
        self._recompute_identity(now)

    def _recompute_identity(self, now: float) -> None:
        counts = Counter(v[0] for v in self.votes)
        unknown_votes = counts.get("__UNKNOWN__", 0)
        reg_counts = {k: c for k, c in counts.items() if k != "__UNKNOWN__"}

        if reg_counts:
            top_name, top_count = max(reg_counts.items(), key=lambda kv: kv[1])
            if top_count >= TRACK_MIN_VOTES and top_count > unknown_votes:
                scores = [s for n, s in self.votes if n == top_name]
                self.confirmed_name = top_name
                self.confirmed_score = sum(scores) / len(scores)
                self.last_face_seen_at = now
                return

        if self.confirmed_name is not None:
            # Drop confirmed identity if repeated unknown votes dominate the rolling window
            if unknown_votes >= TRACK_MIN_VOTES and unknown_votes > reg_counts.get(self.confirmed_name, 0):
                self.confirmed_name = None
                self.confirmed_score = 0.0

    def evaluate_status(self, now: float) -> tuple[str, str]:
        """Return (status, label) where status is 'authorized', 'unauthorized', or 'identifying'."""
        if self.confirmed_name is not None:
            if (now - self.last_face_seen_at) <= TRACK_AUTH_HOLD_SECONDS:
                return "authorized", f"#{self.track_id} {self.confirmed_name} ({self.confirmed_score:.2f})"
            # Hold expired after 10s with no face visible: require fresh verification
            self.confirmed_name = None
            self.confirmed_score = 0.0
            self.votes.clear()
            self.has_any_reg_vote = False
            self.created_at = now

        counts = Counter(v[0] for v in self.votes)
        unknown_votes = counts.get("__UNKNOWN__", 0)
        top_reg_votes = max((c for k, c in counts.items() if k != "__UNKNOWN__"), default=0)
        age = now - self.created_at

        if (age >= TRACK_UNAUTH_GRACE_SECONDS and not self.has_any_reg_vote) or (
            unknown_votes >= TRACK_MIN_UNKNOWN_VOTES and unknown_votes > top_reg_votes
        ):
            return "unauthorized", f"#{self.track_id} UNAUTHORIZED"

        return "identifying", f"#{self.track_id} Identifying..."


class RTSPCameraStream:
    """Background RTSP frame reader keeping only the most recent frame."""

    def __init__(self, rtsp_url: str, transport: str = RTSP_TRANSPORT) -> None:
        self.rtsp_url = rtsp_url
        self.transport = transport if transport in ("tcp", "udp") else "tcp"
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._online = False
        self._last_frame_time = 0.0
        self._last_error = ""
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="rtsp-reader")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    @property
    def online(self) -> bool:
        with self._lock:
            return self._online

    def get_latest_frame(self) -> tuple[int, np.ndarray | None, bool]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return self._frame_seq, frame, self._online

    def _open_capture(self) -> cv2.VideoCapture:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{self.transport}"
        params: list[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_TIMEOUT_MSEC])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MSEC])
        if params:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG, params)
        else:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _diagnose_connection_failure(self, context: str) -> str:
        """Probe TCP and RTSP DESCRIBE (masking secrets) to explain why OpenCV failed."""
        try:
            _, rest = self.rtsp_url.split("://", 1)
            authority, path_part = (rest.split("/", 1)[0], "/" + rest.split("/", 1)[1]) if "/" in rest else (rest, "/")
            username, password = "", ""
            hostport = authority
            if "@" in authority:
                userinfo, hostport = authority.rsplit("@", 1)
                if ":" in userinfo:
                    u, p = userinfo.split(":", 1)
                    username, password = unquote(u), unquote(p)
                else:
                    username = unquote(userinfo)
            parsed = urlparse(f"rtsp://{hostport}")
            host = parsed.hostname or "192.168.1.47"
            port = parsed.port or 554
        except Exception as exc:
            return f"{context}: invalid RTSP URL ({exc})"

        try:
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                target = f"rtsp://{host}:{port}{path_part}"

                def rtsp_req(method: str, cseq: int, auth: str = "") -> str:
                    msg = f"{method} {target} RTSP/1.0\r\nCSeq: {cseq}\r\nUser-Agent: person_security\r\n"
                    if auth:
                        msg += f"Authorization: {auth}\r\n"
                    msg += "\r\n"
                    sock.sendall(msg.encode("ascii"))
                    data = sock.recv(4096).decode("utf-8", errors="replace")
                    return data

                desc = rtsp_req("DESCRIBE", 1)
                line = desc.splitlines()[0] if desc.splitlines() else "empty RTSP response"
                if "401 " in line and password:
                    m_realm = re.search(r'realm="([^"]+)"', desc, re.IGNORECASE)
                    m_nonce = re.search(r'nonce="([^"]+)"', desc, re.IGNORECASE)
                    if m_realm and m_nonce:
                        ha1 = hashlib.md5(f"{username}:{m_realm.group(1)}:{password}".encode()).hexdigest()
                        ha2 = hashlib.md5(f"DESCRIBE:{target}".encode()).hexdigest()
                        resp = hashlib.md5(f"{ha1}:{m_nonce.group(1)}:{ha2}".encode()).hexdigest()
                        auth = (
                            f'Digest username="{username}", realm="{m_realm.group(1)}", '
                            f'nonce="{m_nonce.group(1)}", uri="{target}", response="{resp}"'
                        )
                        desc = rtsp_req("DESCRIBE", 2, auth)
                        line = desc.splitlines()[0] if desc.splitlines() else line
                if "200 " in line:
                    return f"{context}: RTSP DESCRIBE returned 200 OK, but FFmpeg failed to decode video over {self.transport.upper()}"
                return f"{context}: camera responded '{line}'"
        except socket.timeout:
            return f"{context}: TCP timeout connecting to {host}:{port} (host unreachable, wrong IP, or camera off)"
        except ConnectionRefusedError:
            return f"{context}: TCP connection refused by {host}:{port} (port closed or RTSP disabled)"
        except OSError as exc:
            return f"{context}: network error reaching {host}:{port} ({exc})"

    def _set_offline(self) -> None:
        with self._lock:
            self._online = False
            self._latest_frame = None

    def _reader_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        consecutive_failures = 0
        logger.info(
            "RTSP reader started for %s (transport=%s)",
            mask_rtsp_url(self.rtsp_url),
            self.transport,
        )

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    self._set_offline()
                    if cap is not None:
                        cap.release()
                    cap = self._open_capture()
                    if not cap.isOpened():
                        reason = self._diagnose_connection_failure("Open failed")
                        logger.error("RTSP error (%s) -> %s", mask_rtsp_url(self.rtsp_url), reason)
                        cap.release()
                        cap = None
                        self._stop_event.wait(2.5)
                        continue
                    consecutive_failures = 0
                    logger.info(
                        "Connected to RTSP stream %s (transport=%s)",
                        mask_rtsp_url(self.rtsp_url),
                        self.transport,
                    )

                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 3:
                        reason = self._diagnose_connection_failure("Stream read failed")
                        logger.warning(
                            "RTSP stream dropped (%s) -> %s; reconnecting...",
                            mask_rtsp_url(self.rtsp_url),
                            reason,
                        )
                        cap.release()
                        cap = None
                        self._set_offline()
                        self._stop_event.wait(2.0)
                    continue

                consecutive_failures = 0
                now = time.time()
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._online = True
                    self._last_frame_time = now
        finally:
            if cap is not None:
                cap.release()
            self._set_offline()


class SecurityMonitorEngine:
    """Runs YOLO person detection, YuNet/SFace recognition, registration, and alerts."""

    def __init__(self, camera: RTSPCameraStream) -> None:
        self.camera = camera
        os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)
        os.makedirs(REGISTERED_FACES_DIR, exist_ok=True)

        weights_path = resolve_yolo_weights()
        logger.info("Loading YOLO weights from %s", weights_path)
        self.yolo_model = YOLO(weights_path)
        self.person_class_ids = self._resolve_person_class_ids()
        logger.info("YOLO person class IDs: %s (imgsz=%d)", self.person_class_ids, YOLO_IMGSZ)

        self._backend_lock = threading.Lock()
        self.face_backend = create_face_backend(FACE_BACKEND)

        self._faces_lock = threading.Lock()
        self.registered_faces: dict[str, list[np.ndarray]] = load_faces_file(FACES_PKL_PATH)

        self._reg_lock = threading.Lock()
        self._reg_state: dict[str, object] = {
            "active": False,
            "status": "idle",
            "name": "",
            "captured": 0,
            "total": REGISTER_SAMPLE_COUNT,
            "message": "Enter a name and start capture.",
            "samples": [],
            "last_sample_time": 0.0,
        }

        self._state_lock = threading.Lock()
        self._match_threshold = MATCH_THRESHOLD
        self._alert_cooldown = ALERT_COOLDOWN_SECONDS
        self._save_unknown_faces = SAVE_UNKNOWN_FACES
        self._alerts: list[dict[str, object]] = self._load_alerts()
        self._counters = {
            "authorized": 0,
            "unauthorized": 0,
            "fps": 0.0,
            "camera_online": False,
            "alert_active": False,
        }

        self._tracks: dict[int, PersonTrack] = {}
        self._next_track_id = 1

        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_jpeg: bytes | None = None
        self._jpeg_seq = 0

        self._consecutive_alert_frames = 0
        self._last_alert_time = 0.0
        self._last_alert_banner_until = 0.0
        self._fps_ema = 0.0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _resolve_person_class_ids(self) -> list[int]:
        names = getattr(self.yolo_model, "names", {}) or {}
        if isinstance(names, dict):
            ids = [int(k) for k, v in names.items() if str(v).strip().lower() == "person"]
            if ids:
                return ids
            if len(names) == 1:
                return [int(next(iter(names.keys())))]
        return [0]

    def _load_faces(self) -> dict[str, list[np.ndarray]]:
        if not os.path.exists(FACES_PKL_PATH):
            return {}
        try:
            with open(FACES_PKL_PATH, "rb") as f:
                data = pickle.load(f)
            if not isinstance(data, dict):
                return {}
            cleaned: dict[str, list[np.ndarray]] = {}
            for name, embs in data.items():
                if not isinstance(name, str) or not isinstance(embs, list):
                    continue
                valid = [
                    np.asarray(e, dtype=np.float32).reshape(1, -1)
                    for e in embs
                    if e is not None
                ]
                if valid:
                    cleaned[name] = valid
            logger.info("Loaded %d registered person(s) from faces.pkl", len(cleaned))
            return cleaned
        except Exception as exc:
            logger.warning("Failed to load faces.pkl (%s); starting empty.", exc)
            return {}

    def _save_faces_locked(self) -> None:
        tmp_path = FACES_PKL_PATH + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(self.registered_faces, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, FACES_PKL_PATH)

    def _load_alerts(self) -> list[dict[str, object]]:
        if not os.path.exists(ALERTS_LOG_PATH):
            return []
        try:
            with open(ALERTS_LOG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            valid = [
                item
                for item in data
                if isinstance(item, dict)
                and item.get("filename")
                and os.path.exists(os.path.join(SNAPSHOTS_DIR, str(item["filename"])))
            ]
            return valid[:50]
        except Exception as exc:
            logger.warning("Could not load alerts log (%s); starting fresh.", exc)
            return []

    def _save_alerts_locked(self) -> None:
        tmp_path = ALERTS_LOG_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._alerts[:50], f, indent=2)
        os.replace(tmp_path, ALERTS_LOG_PATH)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._process_loop, daemon=True, name="security-engine"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def start_registration(self, raw_name: str) -> tuple[bool, str]:
        name = " ".join(raw_name.strip().split())
        if not name:
            return False, "Please enter a valid person name."
        if len(name) > 64:
            return False, "Name must be 64 characters or fewer."
        with self._reg_lock:
            if self._reg_state["active"]:
                return False, f"Already registering '{self._reg_state['name']}'."
            self._reg_state = {
                "active": True,
                "status": "capturing",
                "name": name,
                "captured": 0,
                "total": REGISTER_SAMPLE_COUNT,
                "message": "Looking for 1 visible face...",
                "samples": [],
                "last_sample_time": 0.0,
            }
        return True, f"Registration started for {name}."

    def cancel_registration(self) -> None:
        with self._reg_lock:
            self._reg_state = {
                "active": False,
                "status": "idle",
                "name": "",
                "captured": 0,
                "total": REGISTER_SAMPLE_COUNT,
                "message": "Registration cancelled.",
                "samples": [],
                "last_sample_time": 0.0,
            }

    def _person_dir(self, name: str) -> tuple[str, str]:
        folder = sanitize_person_folder(name)
        root = os.path.realpath(REGISTERED_FACES_DIR)
        target = os.path.realpath(os.path.join(root, folder))
        if os.path.commonpath([root, target]) != root or target == root:
            raise ValueError("Invalid person folder path")
        return folder, target

    def _load_person_manifest(self, person_dir: str) -> dict[str, object]:
        mpath = os.path.join(person_dir, "manifest.json")
        if not os.path.isfile(mpath):
            return {"best_quality": [0.0, 0.0], "samples": {}}
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {"best_quality": [0.0, 0.0], "samples": {}}
            best_q = data.get("best_quality")
            if not isinstance(best_q, list) or len(best_q) != 2:
                best_q = [0.0, 0.0]
            samples = data.get("samples")
            if not isinstance(samples, dict):
                samples = {}
            return {"best_quality": [float(best_q[0]), float(best_q[1])], "samples": samples}
        except Exception:
            return {"best_quality": [0.0, 0.0], "samples": {}}

    def _save_person_manifest(self, person_dir: str, manifest: dict[str, object]) -> None:
        mpath = os.path.join(person_dir, "manifest.json")
        tmp = mpath + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, mpath)

    def _list_person_photos_internal(self, name: str) -> tuple[str | None, list[dict[str, str]]]:
        folder, person_dir = self._person_dir(name)
        if not os.path.isdir(person_dir):
            return None, []
        profile_path = os.path.join(person_dir, "profile.jpg")
        profile_url = None
        if os.path.isfile(profile_path):
            profile_url = f"/registered_faces/{folder}/profile.jpg"
        photos: list[dict[str, str]] = []
        for entry in sorted(os.listdir(person_dir), reverse=True):
            if entry in ("profile.jpg", "manifest.json") or entry.startswith("."):
                continue
            if not entry.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            full = os.path.join(person_dir, entry)
            if os.path.isfile(full):
                photos.append(
                    {
                        "filename": entry,
                        "url": f"/registered_faces/{folder}/{entry}",
                    }
                )
        return profile_url, photos

    def _save_registered_samples(
        self,
        name: str,
        records: list[dict[str, object]],
    ) -> None:
        """Append embeddings to faces.pkl and save aligned crops + best profile.jpg."""
        folder, person_dir = self._person_dir(name)
        os.makedirs(person_dir, exist_ok=True)
        manifest = self._load_person_manifest(person_dir)
        samples_map: dict[str, str] = dict(manifest.get("samples", {}))  # type: ignore[arg-type]
        prev_best = tuple(manifest.get("best_quality", [0.0, 0.0]))  # type: ignore[arg-type]

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        new_embs: list[np.ndarray] = []
        best_rec: dict[str, object] | None = None
        best_q: tuple[float, float] = (float(prev_best[0]), float(prev_best[1]))

        for idx, rec in enumerate(records, start=1):
            emb = normalize_embedding(rec["embedding"])  # type: ignore[arg-type]
            aligned = rec["aligned_crop"]  # type: ignore[assignment]
            filename = f"{stamp}_{idx:02d}.jpg"
            filepath = os.path.join(person_dir, filename)
            cv2.imwrite(filepath, aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            samples_map[filename] = embedding_sha256(emb)
            new_embs.append(emb)

            q_pair = (float(rec["score"]), float(rec["blur"]))
            if best_rec is None and not os.path.isfile(os.path.join(person_dir, "profile.jpg")):
                best_rec = rec
                best_q = q_pair
            elif q_pair > best_q:
                best_rec = rec
                best_q = q_pair

        if best_rec is not None:
            profile_img = best_rec["profile_crop"]  # type: ignore[assignment]
            profile_path = os.path.join(person_dir, "profile.jpg")
            cv2.imwrite(profile_path, profile_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        manifest["best_quality"] = [best_q[0], best_q[1]]
        manifest["samples"] = samples_map
        self._save_person_manifest(person_dir, manifest)

        with self._faces_lock:
            existing = list(self.registered_faces.get(name, []))
            self.registered_faces[name] = existing + new_embs
            self._save_faces_locked()

    def get_person_photos(self, name: str) -> tuple[bool, dict[str, object]]:
        with self._faces_lock:
            if name not in self.registered_faces:
                return False, {"error": "Person not found"}
            sample_count = len(self.registered_faces[name])
        profile_url, photos = self._list_person_photos_internal(name)
        return True, {
            "ok": True,
            "name": name,
            "samples": sample_count,
            "photo_count": len(photos),
            "profile_url": profile_url,
            "photos": photos,
        }

    def delete_person_photo(self, name: str, filename: str) -> tuple[int, dict[str, object]]:
        """Delete one saved photo and its matching embedding from faces.pkl."""
        if not filename or filename != os.path.basename(filename) or "/" in filename or "\\" in filename or ".." in filename:
            return 400, {"ok": False, "error": "Invalid filename"}
        if filename in ("profile.jpg", "manifest.json"):
            return 400, {"ok": False, "error": "Cannot delete system file"}

        with self._faces_lock:
            if name not in self.registered_faces:
                return 404, {"ok": False, "error": "Person not found"}
            folder, person_dir = self._person_dir(name)
            if not os.path.isdir(person_dir):
                return 404, {"ok": False, "error": "Photo folder not found"}

            target = os.path.realpath(os.path.join(person_dir, filename))
            if os.path.commonpath([person_dir, target]) != person_dir or not os.path.isfile(target):
                return 404, {"ok": False, "error": "Photo not found"}

            manifest = self._load_person_manifest(person_dir)
            samples_map: dict[str, str] = dict(manifest.get("samples", {}))  # type: ignore[arg-type]
            target_hash = samples_map.pop(filename, None)

            embs = list(self.registered_faces.get(name, []))
            removed_emb = False
            if target_hash:
                for i, emb in enumerate(embs):
                    if embedding_sha256(emb) == target_hash:
                        embs.pop(i)
                        removed_emb = True
                        break
            if not removed_emb and embs:
                embs.pop()

            try:
                os.remove(target)
            except OSError as exc:
                return 500, {"ok": False, "error": f"Could not remove photo: {exc}"}

            manifest["samples"] = samples_map
            self._save_person_manifest(person_dir, manifest)

            if embs:
                self.registered_faces[name] = embs
                self._save_faces_locked()
                person_deleted = False
            else:
                del self.registered_faces[name]
                self._save_faces_locked()
                shutil.rmtree(person_dir, ignore_errors=True)
                person_deleted = True

        _, remaining_photos = self._list_person_photos_internal(name)
        logger.info("Deleted photo '%s' for person '%s' (remaining_embs=%d)", filename, name, len(embs))
        return 200, {
            "ok": True,
            "remaining_samples": len(embs),
            "remaining_photos": len(remaining_photos),
            "person_deleted": person_deleted,
        }

    def delete_person(self, name: str) -> bool:
        with self._faces_lock:
            if name not in self.registered_faces:
                return False
            del self.registered_faces[name]
            self._save_faces_locked()
        _, person_dir = self._person_dir(name)
        if os.path.isdir(person_dir):
            shutil.rmtree(person_dir, ignore_errors=True)
        logger.info("Deleted registered person '%s' and photo folder", name)
        return True

    def clear_alerts(self) -> int:
        """Delete stored alert records and their snapshot images."""
        with self._state_lock:
            removed = len(self._alerts)
            filenames = [str(a.get("filename", "")) for a in self._alerts if a.get("filename")]
            self._alerts = []
            self._last_alert_banner_until = 0.0
            self._save_alerts_locked()
        for fname in filenames:
            safe_name = os.path.basename(fname)
            fpath = os.path.join(SNAPSHOTS_DIR, safe_name)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError as exc:
                    logger.warning("Failed to remove snapshot %s: %s", safe_name, exc)
        logger.info("Cleared %d alert record(s)", removed)
        return removed

    def export_alerts_csv(self) -> str:
        """Export recorded alerts as CSV text."""
        with self._state_lock:
            rows = list(self._alerts)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ID", "Time", "Reason", "Unauthorized Count", "Snapshot"])
        for a in rows:
            writer.writerow(
                [
                    a.get("id", ""),
                    a.get("time", ""),
                    a.get("reason", ""),
                    a.get("count", 0),
                    a.get("filename", ""),
                ]
            )
        return buf.getvalue()

    def register_from_photos(
        self, raw_name: str, named_images: list[tuple[str, np.ndarray]]
    ) -> tuple[bool, dict[str, object]]:
        """Validate 3-10 uploaded photos using quality checks and save embeddings to faces.pkl."""
        name = " ".join(raw_name.strip().split())
        if not name:
            return False, {"error": "Please enter a valid person name."}
        if len(name) > 64:
            return False, {"error": "Name must be 64 characters or fewer."}
        if not (3 <= len(named_images) <= 10):
            return False, {"error": "Please upload between 3 and 10 photos."}

        accepted_records: list[dict[str, object]] = []
        results: list[dict[str, object]] = []

        for fname, img in named_images:
            if img is None or img.size == 0:
                results.append({"file": fname, "ok": False, "reason": "Unreadable image"})
                continue
            h, w = img.shape[:2]
            scale = 1.0
            if min(h, w) < 320:
                scale = min(3.0, 320.0 / max(1, min(h, w)))
                det_img = cv2.resize(
                    img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR
                )
            else:
                det_img = img

            with self._backend_lock:
                faces = self.face_backend.detect(det_img, min_score=0.50)
                if len(faces) != 1:
                    reason = (
                        "No face detected"
                        if len(faces) == 0
                        else f"Expected 1 face, found {len(faces)}"
                    )
                    results.append({"file": fname, "ok": False, "reason": reason})
                    continue

                f_item = faces[0]
                dx1, dy1, dx2, dy2 = f_item["bbox"]  # type: ignore[misc]
                orig_bbox = (
                    max(0, int(round(dx1 / scale))),
                    max(0, int(round(dy1 / scale))),
                    min(w, int(round(dx2 / scale))),
                    min(h, int(round(dy2 / scale))),
                )
                det_score = float(f_item["score"])
                ok_q, q_reason = check_face_quality(img, orig_bbox, det_score)
                if not ok_q:
                    results.append({"file": fname, "ok": False, "reason": q_reason})
                    continue
                emb = self.face_backend.embed(det_img, f_item)
                aligned_crop = self.face_backend.get_aligned_face_crop(det_img, f_item)

            blur_val = compute_laplacian_variance(img, orig_bbox)
            profile_crop = crop_portrait_face(img, orig_bbox)
            accepted_records.append(
                {
                    "embedding": emb,
                    "aligned_crop": aligned_crop,
                    "profile_crop": profile_crop,
                    "score": det_score,
                    "blur": blur_val,
                }
            )
            results.append({"file": fname, "ok": True, "reason": "Accepted"})

        if len(accepted_records) < 3:
            rejected_summary = "; ".join(
                f"{r['file']}: {r['reason']}" for r in results if not r["ok"]
            )
            return False, {
                "error": (
                    f"Only {len(accepted_records)}/{len(named_images)} photos passed quality checks "
                    f"(need at least 3). {rejected_summary}"
                ),
                "details": results,
            }

        self._save_registered_samples(name, accepted_records)
        logger.info(
            "Registered person '%s' from %d uploaded photo(s)", name, len(accepted_records)
        )
        return True, {
            "ok": True,
            "accepted": len(accepted_records),
            "total": len(named_images),
            "details": results,
            "message": f"Registered '{name}' from {len(accepted_records)} photo(s).",
        }

    def update_settings(
        self,
        match_threshold: float | None = None,
        alert_cooldown: float | None = None,
        save_unknown_faces: bool | None = None,
    ) -> tuple[bool, str]:
        """Update configurable match threshold, cooldown, and unknown-face saving."""
        with self._state_lock:
            new_thresh = self._match_threshold
            new_cool = self._alert_cooldown
            new_save = self._save_unknown_faces
            if match_threshold is not None:
                if not (0.1 <= match_threshold <= 0.9):
                    return False, "Match threshold must be between 0.10 and 0.90."
                new_thresh = round(float(match_threshold), 3)
            if alert_cooldown is not None:
                if not (1.0 <= alert_cooldown <= 300.0):
                    return False, "Alert cooldown must be between 1 and 300 seconds."
                new_cool = round(float(alert_cooldown), 1)
            if save_unknown_faces is not None:
                new_save = bool(save_unknown_faces)
            self._match_threshold = new_thresh
            self._alert_cooldown = new_cool
            self._save_unknown_faces = new_save
        logger.info(
            "Updated settings: match_threshold=%.3f, alert_cooldown=%.1fs, save_unknown_faces=%s",
            new_thresh,
            new_cool,
            new_save,
        )
        return True, "Settings updated."

    def get_status(self) -> dict[str, object]:
        with self._state_lock:
            counters = dict(self._counters)
            alerts = list(self._alerts[:50])
            match_threshold = self._match_threshold
            alert_cooldown = self._alert_cooldown
            save_unknown_faces = self._save_unknown_faces
        with self._faces_lock:
            names_and_counts = [
                (name, len(embs))
                for name, embs in sorted(self.registered_faces.items(), key=lambda kv: kv[0].lower())
            ]
        people: list[dict[str, object]] = []
        for name, sample_cnt in names_and_counts:
            profile_url, photos = self._list_person_photos_internal(name)
            people.append(
                {
                    "name": name,
                    "samples": sample_cnt,
                    "photo_count": len(photos),
                    "profile_url": profile_url,
                    "thumbnails": [p["url"] for p in photos[:4]],
                }
            )
        with self._reg_lock:
            reg = {
                "active": bool(self._reg_state["active"]),
                "status": self._reg_state["status"],
                "name": self._reg_state["name"],
                "captured": int(self._reg_state["captured"]),
                "total": int(self._reg_state["total"]),
                "message": self._reg_state["message"],
            }
        alert_active = bool(counters["alert_active"])
        return {
            **counters,
            "status_text": "UNAUTHORIZED PERSON DETECTED" if alert_active else "SECURE",
            "registration": reg,
            "registered_people": people,
            "alerts": alerts,
            "match_threshold": match_threshold,
            "match_margin": MATCH_MARGIN,
            "alert_cooldown": alert_cooldown,
            "save_unknown_faces": save_unknown_faces,
            "face_backend": self.face_backend.name,
            "rtsp_target": mask_rtsp_url(self.camera.rtsp_url),
        }

    def iter_mjpeg(self):
        last_seq = -1
        while not self._stop_event.is_set():
            with self._frame_cond:
                if self._jpeg_seq == last_seq:
                    self._frame_cond.wait(timeout=1.0)
                if self._latest_jpeg is None:
                    continue
                if self._jpeg_seq == last_seq:
                    continue
                jpg = self._latest_jpeg
                last_seq = self._jpeg_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                + jpg
                + b"\r\n"
            )

    def _publish_jpeg(self, bgr_frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return
        jpg = buf.tobytes()
        with self._frame_cond:
            self._latest_jpeg = jpg
            self._jpeg_seq += 1
            self._frame_cond.notify_all()

    def _build_offline_frame(self) -> np.ndarray:
        canvas = np.zeros((540, PROCESS_WIDTH, 3), dtype=np.uint8)
        canvas[:] = (23, 18, 13)
        cv2.rectangle(canvas, (20, 20), (PROCESS_WIDTH - 20, 520), (55, 65, 81), 1)
        cv2.circle(canvas, (PROCESS_WIDTH // 2, 205), 26, (68, 68, 239), 2)
        cv2.line(
            canvas,
            (PROCESS_WIDTH // 2 - 14, 191),
            (PROCESS_WIDTH // 2 + 14, 219),
            (68, 68, 239),
            2,
        )
        self._draw_centered_text(
            canvas, "CAMERA OFFLINE - AUTO-RECONNECTING...", 275, 0.85, (241, 245, 249), 2
        )
        self._draw_centered_text(
            canvas,
            mask_rtsp_url(self.camera.rtsp_url),
            318,
            0.52,
            (148, 163, 184),
            1,
        )
        self._draw_centered_text(
            canvas,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            352,
            0.5,
            (100, 116, 139),
            1,
        )
        return canvas

    @staticmethod
    def _draw_centered_text(
        img: np.ndarray,
        text: str,
        y: int,
        scale: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x = max(16, (img.shape[1] - tw) // 2)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _resize_to_process_width(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w == PROCESS_WIDTH or w <= 0:
            return frame.copy()
        new_h = max(1, int(round(h * (PROCESS_WIDTH / float(w)))))
        return cv2.resize(frame, (PROCESS_WIDTH, new_h), interpolation=cv2.INTER_LINEAR)

    def _match_face(self, embedding: np.ndarray) -> tuple[str | None, float]:
        with self._faces_lock:
            person_scores = score_embedding_per_person(embedding, self.registered_faces)
        with self._state_lock:
            threshold = self._match_threshold
        matched_name, best_score, _ = decide_match_from_scores(
            person_scores, threshold=threshold, margin=MATCH_MARGIN
        )
        return matched_name, best_score

    @staticmethod
    def _registration_pose_prompt(captured: int) -> str:
        if captured < 8:
            return "Look straight at the camera"
        if captured < 14:
            return "Slowly turn your head LEFT"
        if captured < 20:
            return "Slowly turn your head RIGHT"
        if captured < 25:
            return "Slowly tilt your head UP"
        return "Slowly tilt your head DOWN"

    def _detect_face_in_person_crop(
        self,
        raw_frame: np.ndarray,
        proc_box: tuple[int, int, int, int],
        proc_w: int,
        proc_h: int,
    ) -> dict[str, object] | None:
        """Crop upper 40% of a YOLO person box from full-res frame, upscale if small, and detect face."""
        full_h, full_w = raw_frame.shape[:2]
        sx = full_w / float(max(1, proc_w))
        sy = full_h / float(max(1, proc_h))

        fx1 = max(0, int(round(proc_box[0] * sx)))
        fy1 = max(0, int(round(proc_box[1] * sy)))
        fx2 = min(full_w, int(round(proc_box[2] * sx)))
        fy2 = min(full_h, int(round(proc_box[3] * sy)))
        bw = fx2 - fx1
        bh = fy2 - fy1
        if bw < 16 or bh < 20:
            return None

        # Upper 40% head zone with slight top/side margin
        crop_x1 = max(0, fx1 - int(0.05 * bw))
        crop_x2 = min(full_w, fx2 + int(0.05 * bw))
        crop_y1 = max(0, fy1 - int(0.05 * bh))
        crop_y2 = min(full_h, fy1 + int(0.42 * bh))
        crop = raw_frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None

        ch, cw = crop.shape[:2]
        scale = 1.0
        if min(cw, ch) < 320:
            scale = min(3.0, 320.0 / max(1, min(cw, ch)))
            det_crop = cv2.resize(
                crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_LINEAR
            )
        elif max(cw, ch) > 800:
            scale = 800.0 / max(cw, ch)
            det_crop = cv2.resize(
                crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_LINEAR
            )
        else:
            det_crop = crop

        with self._backend_lock:
            faces = self.face_backend.detect(det_crop, min_score=YUNET_SCORE_THRESHOLD)
        if not faces:
            return None

        best_face = max(
            faces,
            key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]),
        )
        dx1, dy1, dx2, dy2 = best_face["bbox"]  # type: ignore[misc]
        orig_fx1 = max(0, crop_x1 + int(round(dx1 / scale)))
        orig_fy1 = max(0, crop_y1 + int(round(dy1 / scale)))
        orig_fx2 = min(full_w, crop_x1 + int(round(dx2 / scale)))
        orig_fy2 = min(full_h, crop_y1 + int(round(dy2 / scale)))
        proc_fx1 = int(round(orig_fx1 / sx))
        proc_fy1 = int(round(orig_fy1 / sy))
        proc_fx2 = int(round(orig_fx2 / sx))
        proc_fy2 = int(round(orig_fy2 / sy))

        return {
            "det_crop": det_crop,
            "face_item": best_face,
            "score": float(best_face["score"]),
            "orig_bbox": (orig_fx1, orig_fy1, orig_fx2, orig_fy2),
            "proc_bbox": (proc_fx1, proc_fy1, proc_fx2, proc_fy2),
        }

    def _update_registration(
        self,
        reg_faces: list[dict[str, object]],
        raw_frame: np.ndarray | None,
        camera_online: bool,
    ) -> None:
        with self._reg_lock:
            if not self._reg_state["active"]:
                return
            if not camera_online or raw_frame is None:
                self._reg_state["message"] = "Waiting for camera to come online..."
                return
            count = len(reg_faces)
            if count == 0:
                self._reg_state["message"] = "Paused: no face visible in frame."
                return
            if count > 1:
                self._reg_state["message"] = (
                    f"Paused: {count} faces visible — keep only 1 face in view."
                )
                return

            now = time.time()
            if now - float(self._reg_state["last_sample_time"]) < REGISTER_SAMPLE_INTERVAL:
                return

            f_candidate = reg_faces[0]
            orig_bbox = f_candidate["orig_bbox"]  # type: ignore[assignment]
            det_score = float(f_candidate["score"])
            ok_q, reason = check_face_quality(raw_frame, orig_bbox, det_score)
            if not ok_q:
                self._reg_state["message"] = reason
                return

            with self._backend_lock:
                embedding = self.face_backend.embed(
                    f_candidate["det_crop"],  # type: ignore[arg-type]
                    f_candidate["face_item"],  # type: ignore[arg-type]
                )
                aligned_crop = self.face_backend.get_aligned_face_crop(
                    f_candidate["det_crop"],  # type: ignore[arg-type]
                    f_candidate["face_item"],  # type: ignore[arg-type]
                )

            blur_val = compute_laplacian_variance(raw_frame, orig_bbox)
            profile_crop = crop_portrait_face(raw_frame, orig_bbox)
            samples: list[dict[str, object]] = self._reg_state["samples"]  # type: ignore[assignment]
            samples.append(
                {
                    "embedding": embedding.copy(),
                    "aligned_crop": aligned_crop,
                    "profile_crop": profile_crop,
                    "score": det_score,
                    "blur": blur_val,
                }
            )
            self._reg_state["captured"] = len(samples)
            self._reg_state["last_sample_time"] = now

            name = str(self._reg_state["name"])
            if len(samples) >= REGISTER_SAMPLE_COUNT:
                self._save_registered_samples(name, samples)
                self._reg_state["active"] = False
                self._reg_state["status"] = "completed"
                self._reg_state["message"] = (
                    f"Registered '{name}' ({REGISTER_SAMPLE_COUNT} samples)."
                )
                self._reg_state["samples"] = []
                logger.info(
                    "Registered person '%s' with %d samples", name, REGISTER_SAMPLE_COUNT
                )
            else:
                pose_cue = self._registration_pose_prompt(len(samples))
                self._reg_state["message"] = (
                    f"{pose_cue} ({len(samples)}/{REGISTER_SAMPLE_COUNT})"
                )

    def _update_tracks(
        self, person_boxes: list[tuple[int, int, int, int]], now: float
    ) -> list[PersonTrack]:
        """Simple greedy IoU tracker assigning persistent IDs to YOLO person boxes."""
        # Prune expired tracks
        stale_ids = [
            tid
            for tid, trk in self._tracks.items()
            if (now - trk.last_seen) > TRACK_MAX_LOST_SECONDS
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        unmatched_tracks = set(self._tracks.keys())
        matched_tracks: list[PersonTrack] = []
        pairs: list[tuple[float, int, int]] = []

        for box_idx, pbox in enumerate(person_boxes):
            for tid in unmatched_tracks:
                iou = compute_iou(pbox, self._tracks[tid].bbox)
                if iou >= TRACK_IOU_THRESHOLD:
                    pairs.append((iou, box_idx, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        assigned_boxes: set[int] = set()
        for _, box_idx, tid in pairs:
            if box_idx in assigned_boxes or tid not in unmatched_tracks:
                continue
            assigned_boxes.add(box_idx)
            unmatched_tracks.remove(tid)
            trk = self._tracks[tid]
            trk.bbox = person_boxes[box_idx]
            trk.last_seen = now
            matched_tracks.append(trk)

        for box_idx, pbox in enumerate(person_boxes):
            if box_idx in assigned_boxes:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            trk = PersonTrack(tid, pbox, now)
            self._tracks[tid] = trk
            matched_tracks.append(trk)

        return matched_tracks

    def _save_unknown_face_crops(
        self,
        raw_frame: np.ndarray,
        unauth_tracks: list[PersonTrack],
        proc_w: int,
        proc_h: int,
        stamp: str,
    ) -> None:
        """Save full-resolution cropped faces for unauthorized alerts into unknown_faces/."""
        os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)
        full_h, full_w = raw_frame.shape[:2]
        sx = full_w / float(max(1, proc_w))
        sy = full_h / float(max(1, proc_h))

        for trk in unauth_tracks:
            if trk.last_face_full_box is not None:
                fx1, fy1, fx2, fy2 = trk.last_face_full_box
            else:
                # Fallback to upper-40% head crop if face was turned away
                px1, py1, px2, py2 = trk.bbox
                fx1 = int(round(px1 * sx))
                fy1 = int(round(py1 * sy))
                fx2 = int(round(px2 * sx))
                fy2 = int(round((py1 + 0.42 * (py2 - py1)) * sy))
            cw = max(1, fx2 - fx1)
            ch = max(1, fy2 - fy1)
            pad_x = int(0.25 * cw)
            pad_y = int(0.25 * ch)
            cx1 = max(0, fx1 - pad_x)
            cy1 = max(0, fy1 - pad_y)
            cx2 = min(full_w, fx2 + pad_x)
            cy2 = min(full_h, fy2 + pad_y)
            crop = raw_frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            out_path = os.path.join(
                UNKNOWN_FACES_DIR, f"unknown_{stamp}_t{trk.track_id}.jpg"
            )
            cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    @staticmethod
    def _draw_labeled_box(
        img: np.ndarray,
        box: tuple[int, int, int, int],
        label: str,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        x1, y1, x2, y2 = box
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.58
        text_thick = 2
        (tw, th), baseline = cv2.getTextSize(label, font, scale, text_thick)
        pill_h = th + baseline + 10
        pill_y1 = y1 - pill_h if y1 - pill_h >= 0 else y1
        pill_y2 = pill_y1 + pill_h
        pill_x2 = min(w - 1, x1 + tw + 14)
        cv2.rectangle(img, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            img,
            label,
            (x1 + 7, pill_y2 - baseline - 4),
            font,
            scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    def _trigger_alert(
        self,
        annotated_frame: np.ndarray,
        unauthorized_count: int,
        raw_frame: np.ndarray | None = None,
        unauth_tracks: list[PersonTrack] | None = None,
        proc_size: tuple[int, int] = (PROCESS_WIDTH, 540),
    ) -> None:
        now_dt = datetime.now()
        ts_epoch = time.time()
        stamp = f"{now_dt.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
        filename = f"alert_{stamp}.jpg"
        filepath = os.path.join(SNAPSHOTS_DIR, filename)
        cv2.imwrite(filepath, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        with self._state_lock:
            save_unknown = self._save_unknown_faces
        if save_unknown and raw_frame is not None and unauth_tracks:
            self._save_unknown_face_crops(
                raw_frame, unauth_tracks, proc_size[0], proc_size[1], stamp
            )

        reason = "Unauthorized person detected"
        alert_entry: dict[str, object] = {
            "id": filename,
            "time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": ts_epoch,
            "count": unauthorized_count,
            "unauthorized": unauthorized_count,
            "filename": filename,
            "snapshot_url": f"/snapshots/{filename}",
            "reason": reason,
        }

        with self._state_lock:
            self._alerts.insert(0, alert_entry)
            self._alerts = self._alerts[:50]
            self._save_alerts_locked()

        logger.warning(
            "SECURITY ALERT: %s (count=%d, snapshot=%s)",
            reason,
            unauthorized_count,
            filename,
        )

        threading.Thread(target=self._play_server_beep, daemon=True, name="server-beep").start()
        if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
            threading.Thread(
                target=self._send_telegram_alert,
                args=(filepath, alert_entry),
                daemon=True,
                name="telegram-alert",
            ).start()

    @staticmethod
    def _play_server_beep() -> None:
        if winsound is None:
            return
        try:
            winsound.Beep(1100, 260)
            winsound.Beep(880, 260)
        except Exception as exc:
            logger.debug("Server beep unavailable: %s", exc)

    @staticmethod
    def _send_telegram_alert(snapshot_path: str, alert_entry: dict[str, object]) -> None:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        caption = (
            f"SECURITY ALERT: {alert_entry['reason']}\n"
            f"Time: {alert_entry['time']}\n"
            f"Count: {alert_entry['count']}"
        )
        try:
            with open(snapshot_path, "rb") as photo:
                resp = requests.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                    files={"photo": photo},
                    timeout=15,
                )
            if not resp.ok:
                logger.warning("Telegram alert HTTP %d: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.warning("Failed to send Telegram alert: %s", exc)

    def _process_loop(self) -> None:
        last_seq = -1
        last_proc_ts = 0.0

        while not self._stop_event.is_set():
            seq, raw_frame, online = self.camera.get_latest_frame()

            if not online or raw_frame is None:
                self._consecutive_alert_frames = 0
                self._fps_ema = 0.0
                self._tracks.clear()
                self._update_registration([], None, camera_online=False)
                self._publish_jpeg(self._build_offline_frame())
                with self._state_lock:
                    self._counters = {
                        "authorized": 0,
                        "unauthorized": 0,
                        "fps": 0.0,
                        "camera_online": False,
                        "alert_active": False,
                    }
                self._stop_event.wait(0.25)
                continue

            if seq == last_seq:
                self._stop_event.wait(0.01)
                continue
            last_seq = seq

            t_start = time.perf_counter()
            now = time.time()
            proc = self._resize_to_process_width(raw_frame)
            ph, pw = proc.shape[:2]

            # 1. Fast YOLO person detection at imgsz=480 (people only)
            person_boxes: list[tuple[int, int, int, int]] = []
            results = self.yolo_model.predict(
                proc,
                imgsz=YOLO_IMGSZ,
                classes=self.person_class_ids,
                conf=YOLO_CONF_THRESHOLD,
                verbose=False,
            )
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                xyxy = results[0].boxes.xyxy.cpu().numpy()
                for row in xyxy:
                    x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
                    if x2 > x1 and y2 > y1:
                        person_boxes.append((x1, y1, x2, y2))

            # 2. IoU person tracking
            active_tracks = self._update_tracks(person_boxes, now)

            # 3. Active 30-sample registration (runs on full-res crops every 0.5s)
            with self._reg_lock:
                reg_active = bool(self._reg_state["active"])
                reg_captured = int(self._reg_state["captured"])
                reg_total = int(self._reg_state["total"])
                reg_last_ts = float(self._reg_state["last_sample_time"])

            reg_faces: list[dict[str, object]] = []
            if reg_active and (now - reg_last_ts) >= REGISTER_SAMPLE_INTERVAL:
                if person_boxes:
                    for pbox in person_boxes:
                        det = self._detect_face_in_person_crop(raw_frame, pbox, pw, ph)
                        if det is not None:
                            reg_faces.append(det)
                else:
                    # Close-up fallback if YOLO misses torso
                    full_h, full_w = raw_frame.shape[:2]
                    scale = 1.0
                    if max(full_w, full_h) > 1280:
                        scale = 1280.0 / max(full_w, full_h)
                        fb_img = cv2.resize(
                            raw_frame,
                            (int(round(full_w * scale)), int(round(full_h * scale))),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    else:
                        fb_img = raw_frame
                    with self._backend_lock:
                        fb_faces = self.face_backend.detect(fb_img, min_score=YUNET_SCORE_THRESHOLD)
                    sx_p = pw / float(full_w)
                    sy_p = ph / float(full_h)
                    for f_item in fb_faces:
                        dx1, dy1, dx2, dy2 = f_item["bbox"]  # type: ignore[misc]
                        ox1 = max(0, int(round(dx1 / scale)))
                        oy1 = max(0, int(round(dy1 / scale)))
                        ox2 = min(full_w, int(round(dx2 / scale)))
                        oy2 = min(full_h, int(round(dy2 / scale)))
                        reg_faces.append(
                            {
                                "det_crop": fb_img,
                                "face_item": f_item,
                                "score": float(f_item["score"]),
                                "orig_bbox": (ox1, oy1, ox2, oy2),
                                "proc_bbox": (
                                    int(round(ox1 * sx_p)),
                                    int(round(oy1 * sy_p)),
                                    int(round(ox2 * sx_p)),
                                    int(round(oy2 * sy_p)),
                                ),
                            }
                        )
                self._update_registration(reg_faces, raw_frame, camera_online=True)

            # 4. Per-track face recognition once per second on full-res upper-40% crops
            annotated = proc.copy()
            authorized_count = 0
            unauthorized_count = 0
            unauth_tracks: list[PersonTrack] = []

            green = (74, 197, 34)
            red = (68, 68, 239)

            for trk in active_tracks:
                if (now - trk.last_rec_time) >= RECOGNITION_INTERVAL_SECONDS:
                    trk.last_rec_time = now
                    det = self._detect_face_in_person_crop(raw_frame, trk.bbox, pw, ph)
                    if det is not None:
                        with self._backend_lock:
                            embedding = self.face_backend.embed(
                                det["det_crop"],  # type: ignore[arg-type]
                                det["face_item"],  # type: ignore[arg-type]
                            )
                        matched_name, sim = self._match_face(embedding)
                        trk.record_vote(
                            matched_name,
                            sim,
                            now,
                            face_full_box=det["orig_bbox"],  # type: ignore[arg-type]
                        )

                status, label = trk.evaluate_status(now)
                if status == "authorized":
                    authorized_count += 1
                    self._draw_labeled_box(annotated, trk.bbox, label, green)
                elif status == "unauthorized":
                    unauthorized_count += 1
                    unauth_tracks.append(trk)
                    self._draw_labeled_box(annotated, trk.bbox, label, red)

            # Registration targeting indicator overlay
            if reg_active:
                if len(reg_faces) == 1:
                    fx1, fy1, fx2, fy2 = reg_faces[0]["proc_bbox"]  # type: ignore[misc]
                    cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (245, 190, 56), 2)
                banner = f"REGISTERING: {reg_captured}/{reg_total} samples"
                cv2.rectangle(annotated, (10, ph - 38), (360, ph - 10), (17, 24, 39), -1)
                cv2.putText(
                    annotated,
                    banner,
                    (18, ph - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (56, 189, 248),
                    1,
                    cv2.LINE_AA,
                )

            # 5. Alert state machine (3 consecutive frames + cooldown; never 1-frame alert)
            trigger_present = unauthorized_count > 0
            if trigger_present:
                self._consecutive_alert_frames += 1
            else:
                self._consecutive_alert_frames = 0

            if self._consecutive_alert_frames >= CONSECUTIVE_ALERT_FRAMES:
                self._last_alert_banner_until = max(self._last_alert_banner_until, now + 4.0)
                with self._state_lock:
                    cooldown = self._alert_cooldown
                if (now - self._last_alert_time) >= cooldown:
                    self._last_alert_time = now
                    self._consecutive_alert_frames = 0
                    self._last_alert_banner_until = now + 6.0
                    self._trigger_alert(
                        annotated,
                        unauthorized_count,
                        raw_frame=raw_frame,
                        unauth_tracks=unauth_tracks,
                        proc_size=(pw, ph),
                    )

            alert_active = now < self._last_alert_banner_until

            # 6. FPS & shared state update
            t_end = time.perf_counter()
            if last_proc_ts > 0:
                dt = max(1e-4, t_end - last_proc_ts)
                inst_fps = 1.0 / dt
            else:
                inst_fps = 1.0 / max(1e-4, t_end - t_start)
            last_proc_ts = t_end
            self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)

            with self._state_lock:
                self._counters = {
                    "authorized": authorized_count,
                    "unauthorized": unauthorized_count,
                    "fps": round(self._fps_ema, 1),
                    "camera_online": True,
                    "alert_active": alert_active,
                }

            self._publish_jpeg(annotated)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SentinelOps — Security Operations</title>
  <style>
    /* =========================================================================
       Theme Variables (Dark Default & Light Mode Override)
       ========================================================================= */
    :root {
      --bg-canvas: #060a13;
      --bg-gradient-1: rgba(37, 99, 235, 0.14);
      --bg-gradient-2: rgba(14, 165, 233, 0.08);
      --surface-glass: rgba(15, 23, 42, 0.72);
      --surface-solid: #0f172a;
      --surface-elevated: rgba(30, 41, 59, 0.65);
      --surface-hover: rgba(51, 65, 85, 0.55);
      --surface-input: rgba(9, 14, 26, 0.85);
      --border-subtle: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.24);
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --shadow-card: 0 12px 32px rgba(0, 0, 0, 0.35);
      --shadow-modal: 0 24px 60px rgba(0, 0, 0, 0.6);

      --green: #22c55e;
      --green-soft: rgba(34, 197, 94, 0.14);
      --green-border: rgba(34, 197, 94, 0.35);
      --red: #ef4444;
      --red-soft: rgba(239, 68, 68, 0.16);
      --red-border: rgba(239, 68, 68, 0.45);
      --blue: #3b82f6;
      --blue-hover: #2563eb;
      --blue-soft: rgba(59, 130, 246, 0.16);
      --blue-border: rgba(59, 130, 246, 0.4);

      --radius-md: 12px;
      --radius-lg: 16px;
      --sidebar-width: 240px;
      --sidebar-collapsed-width: 74px;
      --topbar-height: 64px;
      --transition: 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }

    [data-theme="light"] {
      --bg-canvas: #eef2f7;
      --bg-gradient-1: rgba(59, 130, 246, 0.10);
      --bg-gradient-2: rgba(14, 165, 233, 0.08);
      --surface-glass: rgba(255, 255, 255, 0.86);
      --surface-solid: #ffffff;
      --surface-elevated: rgba(241, 245, 249, 0.9);
      --surface-hover: rgba(226, 232, 240, 0.8);
      --surface-input: #f8fafc;
      --border-subtle: rgba(15, 23, 42, 0.10);
      --border-strong: rgba(15, 23, 42, 0.18);
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --shadow-card: 0 8px 24px rgba(15, 23, 42, 0.06);
      --shadow-modal: 0 24px 50px rgba(15, 23, 42, 0.18);
    }

    /* =========================================================================
       Base & Typography (No CDN Dependencies)
       ========================================================================= */
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; }
    body {
      font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background:
        radial-gradient(circle at 12% 0%, var(--bg-gradient-1), transparent 45%),
        radial-gradient(circle at 92% 10%, var(--bg-gradient-2), transparent 40%),
        var(--bg-canvas);
      color: var(--text-primary);
      line-height: 1.45;
      overflow-x: hidden;
      transition: background var(--transition), color var(--transition);
    }
    button, input { font-family: inherit; }

    /* =========================================================================
       App Shell Layout (Top Bar + Left Sidebar + Content)
       ========================================================================= */
    .app-shell {
      display: grid;
      grid-template-columns: var(--sidebar-width) minmax(0, 1fr);
      grid-template-rows: var(--topbar-height) minmax(0, 1fr);
      grid-template-areas:
        "sidebar topbar"
        "sidebar main";
      min-height: 100vh;
      transition: grid-template-columns var(--transition);
    }
    body.sidebar-collapsed .app-shell {
      grid-template-columns: var(--sidebar-collapsed-width) minmax(0, 1fr);
    }

    /* Top Bar */
    .topbar {
      grid-area: topbar;
      position: sticky;
      top: 0;
      z-index: 30;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 0 22px;
      background: var(--surface-glass);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border-subtle);
    }
    .topbar-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .topbar-title-group {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .topbar-mobile-brand {
      display: none;
      align-items: center;
      gap: 9px;
      font-weight: 700;
      font-size: 0.98rem;
      letter-spacing: -0.01em;
    }
    .cam-status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: var(--red-soft);
      border: 1px solid var(--red-border);
      color: var(--red);
      transition: all var(--transition);
      white-space: nowrap;
    }
    .cam-status-pill.online {
      background: var(--green-soft);
      border-color: var(--green-border);
      color: var(--green);
    }
    .cam-status-pill .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
      box-shadow: 0 0 8px currentColor;
    }
    .topbar-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }
    .live-clock {
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      padding: 0 8px;
      font-variant-numeric: tabular-nums;
    }
    .clock-time {
      font-size: 0.88rem;
      font-weight: 700;
      color: var(--text-primary);
      line-height: 1.15;
    }
    .clock-date {
      font-size: 0.7rem;
      color: var(--text-secondary);
    }

    /* Icon & Action Buttons */
    .icon-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      height: 36px;
      padding: 0 11px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border-subtle);
      background: var(--surface-elevated);
      color: var(--text-primary);
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all var(--transition);
      white-space: nowrap;
    }
    .icon-btn:hover {
      background: var(--surface-hover);
      border-color: var(--border-strong);
    }
    .icon-btn.sound-on {
      background: var(--green-soft);
      border-color: var(--green-border);
      color: var(--green);
    }
    .icon-btn svg { width: 17px; height: 17px; flex-shrink: 0; }
    .mobile-menu-btn { display: none; }

    /* Left Sidebar */
    .sidebar {
      grid-area: sidebar;
      position: sticky;
      top: 0;
      height: 100vh;
      z-index: 40;
      display: flex;
      flex-direction: column;
      background: var(--surface-glass);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border-right: 1px solid var(--border-subtle);
      padding: 14px 12px;
      transition: width var(--transition), transform var(--transition);
      overflow-x: hidden;
      overflow-y: auto;
    }
    .sidebar-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 2px 4px 16px;
      border-bottom: 1px solid var(--border-subtle);
      margin-bottom: 14px;
      min-height: 50px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
      min-width: 0;
    }
    .brand-logo {
      width: 36px;
      height: 36px;
      border-radius: 10px;
      background: linear-gradient(135deg, #2563eb, #0ea5e9);
      display: grid;
      place-items: center;
      color: #ffffff;
      flex-shrink: 0;
      box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    }
    .brand-logo svg { width: 20px; height: 20px; }
    .brand-text {
      display: flex;
      flex-direction: column;
      min-width: 0;
      transition: opacity var(--transition);
    }
    .brand-name {
      font-size: 0.96rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      white-space: nowrap;
    }
    .brand-sub {
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
      white-space: nowrap;
    }
    .sidebar-collapse-btn {
      width: 30px;
      height: 30px;
      border-radius: 8px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-secondary);
      display: grid;
      place-items: center;
      cursor: pointer;
      flex-shrink: 0;
      transition: all var(--transition);
    }
    .sidebar-collapse-btn:hover {
      background: var(--surface-hover);
      color: var(--text-primary);
    }
    .sidebar-collapse-btn svg {
      width: 17px;
      height: 17px;
      transition: transform var(--transition);
    }
    body.sidebar-collapsed .sidebar-collapse-btn svg { transform: rotate(180deg); }
    body.sidebar-collapsed .brand-text,
    body.sidebar-collapsed .nav-label,
    body.sidebar-collapsed .nav-badge,
    body.sidebar-collapsed .sidebar-footer {
      opacity: 0;
      width: 0;
      overflow: hidden;
      pointer-events: none;
    }
    body.sidebar-collapsed .sidebar-header {
      justify-content: center;
      padding-left: 0;
      padding-right: 0;
    }
    body.sidebar-collapsed .brand { display: none; }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex: 1;
    }
    .nav-item {
      position: relative;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 11px 12px;
      border-radius: var(--radius-md);
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: background var(--transition), color var(--transition), border-color var(--transition);
      width: 100%;
    }
    .nav-item svg { width: 19px; height: 19px; flex-shrink: 0; }
    /* Subtle ghost hover kept visually distinct from the active tab */
    .nav-item:not(.active):hover {
      background: rgba(148, 163, 184, 0.08);
      color: var(--text-primary);
      border-color: transparent;
    }
    .nav-item:focus-visible {
      outline: 2px solid var(--blue-border);
      outline-offset: 2px;
    }
    .nav-item.active {
      background: var(--blue-soft);
      border-color: var(--blue-border);
      color: var(--blue);
      font-weight: 700;
    }
    .nav-item.active::before {
      content: "";
      position: absolute;
      left: 0;
      top: 8px;
      bottom: 8px;
      width: 3px;
      border-radius: 0 3px 3px 0;
      background: var(--blue);
    }
    body.sidebar-collapsed .nav-item {
      justify-content: center;
      padding: 11px 0;
      gap: 0;
    }
    @media (min-width: 901px) {
      body.sidebar-collapsed .sidebar { overflow: visible; }
      body.sidebar-collapsed .nav-item[data-tooltip]::after {
        content: attr(data-tooltip);
        position: absolute;
        left: calc(100% + 12px);
        top: 50%;
        transform: translateY(-50%) translateX(-4px);
        padding: 6px 11px;
        border-radius: 8px;
        background: var(--surface-solid);
        color: var(--text-primary);
        border: 1px solid var(--border-strong);
        box-shadow: var(--shadow-card);
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
        opacity: 0;
        pointer-events: none;
        z-index: 80;
        transition: opacity 0.15s ease, transform 0.15s ease;
      }
      body.sidebar-collapsed .nav-item[data-tooltip]:hover::after,
      body.sidebar-collapsed .nav-item[data-tooltip]:focus-visible::after {
        opacity: 1;
        transform: translateY(-50%) translateX(0);
      }
    }
    .nav-label { flex: 1; white-space: nowrap; transition: opacity var(--transition); }
    .nav-badge {
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.7rem;
      font-weight: 700;
      background: var(--surface-elevated);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      transition: opacity var(--transition);
    }
    .nav-badge.has-alerts {
      background: var(--red-soft);
      color: var(--red);
      border-color: var(--red-border);
    }

    .sidebar-footer {
      margin-top: auto;
      padding: 12px;
      border-radius: var(--radius-md);
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
      font-size: 0.74rem;
      color: var(--text-secondary);
      transition: opacity var(--transition);
    }
    .sidebar-footer strong {
      display: block;
      color: var(--text-primary);
      font-size: 0.76rem;
      margin-bottom: 3px;
    }
    .sidebar-footer .rtsp-label {
      font-family: ui-monospace, monospace;
      font-size: 0.68rem;
      color: var(--text-muted);
      word-break: break-all;
    }

    .sidebar-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(2, 6, 23, 0.6);
      backdrop-filter: blur(4px);
      z-index: 35;
    }

    /* Main Content Area */
    .main-content {
      grid-area: main;
      padding: 22px 24px 32px;
      max-width: 1480px;
      width: 100%;
      margin: 0 auto;
    }
    .view-section { display: none; animation: fadeIn 0.18s ease; }
    .view-section.active { display: block; }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* Shared Buttons & Cards */
    .glass-card {
      background: var(--surface-glass);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-card);
      transition: border-color var(--transition), box-shadow var(--transition);
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      padding: 9px 15px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border-subtle);
      background: var(--surface-elevated);
      color: var(--text-primary);
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: all var(--transition);
      white-space: nowrap;
    }
    .btn:hover:not(:disabled) {
      background: var(--surface-hover);
      border-color: var(--border-strong);
    }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn svg { width: 16px; height: 16px; flex-shrink: 0; }
    .btn-primary {
      background: var(--blue);
      border-color: var(--blue);
      color: #ffffff;
      box-shadow: 0 4px 14px rgba(59, 130, 246, 0.3);
    }
    .btn-primary:hover:not(:disabled) {
      background: var(--blue-hover);
      border-color: var(--blue-hover);
    }
    .btn-danger {
      background: var(--red-soft);
      border-color: var(--red-border);
      color: var(--red);
    }
    .btn-danger:hover:not(:disabled) {
      background: rgba(239, 68, 68, 0.28);
    }

    .section-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
    }
    .section-title { font-size: 1.25rem; font-weight: 800; letter-spacing: -0.02em; }
    .section-sub { font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px; }
    .section-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }

    /* =========================================================================
       Live View: Status Banner, Video Panel & KPI Row
       ========================================================================= */
    .security-banner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 13px 18px;
      border-radius: var(--radius-lg);
      margin-bottom: 18px;
      background: var(--green-soft);
      border: 1px solid var(--green-border);
      color: var(--green);
      box-shadow: var(--shadow-card);
      transition: all var(--transition);
    }
    .security-banner.alert {
      background: var(--red-soft);
      border-color: var(--red);
      color: #fecaca;
      animation: bannerPulse 1.1s infinite ease-in-out;
    }
    [data-theme="light"] .security-banner.alert {
      color: #991b1b;
    }
    @keyframes bannerPulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
      50% { box-shadow: 0 0 24px 2px rgba(239, 68, 68, 0.45); }
    }
    .banner-left {
      display: flex;
      align-items: center;
      gap: 11px;
      font-weight: 800;
      font-size: 0.96rem;
      letter-spacing: 0.04em;
    }
    .banner-left svg { width: 20px; height: 20px; flex-shrink: 0; }
    .banner-meta { font-size: 0.8rem; font-weight: 500; opacity: 0.9; }

    .video-panel {
      position: relative;
      border-radius: var(--radius-lg);
      overflow: hidden;
      background: #050810;
      border: 2px solid var(--border-subtle);
      aspect-ratio: 16 / 9;
      box-shadow: var(--shadow-card);
      transition: border-color var(--transition), box-shadow var(--transition);
    }
    .video-panel.is-alert {
      border-color: var(--red);
      animation: borderAlert 1s infinite ease-in-out;
    }
    @keyframes borderAlert {
      0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
      50% { box-shadow: 0 0 28px 4px rgba(239, 68, 68, 0.7); }
    }
    .video-panel img.live-stream {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .video-panel.offline img.live-stream { display: none; }

    /* Video Overlay Badges */
    .video-overlay-top {
      position: absolute;
      top: 14px;
      left: 14px;
      right: 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      pointer-events: none;
      z-index: 5;
    }
    .overlay-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .hud-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 8px;
      background: rgba(6, 10, 19, 0.74);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: #f8fafc;
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      font-variant-numeric: tabular-nums;
    }
    .hud-badge .live-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 8px var(--green);
      animation: livePulse 1.5s infinite;
    }
    .hud-badge.offline .live-dot {
      background: var(--red);
      box-shadow: 0 0 8px var(--red);
      animation: none;
    }
    @keyframes livePulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.35; }
    }

    /* Offline Camera Placeholder */
    .offline-placeholder {
      display: none;
      position: absolute;
      inset: 0;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 24px;
      background:
        radial-gradient(circle at center, rgba(59, 130, 246, 0.08), transparent 60%),
        #070b14;
      color: #e2e8f0;
    }
    .video-panel.offline .offline-placeholder { display: flex; }
    .offline-icon-ring {
      width: 72px;
      height: 72px;
      border-radius: 50%;
      background: rgba(239, 68, 68, 0.12);
      border: 1px solid rgba(239, 68, 68, 0.35);
      display: grid;
      place-items: center;
      color: var(--red);
      margin-bottom: 16px;
      animation: ringPulse 2s infinite ease-in-out;
    }
    .offline-icon-ring svg { width: 32px; height: 32px; }
    @keyframes ringPulse {
      0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.25); }
      50% { transform: scale(1.04); box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
    }
    .offline-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 6px; }
    .offline-sub { font-size: 0.8rem; color: #94a3b8; font-family: ui-monospace, monospace; }

    /* KPI Row */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-top: 16px;
    }
    .kpi-card {
      padding: 16px 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .kpi-label {
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-secondary);
    }
    .kpi-value {
      font-size: 1.85rem;
      font-weight: 800;
      margin-top: 4px;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
    }
    .kpi-icon {
      width: 44px;
      height: 44px;
      border-radius: 12px;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .kpi-icon svg { width: 22px; height: 22px; }
    .kpi-card.green .kpi-value { color: var(--green); }
    .kpi-card.green .kpi-icon { background: var(--green-soft); color: var(--green); border: 1px solid var(--green-border); }
    .kpi-card.red .kpi-value { color: var(--red); }
    .kpi-card.red .kpi-icon { background: var(--red-soft); color: var(--red); border: 1px solid var(--red-border); }
    .kpi-card.blue .kpi-value { color: var(--blue); }
    .kpi-card.blue .kpi-icon { background: var(--blue-soft); color: var(--blue); border: 1px solid var(--blue-border); }
    .kpi-card.cam-online .kpi-value { color: var(--green); font-size: 1.35rem; }
    .kpi-card.cam-online .kpi-icon { background: var(--green-soft); color: var(--green); border: 1px solid var(--green-border); }
    .kpi-card.cam-offline .kpi-value { color: var(--red); font-size: 1.35rem; }
    .kpi-card.cam-offline .kpi-icon { background: var(--red-soft); color: var(--red); border: 1px solid var(--red-border); }

    /* =========================================================================
       Alerts Timeline View
       ========================================================================= */
    .timeline-container { padding: 18px; }
    .timeline {
      position: relative;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding-left: 24px;
    }
    .timeline::before {
      content: "";
      position: absolute;
      left: 7px;
      top: 10px;
      bottom: 10px;
      width: 2px;
      background: var(--border-subtle);
    }
    .timeline-item {
      position: relative;
      display: flex;
      align-items: center;
      gap: 14px;
      padding: 12px 14px;
      border-radius: var(--radius-md);
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
      transition: border-color var(--transition), transform var(--transition);
    }
    .timeline-item:hover {
      border-color: var(--red-border);
      transform: translateX(2px);
    }
    .timeline-item::before {
      content: "";
      position: absolute;
      left: -21px;
      top: 50%;
      transform: translateY(-50%);
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--red);
      box-shadow: 0 0 0 4px var(--red-soft);
    }
    .alert-thumb {
      width: 112px;
      height: 64px;
      border-radius: 10px;
      object-fit: cover;
      border: 1px solid var(--border-strong);
      cursor: pointer;
      flex-shrink: 0;
      background: #050810;
      transition: transform var(--transition);
    }
    .alert-thumb:hover { transform: scale(1.03); }
    .alert-body { flex: 1; min-width: 0; }
    .alert-title { font-size: 0.92rem; font-weight: 700; color: var(--red); }
    .alert-sub {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-top: 4px;
      font-size: 0.78rem;
      color: var(--text-secondary);
    }
    .alert-time { font-family: ui-monospace, monospace; }
    .alert-rel {
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--surface-glass);
      border: 1px solid var(--border-subtle);
      font-size: 0.72rem;
      font-weight: 600;
    }
    .alert-count-pill {
      padding: 5px 11px;
      border-radius: 999px;
      background: var(--red-soft);
      border: 1px solid var(--red-border);
      color: var(--red);
      font-size: 0.76rem;
      font-weight: 700;
      flex-shrink: 0;
    }

    /* =========================================================================
       People Grid View
       ========================================================================= */
    .people-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
      gap: 14px;
    }
    .person-card {
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      cursor: pointer;
      transition: border-color var(--transition), transform var(--transition), box-shadow var(--transition);
    }
    .person-card:hover {
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }
    .person-card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      min-width: 0;
    }
    .person-card-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .person-avatar {
      width: 48px;
      height: 48px;
      border-radius: 12px;
      background: var(--green-soft);
      border: 1px solid var(--green-border);
      color: var(--green);
      display: grid;
      place-items: center;
      font-size: 0.98rem;
      font-weight: 800;
      flex-shrink: 0;
    }
    .person-avatar-img {
      width: 48px;
      height: 48px;
      border-radius: 12px;
      object-fit: cover;
      border: 1px solid var(--green-border);
      background: var(--surface-elevated);
      flex-shrink: 0;
      display: block;
    }
    .person-name {
      font-size: 0.96rem;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .person-samples {
      font-size: 0.76rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }
    .person-thumb-strip {
      display: flex;
      align-items: center;
      gap: 6px;
      overflow: hidden;
    }
    .person-thumb {
      width: 38px;
      height: 38px;
      border-radius: 8px;
      object-fit: cover;
      border: 1px solid var(--border-subtle);
      background: var(--surface-elevated);
      flex-shrink: 0;
    }
    .person-thumb-more {
      height: 38px;
      padding: 0 9px;
      border-radius: 8px;
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
      color: var(--text-secondary);
      font-size: 0.74rem;
      font-weight: 700;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .person-no-photos {
      font-size: 0.76rem;
      color: var(--text-muted);
      padding: 8px 10px;
      border-radius: 8px;
      background: var(--surface-elevated);
      border: 1px dashed var(--border-subtle);
    }
    .person-card-actions {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 8px;
      margin-top: auto;
      padding-top: 2px;
    }
    .btn-sm {
      padding: 6px 11px;
      font-size: 0.76rem;
    }
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(126px, 1fr));
      gap: 10px;
      max-height: 55vh;
      overflow-y: auto;
      padding: 2px;
    }
    .gallery-item {
      border-radius: 10px;
      overflow: hidden;
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
    }
    .gallery-img {
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      display: block;
      background: #0b0f17;
    }
    .gallery-item-footer {
      padding: 7px 8px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .gallery-filename {
      font-size: 0.68rem;
      color: var(--text-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      min-width: 0;
    }
    .gallery-empty {
      grid-column: 1 / -1;
      text-align: center;
      padding: 28px 16px;
      color: var(--text-secondary);
      font-size: 0.86rem;
      border-radius: var(--radius-md);
      background: var(--surface-elevated);
      border: 1px dashed var(--border-subtle);
    }

    /* =========================================================================
       Settings View
       ========================================================================= */
    .settings-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }
    .settings-card { padding: 20px; display: flex; flex-direction: column; gap: 16px; }
    .settings-card h3 { font-size: 0.98rem; font-weight: 700; }
    .setting-row {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border-subtle);
    }
    .setting-row:last-child { border-bottom: none; padding-bottom: 0; }
    .setting-row-inline {
      flex-direction: row;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }
    .setting-label { font-size: 0.86rem; font-weight: 600; }
    .setting-desc { font-size: 0.76rem; color: var(--text-secondary); }
    .range-wrap { display: flex; align-items: center; gap: 12px; }
    .range-wrap input[type="range"] {
      flex: 1;
      accent-color: var(--blue);
      cursor: pointer;
    }
    .range-val {
      min-width: 58px;
      text-align: center;
      padding: 4px 8px;
      border-radius: 8px;
      background: var(--surface-input);
      border: 1px solid var(--border-subtle);
      font-size: 0.82rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .num-input {
      width: 96px;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-input);
      color: var(--text-primary);
      font-size: 0.86rem;
      font-weight: 600;
    }

    /* Toggle Switch */
    .switch {
      position: relative;
      display: inline-block;
      width: 46px;
      height: 26px;
      flex-shrink: 0;
    }
    .switch input { opacity: 0; width: 0; height: 0; }
    .slider {
      position: absolute;
      inset: 0;
      cursor: pointer;
      background: var(--surface-hover);
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      transition: all var(--transition);
    }
    .slider::before {
      content: "";
      position: absolute;
      height: 18px;
      width: 18px;
      left: 3px;
      top: 3px;
      border-radius: 50%;
      background: #ffffff;
      transition: transform var(--transition);
    }
    .switch input:checked + .slider {
      background: var(--blue);
      border-color: var(--blue);
    }
    .switch input:checked + .slider::before {
      transform: translateX(20px);
    }

    /* =========================================================================
       Modals (Register Person, Lightbox, Confirm Dialog)
       ========================================================================= */
    .modal-overlay {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 60;
      background: rgba(2, 6, 23, 0.78);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      align-items: center;
      justify-content: center;
      padding: 18px;
    }
    .modal-overlay.open { display: flex; }
    .modal-box {
      width: 100%;
      max-width: 480px;
      padding: 22px;
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-modal);
      animation: fadeIn 0.16s ease;
    }
    .modal-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 16px;
    }
    .modal-title { font-size: 1.05rem; font-weight: 800; }
    .input-field {
      width: 100%;
      padding: 10px 13px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border-strong);
      background: var(--surface-input);
      color: var(--text-primary);
      font-size: 0.9rem;
      outline: none;
      transition: border-color var(--transition);
    }
    .input-field:focus { border-color: var(--blue); }

    .reg-preview-wrap {
      margin-top: 12px;
      border-radius: var(--radius-md);
      overflow: hidden;
      background: #050810;
      border: 1px solid var(--border-subtle);
      aspect-ratio: 16 / 9;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
    }
    .reg-preview-wrap img { width: 100%; height: 100%; object-fit: cover; }

    .reg-ring-row {
      display: flex;
      align-items: center;
      gap: 16px;
      margin-top: 16px;
      padding: 12px 14px;
      border-radius: var(--radius-md);
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
    }
    .ring-wrap {
      position: relative;
      width: 68px;
      height: 68px;
      flex-shrink: 0;
    }
    .ring-wrap svg { transform: rotate(-90deg); width: 68px; height: 68px; }
    .ring-bg { fill: none; stroke: var(--border-strong); stroke-width: 6; }
    .ring-fg {
      fill: none;
      stroke: var(--blue);
      stroke-width: 6;
      stroke-linecap: round;
      stroke-dasharray: 175.93;
      stroke-dashoffset: 175.93;
      transition: stroke-dashoffset 0.22s ease, stroke 0.22s ease;
    }
    .ring-fg.complete { stroke: var(--green); }
    .ring-label {
      position: absolute;
      inset: 0;
      display: grid;
      place-items: center;
      font-size: 0.82rem;
      font-weight: 800;
      font-variant-numeric: tabular-nums;
    }
    .reg-instruction { font-size: 0.88rem; font-weight: 700; }
    .reg-submsg { font-size: 0.78rem; color: var(--text-secondary); margin-top: 3px; }
    .reg-success-box {
      display: none;
      margin-top: 12px;
      padding: 10px 13px;
      border-radius: var(--radius-md);
      background: var(--green-soft);
      border: 1px solid var(--green-border);
      color: var(--green);
      font-size: 0.84rem;
      font-weight: 700;
      align-items: center;
      gap: 8px;
    }
    .reg-success-box.visible { display: flex; }
    .modal-footer {
      display: flex;
      justify-content: flex-end;
      gap: 10px;
      margin-top: 18px;
    }
    .reg-tabs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-bottom: 12px;
      padding: 4px;
      border-radius: var(--radius-md);
      background: var(--surface-elevated);
      border: 1px solid var(--border-subtle);
    }
    .reg-tab-btn {
      padding: 8px 10px;
      border-radius: 9px;
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all var(--transition);
    }
    .reg-tab-btn.active {
      background: var(--blue);
      color: #ffffff;
    }
    .upload-dropzone {
      margin-top: 12px;
      padding: 16px;
      border-radius: var(--radius-md);
      border: 1px dashed var(--border-strong);
      background: var(--surface-elevated);
      text-align: center;
    }
    .upload-dropzone input[type="file"] {
      width: 100%;
      margin-top: 8px;
      color: var(--text-secondary);
      font-size: 0.8rem;
    }
    .upload-details {
      margin-top: 10px;
      max-height: 120px;
      overflow-y: auto;
      font-size: 0.76rem;
      color: var(--text-secondary);
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    /* Lightbox */
    .lightbox-box {
      width: 100%;
      max-width: 960px;
      padding: 16px;
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-modal);
    }
    .lightbox-img-wrap {
      border-radius: var(--radius-md);
      overflow: hidden;
      background: #050810;
      display: flex;
      justify-content: center;
    }
    .lightbox-img-wrap img {
      max-width: 100%;
      max-height: 74vh;
      object-fit: contain;
      display: block;
    }
    .lightbox-footer {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 14px;
    }

    /* Top-Right Alert Toasts */
    .toast-stack {
      position: fixed;
      top: 76px;
      right: 20px;
      z-index: 70;
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-width: 360px;
      width: calc(100vw - 40px);
      pointer-events: none;
    }
    .toast {
      pointer-events: auto;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px;
      border-radius: var(--radius-md);
      background: var(--surface-solid);
      border: 1px solid var(--red-border);
      box-shadow: var(--shadow-modal);
      animation: slideIn 0.22s ease;
      cursor: pointer;
    }
    .toast.info { border-color: var(--blue-border); cursor: default; }
    @keyframes slideIn {
      from { opacity: 0; transform: translateX(24px); }
      to { opacity: 1; transform: translateX(0); }
    }
    .toast-thumb {
      width: 56px;
      height: 36px;
      border-radius: 6px;
      object-fit: cover;
      flex-shrink: 0;
    }
    .toast-body { flex: 1; min-width: 0; }
    .toast-title { font-size: 0.82rem; font-weight: 800; color: var(--red); }
    .toast.info .toast-title { color: var(--blue); }
    .toast-meta { font-size: 0.74rem; color: var(--text-secondary); margin-top: 2px; }

    .empty-state {
      padding: 42px 20px;
      text-align: center;
      color: var(--text-secondary);
      font-size: 0.88rem;
    }

    /* =========================================================================
       Responsive Rules (Tablet & Mobile)
       ========================================================================= */
    @media (max-width: 900px) {
      .app-shell,
      body.sidebar-collapsed .app-shell {
        grid-template-columns: minmax(0, 1fr);
        grid-template-areas:
          "topbar"
          "main";
      }
      .sidebar {
        position: fixed;
        top: 0;
        left: 0;
        width: 248px;
        transform: translateX(-100%);
      }
      body.mobile-drawer-open .sidebar { transform: translateX(0); }
      body.mobile-drawer-open .sidebar-backdrop { display: block; }
      body.sidebar-collapsed .brand-text,
      body.sidebar-collapsed .nav-label,
      body.sidebar-collapsed .nav-badge,
      body.sidebar-collapsed .sidebar-footer {
        opacity: 1;
        width: auto;
        pointer-events: auto;
      }
      body.sidebar-collapsed .brand { display: flex; }
      body.sidebar-collapsed .nav-item {
        justify-content: flex-start;
        padding: 11px 12px;
        gap: 12px;
      }
      .sidebar-collapse-btn { display: none; }
      .mobile-menu-btn { display: inline-flex; }
      .topbar-mobile-brand { display: flex; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 600px) {
      .topbar { padding: 0 12px; }
      .main-content { padding: 14px 12px 24px; }
      .live-clock { display: none; }
      .btn-label-hide-sm { display: none; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
      .kpi-value { font-size: 1.5rem; }
      .timeline-item { flex-wrap: wrap; }
      .alert-thumb { width: 100%; height: 140px; }
    }
  </style>
</head>
<body>
  <div id="sidebarBackdrop" class="sidebar-backdrop"></div>

  <div class="app-shell">
    <!-- Left Navigation Sidebar -->
    <aside class="sidebar" aria-label="Primary Navigation">
      <div class="sidebar-header">
        <div class="brand">
          <div class="brand-logo">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
              <circle cx="12" cy="11" r="2.5"></circle>
            </svg>
          </div>
          <div class="brand-text">
            <span class="brand-name">SentinelOps</span>
            <span class="brand-sub">Security Console</span>
          </div>
        </div>
        <button id="sidebarCollapseBtn" class="sidebar-collapse-btn" type="button" title="Collapse sidebar">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="15 18 9 12 15 6"></polyline>
          </svg>
        </button>
      </div>

      <nav class="nav-list">
        <button class="nav-item active" type="button" data-nav="live" data-tooltip="Live View">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M23 7l-7 5 7 5V7z"></path>
            <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
          </svg>
          <span class="nav-label">Live View</span>
        </button>

        <button class="nav-item" type="button" data-nav="alerts" data-tooltip="Alerts">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>
            <path d="M13.73 21a2 2 0 0 1-3.46 0"></path>
          </svg>
          <span class="nav-label">Alerts</span>
          <span id="navAlertsBadge" class="nav-badge">0</span>
        </button>

        <button class="nav-item" type="button" data-nav="people" data-tooltip="People">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
            <circle cx="9" cy="7" r="4"></circle>
            <path d="M23 21v-2a4 4 0 0 0-3-3.87"></path>
            <path d="M16 3.13a4 4 0 0 1 0 7.75"></path>
          </svg>
          <span class="nav-label">People</span>
          <span id="navPeopleBadge" class="nav-badge">0</span>
        </button>

        <button class="nav-item" type="button" data-nav="settings" data-tooltip="Settings">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="3"></circle>
            <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"></path>
          </svg>
          <span class="nav-label">Settings</span>
        </button>
      </nav>

      <div class="sidebar-footer">
        <strong>RTSP Camera Source</strong>
        <div id="sidebarRtspTarget" class="rtsp-label">Connecting...</div>
      </div>
    </aside>

    <!-- Top Navigation Bar -->
    <header class="topbar">
      <div class="topbar-left">
        <button id="mobileMenuBtn" class="icon-btn mobile-menu-btn" type="button" aria-label="Open menu">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="3" y1="12" x2="21" y2="12"></line>
            <line x1="3" y1="6" x2="21" y2="6"></line>
            <line x1="3" y1="18" x2="21" y2="18"></line>
          </svg>
        </button>

        <div class="topbar-mobile-brand">
          <div class="brand-logo" style="width:30px;height:30px;border-radius:8px;">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width:16px;height:16px;">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
              <circle cx="12" cy="11" r="2.5"></circle>
            </svg>
          </div>
          <span>SentinelOps</span>
        </div>

        <div id="topCamPill" class="cam-status-pill">
          <span class="dot"></span>
          <span id="topCamPillText">Offline</span>
        </div>
      </div>

      <div class="topbar-right">
        <div class="live-clock">
          <span id="clockTime" class="clock-time">--:--:--</span>
          <span id="clockDate" class="clock-date">---</span>
        </div>

        <button id="topSoundBtn" class="icon-btn" type="button" title="Toggle alert sound">
          <svg id="soundIconOn" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:none;">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
            <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
            <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
          </svg>
          <svg id="soundIconOff" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
            <line x1="23" y1="9" x2="17" y2="15"></line>
            <line x1="17" y1="9" x2="23" y2="15"></line>
          </svg>
          <span id="topSoundLabel" class="btn-label-hide-sm">Sound Off</span>
        </button>

        <button id="themeToggleBtn" class="icon-btn" type="button" title="Toggle dark/light theme">
          <svg id="themeIconSun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:none;">
            <circle cx="12" cy="12" r="5"></circle>
            <line x1="12" y1="1" x2="12" y2="3"></line>
            <line x1="12" y1="21" x2="12" y2="23"></line>
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
            <line x1="1" y1="12" x2="3" y2="12"></line>
            <line x1="21" y1="12" x2="23" y2="12"></line>
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
          </svg>
          <svg id="themeIconMoon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
          </svg>
        </button>

        <button id="fullscreenBtn" class="icon-btn" type="button" title="Toggle fullscreen">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="15 3 21 3 21 9"></polyline>
            <polyline points="9 21 3 21 3 15"></polyline>
            <line x1="21" y1="3" x2="14" y2="10"></line>
            <line x1="3" y1="21" x2="10" y2="14"></line>
          </svg>
        </button>
      </div>
    </header>

    <!-- Main Dashboard Content -->
    <main class="main-content">
      <!-- ==================== LIVE VIEW ==================== -->
      <section id="view-live" class="view-section active">
        <div id="securityBanner" class="security-banner">
          <div class="banner-left">
            <svg id="bannerIconSecure" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
              <polyline points="9 12 11 14 15 10"></polyline>
            </svg>
            <svg id="bannerIconAlert" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="display:none;">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
              <line x1="12" y1="9" x2="12" y2="13"></line>
              <line x1="12" y1="17" x2="12.01" y2="17"></line>
            </svg>
            <span id="securityBannerText">SECURE</span>
          </div>
          <span id="securityBannerMeta" class="banner-meta">Perimeter monitoring active</span>
        </div>

        <div id="videoPanel" class="video-panel offline">
          <div class="video-overlay-top">
            <div class="overlay-group">
              <span id="hudLiveBadge" class="hud-badge offline">
                <span class="live-dot"></span>
                <span id="hudLiveText">OFFLINE</span>
              </span>
              <span id="hudTimestamp" class="hud-badge">--:--:--</span>
            </div>
            <div class="overlay-group">
              <span id="hudFps" class="hud-badge">0.0 FPS</span>
            </div>
          </div>

          <img id="videoFeed" class="live-stream" src="/video_feed" alt="Live RTSP Camera Feed" />

          <div class="offline-placeholder">
            <div class="offline-icon-ring">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="1" y1="1" x2="23" y2="23"></line>
                <path d="M16.72 11.06A10.94 10.94 0 0 1 19 12.55"></path>
                <path d="M5 12.55a10.94 10.94 0 0 1 5.17-2.39"></path>
                <path d="M10.71 5.05A16 16 0 0 1 22.58 9"></path>
                <path d="M1.42 9a15.91 15.91 0 0 1 4.7-2.88"></path>
                <path d="M8.53 16.11a6 6 0 0 1 6.95 0"></path>
                <line x1="12" y1="20" x2="12.01" y2="20"></line>
              </svg>
            </div>
            <div class="offline-title">Reconnecting to camera...</div>
            <div id="offlineRtspTarget" class="offline-sub">Waiting for RTSP video stream</div>
          </div>
        </div>

        <div class="kpi-grid">
          <div class="glass-card kpi-card green">
            <div>
              <div class="kpi-label">Authorized</div>
              <div id="kpiAuth" class="kpi-value">0</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                <circle cx="8.5" cy="7" r="4"></circle>
                <polyline points="17 11 19 13 23 9"></polyline>
              </svg>
            </div>
          </div>

          <div class="glass-card kpi-card red">
            <div>
              <div class="kpi-label">Unauthorized</div>
              <div id="kpiUnauth" class="kpi-value">0</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                <circle cx="8.5" cy="7" r="4"></circle>
                <line x1="18" y1="8" x2="23" y2="13"></line>
                <line x1="23" y1="8" x2="18" y2="13"></line>
              </svg>
            </div>
          </div>

          <div class="glass-card kpi-card blue">
            <div>
              <div class="kpi-label">Processing FPS</div>
              <div id="kpiFps" class="kpi-value">0.0</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
              </svg>
            </div>
          </div>

          <div id="kpiCamCard" class="glass-card kpi-card cam-offline">
            <div>
              <div class="kpi-label">Camera Status</div>
              <div id="kpiCam" class="kpi-value">Offline</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M23 7l-7 5 7 5V7z"></path>
                <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
              </svg>
            </div>
          </div>
        </div>
      </section>

      <!-- ==================== ALERTS VIEW ==================== -->
      <section id="view-alerts" class="view-section">
        <div class="section-header">
          <div>
            <h2 class="section-title">Security Alerts Timeline</h2>
            <p class="section-sub">Unauthorized person events triggered by 3 consecutive frames</p>
          </div>
          <div class="section-actions">
            <a id="exportCsvBtn" class="btn" href="/api/alerts/export">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="7 10 12 15 17 10"></polyline>
                <line x1="12" y1="15" x2="12" y2="3"></line>
              </svg>
              Export CSV
            </a>
            <button id="clearAlertsBtn" class="btn btn-danger" type="button">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="3 6 5 6 21 6"></polyline>
                <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
              </svg>
              Clear all
            </button>
          </div>
        </div>

        <div class="glass-card timeline-container">
          <div id="alertsTimeline" class="timeline">
            <div class="empty-state">No unauthorized alerts recorded yet.</div>
          </div>
        </div>
      </section>

      <!-- ==================== PEOPLE VIEW ==================== -->
      <section id="view-people" class="view-section">
        <div class="section-header">
          <div>
            <h2 class="section-title">Authorized People</h2>
            <p class="section-sub">Registered face identities stored in faces.pkl</p>
          </div>
          <div class="section-actions">
            <button id="openRegisterBtn" class="btn btn-primary" type="button">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                <circle cx="8.5" cy="7" r="4"></circle>
                <line x1="20" y1="8" x2="20" y2="14"></line>
                <line x1="23" y1="11" x2="17" y2="11"></line>
              </svg>
              Register person
            </button>
          </div>
        </div>

        <div id="peopleGrid" class="people-grid">
          <div class="glass-card empty-state" style="grid-column:1/-1;">No registered people yet.</div>
        </div>
      </section>

      <!-- ==================== SETTINGS VIEW ==================== -->
      <section id="view-settings" class="view-section">
        <div class="section-header">
          <div>
            <h2 class="section-title">System Settings</h2>
            <p class="section-sub">Live detection thresholds and local console preferences</p>
          </div>
        </div>

        <div class="settings-grid">
          <div class="glass-card settings-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <h3>Detection &amp; Alert Parameters</h3>
              <span id="settingBackendInfo" style="font-size:0.74rem;color:var(--text-secondary);font-family:ui-monospace,monospace;">Backend: sface · Margin: 0.05</span>
            </div>

            <div class="setting-row">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <label class="setting-label" for="settingThreshold">Match threshold (cosine)</label>
                <span id="settingThresholdVal" class="range-val">0.363</span>
              </div>
              <div class="range-wrap">
                <input id="settingThreshold" type="range" min="0.20" max="0.70" step="0.005" value="0.363" />
              </div>
              <p class="setting-desc">Top-3 average score threshold; also requires +0.05 margin over second-best person.</p>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <label class="setting-label" for="settingCooldown">Alert cooldown (seconds)</label>
                <p class="setting-desc">Minimum delay between consecutive alert triggers (default: 10s).</p>
              </div>
              <input id="settingCooldown" class="num-input" type="number" min="1" max="300" step="1" value="10" />
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Save unknown faces</div>
                <p class="setting-desc">Save cropped faces from UNAUTHORIZED alerts to unknown_faces/ for evaluation.</p>
              </div>
              <label class="switch">
                <input id="settingSaveUnknown" type="checkbox" checked />
                <span class="slider"></span>
              </label>
            </div>

            <div style="display:flex;gap:10px;justify-content:flex-end;">
              <button id="resetSettingsBtn" class="btn" type="button">Reset defaults</button>
              <button id="saveSettingsBtn" class="btn btn-primary" type="button">Save settings</button>
            </div>
          </div>

          <div class="glass-card settings-card">
            <h3>Console Preferences</h3>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Alert sound</div>
                <p class="setting-desc">Play an audible browser beep when an unauthorized alert triggers.</p>
              </div>
              <label class="switch">
                <input id="settingSoundToggle" type="checkbox" />
                <span class="slider"></span>
              </label>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Light appearance</div>
                <p class="setting-desc">Switch between dark operations console and light mode.</p>
              </div>
              <label class="switch">
                <input id="settingLightTheme" type="checkbox" />
                <span class="slider"></span>
              </label>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Collapsed sidebar</div>
                <p class="setting-desc">Keep the left navigation rail compact on desktop screens.</p>
              </div>
              <label class="switch">
                <input id="settingSidebarCollapsed" type="checkbox" />
                <span class="slider"></span>
              </label>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <!-- Top-Right Toast Stack -->
  <div id="toastStack" class="toast-stack" aria-live="polite"></div>

  <!-- Register Person Modal -->
  <div id="registerModal" class="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="regModalTitle">
    <div class="modal-box">
      <div class="modal-header">
        <h3 id="regModalTitle" class="modal-title">Register Authorized Person</h3>
        <button id="regCloseX" class="icon-btn" type="button" style="height:30px;padding:0 8px;">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="18" y1="6" x2="6" y2="18"></line>
            <line x1="6" y1="6" x2="18" y2="18"></line>
          </svg>
        </button>
      </div>

      <div class="reg-tabs">
        <button id="regTabLive" class="reg-tab-btn active" type="button">Live Camera (30 samples)</button>
        <button id="regTabUpload" class="reg-tab-btn" type="button">Upload Photos (3–10)</button>
      </div>

      <form id="registerForm">
        <input id="regNameInput" class="input-field" type="text" placeholder="Enter person name (e.g. Alex)" maxlength="64" required />

        <div id="regLivePane">
          <div class="reg-preview-wrap">
            <img id="regVideoPreview" alt="Camera Registration Preview" />
          </div>

          <div class="reg-ring-row">
            <div class="ring-wrap">
              <svg viewBox="0 0 68 68">
                <circle class="ring-bg" cx="34" cy="34" r="28"></circle>
                <circle id="regProgressCircle" class="ring-fg" cx="34" cy="34" r="28"></circle>
              </svg>
              <div id="regRingText" class="ring-label">0/30</div>
            </div>
            <div>
              <div class="reg-instruction">Slowly turn left, right, up, down during capture</div>
              <div id="regLiveStatus" class="reg-submsg">Enter a name and click Start Capture to collect 30 samples.</div>
            </div>
          </div>
        </div>

        <div id="regUploadPane" style="display:none;">
          <div class="upload-dropzone">
            <div style="font-size:0.84rem;font-weight:700;">Select 3 to 10 clear face photos</div>
            <div style="font-size:0.75rem;color:var(--text-secondary);margin-top:2px;">Each photo must contain 1 face (width &ge; 80 px, sharp, confidence &ge; 0.9).</div>
            <input id="regPhotoFiles" type="file" accept="image/*" multiple />
          </div>
          <div id="regUploadDetails" class="upload-details"></div>
        </div>

        <div id="regSuccessBox" class="reg-success-box">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" style="width:18px;height:18px;flex-shrink:0;">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          <span id="regSuccessText">Successfully registered!</span>
        </div>

        <div class="modal-footer">
          <button id="regCancelBtn" class="btn" type="button">Cancel</button>
          <button id="regSubmitBtn" class="btn btn-primary" type="submit">Start Capture</button>
        </div>
      </form>
    </div>
  </div>

  <!-- Person Photo Gallery Modal -->
  <div id="personGalleryModal" class="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="galleryPersonName">
    <div class="modal-box" style="max-width:720px;">
      <div class="modal-header" style="margin-bottom:14px;">
        <div style="display:flex;align-items:center;gap:12px;min-width:0;">
          <div id="galleryAvatarWrap"></div>
          <div style="min-width:0;">
            <h3 id="galleryPersonName" class="modal-title" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Person</h3>
            <div id="gallerySubtitle" style="font-size:0.78rem;color:var(--text-secondary);margin-top:2px;"></div>
          </div>
        </div>
        <button id="galleryCloseX" class="icon-btn" type="button" style="height:30px;padding:0 8px;">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="18" y1="6" x2="6" y2="18"></line>
            <line x1="6" y1="6" x2="18" y2="18"></line>
          </svg>
        </button>
      </div>
      <div id="galleryGrid" class="gallery-grid"></div>
      <div class="modal-footer" style="justify-content:space-between;">
        <button id="galleryAddPhotosBtn" class="btn btn-primary" type="button">Add more photos</button>
        <button id="galleryCloseBtn" class="btn" type="button">Close</button>
      </div>
    </div>
  </div>

  <!-- Snapshot Lightbox Modal -->
  <div id="lightboxModal" class="modal-overlay" role="dialog" aria-modal="true">
    <div class="lightbox-box">
      <div class="lightbox-img-wrap">
        <img id="lightboxImg" src="" alt="Full Alert Snapshot" />
      </div>
      <div class="lightbox-footer">
        <div>
          <div id="lightboxCaption" style="font-size:0.88rem;font-weight:700;">Unauthorized Person Snapshot</div>
          <div id="lightboxTime" style="font-size:0.76rem;color:var(--text-secondary);"></div>
        </div>
        <div style="display:flex;gap:10px;">
          <a id="lightboxDownload" class="btn btn-primary" href="" download="alert_snapshot.jpg">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
              <polyline points="7 10 12 15 17 10"></polyline>
              <line x1="12" y1="15" x2="12" y2="3"></line>
            </svg>
            Download
          </a>
          <button id="lightboxCloseBtn" class="btn" type="button">Close</button>
        </div>
      </div>
    </div>
  </div>

  <!-- Confirm Action Modal -->
  <div id="confirmModal" class="modal-overlay" role="dialog" aria-modal="true">
    <div class="modal-box" style="max-width:410px;">
      <div class="modal-header" style="margin-bottom:10px;">
        <h3 id="confirmTitle" class="modal-title">Confirm Action</h3>
      </div>
      <p id="confirmMessage" style="font-size:0.86rem;color:var(--text-secondary);"></p>
      <div class="modal-footer">
        <button id="confirmCancelBtn" class="btn" type="button">Cancel</button>
        <button id="confirmOkBtn" class="btn btn-danger" type="button">Confirm</button>
      </div>
    </div>
  </div>

  <script>
    /* =========================================================================
       Persistent Preferences & Dashboard State
       ========================================================================= */
    const STORAGE_KEYS = {
      theme: "secmon_theme",
      sidebarCollapsed: "secmon_sidebar_collapsed",
      sound: "secmon_sound_enabled",
      activeNav: "secmon_active_nav"
    };

    let audioCtx = null;
    let soundEnabled = localStorage.getItem(STORAGE_KEYS.sound) === "true";
    let initializedAlerts = false;
    let lastAlertId = null;
    let lastPeopleSig = "";
    let lastAlertsSig = "";
    let latestAlertsCache = [];
    let settingsInitialized = false;
    let awaitingRegCompletion = false;
    let confirmCallback = null;

    const RING_CIRCUMFERENCE = 2 * Math.PI * 28; // r=28 => 175.93

    /* =========================================================================
       DOM References
       ========================================================================= */
    const navItems = document.querySelectorAll(".nav-item[data-nav]");
    const viewSections = document.querySelectorAll(".view-section");
    const sidebarBackdrop = document.getElementById("sidebarBackdrop");
    const topSoundBtn = document.getElementById("topSoundBtn");
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    const settingSoundToggle = document.getElementById("settingSoundToggle");
    const settingLightTheme = document.getElementById("settingLightTheme");
    const settingSidebarCollapsed = document.getElementById("settingSidebarCollapsed");
    const settingThreshold = document.getElementById("settingThreshold");
    const settingThresholdVal = document.getElementById("settingThresholdVal");
    const settingCooldown = document.getElementById("settingCooldown");
    const settingSaveUnknown = document.getElementById("settingSaveUnknown");

    const registerModal = document.getElementById("registerModal");
    const registerForm = document.getElementById("registerForm");
    const regNameInput = document.getElementById("regNameInput");
    const regVideoPreview = document.getElementById("regVideoPreview");
    const regProgressCircle = document.getElementById("regProgressCircle");
    const regRingText = document.getElementById("regRingText");
    const regLiveStatus = document.getElementById("regLiveStatus");
    const regSuccessBox = document.getElementById("regSuccessBox");
    const regSuccessText = document.getElementById("regSuccessText");
    const regSubmitBtn = document.getElementById("regSubmitBtn");
    const regCancelBtn = document.getElementById("regCancelBtn");
    const regTabLive = document.getElementById("regTabLive");
    const regTabUpload = document.getElementById("regTabUpload");
    const regLivePane = document.getElementById("regLivePane");
    const regUploadPane = document.getElementById("regUploadPane");
    const regPhotoFiles = document.getElementById("regPhotoFiles");
    const regUploadDetails = document.getElementById("regUploadDetails");
    let regMode = "live";

    const lightboxModal = document.getElementById("lightboxModal");
    const confirmModal = document.getElementById("confirmModal");

    /* =========================================================================
       Initialization: Theme, Sidebar, Sound & Live Clock
       ========================================================================= */
    function applyTheme(theme) {
      const isLight = theme === "light";
      document.documentElement.setAttribute("data-theme", isLight ? "light" : "dark");
      localStorage.setItem(STORAGE_KEYS.theme, isLight ? "light" : "dark");
      document.getElementById("themeIconSun").style.display = isLight ? "none" : "block";
      document.getElementById("themeIconMoon").style.display = isLight ? "block" : "none";
      settingLightTheme.checked = isLight;
    }

    function applySidebarCollapsed(collapsed) {
      document.body.classList.toggle("sidebar-collapsed", Boolean(collapsed));
      localStorage.setItem(STORAGE_KEYS.sidebarCollapsed, collapsed ? "true" : "false");
      settingSidebarCollapsed.checked = Boolean(collapsed);
    }

    function ensureAudioContext() {
      if (!audioCtx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) audioCtx = new AudioCtx();
      }
      if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
    }

    function playBeep(freq1 = 1040, freq2 = 780) {
      if (!soundEnabled) return;
      ensureAudioContext();
      if (!audioCtx) return;
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq1, now);
      osc.frequency.setValueAtTime(freq2, now + 0.14);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(0.22, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now);
      osc.stop(now + 0.35);
    }

    function applySoundState(enabled, playFeedback = false) {
      soundEnabled = Boolean(enabled);
      localStorage.setItem(STORAGE_KEYS.sound, soundEnabled ? "true" : "false");
      topSoundBtn.classList.toggle("sound-on", soundEnabled);
      document.getElementById("soundIconOn").style.display = soundEnabled ? "block" : "none";
      document.getElementById("soundIconOff").style.display = soundEnabled ? "none" : "block";
      document.getElementById("topSoundLabel").textContent = soundEnabled ? "Sound On" : "Sound Off";
      settingSoundToggle.checked = soundEnabled;
      if (soundEnabled && playFeedback) {
        ensureAudioContext();
        playBeep(880, 1180);
      }
    }

    // Unlock audio context smoothly on first user interaction if sound was restored from localStorage
    document.addEventListener("pointerdown", () => {
      if (soundEnabled) ensureAudioContext();
    }, { once: true });

    function updateClock() {
      const now = new Date();
      const timeStr = now.toLocaleTimeString([], { hour12: false });
      const dateStr = now.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric", year: "numeric" });
      document.getElementById("clockTime").textContent = timeStr;
      document.getElementById("clockDate").textContent = dateStr;
      document.getElementById("hudTimestamp").textContent = timeStr;
    }

    function switchNav(target) {
      const validNav = document.querySelector(`.nav-item[data-nav="${target}"]`) && document.getElementById(`view-${target}`);
      const nextTarget = validNav ? target : "live";

      navItems.forEach((btn) => btn.classList.remove("active"));
      viewSections.forEach((sec) => sec.classList.remove("active"));

      const activeBtn = document.querySelector(`.nav-item[data-nav="${nextTarget}"]`);
      const activeView = document.getElementById(`view-${nextTarget}`);
      if (activeBtn) activeBtn.classList.add("active");
      if (activeView) activeView.classList.add("active");

      localStorage.setItem(STORAGE_KEYS.activeNav, nextTarget);
      document.body.classList.remove("mobile-drawer-open");
    }

    // Restore persisted UI state (explicitly enforce single active tab, default Live View)
    applyTheme(localStorage.getItem(STORAGE_KEYS.theme) || "dark");
    applySidebarCollapsed(localStorage.getItem(STORAGE_KEYS.sidebarCollapsed) === "true");
    applySoundState(soundEnabled, false);
    const savedNav = localStorage.getItem(STORAGE_KEYS.activeNav) || "live";
    switchNav(savedNav);
    updateClock();
    setInterval(updateClock, 1000);

    /* =========================================================================
       Navigation, Top Bar & Settings Event Handlers
       ========================================================================= */
    navItems.forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const navTarget = e.currentTarget.getAttribute("data-nav");
        if (navTarget) switchNav(navTarget);
      });
    });

    document.getElementById("sidebarCollapseBtn").addEventListener("click", () => {
      applySidebarCollapsed(!document.body.classList.contains("sidebar-collapsed"));
    });
    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      document.body.classList.toggle("mobile-drawer-open");
    });
    sidebarBackdrop.addEventListener("click", () => {
      document.body.classList.remove("mobile-drawer-open");
    });

    topSoundBtn.addEventListener("click", () => applySoundState(!soundEnabled, true));
    settingSoundToggle.addEventListener("change", () => applySoundState(settingSoundToggle.checked, true));

    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "light" ? "dark" : "light");
    });
    settingLightTheme.addEventListener("change", () => {
      applyTheme(settingLightTheme.checked ? "light" : "dark");
    });
    settingSidebarCollapsed.addEventListener("change", () => {
      applySidebarCollapsed(settingSidebarCollapsed.checked);
    });

    document.getElementById("fullscreenBtn").addEventListener("click", () => {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen().catch(() => {});
      } else {
        document.exitFullscreen().catch(() => {});
      }
    });

    settingThreshold.addEventListener("input", () => {
      settingThresholdVal.textContent = Number(settingThreshold.value).toFixed(3);
    });

    document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
      const payload = {
        match_threshold: Number(settingThreshold.value),
        alert_cooldown: Number(settingCooldown.value),
        save_unknown_faces: Boolean(settingSaveUnknown.checked)
      };
      const resp = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (resp.ok) {
        showToast({ title: "Settings Saved", meta: `Threshold ${payload.match_threshold.toFixed(3)} · Cooldown ${payload.alert_cooldown}s`, isInfo: true });
        fetchStatus();
      } else {
        showToast({ title: "Invalid Settings", meta: data.error || "Could not update settings." });
      }
    });

    document.getElementById("resetSettingsBtn").addEventListener("click", async () => {
      settingThreshold.value = "0.363";
      settingThresholdVal.textContent = "0.363";
      settingCooldown.value = "10";
      settingSaveUnknown.checked = true;
      const resp = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ match_threshold: 0.363, alert_cooldown: 10, save_unknown_faces: true })
      });
      if (resp.ok) {
        showToast({ title: "Defaults Restored", meta: "Threshold 0.363 · Cooldown 10s", isInfo: true });
        fetchStatus();
      }
    });

    /* =========================================================================
       Helpers: HTML Escaping, Relative Time, Toast & Confirm Dialog
       ========================================================================= */
    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text == null ? "" : String(text);
      return div.innerHTML;
    }

    function getInitials(name) {
      const parts = String(name || "").trim().split(/\\s+/).filter(Boolean);
      if (!parts.length) return "?";
      if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
      return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }

    function formatRelativeTime(epochSec) {
      if (!epochSec) return "just now";
      const diff = Math.max(0, Math.floor(Date.now() / 1000 - Number(epochSec)));
      if (diff < 10) return "just now";
      if (diff < 60) return `${diff}s ago`;
      const mins = Math.floor(diff / 60);
      if (mins < 60) return `${mins} minute${mins === 1 ? "" : "s"} ago`;
      const hrs = Math.floor(mins / 60);
      if (hrs < 24) return `${hrs} hour${hrs === 1 ? "" : "s"} ago`;
      const days = Math.floor(hrs / 24);
      return `${days} day${days === 1 ? "" : "s"} ago`;
    }

    function showToast({ title, meta, snapshotUrl = "", isInfo = false }) {
      const stack = document.getElementById("toastStack");
      const toast = document.createElement("div");
      toast.className = `toast${isInfo ? " info" : ""}`;
      toast.innerHTML = `
        ${snapshotUrl ? `<img class="toast-thumb" src="${escapeHtml(snapshotUrl)}" alt="Alert" />` : ""}
        <div class="toast-body">
          <div class="toast-title">${escapeHtml(title)}</div>
          <div class="toast-meta">${escapeHtml(meta)}</div>
        </div>
      `;
      if (snapshotUrl) {
        toast.addEventListener("click", () => openLightbox(snapshotUrl, meta));
      }
      stack.prepend(toast);
      setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(20px)";
        toast.style.transition = "all 0.2s ease";
        setTimeout(() => toast.remove(), 220);
      }, 5000);
    }

    function openConfirm({ title, message, confirmLabel = "Confirm", onConfirm }) {
      document.getElementById("confirmTitle").textContent = title;
      document.getElementById("confirmMessage").textContent = message;
      document.getElementById("confirmOkBtn").textContent = confirmLabel;
      confirmCallback = onConfirm;
      confirmModal.classList.add("open");
    }

    document.getElementById("confirmCancelBtn").addEventListener("click", () => {
      confirmModal.classList.remove("open");
      confirmCallback = null;
    });
    document.getElementById("confirmOkBtn").addEventListener("click", async () => {
      const cb = confirmCallback;
      confirmModal.classList.remove("open");
      confirmCallback = null;
      if (cb) await cb();
    });

    /* =========================================================================
       Lightbox & Alerts Actions
       ========================================================================= */
    function openLightbox(url, timeStr = "") {
      document.getElementById("lightboxImg").src = url;
      document.getElementById("lightboxDownload").href = url;
      const filename = url.split("/").pop() || "alert_snapshot.jpg";
      document.getElementById("lightboxDownload").setAttribute("download", filename);
      document.getElementById("lightboxTime").textContent = timeStr;
      lightboxModal.classList.add("open");
    }

    document.getElementById("lightboxCloseBtn").addEventListener("click", () => {
      lightboxModal.classList.remove("open");
    });
    lightboxModal.addEventListener("click", (e) => {
      if (e.target === lightboxModal) lightboxModal.classList.remove("open");
    });

    document.getElementById("alertsTimeline").addEventListener("click", (e) => {
      const img = e.target.closest("img[data-snapshot-url]");
      if (!img) return;
      openLightbox(img.getAttribute("data-snapshot-url"), img.getAttribute("data-alert-time") || "");
    });

    document.getElementById("clearAlertsBtn").addEventListener("click", () => {
      openConfirm({
        title: "Clear all alerts?",
        message: "This will permanently delete all recorded alert entries and saved snapshot thumbnails.",
        confirmLabel: "Clear all",
        onConfirm: async () => {
          await fetch("/api/alerts/clear", { method: "POST" });
          lastAlertId = null;
          fetchStatus();
          showToast({ title: "Alerts Cleared", meta: "All alert logs and snapshots were removed.", isInfo: true });
        }
      });
    });

    /* =========================================================================
       People Grid & Register Person Modal (0/30 Live Ring + Photo Upload)
       ========================================================================= */
    function setProgressRing(captured, total, isComplete = false) {
      const safeTotal = total || 30;
      const pct = Math.min(1, Math.max(0, captured / safeTotal));
      regProgressCircle.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - pct));
      regProgressCircle.classList.toggle("complete", isComplete);
      regRingText.textContent = `${captured}/${safeTotal}`;
    }

    function setRegMode(mode) {
      regMode = mode;
      const isLive = mode === "live";
      regTabLive.classList.toggle("active", isLive);
      regTabUpload.classList.toggle("active", !isLive);
      regLivePane.style.display = isLive ? "block" : "none";
      regUploadPane.style.display = isLive ? "none" : "block";
      regSubmitBtn.textContent = isLive ? "Start Capture" : "Upload & Register";
      regSubmitBtn.style.display = "inline-flex";
      regSubmitBtn.disabled = false;
      regSuccessBox.classList.remove("visible");
      if (isLive) {
        if (!regVideoPreview.getAttribute("src")) regVideoPreview.src = "/video_feed";
      } else {
        regVideoPreview.removeAttribute("src");
      }
    }

    regTabLive.addEventListener("click", () => {
      if (!awaitingRegCompletion) setRegMode("live");
    });
    regTabUpload.addEventListener("click", () => {
      if (!awaitingRegCompletion) setRegMode("upload");
    });

    function openRegisterModal(prefillName = "") {
      const cleanName = typeof prefillName === "string" ? prefillName.trim() : "";
      awaitingRegCompletion = false;
      regNameInput.value = cleanName;
      regNameInput.disabled = false;
      regPhotoFiles.value = "";
      regUploadDetails.innerHTML = "";
      regCancelBtn.textContent = "Cancel";
      regSuccessBox.classList.remove("visible");
      document.getElementById("regModalTitle").textContent = cleanName
        ? `Add Photos for ${cleanName}`
        : "Register Authorized Person";
      regLiveStatus.textContent = cleanName
        ? `Collect 30 additional samples for ${cleanName} (appended to existing photos).`
        : "Enter a name and click Start Capture to collect 30 samples.";
      setProgressRing(0, 30, false);
      setRegMode("live");
      registerModal.classList.add("open");
      setTimeout(() => (cleanName ? regSubmitBtn : regNameInput).focus(), 60);
    }

    async function closeRegisterModal() {
      if (awaitingRegCompletion) {
        await fetch("/api/register/cancel", { method: "POST" }).catch(() => {});
      }
      awaitingRegCompletion = false;
      regVideoPreview.removeAttribute("src");
      registerModal.classList.remove("open");
    }

    document.getElementById("openRegisterBtn").addEventListener("click", openRegisterModal);
    document.getElementById("regCloseX").addEventListener("click", closeRegisterModal);
    regCancelBtn.addEventListener("click", closeRegisterModal);

    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = regNameInput.value.trim();
      if (!name) return;
      regSuccessBox.classList.remove("visible");

      if (regMode === "upload") {
        const files = regPhotoFiles.files;
        if (!files || files.length < 3 || files.length > 10) {
          regUploadDetails.innerHTML = '<div style="color:var(--red);">Please select between 3 and 10 photos.</div>';
          return;
        }
        regSubmitBtn.disabled = true;
        regSubmitBtn.textContent = "Uploading...";
        regUploadDetails.innerHTML = "";
        const fd = new FormData();
        fd.append("name", name);
        for (const f of files) {
          fd.append("photos", f);
        }
        try {
          const resp = await fetch("/api/register/upload", { method: "POST", body: fd });
          const data = await resp.json();
          if (Array.isArray(data.details)) {
            regUploadDetails.innerHTML = data.details.map((d) => {
              const col = d.ok ? "var(--green)" : "var(--red)";
              return `<div style="color:${col};">${escapeHtml(d.file)}: ${escapeHtml(d.reason)}</div>`;
            }).join("");
          }
          if (resp.ok) {
            regSuccessText.textContent = data.message || `Registered ${name} from photos!`;
            regSuccessBox.classList.add("visible");
            regSubmitBtn.style.display = "none";
            regCancelBtn.textContent = "Done";
            fetchStatus();
          } else {
            if (!Array.isArray(data.details)) {
              regUploadDetails.innerHTML = `<div style="color:var(--red);">${escapeHtml(data.error || "Upload failed.")}</div>`;
            }
            regSubmitBtn.disabled = false;
            regSubmitBtn.textContent = "Upload & Register";
          }
        } catch (err) {
          regUploadDetails.innerHTML = '<div style="color:var(--red);">Upload failed.</div>';
          regSubmitBtn.disabled = false;
          regSubmitBtn.textContent = "Upload & Register";
        }
        return;
      }

      const resp = await fetch("/api/register/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name })
      });
      const data = await resp.json();
      if (resp.ok) {
        awaitingRegCompletion = true;
        regNameInput.disabled = true;
        regSubmitBtn.disabled = true;
        fetchStatus();
      } else {
        regLiveStatus.textContent = data.error || "Unable to start registration.";
      }
    });

    const personGalleryModal = document.getElementById("personGalleryModal");
    const galleryGrid = document.getElementById("galleryGrid");
    const galleryPersonName = document.getElementById("galleryPersonName");
    const gallerySubtitle = document.getElementById("gallerySubtitle");
    const galleryAvatarWrap = document.getElementById("galleryAvatarWrap");
    let activeGalleryPerson = "";

    function closePersonGallery() {
      personGalleryModal.classList.remove("open");
      activeGalleryPerson = "";
    }

    async function openPersonGallery(name) {
      activeGalleryPerson = name;
      galleryPersonName.textContent = name;
      gallerySubtitle.textContent = "Loading saved photos...";
      galleryAvatarWrap.innerHTML = `<div class="person-avatar">${escapeHtml(getInitials(name))}</div>`;
      galleryGrid.innerHTML = '<div class="gallery-empty">Loading...</div>';
      personGalleryModal.classList.add("open");
      try {
        const resp = await fetch(`/api/people/${encodeURIComponent(name)}/photos`);
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          gallerySubtitle.textContent = data.error || "Unable to load photos.";
          galleryGrid.innerHTML = '<div class="gallery-empty">No photos saved. Re-register to add photos.</div>';
          return;
        }
        const bust = `?v=${Date.now()}`;
        if (data.profile_url) {
          galleryAvatarWrap.innerHTML = `<img class="person-avatar-img" src="${escapeHtml(data.profile_url)}${bust}" alt="${escapeHtml(name)}" />`;
        } else {
          galleryAvatarWrap.innerHTML = `<div class="person-avatar">${escapeHtml(getInitials(name))}</div>`;
        }
        gallerySubtitle.textContent = `${data.samples} face sample${data.samples === 1 ? "" : "s"} · ${data.photo_count} saved photo${data.photo_count === 1 ? "" : "s"}`;
        if (!data.photos || !data.photos.length) {
          galleryGrid.innerHTML = '<div class="gallery-empty">No photos saved. Re-register to add photos.</div>';
          return;
        }
        galleryGrid.innerHTML = data.photos.map((photo) => {
          const safeFile = escapeHtml(photo.filename);
          const safeUrl = `${escapeHtml(photo.url)}${bust}`;
          return `
            <div class="gallery-item">
              <img class="gallery-img" src="${safeUrl}" alt="${escapeHtml(name)} - ${safeFile}" loading="lazy" />
              <div class="gallery-item-footer">
                <span class="gallery-filename" title="${safeFile}">${safeFile}</span>
                <button class="btn btn-danger btn-sm" type="button" data-delete-photo="${safeFile}">Delete</button>
              </div>
            </div>
          `;
        }).join("");
      } catch (err) {
        gallerySubtitle.textContent = "Failed to load photos.";
        galleryGrid.innerHTML = '<div class="gallery-empty">Error loading saved photos.</div>';
      }
    }

    document.getElementById("galleryCloseX").addEventListener("click", closePersonGallery);
    document.getElementById("galleryCloseBtn").addEventListener("click", closePersonGallery);
    personGalleryModal.addEventListener("click", (e) => {
      if (e.target === personGalleryModal) closePersonGallery();
    });
    document.getElementById("galleryAddPhotosBtn").addEventListener("click", () => {
      const targetName = activeGalleryPerson;
      closePersonGallery();
      if (targetName) openRegisterModal(targetName);
    });

    galleryGrid.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-delete-photo]");
      if (!btn || !activeGalleryPerson) return;
      const filename = btn.getAttribute("data-delete-photo");
      const targetName = activeGalleryPerson;
      if (!filename) return;
      openConfirm({
        title: "Delete Photo?",
        message: `Remove "${filename}" and its matching face embedding for "${targetName}" from faces.pkl?`,
        confirmLabel: "Delete",
        onConfirm: async () => {
          const resp = await fetch(
            `/api/people/${encodeURIComponent(targetName)}/photos/${encodeURIComponent(filename)}`,
            { method: "DELETE" }
          );
          const data = await resp.json().catch(() => ({}));
          lastPeopleSig = "";
          await fetchStatus();
          if (!resp.ok) {
            showToast({ title: "Delete Failed", meta: data.error || "Could not delete photo." });
            return;
          }
          showToast({
            title: "Photo Removed",
            meta: `Removed ${filename}. ${data.remaining_samples ?? ""} sample(s) remaining.`,
            isInfo: true
          });
          if (data.person_deleted) {
            closePersonGallery();
          } else {
            await openPersonGallery(targetName);
          }
        }
      });
    });

    document.getElementById("peopleGrid").addEventListener("click", (e) => {
      const deleteBtn = e.target.closest("button[data-delete-name]");
      if (deleteBtn) {
        const name = deleteBtn.getAttribute("data-delete-name");
        if (!name) return;
        openConfirm({
          title: `Delete "${name}"?`,
          message: "This removes their face embeddings from faces.pkl and deletes all saved photos in registered_faces/. They will immediately be treated as UNAUTHORIZED.",
          confirmLabel: "Delete",
          onConfirm: async () => {
            await fetch(`/api/faces/${encodeURIComponent(name)}`, { method: "DELETE" });
            lastPeopleSig = "";
            fetchStatus();
            showToast({ title: "Person Removed", meta: `"${name}" was removed from registered faces.`, isInfo: true });
          }
        });
        return;
      }

      const addBtn = e.target.closest("button[data-add-photos-name]");
      if (addBtn) {
        const name = addBtn.getAttribute("data-add-photos-name");
        if (name) openRegisterModal(name);
        return;
      }

      const card = e.target.closest(".person-card[data-person-name]");
      if (card) {
        const name = card.getAttribute("data-person-name");
        if (name) openPersonGallery(name);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        lightboxModal.classList.remove("open");
        confirmModal.classList.remove("open");
        if (personGalleryModal.classList.contains("open")) closePersonGallery();
        if (registerModal.classList.contains("open")) closeRegisterModal();
      }
    });

    /* =========================================================================
       Renderers (Alerts Timeline, People Cards & Live Polling)
       ========================================================================= */
    function renderPeople(people) {
      document.getElementById("navPeopleBadge").textContent = people.length;
      const sig = JSON.stringify(people);
      if (sig === lastPeopleSig) return;
      lastPeopleSig = sig;
      const grid = document.getElementById("peopleGrid");
      if (!people.length) {
        grid.innerHTML = '<div class="glass-card empty-state" style="grid-column:1/-1;">No registered people yet. Click "Register person" to add someone.</div>';
        return;
      }
      grid.innerHTML = people.map((p) => {
        const safeName = escapeHtml(p.name);
        const initials = escapeHtml(getInitials(p.name));
        const photoCount = Number(p.photo_count || 0);
        const thumbs = Array.isArray(p.thumbnails) ? p.thumbnails : [];
        const cacheKey = `?v=${encodeURIComponent(String(p.samples || 0))}_${encodeURIComponent(String(photoCount))}`;
        const avatarHtml = p.profile_url
          ? `<img class="person-avatar-img" src="${escapeHtml(p.profile_url)}${cacheKey}" alt="${safeName}" />`
          : `<div class="person-avatar">${initials}</div>`;
        let stripHtml = "";
        if (photoCount > 0 && thumbs.length > 0) {
          const shown = thumbs.slice(0, 5);
          const extra = Math.max(0, photoCount - shown.length);
          stripHtml = `
            <div class="person-thumb-strip">
              ${shown.map((u) => `<img class="person-thumb" src="${escapeHtml(u)}${cacheKey}" alt="${safeName} face" loading="lazy" />`).join("")}
              ${extra > 0 ? `<span class="person-thumb-more">+${extra}</span>` : ""}
            </div>
          `;
        } else {
          stripHtml = '<div class="person-no-photos">No photos saved. Re-register to add photos.</div>';
        }
        return `
          <div class="glass-card person-card" data-person-name="${safeName}">
            <div class="person-card-top">
              <div class="person-card-left">
                ${avatarHtml}
                <div style="min-width:0;">
                  <div class="person-name">${safeName}</div>
                  <div class="person-samples">${p.samples} face sample${p.samples === 1 ? "" : "s"}${photoCount > 0 ? ` · ${photoCount} photo${photoCount === 1 ? "" : "s"}` : ""}</div>
                </div>
              </div>
            </div>
            ${stripHtml}
            <div class="person-card-actions">
              <button class="btn btn-sm" type="button" data-add-photos-name="${safeName}">Add more photos</button>
              <button class="btn btn-danger btn-sm" type="button" data-delete-name="${safeName}">Delete</button>
            </div>
          </div>
        `;
      }).join("");
    }

    function renderAlerts(alerts) {
      latestAlertsCache = alerts;
      const badge = document.getElementById("navAlertsBadge");
      badge.textContent = alerts.length;
      badge.classList.toggle("has-alerts", alerts.length > 0);
      document.getElementById("clearAlertsBtn").disabled = alerts.length === 0;

      const sig = JSON.stringify(alerts);
      if (sig === lastAlertsSig) {
        // Refresh relative timestamps ("x minutes ago") smoothly without rebuilding DOM
        document.querySelectorAll(".alert-rel[data-ts]").forEach((el) => {
          el.textContent = formatRelativeTime(el.getAttribute("data-ts"));
        });
        return;
      }
      lastAlertsSig = sig;

      const container = document.getElementById("alertsTimeline");
      if (!alerts.length) {
        container.innerHTML = '<div class="empty-state">No unauthorized alerts recorded yet.</div>';
        return;
      }
      container.innerHTML = alerts.map((a) => {
        const cnt = Number(a.count || 1);
        const rel = formatRelativeTime(a.timestamp);
        const safeUrl = escapeHtml(a.snapshot_url);
        const safeTime = escapeHtml(a.time);
        return `
          <div class="timeline-item">
            <img class="alert-thumb" src="${safeUrl}" data-snapshot-url="${safeUrl}" data-alert-time="${safeTime}" alt="Alert Snapshot" />
            <div class="alert-body">
              <div class="alert-title">${escapeHtml(a.reason || "Unauthorized person detected")}</div>
              <div class="alert-sub">
                <span class="alert-time">${safeTime}</span>
                <span class="alert-rel" data-ts="${escapeHtml(a.timestamp)}">${escapeHtml(rel)}</span>
              </div>
            </div>
            <span class="alert-count-pill">${cnt} person${cnt === 1 ? "" : "s"}</span>
          </div>
        `;
      }).join("");
    }

    async function fetchStatus() {
      try {
        const resp = await fetch("/api/status");
        if (!resp.ok) return;
        const data = await resp.json();

        const online = Boolean(data.camera_online);
        const alertActive = Boolean(data.alert_active);
        const fpsStr = Number(data.fps || 0).toFixed(1);

        // Top Bar & Sidebar target
        const topPill = document.getElementById("topCamPill");
        topPill.classList.toggle("online", online);
        document.getElementById("topCamPillText").textContent = online ? "Online" : "Offline";
        document.getElementById("sidebarRtspTarget").textContent = data.rtsp_target || "RTSP Stream";
        document.getElementById("offlineRtspTarget").textContent = data.rtsp_target || "Waiting for RTSP video stream";

        // Live View Banner
        const banner = document.getElementById("securityBanner");
        banner.classList.toggle("alert", alertActive);
        document.getElementById("bannerIconSecure").style.display = alertActive ? "none" : "block";
        document.getElementById("bannerIconAlert").style.display = alertActive ? "block" : "none";
        document.getElementById("securityBannerText").textContent = alertActive
          ? "UNAUTHORIZED PERSON DETECTED"
          : "SECURE";
        document.getElementById("securityBannerMeta").textContent = online
          ? (alertActive ? "Unrecognized person in view" : "All detected persons authorized or clear")
          : "Camera disconnected — attempting auto-reconnect";

        // Video Panel & Overlays
        const videoPanel = document.getElementById("videoPanel");
        videoPanel.classList.toggle("offline", !online);
        videoPanel.classList.toggle("is-alert", alertActive);
        const hudLive = document.getElementById("hudLiveBadge");
        hudLive.classList.toggle("offline", !online);
        document.getElementById("hudLiveText").textContent = online ? "LIVE" : "OFFLINE";
        document.getElementById("hudFps").textContent = `${fpsStr} FPS`;

        // KPI Cards
        document.getElementById("kpiAuth").textContent = data.authorized;
        document.getElementById("kpiUnauth").textContent = data.unauthorized;
        document.getElementById("kpiFps").textContent = fpsStr;
        document.getElementById("kpiCam").textContent = online ? "Online" : "Offline";
        const kpiCamCard = document.getElementById("kpiCamCard");
        kpiCamCard.classList.toggle("cam-online", online);
        kpiCamCard.classList.toggle("cam-offline", !online);

        // Settings initialization (never overwrite user input while editing)
        if (!settingsInitialized) {
          settingsInitialized = true;
          const tVal = Number(data.match_threshold ?? 0.363).toFixed(3);
          settingThreshold.value = tVal;
          settingThresholdVal.textContent = tVal;
          settingCooldown.value = Math.round(Number(data.alert_cooldown ?? 10));
          settingSaveUnknown.checked = data.save_unknown_faces !== false;
        }
        const backendLabel = data.face_backend || "sface";
        const marginLabel = Number(data.match_margin ?? 0.05).toFixed(2);
        document.getElementById("settingBackendInfo").textContent = `Backend: ${backendLabel} · Margin: ${marginLabel}`;

        // Registration Modal Live State
        const reg = data.registration || {};
        if (registerModal.classList.contains("open") && awaitingRegCompletion) {
          const captured = Number(reg.captured || 0);
          const total = Number(reg.total || 30);
          if (reg.active) {
            setProgressRing(captured, total, false);
            regLiveStatus.textContent = reg.message || "Capturing samples...";
          } else if (reg.status === "completed") {
            setProgressRing(total, total, true);
            regLiveStatus.textContent = "Registration complete.";
            regSuccessText.textContent = reg.message || `Registered ${reg.name || "person"} successfully!`;
            regSuccessBox.classList.add("visible");
            regSubmitBtn.style.display = "none";
            regCancelBtn.textContent = "Done";
            awaitingRegCompletion = false;
          }
        }

        // Render People & Alerts
        renderPeople(data.registered_people || []);
        const alerts = data.alerts || [];
        renderAlerts(alerts);

        // New Alert Notification (Toast + Beep)
        const newest = alerts.length ? alerts[0] : null;
        const newestId = newest ? newest.id : null;
        if (!initializedAlerts) {
          initializedAlerts = true;
          lastAlertId = newestId;
        } else if (newestId && newestId !== lastAlertId) {
          lastAlertId = newestId;
          playBeep();
          showToast({
            title: "UNAUTHORIZED PERSON DETECTED",
            meta: `${newest.time} · ${newest.count} person${newest.count === 1 ? "" : "s"}`,
            snapshotUrl: newest.snapshot_url
          });
        }
      } catch (err) {
        console.error("Status poll failed:", err);
      }
    }

    fetchStatus();
    setInterval(fetchStatus, 500);
  </script>
</body>
</html>
"""


def create_app(start_engine: bool = True) -> Flask:
    """Create and configure the Flask application and monitoring engine."""
    app = Flask(__name__)
    camera = RTSPCameraStream(RTSP_URL, transport=RTSP_TRANSPORT)
    engine = SecurityMonitorEngine(camera)

    if start_engine:
        camera.start()
        engine.start()

    app.extensions["camera"] = camera
    app.extensions["engine"] = engine

    @app.route("/")
    def index():
        return render_template_string(DASHBOARD_HTML)

    @app.route("/video_feed")
    def video_feed():
        return Response(
            engine.iter_mjpeg(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/status")
    def api_status():
        return jsonify(engine.get_status())

    @app.route("/api/register/start", methods=["POST"])
    def api_register_start():
        payload = request.get_json(silent=True) or {}
        name = str(payload.get("name", ""))
        ok, message = engine.start_registration(name)
        code = 200 if ok else 400
        return jsonify({"ok": ok, "message": message, "error": None if ok else message}), code

    @app.route("/api/register/cancel", methods=["POST"])
    def api_register_cancel():
        engine.cancel_registration()
        return jsonify({"ok": True})

    @app.route("/api/register/upload", methods=["POST"])
    def api_register_upload():
        name = str(request.form.get("name", ""))
        files = request.files.getlist("photos")
        if not files:
            return jsonify({"ok": False, "error": "Please upload 3 to 10 photos."}), 400
        decoded_images: list[tuple[str, np.ndarray]] = []
        for f in files:
            raw_bytes = f.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
            decoded_images.append((f.filename or "photo.jpg", img))
        ok, res = engine.register_from_photos(name, decoded_images)
        return jsonify(res), (200 if ok else 400)

    @app.route("/api/faces/<path:name>", methods=["DELETE"])
    def api_delete_face(name: str):
        deleted = engine.delete_person(name)
        if not deleted:
            return jsonify({"ok": False, "error": "Person not found"}), 404
        return jsonify({"ok": True})

    @app.route("/api/people/<path:name>/photos")
    def api_list_person_photos(name: str):
        ok, payload = engine.get_person_photos(name)
        return jsonify(payload), (200 if ok else 404)

    @app.route("/api/people/<path:name>/photos/<filename>", methods=["DELETE"])
    def api_delete_person_photo(name: str, filename: str):
        status_code, payload = engine.delete_person_photo(name, filename)
        return jsonify(payload), status_code

    @app.route("/registered_faces/<person_folder>/<filename>")
    def serve_registered_face(person_folder: str, filename: str):
        safe_folder = sanitize_person_folder(person_folder)
        if safe_folder != person_folder or "/" in filename or "\\" in filename or ".." in filename:
            return jsonify({"ok": False, "error": "Forbidden"}), 404
        safe_file = os.path.basename(filename)
        if (
            safe_file != filename
            or safe_file == "manifest.json"
            or not safe_file.lower().endswith((".jpg", ".jpeg", ".png"))
        ):
            return jsonify({"ok": False, "error": "Not found"}), 404
        root = os.path.realpath(REGISTERED_FACES_DIR)
        person_dir = os.path.realpath(os.path.join(root, safe_folder))
        if os.path.commonpath([root, person_dir]) != root or not os.path.isdir(person_dir):
            return jsonify({"ok": False, "error": "Not found"}), 404
        target = os.path.realpath(os.path.join(person_dir, safe_file))
        if os.path.commonpath([person_dir, target]) != person_dir or not os.path.isfile(target):
            return jsonify({"ok": False, "error": "Not found"}), 404
        return send_from_directory(person_dir, safe_file)

    @app.route("/api/alerts/clear", methods=["POST"])
    def api_clear_alerts():
        removed = engine.clear_alerts()
        return jsonify({"ok": True, "removed": removed})

    @app.route("/api/alerts/export")
    def api_export_alerts():
        csv_data = engine.export_alerts_csv()
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=security_alerts.csv",
            },
        )

    @app.route("/api/settings", methods=["POST"])
    def api_update_settings():
        payload = request.get_json(silent=True) or {}
        try:
            thresh = (
                float(payload["match_threshold"])
                if "match_threshold" in payload and payload["match_threshold"] is not None
                else None
            )
            cool = (
                float(payload["alert_cooldown"])
                if "alert_cooldown" in payload and payload["alert_cooldown"] is not None
                else None
            )
            save_unk = (
                bool(payload["save_unknown_faces"])
                if "save_unknown_faces" in payload and payload["save_unknown_faces"] is not None
                else None
            )
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid setting value."}), 400
        ok, message = engine.update_settings(
            match_threshold=thresh, alert_cooldown=cool, save_unknown_faces=save_unk
        )
        code = 200 if ok else 400
        return jsonify({"ok": ok, "message": message, "error": None if ok else message}), code

    @app.route("/snapshots/<path:filename>")
    def serve_snapshot(filename: str):
        return send_from_directory(SNAPSHOTS_DIR, filename)

    return app


if __name__ == "__main__":
    flask_app = create_app(start_engine=True)
    logger.info("Starting web UI at http://%s:%d", HOST, PORT)
    flask_app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)
