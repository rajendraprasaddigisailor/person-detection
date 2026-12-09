"""RTSP Person Security Monitoring Web Application.

Uses Flask, OpenCV (FFmpeg TCP/UDP RTSP, YuNet face detection, SFace recognition),
NumPy, and Ultralytics YOLO for real-time authorized/unauthorized person monitoring.
"""

from collections import Counter, deque
import csv
import hashlib
import io
import itertools
import json
import logging
import os
import pickle
import queue
import re
import shutil
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, unquote, urlparse

try:
    from zoneinfo import ZoneInfo

    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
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


def sanitize_wa_text(text: str) -> str:
    """Mask WhatsApp, SMS, and Telegram tokens, IDs, and phone numbers in logs or UI."""
    out = str(text or "")
    for secret in (
        WA_TOKEN,
        WA_PHONE_NUMBER_ID,
        WA_TO,
        FAST2SMS_API_KEY,
        SMS_TO,
        RAW_SMS_TO,
        TELEGRAM_BOT_TOKEN,
        TELEGRAM_CHAT_ID,
    ):
        if secret:
            out = out.replace(secret, "***")
    out = re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", out)
    return re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***", out, flags=re.IGNORECASE)


def is_telegram_configured(token: str | None = None, chat_id: str | None = None) -> bool:
    """Return True only when Telegram Bot Token (non-placeholder) and Chat ID are set."""
    tok = (TELEGRAM_BOT_TOKEN if token is None else token).strip()
    cid = (TELEGRAM_CHAT_ID if chat_id is None else chat_id).strip()
    if not tok or not cid:
        return False
    upper = tok.upper()
    if upper in ("YOUR_NEW_BOT_TOKEN", "YOUR_BOT_TOKEN", "REPLACE_ME") or upper.startswith("YOUR_"):
        return False
    return True


def format_ist_datetime(epoch_ts: float) -> tuple[str, str]:
    """Return (YYYY-MM-DD, HH:MM:SS) formatted strictly in Asia/Kolkata (IST)."""
    dt_ist = datetime.fromtimestamp(float(epoch_ts), tz=IST_TZ)
    return dt_ist.strftime("%Y-%m-%d"), dt_ist.strftime("%H:%M:%S")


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
ALARM_SERVER_SOUND = os.environ.get("ALARM_SERVER_SOUND", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
ALARM_WAV_PATH = os.path.join(BASE_DIR, "alarm.wav")
SERVER_ALARM_FREQS = (800, 1200)
SERVER_ALARM_BEEP_MS = 400
SERVER_ALARM_BEEPS = 6

TELEGRAM_BOT_TOKEN = (
    os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    or os.environ.get("TELEGRAM_TOKEN", "").strip()
)
TELEGRAM_TOKEN = TELEGRAM_BOT_TOKEN
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_COOLDOWN = max(0.0, float(os.environ.get("TELEGRAM_COOLDOWN", "5")))
TELEGRAM_CONNECT_TIMEOUT = max(1.0, float(os.environ.get("TELEGRAM_CONNECT_TIMEOUT", "3.5")))
TELEGRAM_READ_TIMEOUT = max(2.0, float(os.environ.get("TELEGRAM_READ_TIMEOUT", "10.0")))
TELEGRAM_MAX_RETRIES = max(0, int(os.environ.get("TELEGRAM_MAX_RETRIES", "2")))
TG_PRIORITY_ALERT = 0
TG_PRIORITY_NORMAL = 1

# WhatsApp Cloud API (Meta Graph API) configuration
WA_TOKEN = os.environ.get("WA_TOKEN", "").strip()
WA_PHONE_NUMBER_ID = os.environ.get("WA_PHONE_NUMBER_ID", "").strip()
WA_TO = re.sub(r"\D", "", os.environ.get("WA_TO", "").strip())
WA_COOLDOWN = max(0.0, float(os.environ.get("WA_COOLDOWN", "60")))
WA_API_VERSION = os.environ.get("WA_API_VERSION", "v21.0").strip() or "v21.0"
WA_TEMPLATE_NAME = os.environ.get("WA_TEMPLATE_NAME", "").strip()
WA_TEMPLATE_LANG = os.environ.get("WA_TEMPLATE_LANG", "en_US").strip() or "en_US"

# Fast2SMS API configuration (10-digit Indian number)
FAST2SMS_API_KEY = os.environ.get("FAST2SMS_API_KEY", "").strip()
RAW_SMS_TO = os.environ.get("SMS_TO", "").strip()
_sms_digits = re.sub(r"\D", "", RAW_SMS_TO)
if len(_sms_digits) == 12 and _sms_digits.startswith("91"):
    _sms_digits = _sms_digits[2:]
elif len(_sms_digits) == 11 and _sms_digits.startswith("0"):
    _sms_digits = _sms_digits[1:]
SMS_TO = _sms_digits
SMS_COOLDOWN = max(0.0, float(os.environ.get("SMS_COOLDOWN", "120")))

MODELS_DIR = os.path.join(BASE_DIR, "models")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
FACES_PKL_PATH = os.path.join(BASE_DIR, "faces.pkl")
ALERTS_LOG_PATH = os.path.join(SNAPSHOTS_DIR, "alerts.json")
SETTINGS_JSON_PATH = os.path.join(BASE_DIR, "settings.json")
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
        self.telegram_alert_sent = False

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
                return "authorized", self.confirmed_name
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
            return "unauthorized", "UNAUTHORIZED"

        return "identifying", "Identifying..."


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
        self._last_frame_perf = 0.0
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

    def get_latest_frame_with_ts(self) -> tuple[int, np.ndarray | None, bool, float, float]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return (
                self._frame_seq,
                frame,
                self._online,
                self._last_frame_time,
                self._last_frame_perf,
            )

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
                now_perf = time.perf_counter()
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._online = True
                    self._last_frame_time = now
                    self._last_frame_perf = now_perf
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
        self._alarm_server_sound = ALARM_SERVER_SOUND
        self._server_alarm_lock = threading.Lock()
        self._last_server_alarm_time = -1e9
        self._server_alarm_stop = threading.Event()
        self._server_alarm_active = False
        self._server_alarm_gen = 0
        self._wa_lock = threading.Lock()
        self._last_wa_alert_time = 0.0
        wa_ready = self._is_wa_configured()
        self._wa_state = "connected" if wa_ready else "not_configured"
        self._wa_status = "WhatsApp: connected" if wa_ready else "WhatsApp: not configured"
        self._sms_lock = threading.Lock()
        self._last_sms_alert_time = 0.0
        sms_ready = self._is_sms_configured()
        self._sms_state = "connected" if sms_ready else "not_configured"
        self._sms_status = "SMS: connected" if sms_ready else "SMS: not configured"
        self._tg_lock = threading.Lock()
        self._settings_file_lock = threading.Lock()
        self._tg_enabled: bool = self._load_telegram_enabled_setting()
        self._tg_skipped_paused = 0
        self._tg_paused_logged_tracks: deque[int] = deque(maxlen=2000)
        self._tg_queue: queue.PriorityQueue[tuple[int, int, dict[str, object]]] = queue.PriorityQueue(
            maxsize=100
        )
        self._tg_seq = itertools.count()
        self._tg_session_lock = threading.Lock()
        self._tg_session = self._build_tg_session()
        self._tg_alerted_track_ids: deque[int] = deque(maxlen=2000)
        self._tg_worker_thread: threading.Thread | None = None
        self._last_tg_alert_time = 0.0
        self._tg_connected = False
        self._tg_status_text = "Telegram Disconnected"
        self._tg_last_error = (
            "" if is_telegram_configured() else "Bot token or chat ID not configured in .env"
        )
        self._tg_last_alert_time = "--"
        self._tg_total_alerts_sent = 0
        self._tg_last_metrics: dict[str, object] = {
            "last_capture_time": "--",
            "last_sent_time": "--",
            "last_queue_wait_ms": 0.0,
            "last_upload_ms": 0.0,
            "last_total_delay_s": 0.0,
        }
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

    def _load_telegram_enabled_setting(self) -> bool:
        """Load persisted telegram_enabled boolean from settings.json (default True)."""
        with self._settings_file_lock:
            if not os.path.exists(SETTINGS_JSON_PATH):
                return True
            try:
                with open(SETTINGS_JSON_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "telegram_enabled" in data:
                    return bool(data["telegram_enabled"])
            except Exception as exc:
                logger.warning("Could not load settings.json (%s); defaulting telegram_enabled=True", exc)
            return True

    def _save_telegram_enabled_setting(self, enabled: bool) -> None:
        """Persist telegram_enabled safely to settings.json using atomic replace."""
        with self._settings_file_lock:
            data: dict[str, object] = {}
            if os.path.exists(SETTINGS_JSON_PATH):
                try:
                    with open(SETTINGS_JSON_PATH, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                    if isinstance(existing, dict):
                        data = existing
                except Exception:
                    data = {}
            data["telegram_enabled"] = bool(enabled)
            tmp_path = SETTINGS_JSON_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, SETTINGS_JSON_PATH)

    def is_telegram_enabled(self) -> bool:
        with self._tg_lock:
            return bool(self._tg_enabled)

    def _drop_queued_telegram_alerts(self) -> int:
        """Drop all queued unauthorized alert messages (preserve non-alert connectivity checks)."""
        dropped = 0
        kept: list[tuple[int, int, dict[str, object]]] = []
        while True:
            try:
                item = self._tg_queue.get_nowait()
            except queue.Empty:
                break
            self._tg_queue.task_done()
            _, _, job = item
            if isinstance(job, dict) and job.get("kind") == "alert":
                dropped += 1
            else:
                kept.append(item)
        for item in kept:
            try:
                self._tg_queue.put_nowait(item)
            except queue.Full:
                break
        return dropped

    def set_telegram_enabled(self, enabled: bool) -> dict[str, object]:
        """Enable or pause automated Telegram security alerts, persisting to settings.json."""
        new_val = bool(enabled)
        with self._tg_lock:
            self._tg_enabled = new_val
            self._tg_paused_logged_tracks.clear()
        dropped = self._drop_queued_telegram_alerts()
        self._save_telegram_enabled_setting(new_val)
        if not new_val:
            if dropped > 0:
                with self._tg_lock:
                    self._tg_skipped_paused += dropped
            logger.info("Telegram alerts paused (dropped %d queued alert(s))", dropped)
        else:
            logger.info("Telegram alerts resumed")
        return {
            "ok": True,
            "enabled": new_val,
            "dropped_queued": dropped,
            "telegram": self._get_telegram_status_snapshot(),
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        if self._tg_worker_thread is None or not self._tg_worker_thread.is_alive():
            self._tg_worker_thread = threading.Thread(
                target=self._telegram_worker_loop, daemon=True, name="telegram-worker"
            )
            self._tg_worker_thread.start()
        self._thread = threading.Thread(
            target=self._process_loop, daemon=True, name="security-engine"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._tg_worker_thread is not None:
            self._tg_worker_thread.join(timeout=3.0)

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
        alarm_server_sound: bool | None = None,
    ) -> tuple[bool, str]:
        """Update configurable match threshold, cooldown, unknown-face saving, and server alarm."""
        with self._state_lock:
            new_thresh = self._match_threshold
            new_cool = self._alert_cooldown
            new_save = self._save_unknown_faces
            new_server_sound = self._alarm_server_sound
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
            if alarm_server_sound is not None:
                new_server_sound = bool(alarm_server_sound)
            self._match_threshold = new_thresh
            self._alert_cooldown = new_cool
            self._save_unknown_faces = new_save
            self._alarm_server_sound = new_server_sound
        if not new_server_sound:
            self.stop_server_alarm()
        logger.info(
            "Updated settings: match_threshold=%.3f, alert_cooldown=%.1fs, save_unknown_faces=%s, alarm_server_sound=%s",
            new_thresh,
            new_cool,
            new_save,
            new_server_sound,
        )
        return True, "Settings updated."

    def get_status(self) -> dict[str, object]:
        with self._state_lock:
            counters = dict(self._counters)
            alerts = list(self._alerts[:50])
            match_threshold = self._match_threshold
            alert_cooldown = self._alert_cooldown
            save_unknown_faces = self._save_unknown_faces
            alarm_server_sound = self._alarm_server_sound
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
            "alarm_server_sound": alarm_server_sound,
            "face_backend": self.face_backend.name,
            "rtsp_target": mask_rtsp_url(self.camera.rtsp_url),
            "whatsapp": self._get_wa_status_snapshot(),
            "sms": self._get_sms_status_snapshot(),
            "telegram": self._get_telegram_status_snapshot(),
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
        self._enqueue_telegram_alerts(
            unauth_tracks=unauth_tracks or [],
            raw_frame=raw_frame,
            fallback_frame=annotated_frame,
            fallback_snapshot=filepath,
            proc_w=proc_size[0],
            proc_h=proc_size[1],
            capture_wall_ts=ts_epoch,
            capture_perf_ts=time.perf_counter(),
            detect_perf_ts=time.perf_counter(),
        )
        if self._is_wa_configured():
            should_send_wa = False
            with self._wa_lock:
                if (ts_epoch - self._last_wa_alert_time) >= WA_COOLDOWN:
                    self._last_wa_alert_time = ts_epoch
                    should_send_wa = True
            if should_send_wa:
                wa_caption = (
                    f"\U0001F6A8 Unauthorized person detected at "
                    f"{now_dt.strftime('%H:%M:%S')} ({unauthorized_count} person)"
                )
                threading.Thread(
                    target=self._dispatch_whatsapp_photo,
                    args=(filepath, wa_caption),
                    daemon=True,
                    name="whatsapp-alert",
                ).start()
            else:
                logger.debug("WhatsApp alert skipped during WA_COOLDOWN (%.0fs)", WA_COOLDOWN)
        if self._is_sms_configured():
            should_send_sms = False
            with self._sms_lock:
                if (ts_epoch - self._last_sms_alert_time) >= SMS_COOLDOWN:
                    self._last_sms_alert_time = ts_epoch
                    should_send_sms = True
            if should_send_sms:
                sms_msg = (
                    f"ALERT: Unauthorized person detected at "
                    f"{now_dt.strftime('%H:%M:%S')} ({unauthorized_count} person)"
                )[:160]
                threading.Thread(
                    target=self._dispatch_sms_alert,
                    args=(sms_msg,),
                    daemon=True,
                    name="sms-alert",
                ).start()
            else:
                logger.debug("SMS alert skipped during SMS_COOLDOWN (%.0fs)", SMS_COOLDOWN)

    def _play_server_beep(self, respect_cooldown: bool = True) -> None:
        """Play loud two-tone Windows horn alarm (or alarm.wav) asynchronously without blocking."""
        with self._state_lock:
            server_sound_enabled = self._alarm_server_sound
            cooldown = self._alert_cooldown
        if not server_sound_enabled or winsound is None:
            return

        with self._server_alarm_lock:
            now_mono = time.monotonic()
            if respect_cooldown and (now_mono - self._last_server_alarm_time) < cooldown:
                logger.debug("Server alarm skipped during alert cooldown (%.1fs)", cooldown)
                return
            if self._server_alarm_active and respect_cooldown:
                return
            if respect_cooldown:
                self._last_server_alarm_time = now_mono
            self._server_alarm_stop.clear()
            self._server_alarm_active = True
            self._server_alarm_gen += 1
            my_gen = self._server_alarm_gen

        try:
            if os.path.isfile(ALARM_WAV_PATH):
                flags = winsound.SND_FILENAME | getattr(winsound, "SND_ASYNC", 1)
                winsound.PlaySound(ALARM_WAV_PATH, flags)
            else:
                for idx in range(SERVER_ALARM_BEEPS):
                    if (
                        self._server_alarm_stop.is_set()
                        or self._stop_event.is_set()
                        or self._server_alarm_gen != my_gen
                    ):
                        break
                    freq = SERVER_ALARM_FREQS[idx % len(SERVER_ALARM_FREQS)]
                    winsound.Beep(freq, SERVER_ALARM_BEEP_MS)
        except Exception as exc:
            logger.debug("Server alarm unavailable: %s", exc)
        finally:
            with self._server_alarm_lock:
                if self._server_alarm_gen == my_gen:
                    self._server_alarm_active = False

    def stop_server_alarm(self) -> None:
        """Silence any active Windows server alarm immediately."""
        with self._server_alarm_lock:
            self._server_alarm_gen += 1
            self._server_alarm_active = False
        self._server_alarm_stop.set()
        if winsound is not None:
            try:
                winsound.PlaySound(None, getattr(winsound, "SND_PURGE", 64))
            except Exception as exc:
                logger.debug("Could not purge winsound PlaySound: %s", exc)

    def trigger_test_server_alarm(self) -> tuple[bool, str]:
        """Trigger server alarm once in a background thread for manual testing."""
        with self._state_lock:
            enabled = self._alarm_server_sound
        if not enabled:
            return False, "Server alarm sound is turned off (ALARM_SERVER_SOUND=false)."
        if winsound is None:
            return False, "winsound is unavailable on this OS."
        self.stop_server_alarm()
        threading.Thread(
            target=self._play_server_beep,
            kwargs={"respect_cooldown": False},
            daemon=True,
            name="server-alarm-test",
        ).start()
        return True, "Server two-tone alarm triggered."

    @staticmethod
    def _build_tg_session() -> requests.Session:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        return sess

    def _reset_tg_session(self) -> requests.Session:
        with self._tg_session_lock:
            try:
                self._tg_session.close()
            except Exception:
                pass
            self._tg_session = self._build_tg_session()
            return self._tg_session

    def _get_tg_session(self) -> requests.Session:
        with self._tg_session_lock:
            return self._tg_session

    def _put_tg_job(self, priority: int, job: dict[str, object]) -> bool:
        item = (priority, next(self._tg_seq), job)
        try:
            self._tg_queue.put_nowait(item)
            return True
        except queue.Full:
            logger.warning("Telegram PriorityQueue full (%d); failed to enqueue job", self._tg_queue.qsize())
            return False

    def _telegram_worker_loop(self) -> None:
        """Dedicated background worker consuming prioritized Telegram jobs."""
        if is_telegram_configured():
            self._put_tg_job(TG_PRIORITY_NORMAL, {"kind": "check"})
        else:
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = "Bot token or chat ID not configured in .env"

        while not self._stop_event.is_set() or not self._tg_queue.empty():
            try:
                _, _, job = self._tg_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process_telegram_job(job)
            except Exception as exc:
                safe_err = sanitize_wa_text(str(exc)) or type(exc).__name__
                logger.warning("Unexpected error in Telegram worker: %s", safe_err)
            finally:
                self._tg_queue.task_done()

    def _check_telegram_connectivity(self) -> tuple[bool, str]:
        """Verify Telegram Bot API connectivity via keep-alive HTTPS getMe."""
        if not is_telegram_configured():
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = "Bot token or chat ID not configured in .env"
            return False, "Telegram Disconnected"
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getMe"
        try:
            resp = self._get_tg_session().get(
                url, timeout=(TELEGRAM_CONNECT_TIMEOUT, TELEGRAM_READ_TIMEOUT)
            )
            data = resp.json() if resp.content else {}
            if resp.ok and isinstance(data, dict) and data.get("ok") is True:
                with self._tg_lock:
                    self._tg_connected = True
                    self._tg_status_text = "Telegram Connected"
                    self._tg_last_error = ""
                bot_user = ""
                res = data.get("result")
                if isinstance(res, dict) and res.get("username"):
                    bot_user = str(res["username"])
                logger.info(
                    "Telegram API connected successfully%s",
                    f" (@{bot_user})" if bot_user else "",
                )
                return True, "Telegram Connected"
            desc = ""
            if isinstance(data, dict) and data.get("description"):
                desc = sanitize_wa_text(str(data["description"]))
            reason = desc or f"HTTP {resp.status_code}"
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = reason
            logger.warning("Telegram connectivity check failed: %s", reason)
            return False, f"Telegram Disconnected ({reason})"
        except Exception as exc:
            self._reset_tg_session()
            reason = sanitize_wa_text(str(exc)) or type(exc).__name__
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = reason
            logger.warning("Telegram connectivity check error: %s", reason)
            return False, f"Telegram Disconnected ({reason})"

    @staticmethod
    def _crop_person_for_telegram(
        raw_frame: np.ndarray | None,
        fallback_frame: np.ndarray | None,
        proc_box: tuple[int, int, int, int],
        proc_w: int,
        proc_h: int,
        track_id: int,
        stamp: str,
        fallback_snapshot: str,
    ) -> tuple[str, bytes | None]:
        """Crop the detected unauthorized person bounding box, save once, and return JPEG bytes."""
        target_img: np.ndarray | None = None
        if raw_frame is not None and raw_frame.size > 0:
            full_h, full_w = raw_frame.shape[:2]
            sx = full_w / float(max(1, proc_w))
            sy = full_h / float(max(1, proc_h))
            px1, py1, px2, py2 = proc_box
            fx1 = int(round(px1 * sx))
            fy1 = int(round(py1 * sy))
            fx2 = int(round(px2 * sx))
            fy2 = int(round(py2 * sy))
            bw = max(1, fx2 - fx1)
            bh = max(1, fy2 - fy1)
            pad_x = int(0.10 * bw)
            pad_y = int(0.10 * bh)
            cx1 = max(0, fx1 - pad_x)
            cy1 = max(0, fy1 - pad_y)
            cx2 = min(full_w, fx2 + pad_x)
            cy2 = min(full_h, fy2 + pad_y)
            if (cx2 - cx1) >= 20 and (cy2 - cy1) >= 20:
                crop = raw_frame[cy1:cy2, cx1:cx2]
                if crop.size > 0:
                    target_img = crop
            if target_img is None:
                target_img = raw_frame
        elif fallback_frame is not None and fallback_frame.size > 0:
            target_img = fallback_frame

        if target_img is not None:
            ok_enc, buf = cv2.imencode(".jpg", target_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                jpg_bytes = buf.tobytes()
                os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
                out_path = os.path.join(SNAPSHOTS_DIR, f"telegram_{stamp}_t{track_id}.jpg")
                try:
                    with open(out_path, "wb") as f:
                        f.write(jpg_bytes)
                    return out_path, jpg_bytes
                except OSError as exc:
                    logger.warning("Could not write snapshot %s: %s", os.path.basename(out_path), exc)
                    return os.path.basename(out_path), jpg_bytes

        if fallback_snapshot and os.path.isfile(fallback_snapshot):
            try:
                with open(fallback_snapshot, "rb") as f:
                    return fallback_snapshot, f.read()
            except OSError:
                return fallback_snapshot, None
        return "", None

    def _enqueue_telegram_alerts(
        self,
        unauth_tracks: list[PersonTrack],
        raw_frame: np.ndarray | None,
        fallback_frame: np.ndarray | None,
        fallback_snapshot: str,
        proc_w: int,
        proc_h: int,
        capture_wall_ts: float,
        capture_perf_ts: float,
        detect_perf_ts: float,
    ) -> None:
        """Capture photo immediately and enqueue high-priority Telegram alerts (one per track)."""
        if not is_telegram_configured() or not unauth_tracks:
            return
        with self._tg_lock:
            if not self._tg_enabled:
                new_paused_tracks = [
                    trk
                    for trk in unauth_tracks
                    if trk.track_id not in self._tg_paused_logged_tracks
                    and (not trk.telegram_alert_sent)
                    and (trk.track_id not in self._tg_alerted_track_ids)
                ]
                for trk in new_paused_tracks:
                    self._tg_paused_logged_tracks.append(trk.track_id)
                    self._tg_skipped_paused += 1
                    logger.info("Telegram paused, alert not sent")
                return
            pending = [
                trk
                for trk in unauth_tracks
                if (not trk.telegram_alert_sent) and (trk.track_id not in self._tg_alerted_track_ids)
            ]
            if not pending:
                return
            now_wall = time.time()
            if (now_wall - self._last_tg_alert_time) < TELEGRAM_COOLDOWN:
                logger.debug(
                    "Telegram alert skipped during TELEGRAM_COOLDOWN (%.1fs)",
                    TELEGRAM_COOLDOWN,
                )
                return
            self._last_tg_alert_time = now_wall

        cap_wall = float(capture_wall_ts) if capture_wall_ts > 0.0 else now_wall
        cap_perf = float(capture_perf_ts) if capture_perf_ts > 0.0 else float(detect_perf_ts)
        cap_dt_ist = datetime.fromtimestamp(cap_wall, tz=IST_TZ)
        stamp = cap_dt_ist.strftime("%Y%m%d_%H%M%S_%f")[:-3]

        for trk in pending:
            snap_path, jpg_bytes = self._crop_person_for_telegram(
                raw_frame,
                fallback_frame,
                trk.bbox,
                proc_w,
                proc_h,
                trk.track_id,
                stamp,
                fallback_snapshot,
            )
            if not snap_path or jpg_bytes is None:
                continue
            photo_captured_perf = time.perf_counter()
            queue_inserted_perf = time.perf_counter()
            job: dict[str, object] = {
                "kind": "alert",
                "snapshot_path": snap_path,
                "photo_bytes": jpg_bytes,
                "track_id": trk.track_id,
                "capture_wall_ts": cap_wall,
                "capture_perf_ts": cap_perf,
                "detect_perf_ts": detect_perf_ts,
                "photo_perf_ts": photo_captured_perf,
                "enqueue_perf_ts": queue_inserted_perf,
            }
            if self._put_tg_job(TG_PRIORITY_ALERT, job):
                trk.telegram_alert_sent = True
                with self._tg_lock:
                    self._tg_alerted_track_ids.append(trk.track_id)

    def _process_telegram_job(self, job: dict[str, object]) -> tuple[bool, str]:
        if job.get("kind") == "check":
            return self._check_telegram_connectivity()

        if not self.is_telegram_enabled():
            extra_dropped = self._drop_queued_telegram_alerts()
            with self._tg_lock:
                self._tg_skipped_paused += 1 + extra_dropped
            logger.info("Telegram paused, alert not sent")
            return False, "Telegram paused"

        worker_start_perf = time.perf_counter()
        snapshot_path = str(job.get("snapshot_path", ""))
        photo_bytes = job.get("photo_bytes")
        track_id = job.get("track_id", "")
        cap_wall = float(job.get("capture_wall_ts", time.time()))
        cap_perf = float(job.get("capture_perf_ts", worker_start_perf))
        detect_perf = float(job.get("detect_perf_ts", cap_perf))
        photo_perf = float(job.get("photo_perf_ts", detect_perf))
        enqueue_perf = float(job.get("enqueue_perf_ts", photo_perf))

        return self._send_telegram_photo(
            snapshot_path=snapshot_path,
            photo_bytes=photo_bytes if isinstance(photo_bytes, (bytes, bytearray)) else None,
            track_id=track_id,
            capture_wall_ts=cap_wall,
            capture_perf_ts=cap_perf,
            detect_perf_ts=detect_perf,
            photo_perf_ts=photo_perf,
            enqueue_perf_ts=enqueue_perf,
            worker_start_perf_ts=worker_start_perf,
        )

    @staticmethod
    def _build_telegram_alert_caption(
        track_id: object,
        capture_wall_ts: float,
        sent_wall_ts: float,
        elapsed_seconds: float,
    ) -> str:
        cap_date, cap_time = format_ist_datetime(capture_wall_ts)
        _, sent_time = format_ist_datetime(sent_wall_ts)
        return (
            "\U0001F6A8 OFFICE SECURITY ALERT\n\n"
            "\u26A0\uFE0F UNAUTHORIZED PERSON DETECTED!\n\n"
            f"\U0001F4C5 Capture Date: {cap_date}\n"
            f"\U0001F552 Capture Time: {cap_time} (IST)\n"
            f"\U0001F4E4 Telegram Sent Time: {sent_time} (IST)\n"
            f"\u23F1\uFE0F Alert Processing Delay: {max(0.0, elapsed_seconds):.2f}s\n"
            f"\U0001F194 Tracking ID: {track_id}\n\n"
            "\U0001F4F7 Actual captured person photo attached."
        )

    def _send_telegram_photo(
        self,
        snapshot_path: str,
        caption: str | None = None,
        photo_bytes: bytes | bytearray | None = None,
        track_id: object = "",
        capture_wall_ts: float | None = None,
        capture_perf_ts: float | None = None,
        detect_perf_ts: float | None = None,
        photo_perf_ts: float | None = None,
        enqueue_perf_ts: float | None = None,
        worker_start_perf_ts: float | None = None,
        allow_when_paused: bool = False,
    ) -> tuple[bool, str]:
        if not allow_when_paused and not self.is_telegram_enabled():
            with self._tg_lock:
                self._tg_skipped_paused += 1
            logger.info("Telegram paused, alert not sent")
            return False, "Telegram paused"
        if not is_telegram_configured():
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = "Bot token or chat ID not configured in .env"
            return False, "Telegram Disconnected"

        if photo_bytes is None:
            try:
                with open(snapshot_path, "rb") as f:
                    photo_bytes = f.read()
            except OSError as exc:
                reason = sanitize_wa_text(str(exc)) or type(exc).__name__
                logger.warning("Could not read Telegram photo %s: %s", snapshot_path, reason)
                return False, reason

        now_wall = time.time()
        now_perf = time.perf_counter()
        cap_wall = capture_wall_ts if capture_wall_ts is not None else now_wall
        cap_perf = capture_perf_ts if capture_perf_ts is not None else now_perf
        w_start_perf = worker_start_perf_ts if worker_start_perf_ts is not None else now_perf
        enq_perf = enqueue_perf_ts if enqueue_perf_ts is not None else w_start_perf
        det_perf = detect_perf_ts if detect_perf_ts is not None else cap_perf
        pho_perf = photo_perf_ts if photo_perf_ts is not None else det_perf

        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        snap_name = os.path.basename(snapshot_path) or "alert.jpg"
        last_reason = "Unknown Telegram error"

        for attempt in range(TELEGRAM_MAX_RETRIES + 1):
            api_req_wall = time.time()
            api_req_perf = time.perf_counter()
            msg_caption = (
                caption
                if caption is not None
                else self._build_telegram_alert_caption(
                    track_id=track_id,
                    capture_wall_ts=cap_wall,
                    sent_wall_ts=api_req_wall,
                    elapsed_seconds=api_req_perf - cap_perf,
                )
            )
            sess = self._get_tg_session()
            try:
                resp = sess.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": msg_caption},
                    files={"photo": (snap_name, bytes(photo_bytes), "image/jpeg")},
                    timeout=(TELEGRAM_CONNECT_TIMEOUT, TELEGRAM_READ_TIMEOUT),
                )
                delivery_perf = time.perf_counter()
                delivery_wall = time.time()
                data = resp.json() if resp.content else {}

                if resp.ok and isinstance(data, dict) and data.get("ok") is True:
                    cap_date, cap_time = format_ist_datetime(cap_wall)
                    _, sent_time = format_ist_datetime(delivery_wall)
                    capture_ms = max(0.0, (pho_perf - det_perf) * 1000.0)
                    queue_wait_ms = max(0.0, (w_start_perf - enq_perf) * 1000.0)
                    upload_ms = max(0.0, (delivery_perf - api_req_perf) * 1000.0)
                    total_delay_s = max(0.0, delivery_perf - cap_perf)
                    q_depth = self._tg_queue.qsize()

                    with self._tg_lock:
                        self._tg_connected = True
                        self._tg_status_text = "Telegram Connected"
                        self._tg_last_error = ""
                        self._tg_last_alert_time = f"{cap_date} {cap_time}"
                        self._tg_total_alerts_sent += 1
                        self._tg_last_metrics = {
                            "last_capture_time": f"{cap_date} {cap_time} IST",
                            "last_sent_time": f"{sent_time} IST",
                            "last_queue_wait_ms": round(queue_wait_ms, 1),
                            "last_upload_ms": round(upload_ms, 1),
                            "last_total_delay_s": round(total_delay_s, 3),
                        }

                    logger.info(
                        "Telegram alert delivered (track_id=%s, snapshot=%s, cap_ist=%s, sent_ist=%s, "
                        "capture_ms=%.1f, queue_wait_ms=%.1f, upload_ms=%.1f, total_delay_s=%.2f, queue_depth=%d)",
                        track_id,
                        snap_name,
                        cap_time,
                        sent_time,
                        capture_ms,
                        queue_wait_ms,
                        upload_ms,
                        total_delay_s,
                        q_depth,
                    )
                    return True, "Telegram Connected"

                desc = ""
                if isinstance(data, dict) and data.get("description"):
                    desc = sanitize_wa_text(str(data["description"]))
                last_reason = desc or f"HTTP {resp.status_code}"
                retryable = resp.status_code in (429, 500, 502, 503, 504)
                logger.warning(
                    "Telegram sendPhoto error (attempt %d/%d, track_id=%s): %s",
                    attempt + 1,
                    TELEGRAM_MAX_RETRIES + 1,
                    track_id,
                    last_reason,
                )
                if retryable and attempt < TELEGRAM_MAX_RETRIES:
                    backoff = 0.4 * (2**attempt)
                    self._stop_event.wait(backoff)
                    continue
                break
            except Exception as exc:
                self._reset_tg_session()
                last_reason = sanitize_wa_text(str(exc)) or type(exc).__name__
                logger.warning(
                    "Telegram sendPhoto exception (attempt %d/%d, track_id=%s): %s",
                    attempt + 1,
                    TELEGRAM_MAX_RETRIES + 1,
                    track_id,
                    last_reason,
                )
                if attempt < TELEGRAM_MAX_RETRIES:
                    backoff = 0.4 * (2**attempt)
                    self._stop_event.wait(backoff)
                    continue
                break

        with self._tg_lock:
            self._tg_connected = False
            self._tg_status_text = "Telegram Disconnected"
            self._tg_last_error = last_reason
        return False, last_reason

    def _get_telegram_status_snapshot(self) -> dict[str, object]:
        configured = is_telegram_configured()
        with self._tg_lock:
            connected = bool(configured and self._tg_connected)
            enabled = bool(self._tg_enabled)
            return {
                "configured": configured,
                "connected": connected,
                "enabled": enabled,
                "paused": not enabled,
                "state": "connected" if connected else "disconnected",
                "status": "Telegram Connected" if connected else "Telegram Disconnected",
                "error": self._tg_last_error if configured else "Not configured",
                "last_alert_time": self._tg_last_alert_time,
                "total_alerts_sent": self._tg_total_alerts_sent,
                "skipped_paused": self._tg_skipped_paused,
                "queue_depth": self._tg_queue.qsize(),
                **self._tg_last_metrics,
            }

    def send_test_telegram(self) -> tuple[int, dict[str, object]]:
        if not is_telegram_configured():
            with self._tg_lock:
                self._tg_connected = False
                self._tg_status_text = "Telegram Disconnected"
                self._tg_last_error = "Bot token or chat ID not configured in .env"
            return 400, {
                "ok": False,
                "status": "Telegram Disconnected",
                "error": "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env and restart.",
            }
        ok_conn, conn_status = self._check_telegram_connectivity()
        if not ok_conn:
            return 502, {"ok": False, "status": "Telegram Disconnected", "error": conn_status}
        paused_now = not self.is_telegram_enabled()
        mode_line = (
            "Mode: MANUAL TEST (Auto-alerts are currently PAUSED)"
            if paused_now
            else "Mode: MANUAL TEST (Auto-alerts ON)"
        )
        test_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        msg_body = (
            "\u2705 OFFICE SECURITY SYSTEM (Manual Test)\n"
            "Telegram connection successful!\n"
            "Bot: @prasad4563_bot\n"
            f"{mode_line}\n"
            "Status: TEST SUCCESSFUL"
        )
        try:
            resp = self._get_tg_session().post(
                test_url,
                data={"chat_id": TELEGRAM_CHAT_ID, "text": msg_body},
                timeout=(TELEGRAM_CONNECT_TIMEOUT, TELEGRAM_READ_TIMEOUT),
            )
            data = resp.json() if resp.content else {}
            if not (resp.ok and isinstance(data, dict) and data.get("ok") is True):
                desc = sanitize_wa_text(str(data.get("description", ""))) if isinstance(data, dict) else ""
                reason = desc or f"HTTP {resp.status_code}"
                with self._tg_lock:
                    self._tg_connected = False
                    self._tg_last_error = reason
                return 502, {"ok": False, "status": "Telegram Disconnected", "error": reason}
            latest_snap = self._latest_snapshot_path()
            if latest_snap:
                now_wall = time.time()
                now_perf = time.perf_counter()
                cap_d, cap_t = format_ist_datetime(now_wall)
                ok_photo, photo_reason = self._send_telegram_photo(
                    snapshot_path=latest_snap,
                    caption=(
                        "\U0001F4F7 Office Security Camera - Manual Test Snapshot\n"
                        f"\U0001F552 Capture Time: {cap_d} {cap_t} (IST)\n"
                        f"{mode_line}"
                    ),
                    track_id="MANUAL-TEST",
                    capture_wall_ts=now_wall,
                    capture_perf_ts=now_perf,
                    detect_perf_ts=now_perf,
                    photo_perf_ts=now_perf,
                    enqueue_perf_ts=now_perf,
                    worker_start_perf_ts=now_perf,
                    allow_when_paused=True,
                )
                if not ok_photo:
                    return 502, {
                        "ok": False,
                        "status": "Telegram Disconnected",
                        "error": f"Manual test text sent, snapshot upload failed: {photo_reason}",
                    }
            return 200, {
                "ok": True,
                "manual_test": True,
                "telegram_enabled": not paused_now,
                "status": "Telegram Connected",
                "message": (
                    "Manual test Telegram delivered (auto-alerts are currently PAUSED)."
                    if paused_now
                    else "Manual test Telegram alert delivered successfully."
                ),
            }
        except Exception as exc:
            self._reset_tg_session()
            reason = sanitize_wa_text(str(exc)) or type(exc).__name__
            with self._tg_lock:
                self._tg_connected = False
                self._tg_last_error = reason
            return 502, {"ok": False, "status": "Telegram Disconnected", "error": reason}

    @staticmethod
    def _is_wa_configured() -> bool:
        return bool(WA_TOKEN and WA_PHONE_NUMBER_ID and WA_TO)

    @staticmethod
    def _is_sms_configured() -> bool:
        return bool(FAST2SMS_API_KEY and SMS_TO)

    def _set_channel_status(self, lock: threading.Lock, prefix: str, state: str, status_text: str) -> None:
        with lock:
            setattr(self, f"_{prefix}_state", state)
            setattr(self, f"_{prefix}_status", status_text)

    def _get_channel_status_snapshot(
        self,
        configured: bool,
        lock: threading.Lock,
        prefix: str,
        label: str,
    ) -> dict[str, object]:
        with lock:
            if not configured:
                return {
                    "configured": False,
                    "state": "not_configured",
                    "status": f"{label}: not configured",
                }
            cur_state = getattr(self, f"_{prefix}_state")
            cur_status = getattr(self, f"_{prefix}_status")
            if cur_state == "not_configured":
                return {
                    "configured": True,
                    "state": "connected",
                    "status": f"{label}: connected",
                }
            return {
                "configured": True,
                "state": cur_state,
                "status": cur_status,
            }

    def _set_wa_status(self, state: str, status_text: str) -> None:
        self._set_channel_status(self._wa_lock, "wa", state, status_text)

    def _get_wa_status_snapshot(self) -> dict[str, object]:
        return self._get_channel_status_snapshot(
            self._is_wa_configured(), self._wa_lock, "wa", "WhatsApp"
        )

    def _set_sms_status(self, state: str, status_text: str) -> None:
        self._set_channel_status(self._sms_lock, "sms", state, status_text)

    def _get_sms_status_snapshot(self) -> dict[str, object]:
        return self._get_channel_status_snapshot(
            self._is_sms_configured(), self._sms_lock, "sms", "SMS"
        )

    @staticmethod
    def _parse_wa_api_error(resp: requests.Response) -> tuple[int | None, str, str]:
        code: int | None = None
        msg = f"HTTP {resp.status_code}"
        try:
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                err = payload["error"]
                raw_code = err.get("code")
                if isinstance(raw_code, int):
                    code = raw_code
                err_data = err.get("error_data") if isinstance(err.get("error_data"), dict) else {}
                raw_msg = err_data.get("details") or err.get("message") or msg
                msg = str(raw_msg)
        except Exception:
            if resp.text:
                msg = resp.text[:200]
        safe_msg = sanitize_wa_text(msg).strip() or f"HTTP {resp.status_code}"
        if len(safe_msg) > 180:
            safe_msg = safe_msg[:177] + "..."
        if code == 190:
            ui_status = "WhatsApp: token expired"
        elif code == 131047:
            ui_status = "WhatsApp: send 'hi' to the bot number to reopen the 24h window"
        else:
            code_part = f" (code {code})" if code is not None else ""
            ui_status = f"WhatsApp: error: {safe_msg}{code_part}"
        return code, safe_msg, ui_status

    def _wa_post_message(self, payload: dict[str, object]) -> tuple[bool, int | None, str, str]:
        url = f"https://graph.facebook.com/{WA_API_VERSION}/{WA_PHONE_NUMBER_ID}/messages"
        headers = {
            "Authorization": f"Bearer {WA_TOKEN}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        if resp.ok:
            return True, None, "", "WhatsApp: connected"
        code, safe_msg, ui_status = self._parse_wa_api_error(resp)
        return False, code, safe_msg, ui_status

    def _wa_send_template_fallback(self, media_id: str | None) -> tuple[bool, str]:
        if not (WA_TEMPLATE_NAME and WA_TEMPLATE_LANG):
            return False, ""
        tpl_payload: dict[str, object] = {
            "messaging_product": "whatsapp",
            "to": WA_TO,
            "type": "template",
            "template": {
                "name": WA_TEMPLATE_NAME,
                "language": {"code": WA_TEMPLATE_LANG},
            },
        }
        if media_id:
            tpl_payload["template"]["components"] = [  # type: ignore[index]
                {
                    "type": "header",
                    "parameters": [
                        {"type": "image", "image": {"id": media_id}},
                    ],
                }
            ]
        ok, code, safe_msg, ui_status = self._wa_post_message(tpl_payload)
        if ok:
            logger.info("WhatsApp template alert '%s' sent successfully", WA_TEMPLATE_NAME)
            return True, "WhatsApp: connected"
        logger.warning("WhatsApp template fallback failed (code=%s): %s", code, safe_msg)
        return False, ui_status

    def _wa_upload_media(self, snapshot_path: str) -> tuple[bool, str, str]:
        media_url = f"https://graph.facebook.com/{WA_API_VERSION}/{WA_PHONE_NUMBER_ID}/media"
        headers = {"Authorization": f"Bearer {WA_TOKEN}"}
        with open(snapshot_path, "rb") as photo:
            resp = requests.post(
                media_url,
                headers=headers,
                data={"messaging_product": "whatsapp"},
                files={"file": (os.path.basename(snapshot_path), photo, "image/jpeg")},
                timeout=15,
            )
        if not resp.ok:
            code, safe_msg, ui_status = self._parse_wa_api_error(resp)
            logger.warning("WhatsApp media upload failed (code=%s): %s", code, safe_msg)
            return False, "", ui_status
        body = resp.json()
        media_id = str(body.get("id", "")).strip() if isinstance(body, dict) else ""
        if not media_id:
            return False, "", "WhatsApp: error: Missing media id from upload response"
        return True, media_id, ""

    def _wa_send_with_fallback(
        self,
        msg_payload: dict[str, object],
        template_media_id: str | None,
        success_mode: str,
        success_log: str,
    ) -> tuple[bool, str, str]:
        ok_msg, code, safe_msg, msg_status = self._wa_post_message(msg_payload)
        if ok_msg:
            self._set_wa_status("connected", "WhatsApp: connected")
            logger.info("%s", success_log)
            return True, success_mode, "WhatsApp: connected"

        logger.warning("WhatsApp message failed (code=%s): %s", code, safe_msg)
        if WA_TEMPLATE_NAME and WA_TEMPLATE_LANG and code != 190:
            ok_tpl, tpl_status = self._wa_send_template_fallback(template_media_id)
            if ok_tpl:
                self._set_wa_status("connected", "WhatsApp: connected")
                return True, "template", "WhatsApp: connected"
            if tpl_status:
                msg_status = tpl_status
        self._set_wa_status("error", msg_status)
        return False, "error", msg_status

    def _dispatch_whatsapp_photo(self, snapshot_path: str, caption: str) -> tuple[bool, str, str]:
        if not self._is_wa_configured():
            self._set_wa_status("not_configured", "WhatsApp: not configured")
            return False, "error", "WhatsApp: not configured"
        try:
            ok_up, media_id, up_status = self._wa_upload_media(snapshot_path)
            if not ok_up:
                self._set_wa_status("error", up_status)
                return False, "error", up_status

            msg_payload: dict[str, object] = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": WA_TO,
                "type": "image",
                "image": {
                    "id": media_id,
                    "caption": caption,
                },
            }
            return self._wa_send_with_fallback(
                msg_payload, media_id, "image", "WhatsApp photo alert sent successfully"
            )
        except Exception as exc:
            safe_exc = sanitize_wa_text(str(exc)) or type(exc).__name__
            err_status = f"WhatsApp: error: {safe_exc}"
            logger.warning("WhatsApp photo alert exception: %s", safe_exc)
            self._set_wa_status("error", err_status)
            return False, "error", err_status

    def _dispatch_whatsapp_text(self, body: str) -> tuple[bool, str, str]:
        if not self._is_wa_configured():
            self._set_wa_status("not_configured", "WhatsApp: not configured")
            return False, "error", "WhatsApp: not configured"
        try:
            payload: dict[str, object] = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": WA_TO,
                "type": "text",
                "text": {"body": body},
            }
            return self._wa_send_with_fallback(
                payload, None, "text", "WhatsApp test text message sent successfully"
            )
        except Exception as exc:
            safe_exc = sanitize_wa_text(str(exc)) or type(exc).__name__
            err_status = f"WhatsApp: error: {safe_exc}"
            logger.warning("WhatsApp text alert exception: %s", safe_exc)
            self._set_wa_status("error", err_status)
            return False, "error", err_status

    def _latest_snapshot_path(self) -> str | None:
        with self._state_lock:
            alerts_copy = list(self._alerts)
        for item in alerts_copy:
            fname = os.path.basename(str(item.get("filename", "")))
            if not fname:
                continue
            fpath = os.path.join(SNAPSHOTS_DIR, fname)
            if os.path.isfile(fpath):
                return fpath
        return None

    def send_test_whatsapp(self) -> tuple[int, dict[str, object]]:
        if not self._is_wa_configured():
            self._set_wa_status("not_configured", "WhatsApp: not configured")
            return 400, {
                "ok": False,
                "status": "WhatsApp: not configured",
                "error": "Set WA_TOKEN, WA_PHONE_NUMBER_ID, and WA_TO in .env or environment variables.",
            }
        latest_snap = self._latest_snapshot_path()
        now_hms = datetime.now().strftime("%H:%M:%S")
        if latest_snap:
            caption = f"\U0001F514 Security Monitor test snapshot at {now_hms}"
            ok, mode, status_text = self._dispatch_whatsapp_photo(latest_snap, caption)
            if ok:
                return 200, {
                    "ok": True,
                    "mode": mode,
                    "status": status_text,
                    "message": "Test WhatsApp photo alert sent.",
                }
            return 502, {"ok": False, "status": status_text, "error": status_text}

        body = f"\U0001F514 Security Monitor test WhatsApp alert at {now_hms} (no snapshot saved yet)."
        ok, mode, status_text = self._dispatch_whatsapp_text(body)
        if ok:
            return 200, {
                "ok": True,
                "mode": mode,
                "status": status_text,
                "message": "Test WhatsApp message sent.",
            }
        return 502, {"ok": False, "status": status_text, "error": status_text}

    def _dispatch_sms_alert(self, message: str) -> tuple[bool, str]:
        if not self._is_sms_configured():
            self._set_sms_status("not_configured", "SMS: not configured")
            return False, "SMS: not configured"
        if len(SMS_TO) != 10 or not SMS_TO.isdigit():
            err_status = "SMS: error: SMS_TO must be a 10-digit Indian number"
            logger.warning("Fast2SMS configuration error: SMS_TO must be a 10-digit Indian number")
            self._set_sms_status("error", err_status)
            return False, err_status

        clean_message = str(message)[:160]
        url = "https://www.fast2sms.com/dev/bulkV2"
        headers = {
            "authorization": FAST2SMS_API_KEY,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "route": "q",
            "message": clean_message,
            "numbers": SMS_TO,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=10)
            body: object = None
            try:
                body = resp.json()
            except Exception:
                body = None

            if resp.ok and isinstance(body, dict) and body.get("return") is True:
                self._set_sms_status("connected", "SMS: connected")
                logger.info("Fast2SMS alert sent successfully")
                return True, "SMS: connected"

            raw_reason = f"HTTP {resp.status_code}"
            if isinstance(body, dict) and body.get("message"):
                msg_val = body.get("message")
                if isinstance(msg_val, list):
                    raw_reason = ", ".join(str(x) for x in msg_val)
                else:
                    raw_reason = str(msg_val)
            elif getattr(resp, "text", ""):
                raw_reason = str(resp.text)[:200]

            safe_reason = sanitize_wa_text(raw_reason).strip() or f"HTTP {resp.status_code}"
            if len(safe_reason) > 160:
                safe_reason = safe_reason[:157] + "..."
            err_status = f"SMS: error: {safe_reason}"
            logger.warning("Fast2SMS error (HTTP %d): %s", resp.status_code, safe_reason)
            self._set_sms_status("error", err_status)
            return False, err_status
        except Exception as exc:
            safe_exc = sanitize_wa_text(str(exc)).strip() or type(exc).__name__
            if len(safe_exc) > 160:
                safe_exc = safe_exc[:157] + "..."
            err_status = f"SMS: error: {safe_exc}"
            logger.warning("Fast2SMS exception: %s", safe_exc)
            self._set_sms_status("error", err_status)
            return False, err_status

    def send_test_sms(self) -> tuple[int, dict[str, object]]:
        if not self._is_sms_configured():
            self._set_sms_status("not_configured", "SMS: not configured")
            return 400, {
                "ok": False,
                "status": "SMS: not configured",
                "error": "Set FAST2SMS_API_KEY and SMS_TO (10-digit Indian number) in .env or environment variables.",
            }
        now_hms = datetime.now().strftime("%H:%M:%S")
        test_msg = f"ALERT: Test SMS from Security Monitor at {now_hms} (1 person)"[:160]
        ok, status_text = self._dispatch_sms_alert(test_msg)
        if ok:
            return 200, {
                "ok": True,
                "status": status_text,
                "message": "Test SMS sent.",
            }
        return 502, {"ok": False, "status": status_text, "error": status_text}

    def _process_loop(self) -> None:
        last_seq = -1
        last_proc_ts = 0.0

        while not self._stop_event.is_set():
            seq, raw_frame, online, frame_cap_wall, frame_cap_perf = self.camera.get_latest_frame_with_ts()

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

            # Instant Telegram notification the moment authorization confirms UNAUTHORIZED
            if unauth_tracks:
                self._enqueue_telegram_alerts(
                    unauth_tracks=unauth_tracks,
                    raw_frame=raw_frame,
                    fallback_frame=annotated,
                    fallback_snapshot="",
                    proc_w=pw,
                    proc_h=ph,
                    capture_wall_ts=frame_cap_wall or now,
                    capture_perf_ts=frame_cap_perf or t_start,
                    detect_perf_ts=time.perf_counter(),
                )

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


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SentinelOps — Owner Security Panel</title>
  <style>
    /* =========================================================================
       Soft-UI Owner Panel Theme Variables (Light Default + Dark Toggle)
       ========================================================================= */
    :root {
      --bg-canvas: #f4f6fb;
      --bg-glow-1: rgba(184, 66, 15, 0.05);
      --bg-glow-2: rgba(37, 99, 235, 0.04);
      --surface-card: #ffffff;
      --surface-soft: #f8fafe;
      --surface-hover: #f1f4fa;
      --surface-input: #f8fafd;
      --border-subtle: rgba(15, 27, 61, 0.06);
      --border-strong: rgba(15, 27, 61, 0.13);
      --text-primary: #0f1b3d;
      --text-secondary: #64748b;
      --text-muted: #8b9bb4;

      --shadow-card: 0 18px 44px rgba(15, 27, 61, 0.06), 0 4px 12px rgba(15, 27, 61, 0.03);
      --shadow-soft: 0 10px 26px rgba(15, 27, 61, 0.05);
      --shadow-modal: 0 28px 70px rgba(15, 27, 61, 0.20);

      --brand: #b8420f;
      --brand-hover: #993409;
      --brand-soft: #fff1e8;
      --brand-border: rgba(184, 66, 15, 0.22);
      --brand-shadow: 0 10px 24px rgba(184, 66, 15, 0.15);

      --green: #16a34a;
      --green-soft: #eaf9f0;
      --green-border: rgba(22, 163, 74, 0.25);

      --red: #dc2626;
      --red-soft: #feeceb;
      --red-border: rgba(220, 38, 38, 0.28);

      --blue: #2563eb;
      --blue-soft: #eaf2ff;
      --blue-border: rgba(37, 99, 235, 0.24);

      --purple: #7c3aed;
      --purple-soft: #f3ecff;
      --purple-border: rgba(124, 58, 237, 0.24);

      --orange: #d97706;
      --orange-soft: #fef3c7;
      --orange-border: rgba(217, 119, 6, 0.26);

      --radius-xl: 26px;
      --radius-lg: 22px;
      --radius-md: 16px;
      --radius-sm: 12px;
      --sidebar-width: 256px;
      --sidebar-collapsed-width: 86px;
      --transition: 0.22s cubic-bezier(0.4, 0, 0.2, 1);
    }

    [data-theme="dark"] {
      --bg-canvas: #0b1120;
      --bg-glow-1: rgba(224, 98, 43, 0.08);
      --bg-glow-2: rgba(37, 99, 235, 0.07);
      --surface-card: #131c31;
      --surface-soft: #1a2540;
      --surface-hover: #223052;
      --surface-input: #0e1629;
      --border-subtle: rgba(148, 163, 184, 0.12);
      --border-strong: rgba(148, 163, 184, 0.22);
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;

      --shadow-card: 0 18px 42px rgba(0, 0, 0, 0.42), 0 4px 14px rgba(0, 0, 0, 0.28);
      --shadow-soft: 0 10px 24px rgba(0, 0, 0, 0.35);
      --shadow-modal: 0 28px 70px rgba(0, 0, 0, 0.65);

      --brand: #ea6c36;
      --brand-hover: #f97316;
      --brand-soft: rgba(234, 108, 54, 0.16);
      --brand-border: rgba(234, 108, 54, 0.34);
      --brand-shadow: 0 10px 24px rgba(0, 0, 0, 0.32);

      --green: #22c55e;
      --green-soft: rgba(34, 197, 94, 0.14);
      --green-border: rgba(34, 197, 94, 0.32);

      --red: #f87171;
      --red-soft: rgba(239, 68, 68, 0.16);
      --red-border: rgba(239, 68, 68, 0.36);

      --blue: #60a5fa;
      --blue-soft: rgba(59, 130, 246, 0.16);
      --blue-border: rgba(59, 130, 246, 0.34);

      --purple: #a78bfa;
      --purple-soft: rgba(139, 92, 246, 0.16);
      --purple-border: rgba(139, 92, 246, 0.34);

      --orange: #fbbf24;
      --orange-soft: rgba(245, 158, 11, 0.16);
      --orange-border: rgba(245, 158, 11, 0.34);
    }

    /* =========================================================================
       Base Reset & Typography (Offline System Stack)
       ========================================================================= */
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; }
    body {
      font-family: "Poppins", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif;
      background:
        radial-gradient(circle at 8% 0%, var(--bg-glow-1), transparent 45%),
        radial-gradient(circle at 92% 6%, var(--bg-glow-2), transparent 42%),
        var(--bg-canvas);
      color: var(--text-primary);
      line-height: 1.5;
      overflow-x: hidden;
      transition: background var(--transition), color var(--transition);
    }
    button, input, select { font-family: inherit; }

    /* =========================================================================
       App Shell Layout (Floating Sidebar + Top Bar + Main Canvas)
       ========================================================================= */
    .app-shell {
      display: grid;
      grid-template-columns: var(--sidebar-width) minmax(0, 1fr);
      grid-template-rows: auto minmax(0, 1fr);
      grid-template-areas:
        "sidebar topbar"
        "sidebar main";
      gap: 22px;
      padding: 20px;
      max-width: 1600px;
      margin: 0 auto;
      min-height: 100vh;
      transition: grid-template-columns var(--transition);
    }
    body.sidebar-collapsed .app-shell {
      grid-template-columns: var(--sidebar-collapsed-width) minmax(0, 1fr);
    }

    /* Floating Sidebar Card */
    .sidebar {
      grid-area: sidebar;
      position: sticky;
      top: 20px;
      height: calc(100vh - 40px);
      z-index: 40;
      display: flex;
      flex-direction: column;
      background: var(--surface-card);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-card);
      padding: 22px 16px;
      overflow-x: hidden;
      overflow-y: auto;
      transition: width var(--transition), transform var(--transition), background var(--transition), box-shadow var(--transition);
    }
    .sidebar-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 2px 6px 20px;
      margin-bottom: 12px;
      border-bottom: 1px solid var(--border-subtle);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .brand-logo {
      width: 42px;
      height: 42px;
      border-radius: 14px;
      background: linear-gradient(135deg, var(--brand), #e3652b);
      display: grid;
      place-items: center;
      color: #ffffff;
      flex-shrink: 0;
      box-shadow: var(--brand-shadow);
    }
    .brand-logo svg { width: 21px; height: 21px; }
    .brand-text {
      display: flex;
      flex-direction: column;
      min-width: 0;
      transition: opacity var(--transition);
    }
    .brand-name {
      font-size: 1.12rem;
      font-weight: 800;
      color: var(--brand);
      letter-spacing: -0.02em;
      white-space: nowrap;
      line-height: 1.15;
    }
    .brand-sub {
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--text-muted);
      letter-spacing: 0.05em;
      text-transform: uppercase;
      white-space: nowrap;
    }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex: 1;
    }
    .nav-item {
      position: relative;
      display: flex;
      align-items: center;
      gap: 12px;
      width: 100%;
      padding: 13px 15px;
      border-radius: var(--radius-md);
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: background var(--transition), color var(--transition), box-shadow var(--transition), transform var(--transition);
    }
    .nav-item svg { width: 20px; height: 20px; flex-shrink: 0; }
    .nav-item:not(.active):hover {
      background: var(--surface-hover);
      color: var(--text-primary);
    }
    .nav-item:focus-visible {
      outline: 2px solid var(--brand-border);
      outline-offset: 2px;
    }
    .nav-item.active {
      background: var(--brand-soft);
      color: var(--brand);
      font-weight: 700;
      box-shadow: var(--brand-shadow);
    }
    .nav-label {
      flex: 1;
      white-space: nowrap;
      transition: opacity var(--transition);
    }
    .nav-badge {
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      background: var(--surface-soft);
      color: var(--text-secondary);
      transition: opacity var(--transition);
    }
    .nav-badge.alerts-pill {
      background: var(--red);
      color: #ffffff;
    }
    .nav-badge.alerts-pill.zero {
      background: var(--red-soft);
      color: var(--red);
    }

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
    body.sidebar-collapsed .nav-item {
      justify-content: center;
      padding: 13px 0;
      gap: 0;
    }
    @media (min-width: 961px) {
      body.sidebar-collapsed .sidebar { overflow: visible; }
      body.sidebar-collapsed .nav-item[data-tooltip]::after {
        content: attr(data-tooltip);
        position: absolute;
        left: calc(100% + 14px);
        top: 50%;
        transform: translateY(-50%) translateX(-4px);
        padding: 7px 12px;
        border-radius: 10px;
        background: var(--text-primary);
        color: var(--surface-card);
        box-shadow: var(--shadow-soft);
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
        opacity: 0;
        pointer-events: none;
        z-index: 90;
        transition: opacity 0.15s ease, transform 0.15s ease;
      }
      body.sidebar-collapsed .nav-item[data-tooltip]:hover::after,
      body.sidebar-collapsed .nav-item[data-tooltip]:focus-visible::after {
        opacity: 1;
        transform: translateY(-50%) translateX(0);
      }
    }

    .sidebar-footer {
      margin-top: auto;
      padding: 14px;
      border-radius: var(--radius-md);
      background: var(--surface-soft);
      border: 1px solid var(--border-subtle);
      font-size: 0.75rem;
      color: var(--text-secondary);
      transition: opacity var(--transition);
    }
    .sidebar-footer strong {
      display: block;
      color: var(--text-primary);
      font-size: 0.76rem;
      margin-bottom: 3px;
    }
    .rtsp-label {
      word-break: break-all;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.69rem;
      color: var(--text-muted);
    }

    .sidebar-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 27, 61, 0.36);
      backdrop-filter: blur(4px);
      z-index: 35;
    }

    /* =========================================================================
       Top Bar
       ========================================================================= */
    .topbar {
      grid-area: topbar;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding: 12px 18px;
      border-radius: var(--radius-lg);
      background: var(--surface-card);
      border: 1px solid var(--border-subtle);
      box-shadow: var(--shadow-soft);
    }
    .topbar-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .hamburger-btn {
      width: 42px;
      height: 42px;
      border-radius: 14px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-soft);
      color: var(--text-primary);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      box-shadow: 0 4px 12px rgba(15, 27, 61, 0.04);
      transition: all var(--transition);
      flex-shrink: 0;
    }
    .hamburger-btn:hover {
      background: var(--brand-soft);
      color: var(--brand);
      transform: translateY(-1px);
    }
    .hamburger-btn svg { width: 20px; height: 20px; }
    .topbar-mobile-brand {
      display: none;
      font-weight: 800;
      font-size: 1rem;
      color: var(--brand);
      white-space: nowrap;
    }
    .topbar-right {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .cam-status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 7px 14px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      background: var(--red-soft);
      color: var(--red);
      white-space: nowrap;
      transition: all var(--transition);
    }
    .cam-status-pill.online {
      background: var(--green-soft);
      color: var(--green);
    }
    .cam-status-pill .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
    }
    .live-clock {
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      padding: 0 6px;
      font-variant-numeric: tabular-nums;
    }
    .clock-time {
      font-size: 0.86rem;
      font-weight: 700;
      color: var(--text-primary);
      line-height: 1.15;
    }
    .clock-date {
      font-size: 0.69rem;
      color: var(--text-secondary);
    }

    .audio-lock-hint {
      height: 32px;
      padding: 0 12px;
      border-radius: 999px;
      border: 1px solid var(--orange-border);
      background: var(--orange-soft);
      color: var(--orange);
      font-size: 0.74rem;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all var(--transition);
    }
    .audio-lock-hint:hover { filter: brightness(0.96); }
    .audio-lock-hint.hidden { display: none; }

    .icon-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      height: 38px;
      padding: 0 12px;
      border-radius: 13px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-soft);
      color: var(--text-primary);
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all var(--transition);
      white-space: nowrap;
    }
    .icon-btn:hover {
      background: var(--surface-hover);
      transform: translateY(-1px);
    }
    .icon-btn svg { width: 17px; height: 17px; flex-shrink: 0; }
    .icon-btn.sound-on {
      background: var(--green-soft);
      border-color: var(--green-border);
      color: var(--green);
    }

    /* Telegram Alerts Switch Pill & Paused Warning Banner */
    .tg-toggle-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      height: 38px;
      padding: 0 12px;
      border-radius: 13px;
      border: 1px solid var(--green-border);
      background: var(--green-soft);
      color: var(--green);
      font-size: 0.77rem;
      font-weight: 700;
      white-space: nowrap;
      transition: all var(--transition);
    }
    .tg-toggle-pill.paused {
      border-color: var(--red-border);
      background: var(--red-soft);
      color: var(--red);
    }
    .tg-toggle-caption {
      font-size: 0.73rem;
      font-weight: 600;
      color: var(--text-secondary);
    }
    .tg-state-chip {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      background: var(--green-soft);
      color: var(--green);
    }
    .tg-state-chip.paused {
      background: var(--red-soft);
      color: var(--red);
    }
    .switch.switch-sm {
      width: 38px;
      height: 22px;
    }
    .switch.switch-sm .slider::before {
      height: 14px;
      width: 14px;
      left: 3px;
      top: 3px;
    }
    .switch.switch-sm input:checked + .slider::before {
      transform: translateX(16px);
    }
    .tg-paused-banner {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
      padding: 12px 18px;
      margin-bottom: 18px;
      border-radius: var(--radius-md);
      background: var(--orange-soft);
      border: 1px solid var(--orange-border);
      color: #b45309;
      box-shadow: var(--shadow-soft);
    }
    [data-theme="dark"] .tg-paused-banner { color: #fbbf24; }
    .tg-paused-banner.visible { display: flex; }
    .tg-paused-banner-text {
      display: flex;
      align-items: center;
      gap: 9px;
      font-size: 0.84rem;
      font-weight: 700;
    }

    /* User Avatar + Dropdown */
    .user-menu-wrap { position: relative; }
    .user-pill-btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 4px 10px 4px 5px;
      border-radius: 999px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-soft);
      color: var(--text-primary);
      cursor: pointer;
      transition: all var(--transition);
    }
    .user-pill-btn:hover { background: var(--surface-hover); }
    .user-avatar-circle {
      width: 32px;
      height: 32px;
      border-radius: 50%;
      background: linear-gradient(135deg, var(--brand), #e06b34);
      color: #ffffff;
      display: grid;
      place-items: center;
      font-size: 0.76rem;
      font-weight: 800;
      flex-shrink: 0;
    }
    .user-dropdown {
      display: none;
      position: absolute;
      right: 0;
      top: calc(100% + 10px);
      min-width: 210px;
      padding: 10px;
      border-radius: var(--radius-md);
      background: var(--surface-card);
      border: 1px solid var(--border-subtle);
      box-shadow: var(--shadow-modal);
      z-index: 60;
    }
    .user-dropdown.open { display: block; animation: fadeIn 0.14s ease; }
    .user-dropdown-head {
      padding: 8px 10px 10px;
      border-bottom: 1px solid var(--border-subtle);
      margin-bottom: 6px;
    }
    .user-dropdown-head strong { display: block; font-size: 0.84rem; color: var(--text-primary); }
    .user-dropdown-head span { font-size: 0.72rem; color: var(--text-secondary); }
    .user-dropdown-item {
      display: flex;
      width: 100%;
      align-items: center;
      gap: 8px;
      padding: 9px 10px;
      border: none;
      background: transparent;
      border-radius: 10px;
      color: var(--text-primary);
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
    }
    .user-dropdown-item:hover {
      background: var(--brand-soft);
      color: var(--brand);
    }

    /* =========================================================================
       Main Content & Soft-UI Cards
       ========================================================================= */
    .main-content {
      grid-area: main;
      min-width: 0;
      padding-bottom: 24px;
    }
    .view-section { display: none; animation: fadeIn 0.2s ease; }
    .view-section.active { display: block; }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .page-header {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 22px;
      padding: 0 2px;
    }
    .page-title {
      font-size: 1.7rem;
      font-weight: 800;
      color: var(--text-primary);
      letter-spacing: -0.025em;
      line-height: 1.15;
    }
    .page-sub {
      font-size: 0.9rem;
      color: var(--text-secondary);
      margin-top: 4px;
      font-weight: 500;
    }
    .page-header-right {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .breadcrumb {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text-muted);
    }
    .breadcrumb .crumb-active { color: var(--brand); font-weight: 700; }

    .soft-card {
      background: var(--surface-card);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-card);
      transition: background var(--transition), border-color var(--transition), box-shadow var(--transition);
    }

    /* Buttons (Pill style) */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 10px 18px;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background: var(--surface-card);
      color: var(--text-primary);
      font-size: 0.83rem;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: all var(--transition);
      white-space: nowrap;
    }
    .btn:hover:not(:disabled) {
      background: var(--surface-hover);
      transform: translateY(-1px);
    }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn svg { width: 16px; height: 16px; }
    .btn-sm { padding: 7px 14px; font-size: 0.77rem; }
    .btn-primary {
      background: var(--brand);
      border-color: var(--brand);
      color: #ffffff;
      box-shadow: var(--brand-shadow);
    }
    .btn-primary:hover:not(:disabled) {
      background: var(--brand-hover);
      border-color: var(--brand-hover);
    }
    .btn-outline-brand {
      background: transparent;
      border-color: var(--brand-border);
      color: var(--brand);
    }
    .btn-outline-brand:hover:not(:disabled) {
      background: var(--brand-soft);
    }
    .btn-danger {
      background: var(--red-soft);
      border-color: var(--red-border);
      color: var(--red);
    }
    .btn-danger:hover:not(:disabled) {
      background: rgba(220, 38, 38, 0.22);
    }
    .btn.is-sounding {
      background: var(--red);
      border-color: var(--red);
      color: #ffffff;
      animation: alertPulse 0.9s infinite ease-in-out;
    }

    /* =========================================================================
       Dashboard Section 1: Wide Current-Plan-Style Security Status Card
       ========================================================================= */
    .status-hero-card {
      padding: 24px 28px;
      margin-bottom: 22px;
      display: grid;
      grid-template-columns: minmax(0, 1.3fr) minmax(260px, 1fr);
      gap: 28px;
      align-items: center;
      border: 2px solid transparent;
    }
    .status-hero-card.alert {
      border-color: var(--red);
      background: linear-gradient(135deg, var(--surface-card) 60%, var(--red-soft));
      animation: alertPulse 1.1s infinite ease-in-out;
    }
    @keyframes alertPulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.35), var(--shadow-card); }
      50% { box-shadow: 0 0 0 8px rgba(220, 38, 38, 0.14), var(--shadow-card); }
    }
    .status-eyebrow {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--text-muted);
      margin-bottom: 6px;
    }
    .status-headline-row {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }
    .status-big-text {
      font-size: 2rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      line-height: 1.1;
      color: var(--green);
    }
    .status-hero-card.alert .status-big-text { color: var(--red); }
    .alert-pill-banner {
      display: none;
      align-items: center;
      gap: 7px;
      padding: 6px 14px;
      border-radius: 999px;
      background: var(--red);
      color: #ffffff;
      font-size: 0.75rem;
      font-weight: 800;
      letter-spacing: 0.04em;
    }
    .status-hero-card.alert .alert-pill-banner { display: inline-flex; }
    .status-camera-meta {
      margin-top: 8px;
      font-size: 0.85rem;
      color: var(--text-secondary);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .status-camera-meta strong { color: var(--text-primary); }
    .status-banner-actions {
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .status-progress-col {
      display: flex;
      flex-direction: column;
      gap: 16px;
      padding-left: 24px;
      border-left: 1px solid var(--border-subtle);
    }
    .progress-row-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.82rem;
      font-weight: 700;
      margin-bottom: 7px;
    }
    .progress-row-val {
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }
    .progress-track {
      height: 10px;
      border-radius: 999px;
      background: var(--surface-hover);
      overflow: hidden;
    }
    .progress-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--brand), #e06b34);
      width: 12%;
      transition: width 0.35s ease;
    }
    .progress-fill.green {
      background: linear-gradient(90deg, #16a34a, #22c55e);
    }

    /* =========================================================================
       Dashboard Section 2: 4 KPI Cards Row
       ========================================================================= */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 18px;
      margin-bottom: 22px;
    }
    .kpi-card {
      padding: 20px 22px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }
    .kpi-label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--text-secondary);
    }
    .kpi-value {
      font-size: 1.85rem;
      font-weight: 800;
      line-height: 1.15;
      margin-top: 6px;
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
      font-size: 0.73rem;
      font-weight: 600;
      color: var(--text-muted);
      margin-top: 4px;
    }
    .kpi-icon {
      width: 52px;
      height: 52px;
      border-radius: 17px;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .kpi-icon svg { width: 24px; height: 24px; }
    .kpi-card.green .kpi-icon { background: var(--green-soft); color: var(--green); }
    .kpi-card.red .kpi-icon { background: var(--red-soft); color: var(--red); }
    .kpi-card.blue .kpi-icon { background: var(--blue-soft); color: var(--blue); }
    .kpi-card.purple .kpi-icon { background: var(--purple-soft); color: var(--purple); }
    .kpi-card.red .kpi-value { color: var(--red); }
    .kpi-card.green .kpi-value { color: var(--green); }

    /* =========================================================================
       Dashboard Section 3: Live Video + Registered People Two-Column Row
       ========================================================================= */
    .dash-split {
      display: grid;
      grid-template-columns: minmax(0, 1.68fr) minmax(300px, 1fr);
      gap: 22px;
      margin-bottom: 22px;
      align-items: stretch;
    }
    .card-section {
      padding: 22px;
      display: flex;
      flex-direction: column;
    }
    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .card-title {
      font-size: 1.05rem;
      font-weight: 800;
      color: var(--text-primary);
    }
    .card-sub {
      font-size: 0.77rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    .video-panel {
      position: relative;
      border-radius: 20px;
      overflow: hidden;
      background: #0d1527;
      border: 2px solid transparent;
      aspect-ratio: 16 / 9;
      flex: 1;
      transition: border-color var(--transition), box-shadow var(--transition);
    }
    .video-panel.is-alert {
      border-color: var(--red);
      box-shadow: 0 0 0 5px rgba(220, 38, 38, 0.22);
      animation: borderAlert 1s infinite ease-in-out;
    }
    @keyframes borderAlert {
      0%, 100% { box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.45); }
      50% { box-shadow: 0 0 0 8px rgba(220, 38, 38, 0.20); }
    }
    .live-stream {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .video-panel.offline .live-stream { display: none; }

    .video-overlay-top {
      position: absolute;
      top: 12px;
      left: 12px;
      right: 12px;
      z-index: 5;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      pointer-events: none;
    }
    .overlay-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .hud-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 12px;
      border-radius: 999px;
      background: rgba(15, 27, 61, 0.72);
      backdrop-filter: blur(8px);
      color: #f8fafc;
      font-size: 0.74rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .hud-badge .live-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #22c55e;
      box-shadow: 0 0 8px #22c55e;
    }
    .hud-badge.offline .live-dot { background: #ef4444; box-shadow: 0 0 8px #ef4444; }

    .offline-placeholder {
      position: absolute;
      inset: 0;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
      padding: 24px;
      text-align: center;
      background: radial-gradient(circle at center, rgba(234, 108, 54, 0.14), rgba(11, 17, 32, 0.96));
      color: #f1f5f9;
    }
    .video-panel.offline .offline-placeholder { display: flex; }
    .offline-icon-ring {
      width: 62px;
      height: 62px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.08);
      display: grid;
      place-items: center;
      color: #fca5a5;
    }
    .offline-icon-ring svg { width: 28px; height: 28px; }
    .offline-title { font-size: 1rem; font-weight: 700; }
    .offline-sub { font-size: 0.76rem; color: #94a3b8; max-width: 400px; word-break: break-all; }

    /* Dashboard Top-Selling-Style Registered People List */
    .dash-people-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      max-height: 360px;
      overflow-y: auto;
      padding-right: 2px;
    }
    .dash-person-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 11px 13px;
      border-radius: var(--radius-md);
      background: var(--surface-soft);
      border: 1px solid var(--border-subtle);
      cursor: pointer;
      transition: all var(--transition);
    }
    .dash-person-row:hover {
      background: var(--surface-hover);
      transform: translateY(-1px);
    }
    .dash-person-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .person-avatar {
      width: 46px;
      height: 46px;
      border-radius: 14px;
      background: var(--brand-soft);
      color: var(--brand);
      display: grid;
      place-items: center;
      font-size: 0.94rem;
      font-weight: 800;
      flex-shrink: 0;
    }
    .person-avatar-img {
      width: 46px;
      height: 46px;
      border-radius: 14px;
      object-fit: cover;
      border: 2px solid var(--surface-card);
      box-shadow: 0 4px 10px rgba(15, 27, 61, 0.10);
      flex-shrink: 0;
      display: block;
    }
    .person-name {
      font-size: 0.92rem;
      font-weight: 700;
      color: var(--text-primary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .person-samples {
      font-size: 0.75rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }
    .pill-active {
      padding: 4px 11px;
      border-radius: 999px;
      background: var(--green-soft);
      color: var(--green);
      font-size: 0.73rem;
      font-weight: 700;
      flex-shrink: 0;
    }

    /* =========================================================================
       Tables (Recent Alerts & Full Alerts Timeline)
       ========================================================================= */
    .table-scroll {
      width: 100%;
      overflow-x: auto;
    }
    .ops-table {
      width: 100%;
      border-collapse: separate;
      border-spacing: 0 10px;
      min-width: 660px;
    }
    .ops-table th {
      text-align: left;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      padding: 4px 14px 8px;
    }
    .ops-table td {
      padding: 12px 14px;
      background: var(--surface-soft);
      font-size: 0.84rem;
      vertical-align: middle;
    }
    .ops-table tbody tr {
      transition: transform var(--transition);
    }
    .ops-table tbody tr:hover td {
      background: var(--surface-hover);
    }
    .ops-table td:first-child { border-radius: 14px 0 0 14px; font-weight: 700; }
    .ops-table td:last-child { border-radius: 0 14px 14px 0; text-align: right; }

    .alert-id-badge {
      display: inline-block;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--brand);
      background: var(--brand-soft);
      padding: 4px 10px;
      border-radius: 999px;
    }
    .table-time-main {
      font-weight: 600;
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
    }
    .table-time-rel {
      font-size: 0.73rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }
    .alert-thumb {
      width: 72px;
      height: 44px;
      border-radius: 10px;
      object-fit: cover;
      cursor: pointer;
      display: block;
      border: 1px solid var(--border-subtle);
      background: #0d1527;
      transition: transform var(--transition);
    }
    .alert-thumb:hover { transform: scale(1.06); }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      white-space: nowrap;
    }
    .status-pill.sent { background: var(--green-soft); color: var(--green); }
    .status-pill.pending { background: var(--orange-soft); color: var(--orange); }
    .status-pill.failed { background: var(--red-soft); color: var(--red); }
    .status-pill.local { background: var(--blue-soft); color: var(--blue); }

    .eye-btn {
      width: 36px;
      height: 36px;
      border-radius: 12px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-card);
      color: var(--text-primary);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all var(--transition);
    }
    .eye-btn:hover {
      background: var(--brand-soft);
      color: var(--brand);
      border-color: var(--brand-border);
    }
    .eye-btn svg { width: 17px; height: 17px; }

    /* =========================================================================
       People Grid View
       ========================================================================= */
    .people-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
      gap: 20px;
    }
    .person-card {
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      cursor: pointer;
      transition: transform var(--transition), box-shadow var(--transition);
    }
    .person-card:hover { transform: translateY(-2px); }
    .person-card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .person-card-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .person-thumb-strip {
      display: flex;
      align-items: center;
      gap: 7px;
      overflow: hidden;
    }
    .person-thumb {
      width: 42px;
      height: 42px;
      border-radius: 10px;
      object-fit: cover;
      border: 1px solid var(--border-subtle);
      background: var(--surface-soft);
      flex-shrink: 0;
    }
    .person-thumb-more {
      height: 42px;
      padding: 0 11px;
      border-radius: 10px;
      background: var(--surface-soft);
      color: var(--text-secondary);
      font-size: 0.75rem;
      font-weight: 700;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }
    .person-no-photos {
      font-size: 0.77rem;
      color: var(--text-muted);
      padding: 10px 12px;
      border-radius: 12px;
      background: var(--surface-soft);
      border: 1px dashed var(--border-strong);
    }
    .person-card-actions {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 8px;
      margin-top: auto;
    }

    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(126px, 1fr));
      gap: 12px;
      max-height: 55vh;
      overflow-y: auto;
      padding: 2px;
    }
    .gallery-item {
      border-radius: 14px;
      overflow: hidden;
      background: var(--surface-soft);
      border: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
    }
    .gallery-img {
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      display: block;
    }
    .gallery-item-footer {
      padding: 8px 10px;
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
      padding: 30px 16px;
      color: var(--text-secondary);
      font-size: 0.86rem;
      border-radius: var(--radius-md);
      background: var(--surface-soft);
      border: 1px dashed var(--border-strong);
    }

    /* =========================================================================
       Settings View
       ========================================================================= */
    .settings-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
      gap: 22px;
    }
    .settings-card {
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .settings-card h3 {
      font-size: 1.02rem;
      font-weight: 800;
      color: var(--text-primary);
    }
    .setting-row {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding-bottom: 15px;
      border-bottom: 1px solid var(--border-subtle);
    }
    .setting-row:last-child { border-bottom: none; padding-bottom: 0; }
    .setting-row-inline {
      flex-direction: row;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }
    .setting-label { font-size: 0.87rem; font-weight: 700; color: var(--text-primary); }
    .setting-desc { font-size: 0.76rem; color: var(--text-secondary); }
    .wa-status-ok { color: var(--green); font-weight: 700; }
    .wa-status-err { color: var(--red); font-weight: 700; }

    .range-wrap { display: flex; align-items: center; gap: 12px; }
    .range-wrap input[type="range"] {
      flex: 1;
      accent-color: var(--brand);
      cursor: pointer;
    }
    .range-val {
      min-width: 60px;
      text-align: center;
      padding: 5px 10px;
      border-radius: 10px;
      background: var(--surface-input);
      border: 1px solid var(--border-subtle);
      font-size: 0.82rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .num-input {
      width: 96px;
      padding: 8px 12px;
      border-radius: 12px;
      border: 1px solid var(--border-subtle);
      background: var(--surface-input);
      color: var(--text-primary);
      font-size: 0.86rem;
      font-weight: 700;
    }

    .switch {
      position: relative;
      display: inline-block;
      width: 48px;
      height: 28px;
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
      height: 20px;
      width: 20px;
      left: 3px;
      top: 3px;
      border-radius: 50%;
      background: #ffffff;
      box-shadow: 0 2px 6px rgba(15, 27, 61, 0.22);
      transition: transform var(--transition);
    }
    .switch input:checked + .slider {
      background: var(--brand);
      border-color: var(--brand);
    }
    .switch input:checked + .slider::before { transform: translateX(20px); }

    /* =========================================================================
       Modals & Top-Right Toasts (Soft Rounded Style)
       ========================================================================= */
    .modal-overlay {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 70;
      background: rgba(15, 27, 61, 0.45);
      backdrop-filter: blur(8px);
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    .modal-overlay.open { display: flex; }
    .modal-box {
      width: 100%;
      max-width: 500px;
      padding: 26px;
      background: var(--surface-card);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-modal);
      animation: fadeIn 0.16s ease;
    }
    .modal-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 16px;
    }
    .modal-title { font-size: 1.08rem; font-weight: 800; color: var(--text-primary); }
    .input-field {
      width: 100%;
      padding: 12px 15px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border-strong);
      background: var(--surface-input);
      color: var(--text-primary);
      font-size: 0.9rem;
      outline: none;
      transition: border-color var(--transition);
    }
    .input-field:focus { border-color: var(--brand); }

    .reg-tabs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-bottom: 14px;
      padding: 5px;
      border-radius: 16px;
      background: var(--surface-soft);
    }
    .reg-tab-btn {
      padding: 9px 12px;
      border-radius: 12px;
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.8rem;
      font-weight: 700;
      cursor: pointer;
      transition: all var(--transition);
    }
    .reg-tab-btn.active {
      background: var(--brand);
      color: #ffffff;
      box-shadow: var(--brand-shadow);
    }
    .reg-preview-wrap {
      margin-top: 12px;
      border-radius: var(--radius-md);
      overflow: hidden;
      background: #0d1527;
      aspect-ratio: 16 / 9;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .reg-preview-wrap img { width: 100%; height: 100%; object-fit: cover; }

    .reg-ring-row {
      display: flex;
      align-items: center;
      gap: 16px;
      margin-top: 16px;
      padding: 14px;
      border-radius: var(--radius-md);
      background: var(--surface-soft);
    }
    .ring-wrap { position: relative; width: 68px; height: 68px; flex-shrink: 0; }
    .ring-wrap svg { transform: rotate(-90deg); width: 68px; height: 68px; }
    .ring-bg { fill: none; stroke: var(--border-strong); stroke-width: 6; }
    .ring-fg {
      fill: none;
      stroke: var(--brand);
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
    .reg-instruction { font-size: 0.88rem; font-weight: 700; color: var(--text-primary); }
    .reg-submsg { font-size: 0.78rem; color: var(--text-secondary); margin-top: 3px; }
    .reg-success-box {
      display: none;
      margin-top: 12px;
      padding: 11px 14px;
      border-radius: var(--radius-md);
      background: var(--green-soft);
      color: var(--green);
      font-size: 0.84rem;
      font-weight: 700;
      align-items: center;
      gap: 8px;
    }
    .reg-success-box.visible { display: flex; }

    .upload-dropzone {
      margin-top: 12px;
      padding: 18px;
      border-radius: var(--radius-md);
      border: 1.5px dashed var(--border-strong);
      background: var(--surface-soft);
      text-align: center;
    }
    .upload-dropzone input[type="file"] {
      width: 100%;
      margin-top: 8px;
      font-size: 0.8rem;
      color: var(--text-secondary);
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
    .modal-footer {
      display: flex;
      justify-content: flex-end;
      gap: 10px;
      margin-top: 18px;
    }

    .lightbox-box {
      width: 100%;
      max-width: 960px;
      padding: 20px;
      background: var(--surface-card);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-modal);
    }
    .lightbox-img-wrap {
      border-radius: var(--radius-md);
      overflow: hidden;
      background: #0d1527;
      display: flex;
      justify-content: center;
    }
    .lightbox-img-wrap img { max-width: 100%; max-height: 74vh; object-fit: contain; display: block; }
    .lightbox-footer {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 14px;
    }

    .toast-stack {
      position: fixed;
      top: 84px;
      right: 22px;
      z-index: 80;
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-width: 360px;
      width: calc(100vw - 44px);
      pointer-events: none;
    }
    .toast {
      pointer-events: auto;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 13px 14px;
      border-radius: 18px;
      background: var(--surface-card);
      border: 1.5px solid var(--red-border);
      box-shadow: var(--shadow-modal);
      animation: slideIn 0.22s ease;
      cursor: pointer;
    }
    .toast.info { border-color: var(--brand-border); cursor: default; }
    @keyframes slideIn {
      from { opacity: 0; transform: translateX(24px); }
      to { opacity: 1; transform: translateX(0); }
    }
    .toast-thumb { width: 56px; height: 38px; border-radius: 10px; object-fit: cover; flex-shrink: 0; }
    .toast-body { flex: 1; min-width: 0; }
    .toast-title { font-size: 0.82rem; font-weight: 800; color: var(--red); }
    .toast.info .toast-title { color: var(--brand); }
    .toast-meta { font-size: 0.74rem; color: var(--text-secondary); margin-top: 2px; }

    .empty-state {
      padding: 36px 20px;
      text-align: center;
      color: var(--text-secondary);
      font-size: 0.88rem;
    }

    /* =========================================================================
       Responsive Rules (Tablet & Mobile)
       ========================================================================= */
    @media (max-width: 1140px) {
      .dash-split { grid-template-columns: 1fr; }
      .status-hero-card { grid-template-columns: 1fr; gap: 20px; }
      .status-progress-col { padding-left: 0; border-left: none; padding-top: 16px; border-top: 1px solid var(--border-subtle); }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 960px) {
      .app-shell,
      body.sidebar-collapsed .app-shell {
        grid-template-columns: minmax(0, 1fr);
        grid-template-areas:
          "topbar"
          "main";
        padding: 14px;
        gap: 16px;
      }
      .sidebar {
        position: fixed;
        top: 12px;
        left: 12px;
        bottom: 12px;
        height: auto;
        width: 260px;
        transform: translateX(-115%);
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
      body.sidebar-collapsed .nav-item { justify-content: flex-start; padding: 13px 15px; gap: 12px; }
      .topbar-mobile-brand { display: inline-block; }
    }

    @media (max-width: 640px) {
      .live-clock { display: none; }
      .btn-label-hide-sm { display: none; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
      .kpi-value { font-size: 1.5rem; }
      .status-hero-card { padding: 18px; }
      .topbar { padding: 10px 12px; }
    }
  </style>
</head>
<body>
  <div id="sidebarBackdrop" class="sidebar-backdrop"></div>

  <div class="app-shell">
    <!-- Floating Rounded Sidebar Card -->
    <aside class="sidebar" aria-label="Primary Navigation">
      <div class="sidebar-header">
        <div class="brand">
          <div class="brand-logo">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
              <circle cx="12" cy="11" r="2.5"></circle>
            </svg>
          </div>
          <div class="brand-text">
            <span class="brand-name">SentinelOps</span>
            <span class="brand-sub">Owner Panel</span>
          </div>
        </div>
      </div>

      <nav class="nav-list">
        <button class="nav-item active" type="button" data-nav="live" data-tooltip="Dashboard">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="7" height="9" rx="2"></rect>
            <rect x="14" y="3" width="7" height="5" rx="2"></rect>
            <rect x="14" y="12" width="7" height="9" rx="2"></rect>
            <rect x="3" y="16" width="7" height="5" rx="2"></rect>
          </svg>
          <span class="nav-label">Dashboard</span>
        </button>

        <button class="nav-item" type="button" data-nav="alerts" data-tooltip="Alerts">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>
            <path d="M13.73 21a2 2 0 0 1-3.46 0"></path>
          </svg>
          <span class="nav-label">Alerts</span>
          <span id="navAlertsBadge" class="nav-badge alerts-pill zero">0</span>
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
        <strong>RTSP Camera Stream</strong>
        <div id="sidebarRtspTarget" class="rtsp-label">Connecting...</div>
        <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border-subtle);">
          <div style="display:flex;align-items:center;gap:6px;">
            <span id="sidebarTgDot" style="width:8px;height:8px;border-radius:50%;background:var(--red);display:inline-block;flex-shrink:0;"></span>
            <strong id="sidebarTgStatus" style="margin:0;">Telegram Disconnected</strong>
          </div>
          <div id="sidebarTgMeta" style="font-size:0.69rem;color:var(--text-muted);margin-top:3px;">Last Alert: -- · Sent: 0</div>
        </div>
      </div>
    </aside>

    <!-- Top Header Bar -->
    <header class="topbar">
      <div class="topbar-left">
        <button id="sidebarToggleBtn" class="hamburger-btn" type="button" title="Toggle sidebar" aria-label="Toggle sidebar">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <line x1="3" y1="7" x2="21" y2="7"></line>
            <line x1="3" y1="12" x2="21" y2="12"></line>
            <line x1="3" y1="17" x2="21" y2="17"></line>
          </svg>
        </button>
        <span class="topbar-mobile-brand">SentinelOps</span>
      </div>

      <div class="topbar-right">
        <div id="topCamPill" class="cam-status-pill">
          <span class="dot"></span>
          <span id="topCamPillText">Offline</span>
        </div>

        <div class="live-clock">
          <span id="clockTime" class="clock-time">--:--:--</span>
          <span id="clockDate" class="clock-date">---</span>
        </div>

        <button id="audioLockHint" class="audio-lock-hint" type="button" title="Click to unlock browser alarm audio">Click Sound On to enable alarm</button>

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

        <div id="topTelegramWrap" class="tg-toggle-pill" title="Telegram Alerts">
          <span class="tg-toggle-caption btn-label-hide-sm">Telegram Alerts</span>
          <span id="topTelegramLabel">Telegram: ON</span>
          <label class="switch switch-sm" aria-label="Telegram Alerts">
            <input id="topTelegramToggle" type="checkbox" checked />
            <span class="slider"></span>
          </label>
        </div>

        <button id="themeToggleBtn" class="icon-btn" type="button" title="Toggle light/dark theme">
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

        <div class="user-menu-wrap">
          <button id="userMenuBtn" class="user-pill-btn" type="button" aria-expanded="false" aria-label="Security Admin Menu">
            <span class="user-avatar-circle">SA</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:15px;height:15px;color:var(--text-secondary);">
              <polyline points="6 9 12 15 18 9"></polyline>
            </svg>
          </button>
          <div id="userMenuDropdown" class="user-dropdown" role="menu">
            <div class="user-dropdown-head">
              <strong>Security Admin</strong>
              <span>Owner Panel · Local Host</span>
            </div>
            <button class="user-dropdown-item" type="button" data-quick-nav="live">Dashboard Live View</button>
            <button class="user-dropdown-item" type="button" data-quick-nav="people">Registered People</button>
            <button class="user-dropdown-item" type="button" data-quick-nav="alerts">Security Alerts</button>
            <button class="user-dropdown-item" type="button" data-quick-nav="settings">System Settings</button>
          </div>
        </div>
      </div>
    </header>

    <!-- Main Dashboard Content -->
    <main class="main-content">
      <!-- Paused Telegram Warning Banner -->
      <div id="tgPausedBanner" class="tg-paused-banner" role="alert">
        <div class="tg-paused-banner-text">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:18px;height:18px;flex-shrink:0;">
            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
            <line x1="12" y1="9" x2="12" y2="13"></line>
            <line x1="12" y1="17" x2="12.01" y2="17"></line>
          </svg>
          <span>Telegram alerts are paused. Your phone will NOT get messages.</span>
        </div>
        <button id="tgPausedTurnOnBtn" class="btn btn-primary btn-sm" type="button">Turn ON</button>
      </div>

      <!-- ==================== DASHBOARD VIEW ==================== -->
      <section id="view-live" class="view-section active">
        <div class="page-header">
          <div>
            <h1 class="page-title">Dashboard</h1>
            <p class="page-sub">Welcome back, Security Admin!</p>
          </div>
          <nav class="breadcrumb" aria-label="Breadcrumb">
            <span>Home</span>
            <span>/</span>
            <span class="crumb-active">Dashboard</span>
          </nav>
        </div>

        <!-- Wide Status Card (Current Plan Style) -->
        <div id="securityBanner" class="soft-card status-hero-card">
          <div>
            <div class="status-eyebrow">Perimeter Security Status</div>
            <div class="status-headline-row">
              <div id="securityBannerText" class="status-big-text">SECURE</div>
              <span class="alert-pill-banner">UNAUTHORIZED PERSON DETECTED</span>
            </div>
            <div class="status-camera-meta">
              <strong>Office Camera (Main RTSP)</strong>
              <span>·</span>
              <span id="securityBannerMeta">Waiting for camera stream...</span>
            </div>
            <div class="status-banner-actions">
              <button id="bannerTestAlarmBtn" class="btn btn-sm" type="button">Test alarm</button>
              <button id="bannerStopAlarmBtn" class="btn btn-sm btn-danger" type="button">Stop alarm</button>
            </div>
          </div>

          <div class="status-progress-col">
            <div>
              <div class="progress-row-head">
                <span>Telegram alerts sent</span>
                <span id="dashTgSentVal" class="progress-row-val">0 sent</span>
              </div>
              <div class="progress-track">
                <div id="dashTgProgressFill" class="progress-fill green" style="width:12%;"></div>
              </div>
            </div>

            <div>
              <div class="progress-row-head">
                <span>Registered people</span>
                <span id="dashRegPeopleVal" class="progress-row-val">0 people</span>
              </div>
              <div class="progress-track">
                <div id="dashRegProgressFill" class="progress-fill" style="width:10%;"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- Row of 4 KPI Cards -->
        <div class="kpi-grid">
          <div class="soft-card kpi-card green">
            <div>
              <div class="kpi-label">Authorized in view</div>
              <div id="kpiAuth" class="kpi-value">0</div>
              <div class="kpi-sub">Recognized staff</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                <circle cx="8.5" cy="7" r="4"></circle>
                <polyline points="17 11 19 13 23 9"></polyline>
              </svg>
            </div>
          </div>

          <div class="soft-card kpi-card red">
            <div>
              <div class="kpi-label">Unauthorized in view</div>
              <div id="kpiUnauth" class="kpi-value">0</div>
              <div class="kpi-sub">Alert triggers</div>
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

          <div class="soft-card kpi-card blue">
            <div>
              <div class="kpi-label">Alerts today</div>
              <div id="kpiAlertsToday" class="kpi-value">0</div>
              <div class="kpi-sub">Recorded events</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>
                <path d="M13.73 21a2 2 0 0 1-3.46 0"></path>
              </svg>
            </div>
          </div>

          <div class="soft-card kpi-card purple">
            <div>
              <div class="kpi-label">FPS</div>
              <div id="kpiFps" class="kpi-value">0.0</div>
              <div id="kpiCamSub" class="kpi-sub">Camera Offline</div>
            </div>
            <div class="kpi-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
              </svg>
            </div>
          </div>
        </div>

        <!-- Two-Column Section: Live Camera Feed + Registered People -->
        <div class="dash-split">
          <div class="soft-card card-section">
            <div class="card-head">
              <div>
                <h2 class="card-title">Live Camera Feed</h2>
                <div class="card-sub">Real-time YOLO + face recognition stream</div>
              </div>
              <button id="dashQuickRegBtn" class="btn btn-primary btn-sm" type="button">+ Register Person</button>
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
          </div>

          <div class="soft-card card-section">
            <div class="card-head">
              <div>
                <h2 class="card-title">Registered People</h2>
                <div class="card-sub">Authorized staff profiles</div>
              </div>
              <button id="dashViewPeopleBtn" class="btn btn-outline-brand btn-sm" type="button">Manage</button>
            </div>
            <div id="dashPeopleList" class="dash-people-list">
              <div class="empty-state">No registered people yet.</div>
            </div>
          </div>
        </div>

        <!-- Bottom Card: Recent Alerts Table -->
        <div class="soft-card card-section">
          <div class="card-head">
            <div>
              <h2 class="card-title">Recent Alerts</h2>
              <div class="card-sub">Latest unauthorized detections &amp; Telegram dispatch</div>
            </div>
            <button id="dashViewAllAlertsBtn" class="btn btn-outline-brand btn-sm" type="button">View All</button>
          </div>
          <div class="table-scroll">
            <table class="ops-table">
              <thead>
                <tr>
                  <th>Alert ID</th>
                  <th>Time</th>
                  <th>Persons</th>
                  <th>Snapshot</th>
                  <th>Status</th>
                  <th style="text-align:right;">Action</th>
                </tr>
              </thead>
              <tbody id="recentAlertsBody">
                <tr><td colspan="6" class="empty-state">No unauthorized alerts recorded yet.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- ==================== ALERTS VIEW ==================== -->
      <section id="view-alerts" class="view-section">
        <div class="page-header">
          <div>
            <h1 class="page-title">Alerts</h1>
            <p class="page-sub">Full unauthorized person log and captured snapshots</p>
          </div>
          <div class="page-header-right">
            <a id="exportCsvBtn" class="btn btn-outline-brand btn-sm" href="/api/alerts/export">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="7 10 12 15 17 10"></polyline>
                <line x1="12" y1="15" x2="12" y2="3"></line>
              </svg>
              Export CSV
            </a>
            <button id="clearAlertsBtn" class="btn btn-danger btn-sm" type="button">Clear all</button>
            <nav class="breadcrumb" aria-label="Breadcrumb">
              <span>Home</span>
              <span>/</span>
              <span class="crumb-active">Alerts</span>
            </nav>
          </div>
        </div>

        <div class="soft-card card-section">
          <div class="table-scroll">
            <table class="ops-table">
              <thead>
                <tr>
                  <th>Alert ID</th>
                  <th>Time</th>
                  <th>Persons</th>
                  <th>Snapshot</th>
                  <th>Status</th>
                  <th style="text-align:right;">Action</th>
                </tr>
              </thead>
              <tbody id="alertsTimeline">
                <tr><td colspan="6" class="empty-state">No unauthorized alerts recorded yet.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- ==================== PEOPLE VIEW ==================== -->
      <section id="view-people" class="view-section">
        <div class="page-header">
          <div>
            <h1 class="page-title">People</h1>
            <p class="page-sub">Registered face identities &amp; saved gallery samples</p>
          </div>
          <div class="page-header-right">
            <button id="openRegisterBtn" class="btn btn-primary" type="button">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                <circle cx="8.5" cy="7" r="4"></circle>
                <line x1="20" y1="8" x2="20" y2="14"></line>
                <line x1="23" y1="11" x2="17" y2="11"></line>
              </svg>
              Register person
            </button>
            <nav class="breadcrumb" aria-label="Breadcrumb">
              <span>Home</span>
              <span>/</span>
              <span class="crumb-active">People</span>
            </nav>
          </div>
        </div>

        <div id="peopleGrid" class="people-grid">
          <div class="soft-card empty-state" style="grid-column:1/-1;">No registered people yet.</div>
        </div>
      </section>

      <!-- ==================== SETTINGS VIEW ==================== -->
      <section id="view-settings" class="view-section">
        <div class="page-header">
          <div>
            <h1 class="page-title">Settings</h1>
            <p class="page-sub">Detection parameters, alarm audio, and notification integrations</p>
          </div>
          <nav class="breadcrumb" aria-label="Breadcrumb">
            <span>Home</span>
            <span>/</span>
            <span class="crumb-active">Settings</span>
          </nav>
        </div>

        <div class="settings-grid">
          <div class="soft-card settings-card">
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

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Server alarm sound (Windows)</div>
                <p class="setting-desc">Play two-tone horn beeps (or alarm.wav) on the server when an alert triggers.</p>
              </div>
              <label class="switch">
                <input id="settingServerSound" type="checkbox" checked />
                <span class="slider"></span>
              </label>
            </div>

            <div style="display:flex;gap:10px;justify-content:flex-end;">
              <button id="resetSettingsBtn" class="btn" type="button">Reset defaults</button>
              <button id="saveSettingsBtn" class="btn btn-primary" type="button">Save settings</button>
            </div>
          </div>

          <div class="soft-card settings-card">
            <h3>Console &amp; Alarm Preferences</h3>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Alert sound</div>
                <p class="setting-desc">Play loud two-tone horn siren in browser when an unauthorized alert triggers.</p>
                <p id="soundLockNote" class="setting-desc" style="color:var(--orange);margin-top:2px;">Click Sound On to enable alarm</p>
              </div>
              <label class="switch">
                <input id="settingSoundToggle" type="checkbox" />
                <span class="slider"></span>
              </label>
            </div>

            <div class="setting-row">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <label class="setting-label" for="settingAlarmVolume">Alarm volume</label>
                <span id="settingAlarmVolumeVal" class="range-val">80%</span>
              </div>
              <div class="range-wrap">
                <input id="settingAlarmVolume" type="range" min="0" max="1" step="0.05" value="0.80" />
              </div>
              <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-top:4px;">
                <p class="setting-desc">Two-tone 440/660 Hz bus horn volume (saved locally).</p>
                <div style="display:flex;gap:8px;">
                  <button id="settingsTestAlarmBtn" class="btn btn-sm" type="button">Test alarm</button>
                  <button id="settingsStopAlarmBtn" class="btn btn-sm btn-danger" type="button">Stop alarm</button>
                </div>
              </div>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">Dark theme</div>
                <p class="setting-desc">Switch between the default soft light panel and dark mode.</p>
              </div>
              <label class="switch">
                <input id="settingDarkTheme" type="checkbox" />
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

            <div class="setting-row setting-row-inline">
              <div>
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <div class="setting-label">Telegram Alerts</div>
                  <span id="settingTelegramBadge" class="tg-state-chip">Telegram: ON</span>
                </div>
                <p id="tgStatusText" class="setting-desc">Telegram Disconnected</p>
                <p id="tgMetaText" class="setting-desc" style="font-size:0.71rem;margin-top:2px;">Last Alert Time: -- · Total Alerts Sent: 0 · Skipped (paused): 0</p>
              </div>
              <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                <label class="switch" aria-label="Telegram Alerts">
                  <input id="settingTelegramToggle" type="checkbox" checked />
                  <span class="slider"></span>
                </label>
                <button id="testTelegramBtn" class="btn btn-sm" type="button">Send test Telegram</button>
              </div>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">WhatsApp photo alerts</div>
                <p id="waStatusText" class="setting-desc">WhatsApp: not configured</p>
              </div>
              <button id="testWhatsappBtn" class="btn btn-sm" type="button">Send test WhatsApp</button>
            </div>

            <div class="setting-row setting-row-inline">
              <div>
                <div class="setting-label">SMS alerts (Fast2SMS)</div>
                <p id="smsStatusText" class="setting-desc">SMS: not configured</p>
              </div>
              <button id="testSmsBtn" class="btn btn-sm" type="button">Send test SMS</button>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <!-- Top-Right Alert Toast Stack -->
  <div id="toastStack" class="toast-stack" aria-live="polite"></div>

  <!-- Register Person Modal -->
  <div id="registerModal" class="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="regModalTitle">
    <div class="modal-box">
      <div class="modal-header">
        <h3 id="regModalTitle" class="modal-title">Register Authorized Person</h3>
        <button id="regCloseX" class="icon-btn" type="button" style="height:34px;padding:0 10px;">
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
    <div class="modal-box" style="max-width:740px;">
      <div class="modal-header" style="margin-bottom:14px;">
        <div style="display:flex;align-items:center;gap:12px;min-width:0;">
          <div id="galleryAvatarWrap"></div>
          <div style="min-width:0;">
            <h3 id="galleryPersonName" class="modal-title" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Person</h3>
            <div id="gallerySubtitle" style="font-size:0.78rem;color:var(--text-secondary);margin-top:2px;"></div>
          </div>
        </div>
        <button id="galleryCloseX" class="icon-btn" type="button" style="height:34px;padding:0 10px;">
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
          <div id="lightboxCaption" style="font-size:0.9rem;font-weight:700;">Unauthorized Person Snapshot</div>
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
    <div class="modal-box" style="max-width:420px;">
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
      theme: "secmon_theme_v2",
      sidebarCollapsed: "secmon_sidebar_collapsed",
      sound: "secmon_sound_enabled",
      alarmVolume: "secmon_alarm_volume",
      activeNav: "secmon_active_nav"
    };

    let audioCtx = null;
    let soundEnabled = localStorage.getItem(STORAGE_KEYS.sound) === "true";
    const storedVolRaw = localStorage.getItem(STORAGE_KEYS.alarmVolume);
    let alarmVolume = (storedVolRaw !== null && Number.isFinite(Number(storedVolRaw)))
      ? Math.max(0, Math.min(1, Number(storedVolRaw)))
      : 0.8;
    let activeAlarmNodes = null;
    let isAlarmPlaying = false;
    let lastBrowserAlarmAtMs = 0;
    let currentAlertCooldownSec = 10;
    let initializedAlerts = false;
    let lastAlertId = null;
    let lastPeopleSig = "";
    let lastAlertsSig = "";
    let latestAlertsCache = [];
    let latestTgState = {};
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
    const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
    const topSoundBtn = document.getElementById("topSoundBtn");
    const topTelegramWrap = document.getElementById("topTelegramWrap");
    const topTelegramToggle = document.getElementById("topTelegramToggle");
    const topTelegramLabel = document.getElementById("topTelegramLabel");
    const settingTelegramToggle = document.getElementById("settingTelegramToggle");
    const settingTelegramBadge = document.getElementById("settingTelegramBadge");
    const tgPausedBanner = document.getElementById("tgPausedBanner");
    const tgPausedTurnOnBtn = document.getElementById("tgPausedTurnOnBtn");
    let telegramEnabled = true;
    const audioLockHint = document.getElementById("audioLockHint");
    const soundLockNote = document.getElementById("soundLockNote");
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    const userMenuBtn = document.getElementById("userMenuBtn");
    const userMenuDropdown = document.getElementById("userMenuDropdown");

    const settingSoundToggle = document.getElementById("settingSoundToggle");
    const settingAlarmVolume = document.getElementById("settingAlarmVolume");
    const settingAlarmVolumeVal = document.getElementById("settingAlarmVolumeVal");
    const settingDarkTheme = document.getElementById("settingDarkTheme");
    const settingSidebarCollapsed = document.getElementById("settingSidebarCollapsed");
    const settingThreshold = document.getElementById("settingThreshold");
    const settingThresholdVal = document.getElementById("settingThresholdVal");
    const settingCooldown = document.getElementById("settingCooldown");
    const settingSaveUnknown = document.getElementById("settingSaveUnknown");
    const settingServerSound = document.getElementById("settingServerSound");
    const bannerTestAlarmBtn = document.getElementById("bannerTestAlarmBtn");
    const bannerStopAlarmBtn = document.getElementById("bannerStopAlarmBtn");
    const settingsTestAlarmBtn = document.getElementById("settingsTestAlarmBtn");
    const settingsStopAlarmBtn = document.getElementById("settingsStopAlarmBtn");

    const waStatusText = document.getElementById("waStatusText");
    const testWhatsappBtn = document.getElementById("testWhatsappBtn");
    const smsStatusText = document.getElementById("smsStatusText");
    const testSmsBtn = document.getElementById("testSmsBtn");
    const tgStatusText = document.getElementById("tgStatusText");
    const tgMetaText = document.getElementById("tgMetaText");
    const testTelegramBtn = document.getElementById("testTelegramBtn");
    const sidebarTgStatus = document.getElementById("sidebarTgStatus");
    const sidebarTgDot = document.getElementById("sidebarTgDot");
    const sidebarTgMeta = document.getElementById("sidebarTgMeta");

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
       Theme, Sidebar, User Menu & Audio Alarm Engine
       ========================================================================= */
    function applyTheme(theme) {
      const isDark = theme === "dark";
      document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
      localStorage.setItem(STORAGE_KEYS.theme, isDark ? "dark" : "light");
      document.getElementById("themeIconSun").style.display = isDark ? "block" : "none";
      document.getElementById("themeIconMoon").style.display = isDark ? "none" : "block";
      if (settingDarkTheme) settingDarkTheme.checked = isDark;
    }

    function applySidebarCollapsed(collapsed) {
      document.body.classList.toggle("sidebar-collapsed", Boolean(collapsed));
      localStorage.setItem(STORAGE_KEYS.sidebarCollapsed, collapsed ? "true" : "false");
      if (settingSidebarCollapsed) settingSidebarCollapsed.checked = Boolean(collapsed);
    }

    function updateAudioLockUI() {
      const unlocked = Boolean(audioCtx && audioCtx.state === "running");
      if (audioLockHint) {
        audioLockHint.classList.toggle("hidden", unlocked);
      }
      if (soundLockNote) {
        if (!unlocked) {
          soundLockNote.textContent = "Click Sound On to enable alarm";
          soundLockNote.style.color = "var(--orange)";
        } else if (!soundEnabled) {
          soundLockNote.textContent = "Audio unlocked — turn Sound On to arm live alert alarm";
          soundLockNote.style.color = "var(--text-secondary)";
        } else {
          soundLockNote.textContent = "Audio unlocked — alarm armed";
          soundLockNote.style.color = "var(--green)";
        }
      }
    }

    function ensureAudioContext() {
      if (!audioCtx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          audioCtx = new AudioCtx();
          audioCtx.onstatechange = updateAudioLockUI;
        }
      }
      if (audioCtx && audioCtx.state === "suspended") {
        return audioCtx.resume().then(() => {
          updateAudioLockUI();
        }).catch(() => {
          updateAudioLockUI();
        });
      }
      updateAudioLockUI();
      return Promise.resolve();
    }

    function setAlarmPlayingUI(playing) {
      isAlarmPlaying = Boolean(playing);
      if (bannerStopAlarmBtn) bannerStopAlarmBtn.classList.toggle("is-sounding", isAlarmPlaying);
      if (settingsStopAlarmBtn) settingsStopAlarmBtn.classList.toggle("is-sounding", isAlarmPlaying);
    }

    function stopAlarmHorn(notifyServer = true) {
      if (activeAlarmNodes) {
        if (activeAlarmNodes.stopTimer) clearTimeout(activeAlarmNodes.stopTimer);
        try {
          if (activeAlarmNodes.masterGain && audioCtx) {
            const t = audioCtx.currentTime;
            activeAlarmNodes.masterGain.gain.cancelScheduledValues(t);
            activeAlarmNodes.masterGain.gain.setValueAtTime(0.0001, t);
            activeAlarmNodes.masterGain.disconnect();
          }
        } catch (err) {}
        try { if (activeAlarmNodes.osc1) activeAlarmNodes.osc1.stop(); } catch (err) {}
        try { if (activeAlarmNodes.osc2) activeAlarmNodes.osc2.stop(); } catch (err) {}
        try { if (activeAlarmNodes.osc1) activeAlarmNodes.osc1.disconnect(); } catch (err) {}
        try { if (activeAlarmNodes.osc2) activeAlarmNodes.osc2.disconnect(); } catch (err) {}
        activeAlarmNodes = null;
      }
      setAlarmPlayingUI(false);
      if (notifyServer) {
        fetch("/api/stop_alarm", { method: "POST" }).catch(() => {});
      }
    }

    function startAlarmHorn({ manual = false } = {}) {
      if (!manual && !soundEnabled) return;
      if (!manual) {
        const nowMs = Date.now();
        const cooldownMs = Math.max(1000, Number(currentAlertCooldownSec || 10) * 1000);
        if ((nowMs - lastBrowserAlarmAtMs) < cooldownMs) return;
        lastBrowserAlarmAtMs = nowMs;
      }

      stopAlarmHorn(false);
      ensureAudioContext().then(() => {
        if (!manual && !soundEnabled) return;
        if (!audioCtx || audioCtx.state !== "running") {
          updateAudioLockUI();
          return;
        }

        // Two-tone bus-horn / siren pattern: alternating 440 Hz and 660 Hz for 0.4s each over 6.0s
        const stepSec = 0.4;
        const steps = 15;
        const totalSec = steps * stepSec;
        const now = audioCtx.currentTime;
        const vol = Math.max(0, Math.min(1, Number(alarmVolume)));

        const masterGain = audioCtx.createGain();
        masterGain.gain.setValueAtTime(0.0001, now);
        masterGain.gain.linearRampToValueAtTime(Math.max(0.0001, vol), now + 0.025);
        masterGain.gain.setValueAtTime(Math.max(0.0001, vol), now + totalSec - 0.04);
        masterGain.gain.linearRampToValueAtTime(0.0001, now + totalSec);
        masterGain.connect(audioCtx.destination);

        const osc1 = audioCtx.createOscillator();
        const osc2 = audioCtx.createOscillator();
        const mix1 = audioCtx.createGain();
        const mix2 = audioCtx.createGain();
        osc1.type = "sawtooth";
        osc2.type = "square";
        mix1.gain.value = 0.65;
        mix2.gain.value = 0.35;

        for (let i = 0; i < steps; i++) {
          const t = now + i * stepSec;
          const freq = (i % 2 === 0) ? 440 : 660;
          osc1.frequency.setValueAtTime(freq, t);
          osc2.frequency.setValueAtTime(freq, t);
        }

        osc1.connect(mix1);
        osc2.connect(mix2);
        mix1.connect(masterGain);
        mix2.connect(masterGain);

        osc1.start(now);
        osc2.start(now);
        osc1.stop(now + totalSec + 0.03);
        osc2.stop(now + totalSec + 0.03);

        const stopTimer = setTimeout(() => {
          stopAlarmHorn(false);
        }, Math.ceil(totalSec * 1000) + 60);

        activeAlarmNodes = { osc1, osc2, masterGain, stopTimer };
        setAlarmPlayingUI(true);
      });
    }

    function playConfirmChime() {
      ensureAudioContext().then(() => {
        if (!audioCtx || audioCtx.state !== "running") return;
        const now = audioCtx.currentTime;
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(660, now);
        osc.frequency.setValueAtTime(880, now + 0.09);
        gain.gain.setValueAtTime(0.001, now);
        gain.gain.exponentialRampToValueAtTime(Math.max(0.05, alarmVolume * 0.25), now + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now);
        osc.stop(now + 0.23);
      });
    }

    function applyAlarmVolume(vol) {
      alarmVolume = Math.max(0, Math.min(1, Number(vol)));
      localStorage.setItem(STORAGE_KEYS.alarmVolume, alarmVolume.toFixed(2));
      if (settingAlarmVolume) settingAlarmVolume.value = alarmVolume.toFixed(2);
      if (settingAlarmVolumeVal) settingAlarmVolumeVal.textContent = `${Math.round(alarmVolume * 100)}%`;
      if (activeAlarmNodes && activeAlarmNodes.masterGain && audioCtx) {
        try {
          activeAlarmNodes.masterGain.gain.setValueAtTime(Math.max(0.0001, alarmVolume), audioCtx.currentTime);
        } catch (err) {}
      }
    }

    function applySoundState(enabled, playFeedback = false) {
      soundEnabled = Boolean(enabled);
      localStorage.setItem(STORAGE_KEYS.sound, soundEnabled ? "true" : "false");
      topSoundBtn.classList.toggle("sound-on", soundEnabled);
      document.getElementById("soundIconOn").style.display = soundEnabled ? "block" : "none";
      document.getElementById("soundIconOff").style.display = soundEnabled ? "none" : "block";
      document.getElementById("topSoundLabel").textContent = soundEnabled ? "Sound On" : "Sound Off";
      if (settingSoundToggle) settingSoundToggle.checked = soundEnabled;
      if (!soundEnabled) {
        stopAlarmHorn(false);
      } else if (playFeedback) {
        playConfirmChime();
      }
      updateAudioLockUI();
    }

    function handleFirstInteractionUnlock() {
      if (!audioCtx || audioCtx.state !== "running") {
        ensureAudioContext();
      } else {
        document.removeEventListener("pointerdown", handleFirstInteractionUnlock, true);
        document.removeEventListener("click", handleFirstInteractionUnlock, true);
        document.removeEventListener("keydown", handleFirstInteractionUnlock, true);
      }
    }
    document.addEventListener("pointerdown", handleFirstInteractionUnlock, true);
    document.addEventListener("click", handleFirstInteractionUnlock, true);
    document.addEventListener("keydown", handleFirstInteractionUnlock, true);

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
      if (userMenuDropdown) {
        userMenuDropdown.classList.remove("open");
        userMenuBtn.setAttribute("aria-expanded", "false");
      }
    }

    // Restore persisted UI state (Light theme default)
    applyTheme(localStorage.getItem(STORAGE_KEYS.theme) || "light");
    applySidebarCollapsed(localStorage.getItem(STORAGE_KEYS.sidebarCollapsed) === "true");
    applyAlarmVolume(alarmVolume);
    applySoundState(soundEnabled, false);
    switchNav(localStorage.getItem(STORAGE_KEYS.activeNav) || "live");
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

    sidebarToggleBtn.addEventListener("click", () => {
      if (window.innerWidth <= 960) {
        document.body.classList.toggle("mobile-drawer-open");
      } else {
        applySidebarCollapsed(!document.body.classList.contains("sidebar-collapsed"));
      }
    });
    sidebarBackdrop.addEventListener("click", () => {
      document.body.classList.remove("mobile-drawer-open");
    });

    if (userMenuBtn && userMenuDropdown) {
      userMenuBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const isOpen = userMenuDropdown.classList.toggle("open");
        userMenuBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });
      userMenuDropdown.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-quick-nav]");
        if (btn) switchNav(btn.getAttribute("data-quick-nav"));
      });
      document.addEventListener("click", (e) => {
        if (!e.target.closest(".user-menu-wrap")) {
          userMenuDropdown.classList.remove("open");
          userMenuBtn.setAttribute("aria-expanded", "false");
        }
      });
    }

    document.getElementById("dashViewPeopleBtn").addEventListener("click", () => switchNav("people"));
    document.getElementById("dashViewAllAlertsBtn").addEventListener("click", () => switchNav("alerts"));
    document.getElementById("dashQuickRegBtn").addEventListener("click", () => openRegisterModal(""));

    topSoundBtn.addEventListener("click", () => applySoundState(!soundEnabled, true));
    if (audioLockHint) {
      audioLockHint.addEventListener("click", () => applySoundState(true, true));
    }
    settingSoundToggle.addEventListener("change", () => applySoundState(settingSoundToggle.checked, true));
    if (settingAlarmVolume) {
      settingAlarmVolume.addEventListener("input", () => applyAlarmVolume(settingAlarmVolume.value));
    }

    async function handleTestAlarmClick() {
      startAlarmHorn({ manual: true });
      try {
        const resp = await fetch("/api/test_alarm", { method: "POST" });
        const data = await resp.json().catch(() => ({}));
        showToast({
          title: "Test Alarm Active",
          meta: data.server_played
            ? "Browser horn + Windows server alarm active (~6s)."
            : `Browser horn active (~6s). ${data.message || ""}`.trim(),
          isInfo: true
        });
      } catch (err) {
        showToast({ title: "Browser Alarm Active", meta: "Playing two-tone bus horn (~6s).", isInfo: true });
      }
    }

    function handleStopAlarmClick() {
      stopAlarmHorn(true);
      showToast({ title: "Alarm Stopped", meta: "Browser and server alarm silenced.", isInfo: true });
    }

    if (bannerTestAlarmBtn) bannerTestAlarmBtn.addEventListener("click", handleTestAlarmClick);
    if (settingsTestAlarmBtn) settingsTestAlarmBtn.addEventListener("click", handleTestAlarmClick);
    if (bannerStopAlarmBtn) bannerStopAlarmBtn.addEventListener("click", handleStopAlarmClick);
    if (settingsStopAlarmBtn) settingsStopAlarmBtn.addEventListener("click", handleStopAlarmClick);

    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
    if (settingDarkTheme) {
      settingDarkTheme.addEventListener("change", () => {
        applyTheme(settingDarkTheme.checked ? "dark" : "light");
      });
    }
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
        save_unknown_faces: Boolean(settingSaveUnknown.checked),
        alarm_server_sound: Boolean(settingServerSound ? settingServerSound.checked : true)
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
      if (settingServerSound) settingServerSound.checked = true;
      const resp = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          match_threshold: 0.363,
          alert_cooldown: 10,
          save_unknown_faces: true,
          alarm_server_sound: true
        })
      });
      if (resp.ok) {
        showToast({ title: "Defaults Restored", meta: "Threshold 0.363 · Cooldown 10s", isInfo: true });
        fetchStatus();
      }
    });

    function renderChannelStatus(statusEl, info, defaultText) {
      if (!statusEl) return;
      const text = (info && info.status) ? info.status : defaultText;
      const state = (info && info.state) ? info.state : "not_configured";
      statusEl.textContent = text;
      statusEl.classList.toggle("wa-status-ok", state === "connected");
      statusEl.classList.toggle("wa-status-err", state === "error");
    }

    function bindChannelTestButton(btn, endpoint, statusEl, idleLabel, unconfiguredText, okTitle, errTitle) {
      if (!btn) return;
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Sending...";
        try {
          const resp = await fetch(endpoint, { method: "POST" });
          const data = await resp.json().catch(() => ({}));
          if (data.status) {
            renderChannelStatus(
              statusEl,
              {
                status: data.status,
                state: resp.ok
                  ? "connected"
                  : (data.status === unconfiguredText ? "not_configured" : "error")
              },
              unconfiguredText
            );
          }
          showToast({
            title: resp.ok ? okTitle : errTitle,
            meta: data.message || data.error || data.status || "Request completed.",
            isInfo: resp.ok
          });
          fetchStatus();
        } catch (err) {
          showToast({ title: errTitle, meta: "Network error reaching server." });
        } finally {
          btn.disabled = false;
          btn.textContent = idleLabel;
        }
      });
    }

    function applyTelegramEnabledUI(enabled) {
      telegramEnabled = Boolean(enabled);
      if (topTelegramToggle) topTelegramToggle.checked = telegramEnabled;
      if (settingTelegramToggle) settingTelegramToggle.checked = telegramEnabled;
      const badgeTxt = telegramEnabled ? "Telegram: ON" : "Telegram: PAUSED";
      if (topTelegramLabel) topTelegramLabel.textContent = badgeTxt;
      if (topTelegramWrap) topTelegramWrap.classList.toggle("paused", !telegramEnabled);
      if (settingTelegramBadge) {
        settingTelegramBadge.textContent = badgeTxt;
        settingTelegramBadge.classList.toggle("paused", !telegramEnabled);
      }
      if (tgPausedBanner) tgPausedBanner.classList.toggle("visible", !telegramEnabled);
    }

    async function loadTelegramEnabledState() {
      try {
        const resp = await fetch("/api/telegram/enabled");
        if (!resp.ok) return;
        const data = await resp.json();
        if (typeof data.enabled === "boolean") {
          applyTelegramEnabledUI(data.enabled);
        }
        if (data.telegram) renderTelegramStatus(data.telegram);
      } catch (err) {}
    }

    async function setTelegramEnabledRemote(nextEnabled) {
      try {
        const resp = await fetch("/api/telegram/enabled", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: Boolean(nextEnabled) })
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          showToast({ title: "Telegram Toggle Failed", meta: data.error || "Could not update state." });
          loadTelegramEnabledState();
          return;
        }
        applyTelegramEnabledUI(Boolean(data.enabled));
        if (data.telegram) renderTelegramStatus(data.telegram);
        showToast({
          title: data.enabled ? "Telegram alerts resumed" : "Telegram alerts paused",
          meta: data.enabled
            ? "Phone alerts are active for future unauthorized detections."
            : "Phone notifications are stopped until turned back ON.",
          isInfo: true
        });
        fetchStatus();
      } catch (err) {
        showToast({ title: "Network Error", meta: "Could not reach server to update Telegram state." });
        loadTelegramEnabledState();
      }
    }

    function handleTelegramToggleRequest(wantEnabled) {
      if (wantEnabled) {
        setTelegramEnabledRemote(true);
      } else {
        // Keep switches visually ON until the user confirms pausing phone alerts
        applyTelegramEnabledUI(true);
        openConfirm({
          title: "Pause Telegram Alerts?",
          message: "Phone alerts will stop. Continue?",
          confirmLabel: "Pause Alerts",
          onConfirm: async () => {
            await setTelegramEnabledRemote(false);
          }
        });
      }
    }

    function renderTelegramStatus(tg) {
      const connected = Boolean(tg && tg.connected);
      const enabled = (tg && typeof tg.enabled === "boolean") ? tg.enabled : telegramEnabled;
      applyTelegramEnabledUI(enabled);

      const baseStatus = (tg && tg.status) ? tg.status : (connected ? "Telegram Connected" : "Telegram Disconnected");
      const lastAt = (tg && tg.last_alert_time) ? tg.last_alert_time : "--";
      const totalSent = Number((tg && tg.total_alerts_sent) || 0);
      const skippedPaused = Number((tg && tg.skipped_paused) || 0);
      if (tgStatusText) {
        tgStatusText.textContent = enabled ? baseStatus : `${baseStatus} · Alerts PAUSED`;
        tgStatusText.classList.toggle("wa-status-ok", connected && enabled);
        tgStatusText.classList.toggle("wa-status-err", !connected || !enabled);
      }
      if (tgMetaText) {
        tgMetaText.textContent = `Last Alert Time: ${lastAt} · Total Alerts Sent: ${totalSent} · Skipped (paused): ${skippedPaused}`;
      }
      if (sidebarTgStatus) {
        sidebarTgStatus.textContent = enabled ? baseStatus : `${baseStatus} · Alerts PAUSED`;
        sidebarTgStatus.style.color = !enabled ? "var(--orange)" : (connected ? "var(--green)" : "var(--red)");
      }
      if (sidebarTgDot) {
        sidebarTgDot.style.background = !enabled ? "var(--orange)" : (connected ? "var(--green)" : "var(--red)");
      }
      if (sidebarTgMeta) {
        sidebarTgMeta.textContent = `Last Alert: ${lastAt} · Sent: ${totalSent}${skippedPaused > 0 ? ` · Skipped: ${skippedPaused}` : ""}`;
      }
    }

    if (topTelegramToggle) {
      topTelegramToggle.addEventListener("change", () => handleTelegramToggleRequest(topTelegramToggle.checked));
    }
    if (settingTelegramToggle) {
      settingTelegramToggle.addEventListener("change", () => handleTelegramToggleRequest(settingTelegramToggle.checked));
    }
    if (tgPausedTurnOnBtn) {
      tgPausedTurnOnBtn.addEventListener("click", () => handleTelegramToggleRequest(true));
    }

    if (testTelegramBtn) {
      testTelegramBtn.addEventListener("click", async () => {
        testTelegramBtn.disabled = true;
        testTelegramBtn.textContent = "Sending...";
        try {
          const resp = await fetch("/api/test_telegram", { method: "POST" });
          const data = await resp.json().catch(() => ({}));
          showToast({
            title: resp.ok ? "Telegram Test Sent" : "Telegram Test Failed",
            meta: data.message || data.error || data.status || "Request completed.",
            isInfo: resp.ok
          });
          fetchStatus();
        } catch (err) {
          showToast({ title: "Telegram Test Failed", meta: "Network error reaching server." });
        } finally {
          testTelegramBtn.disabled = false;
          testTelegramBtn.textContent = "Send test Telegram";
        }
      });
    }

    bindChannelTestButton(
      testWhatsappBtn,
      "/api/test_whatsapp",
      waStatusText,
      "Send test WhatsApp",
      "WhatsApp: not configured",
      "WhatsApp Test Sent",
      "WhatsApp Test Failed"
    );
    bindChannelTestButton(
      testSmsBtn,
      "/api/test_sms",
      smsStatusText,
      "Send test SMS",
      "SMS: not configured",
      "SMS Test Sent",
      "SMS Test Failed"
    );

    /* =========================================================================
       Helpers: Escaping, Short IDs, Relative Time, Toast & Confirm Dialog
       ========================================================================= */
    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text == null ? "" : String(text);
      return div.innerHTML;
    }

    function getInitials(name) {
      const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
      if (!parts.length) return "?";
      if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
      return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }

    function formatShortAlertId(rawId, idx) {
      const s = String(rawId || "");
      const m = s.match(/(\d{6})_(\d{3})/);
      if (m) return `#${m[1]}-${m[2]}`;
      return `#ALT-${String(idx + 1).padStart(2, "0")}`;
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

    function getAlertDispatchPill(idx, tg) {
      if (!tg || !tg.configured) {
        return { cls: "local", label: "Logged" };
      }
      if (idx === 0 && Number(tg.queue_depth || 0) > 0) {
        return { cls: "pending", label: "Pending" };
      }
      if (tg.connected) {
        return { cls: "sent", label: "Sent" };
      }
      return { cls: "failed", label: "Failed" };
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

    function handleSnapshotClickDelegate(e) {
      const trigger = e.target.closest("[data-snapshot-url]");
      if (!trigger) return;
      openLightbox(trigger.getAttribute("data-snapshot-url"), trigger.getAttribute("data-alert-time") || "");
    }
    document.getElementById("recentAlertsBody").addEventListener("click", handleSnapshotClickDelegate);
    document.getElementById("alertsTimeline").addEventListener("click", handleSnapshotClickDelegate);

    document.getElementById("clearAlertsBtn").addEventListener("click", () => {
      openConfirm({
        title: "Clear all alerts?",
        message: "This will permanently delete all recorded alert entries and saved snapshot thumbnails.",
        confirmLabel: "Clear all",
        onConfirm: async () => {
          await fetch("/api/alerts/clear", { method: "POST" });
          lastAlertId = null;
          lastAlertsSig = "";
          fetchStatus();
          showToast({ title: "Alerts Cleared", meta: "All alert logs and snapshots were removed.", isInfo: true });
        }
      });
    });

    /* =========================================================================
       People Grid, Dashboard People Widget, Gallery & Register Person Modal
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

    document.getElementById("openRegisterBtn").addEventListener("click", () => openRegisterModal(""));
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

    document.getElementById("dashPeopleList").addEventListener("click", (e) => {
      const row = e.target.closest("[data-person-name]");
      if (row) openPersonGallery(row.getAttribute("data-person-name"));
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
        if (userMenuDropdown) {
          userMenuDropdown.classList.remove("open");
          userMenuBtn.setAttribute("aria-expanded", "false");
        }
      }
    });

    /* =========================================================================
       Renderers (Dashboard Widgets, People Cards, Alerts Tables & Polling)
       ========================================================================= */
    function renderPeople(people) {
      document.getElementById("navPeopleBadge").textContent = people.length;

      const totalSamples = people.reduce((acc, p) => acc + Number(p.samples || 0), 0);
      document.getElementById("dashRegPeopleVal").textContent =
        `${people.length} person${people.length === 1 ? "" : "s"} · ${totalSamples} samples`;
      document.getElementById("dashRegProgressFill").style.width =
        `${Math.min(100, Math.max(8, people.length * 16))}%`;

      const sig = JSON.stringify(people);
      if (sig === lastPeopleSig) return;
      lastPeopleSig = sig;

      const dashList = document.getElementById("dashPeopleList");
      const grid = document.getElementById("peopleGrid");

      if (!people.length) {
        dashList.innerHTML = '<div class="empty-state">No registered people yet.</div>';
        grid.innerHTML = '<div class="soft-card empty-state" style="grid-column:1/-1;">No registered people yet. Click "Register person" to add someone.</div>';
        return;
      }

      dashList.innerHTML = people.map((p) => {
        const safeName = escapeHtml(p.name);
        const initials = escapeHtml(getInitials(p.name));
        const photoCount = Number(p.photo_count || 0);
        const cacheKey = `?v=${encodeURIComponent(String(p.samples || 0))}_${encodeURIComponent(String(photoCount))}`;
        const avatarHtml = p.profile_url
          ? `<img class="person-avatar-img" src="${escapeHtml(p.profile_url)}${cacheKey}" alt="${safeName}" />`
          : `<div class="person-avatar">${initials}</div>`;
        return `
          <div class="dash-person-row" data-person-name="${safeName}">
            <div class="dash-person-left">
              ${avatarHtml}
              <div style="min-width:0;">
                <div class="person-name">${safeName}</div>
                <div class="person-samples">${p.samples} sample${p.samples === 1 ? "" : "s"}${photoCount > 0 ? ` · ${photoCount} photo${photoCount === 1 ? "" : "s"}` : ""}</div>
              </div>
            </div>
            <span class="pill-active">Active</span>
          </div>
        `;
      }).join("");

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
          <div class="soft-card person-card" data-person-name="${safeName}">
            <div class="person-card-top">
              <div class="person-card-left">
                ${avatarHtml}
                <div style="min-width:0;">
                  <div class="person-name">${safeName}</div>
                  <div class="person-samples">${p.samples} face sample${p.samples === 1 ? "" : "s"}${photoCount > 0 ? ` · ${photoCount} photo${photoCount === 1 ? "" : "s"}` : ""}</div>
                </div>
              </div>
              <span class="pill-active">Active</span>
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

    function buildAlertRowHtml(a, idx, tg) {
      const cnt = Number(a.count || 1);
      const rel = formatRelativeTime(a.timestamp);
      const safeUrl = escapeHtml(a.snapshot_url);
      const safeTime = escapeHtml(a.time || "--");
      const shortId = escapeHtml(formatShortAlertId(a.id, idx));
      const pill = getAlertDispatchPill(idx, tg);
      return `
        <tr>
          <td><span class="alert-id-badge">${shortId}</span></td>
          <td>
            <div class="table-time-main">${safeTime}</div>
            <div class="table-time-rel alert-rel" data-ts="${escapeHtml(a.timestamp)}">${escapeHtml(rel)}</div>
          </td>
          <td><strong>${cnt}</strong> person${cnt === 1 ? "" : "s"}</td>
          <td>
            <img class="alert-thumb" src="${safeUrl}" data-snapshot-url="${safeUrl}" data-alert-time="${safeTime}" alt="Alert Snapshot" loading="lazy" />
          </td>
          <td><span class="status-pill ${pill.cls}">${pill.label}</span></td>
          <td>
            <button class="eye-btn" type="button" title="Inspect Snapshot" data-snapshot-url="${safeUrl}" data-alert-time="${safeTime}" aria-label="View snapshot ${shortId}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
                <circle cx="12" cy="12" r="3"></circle>
              </svg>
            </button>
          </td>
        </tr>
      `;
    }

    function renderAlerts(alerts, tg) {
      latestAlertsCache = alerts;
      latestTgState = tg || {};

      const badge = document.getElementById("navAlertsBadge");
      badge.textContent = alerts.length;
      badge.classList.toggle("zero", alerts.length === 0);
      document.getElementById("clearAlertsBtn").disabled = alerts.length === 0;

      // Compute "Alerts today" KPI from alert timestamps matching local calendar date
      const nowD = new Date();
      const todayPrefix = `${nowD.getFullYear()}-${String(nowD.getMonth() + 1).padStart(2, "0")}-${String(nowD.getDate()).padStart(2, "0")}`;
      const alertsTodayCount = alerts.filter((a) => String(a.time || "").startsWith(todayPrefix)).length;
      document.getElementById("kpiAlertsToday").textContent = String(alertsTodayCount);

      const sig = JSON.stringify({ alerts, tgConnected: Boolean(tg && tg.connected), qd: Number((tg && tg.queue_depth) || 0) });
      if (sig === lastAlertsSig) {
        document.querySelectorAll(".alert-rel[data-ts]").forEach((el) => {
          el.textContent = formatRelativeTime(el.getAttribute("data-ts"));
        });
        return;
      }
      lastAlertsSig = sig;

      const recentBody = document.getElementById("recentAlertsBody");
      const fullBody = document.getElementById("alertsTimeline");

      if (!alerts.length) {
        recentBody.innerHTML = '<tr><td colspan="6" class="empty-state">No unauthorized alerts recorded yet.</td></tr>';
        fullBody.innerHTML = '<tr><td colspan="6" class="empty-state">No unauthorized alerts recorded yet.</td></tr>';
        return;
      }

      recentBody.innerHTML = alerts.slice(0, 6).map((a, idx) => buildAlertRowHtml(a, idx, tg)).join("");
      fullBody.innerHTML = alerts.map((a, idx) => buildAlertRowHtml(a, idx, tg)).join("");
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

        // Wide Security Status Card
        const banner = document.getElementById("securityBanner");
        banner.classList.toggle("alert", alertActive);
        document.getElementById("securityBannerText").textContent = alertActive ? "ALERT" : "SECURE";
        document.getElementById("securityBannerMeta").textContent = online
          ? (alertActive ? `Unrecognized person in view · ${data.rtsp_target || ""}` : `Online · ${data.rtsp_target || "Perimeter clear"}`)
          : "Offline — attempting auto-reconnect";

        // Status Card Telegram Progress Row
        const tg = data.telegram || {};
        const tgSent = Number(tg.total_alerts_sent || 0);
        document.getElementById("dashTgSentVal").textContent =
          `${tgSent} sent · ${tg.connected ? "Connected" : "Disconnected"}`;
        document.getElementById("dashTgProgressFill").style.width =
          `${tgSent === 0 ? 6 : Math.min(100, Math.max(14, tgSent * 4))}%`;

        // Video Panel & Overlays
        const videoPanel = document.getElementById("videoPanel");
        videoPanel.classList.toggle("offline", !online);
        videoPanel.classList.toggle("is-alert", alertActive);
        const hudLive = document.getElementById("hudLiveBadge");
        hudLive.classList.toggle("offline", !online);
        document.getElementById("hudLiveText").textContent = online ? "LIVE" : "OFFLINE";
        document.getElementById("hudFps").textContent = `${fpsStr} FPS`;

        // 4 KPI Cards
        document.getElementById("kpiAuth").textContent = data.authorized;
        document.getElementById("kpiUnauth").textContent = data.unauthorized;
        document.getElementById("kpiFps").textContent = fpsStr;
        const kpiCamSub = document.getElementById("kpiCamSub");
        kpiCamSub.textContent = online ? "Camera Online" : "Camera Offline";
        kpiCamSub.style.color = online ? "var(--green)" : "var(--red)";

        currentAlertCooldownSec = Math.max(1, Number(data.alert_cooldown ?? 10));

        // Settings initialization (never overwrite user input while editing)
        if (!settingsInitialized) {
          settingsInitialized = true;
          const tVal = Number(data.match_threshold ?? 0.363).toFixed(3);
          settingThreshold.value = tVal;
          settingThresholdVal.textContent = tVal;
          settingCooldown.value = Math.round(Number(data.alert_cooldown ?? 10));
          settingSaveUnknown.checked = data.save_unknown_faces !== false;
          if (settingServerSound) settingServerSound.checked = data.alarm_server_sound !== false;
        }
        const backendLabel = data.face_backend || "sface";
        const marginLabel = Number(data.match_margin ?? 0.05).toFixed(2);
        document.getElementById("settingBackendInfo").textContent = `Backend: ${backendLabel} · Margin: ${marginLabel}`;
        renderChannelStatus(waStatusText, data.whatsapp, "WhatsApp: not configured");
        renderChannelStatus(smsStatusText, data.sms, "SMS: not configured");
        renderTelegramStatus(tg);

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

        // Render People & Alerts Tables
        renderPeople(data.registered_people || []);
        const alerts = data.alerts || [];
        renderAlerts(alerts, tg);

        // New Alert Notification (Toast + Loud Two-Tone Horn respecting cooldown)
        const newest = alerts.length ? alerts[0] : null;
        const newestId = newest ? newest.id : null;
        if (!initializedAlerts) {
          initializedAlerts = true;
          lastAlertId = newestId;
        } else if (newestId && newestId !== lastAlertId) {
          lastAlertId = newestId;
          startAlarmHorn({ manual: false });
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

    loadTelegramEnabledState();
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
            srv_sound = (
                bool(payload["alarm_server_sound"])
                if "alarm_server_sound" in payload and payload["alarm_server_sound"] is not None
                else None
            )
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid setting value."}), 400
        ok, message = engine.update_settings(
            match_threshold=thresh,
            alert_cooldown=cool,
            save_unknown_faces=save_unk,
            alarm_server_sound=srv_sound,
        )
        code = 200 if ok else 400
        return jsonify({"ok": ok, "message": message, "error": None if ok else message}), code

    @app.route("/api/test_alarm", methods=["POST"])
    def api_test_alarm():
        ok, message = engine.trigger_test_server_alarm()
        return jsonify({"ok": True, "server_played": ok, "message": message}), 200

    @app.route("/api/stop_alarm", methods=["POST"])
    def api_stop_alarm():
        engine.stop_server_alarm()
        return jsonify({"ok": True, "message": "Alarm stopped."}), 200

    @app.route("/api/test_whatsapp", methods=["POST"])
    def api_test_whatsapp():
        code, payload = engine.send_test_whatsapp()
        return jsonify(payload), code

    @app.route("/api/test_sms", methods=["POST"])
    def api_test_sms():
        code, payload = engine.send_test_sms()
        return jsonify(payload), code

    @app.route("/api/test_telegram", methods=["POST"])
    def api_test_telegram():
        code, payload = engine.send_test_telegram()
        return jsonify(payload), code

    @app.route("/api/telegram/enabled", methods=["GET", "POST"])
    def api_telegram_enabled():
        if request.method == "GET":
            return jsonify({
                "ok": True,
                "enabled": engine.is_telegram_enabled(),
                "telegram": engine._get_telegram_status_snapshot(),
            }), 200
        payload = request.get_json(silent=True) or {}
        if "enabled" not in payload or not isinstance(payload["enabled"], bool):
            return jsonify({"ok": False, "error": "JSON body must contain boolean 'enabled'."}), 400
        res = engine.set_telegram_enabled(bool(payload["enabled"]))
        return jsonify(res), 200

    @app.route("/snapshots/<path:filename>")
    def serve_snapshot(filename: str):
        return send_from_directory(SNAPSHOTS_DIR, filename)

    return app


if __name__ == "__main__":
    flask_app = create_app(start_engine=True)
    logger.info("Starting web UI at http://%s:%d", HOST, PORT)
    flask_app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)
