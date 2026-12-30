"""Central project settings. Every tunable value lives here."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REVIEW_DIR = BASE_DIR / "review"            # snapshots of uncertain passages, for a person to check

PEOPLE_FILE = DATA_DIR / "people.json"      # enrolled people: names + face embeddings
FACES_DIR = DATA_DIR / "faces"              # enrollment face photos (lets `reindex` rebuild embeddings for a new model)
EXCEL_FILE = BASE_DIR / "attendance.xlsx"   # output file with entry/exit records

# ---------- Models ----------
# Detector:   "scrfd_500m" (fast, finds small / half-hidden faces) | "scrfd_10g" (slower) | "yunet" (old)
# Recognizer: "arcface_r50" (most accurate) | "arcface_mbf" (fast) | "sface" (old)
# The InsightFace models (SCRFD, ArcFace) are free for research / non-commercial use only.
DETECTOR = "scrfd_500m"
RECOGNIZER = "arcface_r50"
SCRFD_INPUT_SIZE = 0            # 0 = automatic: detect near the frame's own resolution
SCRFD_MAX_INPUT = 1280         # upper limit for the automatic size (speed)

MODELS = {
    "yunet": {"kind": "yunet", "file": "face_detection_yunet_2023mar.onnx", "min_bytes": 100_000, "urls": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"]},
    "sface": {"kind": "sface", "file": "face_recognition_sface_2021dec.onnx", "min_bytes": 10_000_000, "urls": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"]},
    "scrfd_10g": {"kind": "scrfd", "file": "det_10g.onnx", "min_bytes": 16_000_000, "urls": [
        "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx", "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_l/det_10g.onnx"]},
    "scrfd_500m": {"kind": "scrfd", "file": "det_500m.onnx", "min_bytes": 2_400_000, "urls": [
        "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/det_500m.onnx"]},
    "arcface_r50": {"kind": "arcface", "file": "w600k_r50.onnx", "min_bytes": 170_000_000, "urls": [
        "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx", "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_l/w600k_r50.onnx"]},
    "arcface_mbf": {"kind": "arcface", "file": "w600k_mbf.onnx", "min_bytes": 13_000_000, "urls": [
        "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/w600k_mbf.onnx"]},
}

# ---------- Detection and recognition ----------
DETECT_SCORE_THRESHOLD = 0.40   # low on purpose: half-hidden faces score low; bad frames are filtered by quality
NMS_THRESHOLD = 0.3
TOP_K = 5000
ENHANCE_RETRY = True            # no face found -> retry on an enhanced frame (dark car, glare, backlight)
ENHANCE_FACE = True             # enhance dark / low-contrast face crops before the embedding
FLIP_TTA = True                 # average the embedding with the mirrored face (more stable)
TOP_N_SAMPLES = 3               # a person's score = mean of their best N sample similarities
MIN_FACE_SIZE = 40              # faces smaller than this (pixels) are ignored
MIN_QUALITY = 0.12              # frames below this quality are not used at all

# Thresholds per recognizer (cosine similarity; measured on LFW, see README "Accuracy").
#   match  : one good frame is enough to accept the identity
#   fused  : accepted when the quality-weighted fusion of several frames reaches this
#   review : below "fused" but above this -> logged as "needs review" with a photo, never as entry/exit
#   margin : best person must beat the second-best person by this much
THRESHOLDS = {
    "arcface_r50": {"match": 0.40, "fused": 0.34, "review": 0.24, "margin": 0.08},
    "arcface_mbf": {"match": 0.42, "fused": 0.36, "review": 0.26, "margin": 0.08},
    "sface":       {"match": 0.40, "fused": 0.36, "review": 0.30, "margin": 0.05},
}

# ---------- Passage logic (one face track = one person passing the camera) ----------
TRACK_IOU = 0.25                # box overlap needed to continue the same track in the next frame
TRACK_MAX_MISSES = 8            # frames a track survives without a detection (wheel / hand / glare hides the face)
MIN_TRACK_FRAMES = 3            # usable frames needed before a track can be decided
MAX_TRACK_FRAMES = 40           # frames kept per track (the best ones by quality)
REPORT_MIN_DET = 0.60           # an unrecognized track is reported (Review sheet) only if it surely was a face
DECIDE_TIMEOUT = 6.0            # seconds: an undecided track is closed as "needs review" or "unknown" after this

# ---------- Entry/exit logic ----------
CONFIRM_FRAMES = 5              # consecutive frames a person must be recognized before logging
MIN_GAP_SECONDS = 20            # minimum time between two records of the same person
LEAVE_SECONDS = 2.0             # person must be out of view this long before the next record is possible
BANNER_SECONDS = 3.0            # how long the on-screen confirmation banner stays visible

# ---------- Backward compatibility ----------
MATCH_THRESHOLD = THRESHOLDS[RECOGNIZER]["match"]
MIN_MARGIN = THRESHOLDS[RECOGNIZER]["margin"]
DETECTOR_MODEL = MODELS_DIR / MODELS[DETECTOR]["file"]
RECOGNIZER_MODEL = MODELS_DIR / MODELS[RECOGNIZER]["file"]

# ---------- Enrollment ----------
ENROLL_SAMPLES = 10
ENROLL_INTERVAL = 0.7           # seconds between two captured samples
ENROLL_MIN_FACE_SIZE = 110
ENROLL_MIN_SCORE = 0.50   # SCRFD confidence of a clear face is usually 0.6-0.9
ENROLL_SAME_PERSON_MIN = 0.35   # a new sample must be at least this similar to the first one

# ---------- Camera ----------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
