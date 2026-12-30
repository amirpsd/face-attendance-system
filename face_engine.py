# -*- coding: utf-8 -*-
"""Face engine.

Detection : SCRFD (InsightFace, robust to small / partly hidden / tilted faces) or YuNet (OpenCV Zoo, light).
Embedding : ArcFace (InsightFace w600k, 512-d) or SFace (OpenCV Zoo, 128-d).
All models run with OpenCV DNN only (no extra library).

A detection row has the YuNet layout used everywhere in the project:
    x, y, w, h, 10 landmark coordinates (eye, eye, nose, mouth, mouth; image-left first), score
"""
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

import config
from enhance import enhance, needs_enhancement, to_bgr

# ArcFace reference positions of the 5 landmarks in a 112x112 crop
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


# ====================================================================== model files
def _download(urls, dest: Path, min_bytes: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        # curl resumes interrupted downloads and uses the system proxy (helps on slow / filtered networks)
        if shutil.which("curl"):
            for _ in range(8):
                print(f"Downloading: {url}")
                rc = subprocess.call(["curl", "-L", "-C", "-", "--retry", "3", "-o", str(tmp), url])
                if rc in (0, 33) or (tmp.exists() and tmp.stat().st_size >= min_bytes):
                    break
        else:
            try:
                print(f"Downloading: {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out, 1 << 16)
            except Exception as exc:  # noqa: BLE001
                print(f"Download failed: {exc}")
        if tmp.exists() and tmp.stat().st_size >= min_bytes:
            tmp.replace(dest)
            return True
        print("Download incomplete, trying the next URL.")
        if tmp.exists():
            tmp.unlink()
    return False


def ensure_model(name: str) -> Path:
    spec = config.MODELS[name]
    path = config.MODELS_DIR / spec["file"]
    if path.exists() and path.stat().st_size >= spec["min_bytes"]:
        return path
    if not _download(spec["urls"], path, spec["min_bytes"]):
        print(f"\nError: model file not found / could not be downloaded: {spec['file']}\n"
              f"Download it manually and put it in the models folder:\n  " + "\n  ".join(spec["urls"]))
        sys.exit(1)
    return path


def ensure_models() -> None:
    """Download the model files of the selected detector and recognizer if they are missing (or broken)."""
    for name in (config.DETECTOR, config.RECOGNIZER):
        ensure_model(name)


def _ascii_model_path(path: Path) -> str:
    """On Windows, OpenCV cannot read a model from a path containing non-ASCII characters
    (e.g. a Persian folder name). In that case the model is copied to an ASCII-only
    location and loaded from there."""
    if str(path).isascii():
        return str(path)
    bases = [os.environ.get("PUBLIC"), os.environ.get("ProgramData"), tempfile.gettempdir(),
             os.path.splitdrive(str(path))[0] + os.sep if os.path.splitdrive(str(path))[0] else None]
    for base in bases:
        if not base or not str(base).isascii():
            continue
        dest = Path(base) / "face_attendance_models" / path.name
        try:
            if not (dest.exists() and dest.stat().st_size == path.stat().st_size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            return str(dest)
        except OSError:
            continue
    print("Error: the project path contains non-ASCII characters and the model could not be copied "
          "to a fallback location.\nMove the project folder to an ASCII-only path, e.g. C:\\face-attendance-system")
    sys.exit(1)


def _net(name: str):
    net = cv2.dnn.readNetFromONNX(_ascii_model_path(ensure_model(name)))
    return net


def _nms(rows: np.ndarray, iou: float) -> np.ndarray:
    if len(rows) == 0:
        return rows
    keep = cv2.dnn.NMSBoxes(rows[:, :4].tolist(), rows[:, 14].tolist(), 0.0, iou)
    keep = np.array(keep).reshape(-1)
    return rows[keep]


# ====================================================================== detectors
class ScrfdDetector:
    """SCRFD face detector (InsightFace) decoded for OpenCV DNN.
    input_size = 0 (auto): the frame is processed near its own resolution (long side clamped to
    [320, max_input]), so the small face of a driver a few meters away is not shrunk away."""
    STRIDES = (8, 16, 32)
    ANCHORS = 2

    def __init__(self, name: str, score_threshold: float, nms_threshold: float, input_size: int = 0,
                 max_input: int = 1280):
        self.net = _net(name)
        self.out_names = self.net.getUnconnectedOutLayersNames()
        self.size = input_size
        self.max_input = max_input
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._centers = {}

    def _anchor_centers(self, stride, ih, iw):
        key = (stride, ih, iw)
        if key not in self._centers:
            ys, xs = np.mgrid[:ih // stride, :iw // stride]
            c = (np.stack([xs, ys], axis=-1).reshape(-1, 2) * stride).astype(np.float32)
            self._centers[key] = np.repeat(c, self.ANCHORS, axis=0)
        return self._centers[key]

    def _input_shape(self, h, w):
        if self.size:                                   # fixed square input (classic InsightFace behaviour)
            scale = self.size / max(h, w)
            return scale, self.size, self.size
        target = min(max(max(h, w), 320), self.max_input)
        scale = target / max(h, w)
        ih = int(np.ceil(h * scale / 32) * 32)
        iw = int(np.ceil(w * scale / 32) * 32)
        return scale, ih, iw

    def detect(self, img: np.ndarray, score_threshold=None) -> np.ndarray:
        thr = self.score_threshold if score_threshold is None else score_threshold
        h, w = img.shape[:2]
        scale, ih, iw = self._input_shape(h, w)
        nh, nw = min(ih, int(round(h * scale))), min(iw, int(round(w * scale)))
        canvas = np.zeros((ih, iw, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (iw, ih), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        outs = self.net.forward(self.out_names)
        rows = []
        for i, stride in enumerate(self.STRIDES):
            scores = outs[i].reshape(-1)
            keep = np.where(scores >= thr)[0]
            if len(keep) == 0:
                continue
            c = self._anchor_centers(stride, ih, iw)[keep]
            d = outs[i + 3].reshape(-1, 4)[keep] * stride
            k = outs[i + 6].reshape(-1, 10)[keep] * stride
            x1, y1, x2, y2 = c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]
            kps = k.reshape(-1, 5, 2) + c[:, None, :]
            r = np.zeros((len(keep), 15), np.float32)
            r[:, 0], r[:, 1], r[:, 2], r[:, 3] = x1, y1, x2 - x1, y2 - y1
            r[:, 4:14] = kps.reshape(-1, 10)
            r[:, 14] = scores[keep]
            rows.append(r)
        if not rows:
            return np.empty((0, 15), np.float32)
        rows = np.vstack(rows)
        rows[:, :14] /= scale
        return _nms(rows, self.nms_threshold)


class YunetDetector:
    def __init__(self, name: str, score_threshold: float, nms_threshold: float):
        self.det = cv2.FaceDetectorYN.create(_ascii_model_path(ensure_model(name)), "", (320, 320),
                                             score_threshold, nms_threshold, config.TOP_K)
        self.score_threshold = score_threshold

    def detect(self, img: np.ndarray, score_threshold=None) -> np.ndarray:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        self.det.setScoreThreshold(self.score_threshold if score_threshold is None else score_threshold)
        _, faces = self.det.detect(img)
        return np.empty((0, 15), np.float32) if faces is None else faces.astype(np.float32)


# ====================================================================== recognizers
def align_arcface(img: np.ndarray, row: np.ndarray, size: int = 112) -> np.ndarray:
    lm = row[4:14].reshape(5, 2).astype(np.float32)
    m, _ = cv2.estimateAffinePartial2D(lm, ARCFACE_TEMPLATE * (size / 112.0), method=cv2.LMEDS)
    if m is None:
        raise cv2.error("alignment failed")
    return cv2.warpAffine(img, m, (size, size), borderValue=0)


class ArcFaceRecognizer:
    def __init__(self, name: str):
        self.net = _net(name)

    def align(self, img, row):
        return align_arcface(img, row)

    def features(self, aligned_batch):
        blob = cv2.dnn.blobFromImages(aligned_batch, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        return self.net.forward().astype(np.float32)


class SFaceRecognizer:
    def __init__(self, name: str):
        self.rec = cv2.FaceRecognizerSF.create(_ascii_model_path(ensure_model(name)), "")

    def align(self, img, row):
        return self.rec.alignCrop(img, row)

    def features(self, aligned_batch):
        return np.vstack([self.rec.feature(a).reshape(1, -1) for a in aligned_batch]).astype(np.float32)


# ====================================================================== quality
def face_quality(row: np.ndarray, aligned: np.ndarray) -> dict:
    """Quality in [0, 1] from detector confidence, size, sharpness, exposure and head pose (yaw).
    Used to drop useless frames and to weight good frames more when several frames are fused."""
    size = float(min(row[2], row[3]))
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    center = gray[20:100, 20:92]
    sharp = float(cv2.Laplacian(center, cv2.CV_32F).var())
    mean, std = float(center.mean()), float(center.std())
    lm = row[4:14].reshape(5, 2)
    eye_dist = float(np.linalg.norm(lm[1] - lm[0])) + 1e-6
    yaw = abs(float(lm[2, 0] - (lm[0, 0] + lm[1, 0]) / 2)) / eye_dist          # 0 = frontal, ~0.5 = strong profile
    s_det = float(np.clip(row[14], 0, 1))
    s_size = float(np.clip((size - 24) / (100 - 24), 0, 1))
    s_sharp = float(np.clip(sharp / 120.0, 0, 1))
    s_expo = float(np.clip(min(mean - 25, 235 - mean) / 45.0, 0, 1)) * float(np.clip(std / 30.0, 0, 1))
    s_pose = float(np.clip(1.0 - yaw / 0.55, 0, 1))
    q = s_det * (0.35 + 0.65 * s_size) * (0.4 + 0.6 * s_sharp) * (0.4 + 0.6 * s_expo) * (0.3 + 0.7 * s_pose)
    return {"quality": float(q), "size": size, "sharpness": sharp, "brightness": mean,
            "contrast": std, "yaw": yaw, "det": s_det}


class Face:
    """One detected face. The embedding is computed only when it is first needed (a face whose person is
    already recognized, or a frame too poor to use, never pays for the recognition model)."""

    def __init__(self, row, aligned, info, enhanced, embed_fn, embedding=None):
        self.row = row                  # detection row (YuNet layout), in full-frame coordinates
        self.aligned = aligned          # aligned face crop
        self.info = info
        self.quality = info["quality"]
        self.enhanced = enhanced
        self._embed_fn = embed_fn
        self._embedding = embedding

    @property
    def embedding(self) -> np.ndarray:
        if self._embedding is None:
            self._embedding = self._embed_fn(self.aligned)
        return self._embedding

    @property
    def box(self):
        return tuple(int(v) for v in self.row[:4])


# ====================================================================== engine
class FaceEngine:
    def __init__(self, detector: str = None, recognizer: str = None) -> None:
        self.detector_name = detector or config.DETECTOR
        self.recognizer_name = recognizer or config.RECOGNIZER
        thr = config.DETECT_SCORE_THRESHOLD
        if config.MODELS[self.detector_name]["kind"] == "scrfd":
            self.detector = ScrfdDetector(self.detector_name, thr, config.NMS_THRESHOLD, config.SCRFD_INPUT_SIZE,
                                         config.SCRFD_MAX_INPUT)
        else:
            self.detector = YunetDetector(self.detector_name, thr, config.NMS_THRESHOLD)
        if config.MODELS[self.recognizer_name]["kind"] == "arcface":
            self.recognizer = ArcFaceRecognizer(self.recognizer_name)
        else:
            self.recognizer = SFaceRecognizer(self.recognizer_name)
        self.model_key = self.recognizer_name    # embeddings of different models are never compared

    # ---------------------------------------------------------- detection
    def detect(self, frame: np.ndarray, score_threshold=None, roi=None) -> np.ndarray:
        """Array of shape (N,15): x,y,w,h, 10 landmark coordinates, score. Shape (0,15) if no face.
        roi=(x,y,w,h): also search this region (e.g. the driver's window) at higher resolution,
        which finds faces that are too small in the full frame."""
        frame = to_bgr(frame)
        faces = self.detector.detect(frame, score_threshold)
        if roi is not None:
            x, y, w, h = [int(v) for v in roi]
            crop = frame[max(0, y):y + h, max(0, x):x + w]
            if crop.size:
                extra = self.detector.detect(crop, score_threshold)
                if len(extra):
                    extra = extra.copy()
                    extra[:, [0, 4, 6, 8, 10, 12]] += max(0, x)
                    extra[:, [1, 5, 7, 9, 11, 13]] += max(0, y)
                    faces = _nms(np.vstack([faces, extra]), config.NMS_THRESHOLD) if len(faces) else extra
        return faces

    def detect_hard(self, frame: np.ndarray, score_threshold=None, roi=None):
        """Detection for hard scenes: if nothing is found, retry on an enhanced copy of the frame
        (dark car interior, windshield glare, backlight). Returns (faces, image_used, enhanced)."""
        frame = to_bgr(frame)
        faces = self.detect(frame, score_threshold, roi)
        if len(faces) == 0 and config.ENHANCE_RETRY:
            better = enhance(frame)
            faces = self.detect(better, score_threshold, roi)
            if len(faces):
                return faces, better, True
        return faces, frame, False

    # ---------------------------------------------------------- embeddings
    def align(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        return self.recognizer.align(to_bgr(frame), face_row)

    def _embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        crops = [aligned]
        if config.ENHANCE_FACE and needs_enhancement(aligned):
            aligned = enhance(aligned)
            crops = [aligned]
        if config.FLIP_TTA:                      # mirrored copy: a cheap and well-known accuracy gain
            crops.append(cv2.flip(aligned, 1))
        feats = self.recognizer.features(crops)
        vec = feats.sum(axis=0)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """L2-normalized face embedding (512-d for ArcFace, 128-d for SFace)."""
        return self._embed_aligned(self.align(frame, face_row))

    def analyze(self, frame: np.ndarray, roi=None, score_threshold=None):
        """Detect + quality + embedding for every face in the frame. Returns a list of Face."""
        faces, img, enhanced = self.detect_hard(frame, score_threshold, roi)
        out = []
        for row in faces:
            try:
                aligned = self.align(img, row)
            except cv2.error:
                continue
            out.append(Face(row, aligned, face_quality(row, aligned), enhanced, self._embed_aligned))
        return out
