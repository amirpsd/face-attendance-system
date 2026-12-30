# -*- coding: utf-8 -*-
"""Multi-frame recognition ("passages").

One person passing the camera (walking, or sitting in a car at the gate) is one *track*: the same face box
followed from frame to frame. Instead of trusting single frames, a track collects the usable frames, weights
each by its quality and fuses their embeddings. A face that is half hidden by the steering wheel, a hand or
windshield glare in one frame is usually visible a bit better in another one, and the fused embedding is much
more reliable than any single frame.

Each track ends in exactly one of:
    known    -> identity accepted, attendance can be logged
    review   -> looks like someone enrolled but not certain enough: saved with a photo for a person to check
    unknown  -> clearly not an enrolled person (or no usable face)
Only "known" ever produces an entry/exit record.
"""
import itertools
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np

import config

KNOWN, REVIEW, UNKNOWN = "known", "review", "unknown"


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def fuse(embeddings, weights) -> np.ndarray:
    """Quality-weighted average of L2-normalized embeddings, normalized again."""
    e = np.asarray(embeddings, np.float32)
    w = np.asarray(weights, np.float32).reshape(-1, 1)
    v = (e * w).sum(axis=0)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def face_snapshot(frame, box, margin=0.6, max_side=320):
    """Crop around the face (with context) for the review folder."""
    x, y, w, h = box
    H, W = frame.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    crop = frame[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]
    if crop.size == 0:
        return None
    s = max_side / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


@dataclass
class Decision:
    status: str                    # KNOWN / REVIEW / UNKNOWN
    track_id: int
    person_id: Optional[str]       # for REVIEW: the best guess
    score: float
    frames: int                    # usable frames that were fused
    at: datetime
    snapshot: Optional[np.ndarray] = None
    reason: str = ""


@dataclass
class Track:
    id: int
    box: tuple
    started: datetime
    last_seen: datetime
    misses: int = 0
    samples: list = field(default_factory=list)    # (quality, embedding)
    seen_frames: int = 0
    best_quality: float = -1.0
    max_det: float = 0.0                           # best detector confidence seen on this track
    snapshot: Optional[np.ndarray] = None
    status: Optional[str] = None                   # None = still deciding
    person_id: Optional[str] = None
    score: float = 0.0
    review_sent: bool = False

    @property
    def usable(self) -> int:
        return len(self.samples)

    def label(self) -> str:
        if self.status == KNOWN:
            return f"{self.person_id}  {self.score:.2f}"
        if self.status == REVIEW:
            return f"? {self.person_id}  {self.score:.2f}"
        if self.status == UNKNOWN:
            return "Unknown"
        return f"checking {min(self.usable, config.MIN_TRACK_FRAMES)}/{config.MIN_TRACK_FRAMES}"


class PassageTracker:
    def __init__(self, store, thresholds: dict = None) -> None:
        self.store = store
        self.thr = thresholds or config.THRESHOLDS[store.model]
        self.tracks: List[Track] = []
        self._ids = itertools.count(1)

    # ---------------------------------------------------------- evidence
    def evaluate(self, track: Track) -> dict:
        """Fused evidence of a track: person, fused score, margin to the 2nd person, share of (quality-weighted)
        single frames that agree, and whether one single frame alone is a strong match."""
        ev = {"pid": None, "score": 0.0, "margin": 0.0, "agree": 0.0, "strong_single": False}
        if not track.samples:
            return ev
        q = np.array([s[0] for s in track.samples], np.float32)
        emb = np.array([s[1] for s in track.samples], np.float32)
        ranked = self.store.ranked(fuse(emb, q))
        if not ranked:
            return ev
        best, pid = ranked[0]
        ev.update(pid=pid, score=best, margin=best - ranked[1][0] if len(ranked) > 1 else 1.0)
        votes = 0.0
        for qi, e in track.samples:
            r = self.store.ranked(e)
            if r and r[0][1] == pid:
                if r[0][0] >= self.thr["review"]:
                    votes += qi
                if r[0][0] >= self.thr["match"] and (len(r) == 1 or r[0][0] - r[1][0] >= self.thr["margin"]):
                    ev["strong_single"] = True
        ev["agree"] = votes / float(q.sum()) if q.sum() > 0 else 0.0
        return ev

    def _decide(self, track: Track, now: datetime, final: bool) -> Optional[Decision]:
        ev = self.evaluate(track)
        pid, score, margin = ev["pid"], ev["score"], ev["margin"]
        track.person_id, track.score = pid, score
        enough = track.usable >= config.MIN_TRACK_FRAMES
        if pid is not None and enough and margin >= self.thr["margin"] and ev["agree"] >= 0.5 \
                and (score >= self.thr["fused"] or (ev["strong_single"] and score >= self.thr["review"])):
            track.status = KNOWN
            return Decision(KNOWN, track.id, pid, score, track.usable, now, track.snapshot)
        timed_out = (now - track.started).total_seconds() >= config.DECIDE_TIMEOUT
        if not (final or timed_out) or track.review_sent:
            return None
        track.review_sent = True
        if pid is not None and score >= self.thr["review"] and track.usable > 0:
            track.status = REVIEW
            why = ("too few clear frames" if not enough else
                   "two enrolled people look similar" if margin < self.thr["margin"] else "low similarity")
            return Decision(REVIEW, track.id, pid, score, track.usable, now, track.snapshot, why)
        if track.max_det < config.REPORT_MIN_DET:
            return None            # probably not a face at all (a poster, a wheel...): do not report it
        if not enough:
            track.status = REVIEW
            return Decision(REVIEW, track.id, pid, score, track.usable, now, track.snapshot, "face not clearly visible")
        track.status = UNKNOWN
        return Decision(UNKNOWN, track.id, None, score, track.usable, now, track.snapshot, "not an enrolled person")

    # ---------------------------------------------------------- per frame
    def update(self, faces, frame, now: datetime):
        """faces: list of face_engine.Face for this frame. Returns (alive tracks, decisions made in this frame)."""
        decisions = []
        boxes = [f.box for f in faces]
        pairs = sorted(((iou(t.box, b), ti, fi) for ti, t in enumerate(self.tracks) for fi, b in enumerate(boxes)),
                       reverse=True)
        used_t, used_f, assign = set(), set(), {}
        for ov, ti, fi in pairs:
            if ov < config.TRACK_IOU or ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            assign[fi] = self.tracks[ti]
        for fi, face in enumerate(faces):
            t = assign.get(fi)
            if t is None:
                t = Track(next(self._ids), face.box, now, now)
                self.tracks.append(t)
            t.box, t.last_seen, t.misses = face.box, now, 0
            t.seen_frames += 1
            t.max_det = max(t.max_det, float(face.info.get("det", 1.0)))
            if t.status != KNOWN and face.info["size"] >= config.MIN_FACE_SIZE and face.quality >= config.MIN_QUALITY:
                t.samples.append((face.quality, face.embedding))   # embedding computed only here
                if len(t.samples) > config.MAX_TRACK_FRAMES:          # keep the best frames
                    t.samples.sort(key=lambda s: s[0], reverse=True)
                    t.samples = t.samples[:config.MAX_TRACK_FRAMES]
            if face.quality > t.best_quality and frame is not None:
                t.best_quality = face.quality
                t.snapshot = face_snapshot(frame, face.box)
        alive = []
        for ti, t in enumerate(self.tracks):
            if ti not in used_t and t.last_seen != now:
                t.misses += 1
            if t.misses > config.TRACK_MAX_MISSES:
                if t.status != KNOWN:
                    d = self._decide(t, now, final=True)
                    if d:
                        decisions.append(d)
                continue
            alive.append(t)
            if t.status != KNOWN and t.last_seen == now:
                d = self._decide(t, now, final=False)
                if d:
                    decisions.append(d)
        self.tracks = alive
        return alive, decisions

    def close_all(self, now: datetime):
        """End of the program: give a final answer for every open track."""
        out = []
        for t in self.tracks:
            if t.status != KNOWN:
                d = self._decide(t, now, final=True)
                if d:
                    out.append(d)
        self.tracks = []
        return out

    def present_ids(self):
        """IDs of people whose track is accepted and still alive (in view, or hidden for a few frames)."""
        return {t.person_id for t in self.tracks if t.status == KNOWN}
