# -*- coding: utf-8 -*-
"""Tests for the accuracy / parking upgrade:  python -m unittest -v test_parking
The "Real" tests use the real models and the OpenCV sample images lena.jpg and messi5.jpg (put them in
TEST_IMG_DIR, default /tmp/imgs); they are skipped if missing."""
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

import config
import main as app
from attendance import AttendanceTracker
from enhance import enhance, needs_enhancement, to_bgr
from excel_log import ENTRY, EXIT, REVIEW_SHEET, ExcelLog, ExcelLogError, ReviewItem, _FileLock
from passage import KNOWN, REVIEW, UNKNOWN, PassageTracker, fuse
from people_store import PeopleStore

T0 = datetime(2026, 12, 14, 8, 0, 0)
RNG = np.random.default_rng(3)


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeFace:
    """Stand-in for face_engine.Face."""

    def __init__(self, emb, box=(100, 100, 120, 120), quality=0.6, size=120):
        self.embedding, self.box, self.quality = unit(emb), box, quality
        self.info = {"size": size}


def noisy(base, sim):
    """Unit vector with cosine similarity ~= sim to base (512-d)."""
    n = unit(RNG.normal(size=base.shape))
    n = unit(n - (n @ base) * base)
    return unit(sim * base + np.sqrt(1 - sim ** 2) * n)


class StoreMixin:
    def make_store(self, d, people=2, dim=512):
        s = PeopleStore(Path(d) / "p.json", model="arcface_r50")
        self.ids = {}
        for i in range(people):
            c = unit(RNG.normal(size=dim))
            s.add(str(i + 1), f"P{i + 1}", np.vstack([noisy(c, 0.85) for _ in range(5)]))
            self.ids[str(i + 1)] = c
        return s


# ====================================================================== enhancement
class TestEnhance(unittest.TestCase):
    def test_dark_frame_is_brightened(self):
        img = (np.random.default_rng(0).random((120, 160, 3)) * 50).astype(np.uint8)
        self.assertTrue(needs_enhancement(img))
        out = enhance(img)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(out.mean(), img.mean() + 30)

    def test_gray_and_bgra_frames(self):
        self.assertEqual(to_bgr(np.zeros((10, 10), np.uint8)).shape, (10, 10, 3))
        self.assertEqual(to_bgr(np.zeros((10, 10, 4), np.uint8)).shape, (10, 10, 3))
        self.assertEqual(enhance(np.full((20, 20), 90, np.uint8)).shape, (20, 20, 3))

    def test_normal_frame_left_alone(self):
        img = (np.random.default_rng(1).random((100, 100, 3)) * 255).astype(np.uint8)
        self.assertFalse(needs_enhancement(img))


# ====================================================================== passages (multi-frame)
class TestPassage(StoreMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = self.make_store(self.tmp.name)
        self.p = PassageTracker(self.store)
        self.thr = config.THRESHOLDS["arcface_r50"]

    def tearDown(self):
        self.tmp.cleanup()

    def feed(self, embs, start=T0, step=0.2, quality=0.6):
        all_dec = []
        for i, e in enumerate(embs):
            _, dec = self.p.update([FakeFace(e, quality=quality)] if e is not None else [], None,
                                   start + timedelta(seconds=step * i))
            all_dec += dec
        return all_dec

    def test_fusion_beats_single_frames(self):
        # every single frame is too weak to be accepted alone, the fusion is clearly above the threshold
        c = self.ids["1"]
        frames = [noisy(c, 0.30) for _ in range(6)]
        for f in frames:
            self.assertLess(self.store.ranked(f)[0][0], self.thr["match"])
        q = [1.0] * len(frames)
        self.assertGreater(self.store.ranked(fuse(frames, q))[0][0], self.thr["fused"])
        dec = self.feed(frames)
        self.assertEqual([(d.status, d.person_id) for d in dec], [(KNOWN, "1")])
        self.assertEqual(self.p.present_ids(), {"1"})

    def test_needs_several_frames(self):
        c = self.ids["2"]
        self.assertEqual(self.feed([noisy(c, 0.9)] * (config.MIN_TRACK_FRAMES - 1)), [])
        dec = self.feed([noisy(c, 0.9)], start=T0 + timedelta(seconds=1))
        self.assertEqual(dec[0].status, KNOWN)

    def test_unknown_person(self):
        stranger = unit(RNG.normal(size=512))
        dec = self.feed([noisy(stranger, 0.9) for _ in range(5)] + [None] * (config.TRACK_MAX_MISSES + 1))
        self.assertEqual([d.status for d in dec], [UNKNOWN])
        self.assertEqual(self.p.present_ids(), set())

    def test_uncertain_goes_to_review_never_known(self):
        c = self.ids["1"]
        frames = [noisy(c, 0.33)] * 4      # consistently between the review and fused thresholds
        dec = self.feed(frames + [None] * (config.TRACK_MAX_MISSES + 1))
        self.assertTrue(all(d.status != KNOWN for d in dec))
        self.assertEqual(dec[-1].status, REVIEW)
        self.assertEqual(dec[-1].person_id, "1")

    def test_timeout_sends_review_while_still_in_view(self):
        c = self.ids["1"]
        frames = [noisy(c, 0.33)] * 40
        dec = self.feed(frames, step=0.25)                     # 10 s > DECIDE_TIMEOUT
        self.assertEqual([d.status for d in dec], [REVIEW])    # exactly one review, not one per frame

    def test_hidden_for_a_few_frames_keeps_the_track(self):
        c = self.ids["1"]
        frames = [noisy(c, 0.8)] * 3 + [None] * (config.TRACK_MAX_MISSES - 1) + [noisy(c, 0.8)]
        self.feed(frames)
        self.assertEqual(len(self.p.tracks), 1)
        self.assertEqual(self.p.present_ids(), {"1"})

    def test_bad_quality_frames_are_not_used(self):
        c = self.ids["1"]
        dec = self.feed([noisy(c, 0.9)] * 5 + [None] * (config.TRACK_MAX_MISSES + 1), quality=0.01)
        self.assertEqual([(d.status, d.reason) for d in dec], [(REVIEW, "face not clearly visible")])

    def test_two_people_two_tracks(self):
        a, b = self.ids["1"], self.ids["2"]
        decs = []
        for i in range(4):
            faces = [FakeFace(noisy(a, 0.8), box=(10, 10, 100, 100)), FakeFace(noisy(b, 0.8), box=(400, 10, 100, 100))]
            decs += self.p.update(faces, None, T0 + timedelta(seconds=0.2 * i))[1]
        self.assertEqual(sorted(d.person_id for d in decs), ["1", "2"])

    def test_similar_people_need_margin(self):
        # a face exactly between two enrolled people must not be given to either of them
        mid = unit(self.ids["1"] + self.ids["2"])
        st = self.store
        st.people["2"]["embeddings"] = np.vstack([noisy(self.ids["1"], 0.85) for _ in range(5)])
        dec = self.feed([noisy(mid, 0.95) for _ in range(5)] + [None] * (config.TRACK_MAX_MISSES + 1))
        self.assertTrue(all(d.status != KNOWN for d in dec))


# ====================================================================== entry / exit
class TestGateAndLowFps(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = ExcelLog(Path(self.tmp.name) / "a.xlsx")
        self.log.ensure_exists()

    def tearDown(self):
        self.tmp.cleanup()

    def test_entry_and_exit_gates(self):
        ent, ext = AttendanceTracker(self.log, "entry"), AttendanceTracker(self.log, "exit")
        self.assertEqual(ent.register("1", "a", 0.6, T0).event.kind, ENTRY)
        self.assertEqual(ent.register("1", "a", 0.6, T0 + timedelta(hours=1)).event.kind, ENTRY)
        self.assertEqual(ext.register("1", "a", 0.6, T0 + timedelta(hours=2)).event.kind, EXIT)
        with self.assertRaises(ValueError):
            AttendanceTracker(self.log, "both")

    def test_slow_frame_rate_does_not_toggle(self):
        # 1 frame every 2.5 s (slow PC): a car waiting at the barrier must give exactly one record
        t = AttendanceTracker(self.log)
        kinds = []
        for i in range(8):
            for pid in t.update_frame({"1"}, T0 + timedelta(seconds=2.5 * i), confirm_frames=1):
                kinds.append(t.register(pid, "a", 0.6, T0 + timedelta(seconds=2.5 * i)).event)
        self.assertEqual(len(kinds), 1)
        # leaves (missing in a frame), comes back after the minimum gap -> exit
        t.update_frame(set(), T0 + timedelta(seconds=30))
        later = T0 + timedelta(minutes=10)
        self.assertEqual(t.update_frame({"1"}, later, confirm_frames=1), ["1"])
        self.assertEqual(t.register("1", "a", 0.6, later).event.kind, EXIT)


# ====================================================================== Excel review sheet
class TestReviewSheet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "a.xlsx"

    def tearDown(self):
        self.tmp.cleanup()

    def test_review_rows_added_to_old_file(self):
        from openpyxl import load_workbook
        ExcelLog(self.path).ensure_exists()
        wb = load_workbook(self.path)
        del wb[REVIEW_SHEET]
        wb.save(self.path)                       # file made by the previous version (no Review sheet)
        log = ExcelLog(self.path)
        log.ensure_exists()
        log.append_reviews([ReviewItem(T0, "review", "1", "\u0639\u0644\u06cc", 0.31, 4, "low similarity",
                                       "review/2026-12-14/080000_review_1_3.jpg"),
                            ReviewItem(T0, "unknown", "", "", 0.05, 6, "not an enrolled person", "")])
        rows = log.read_reviews()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][3], "Needs review")
        self.assertEqual(rows[0][5], "\u0639\u0644\u06cc")
        self.assertEqual(rows[1][3], "Unknown")
        log.append_events([app_event()])
        self.assertEqual(len(log.read_events()), 1)
        self.assertEqual(len(log.read_reviews()), 2)

    def test_new_file_has_review_sheet(self):
        log = ExcelLog(self.path)
        log.ensure_exists()
        from openpyxl import load_workbook
        self.assertIn(REVIEW_SHEET, load_workbook(self.path).sheetnames)

    def test_lock_waits_and_cleans_stale(self):
        lock = self.path.with_name("a.xlsx.lock")
        with _FileLock(lock):
            with self.assertRaises(ExcelLogError):
                with _FileLock(lock, timeout=0.3):
                    pass
        self.assertFalse(lock.exists())
        lock.write_text("123")
        old = time.time() - 120
        os.utime(lock, (old, old))               # left behind by a crashed program
        with _FileLock(lock, timeout=0.3):
            pass


def app_event():
    from excel_log import Event
    return Event("1", "a", T0, ENTRY, 0.5)


# ====================================================================== people store
class TestStoreModels(unittest.TestCase):
    def test_old_file_and_model_separation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.json"
            old = unit(RNG.normal(size=128))
            p.write_text(json.dumps({"7": {"name": "Old", "embeddings": [old.tolist()] * 3}}), encoding="utf-8")
            s = PeopleStore(p, model="sface")
            s.load()
            self.assertEqual(s.identify(old, 0.4, 0.05)[0], "7")
            a = PeopleStore(p, model="arcface_r50")
            a.load()
            self.assertEqual(a.missing_model(), ["7"])
            self.assertEqual(a.identify(unit(RNG.normal(size=512)))[0], None)   # never compares 512-d with 128-d
            a.set_embeddings("7", np.vstack([unit(RNG.normal(size=512))] * 3))
            s.load()
            self.assertEqual(s.people["7"]["embeddings"].shape, (3, 128))       # old model data kept
            a.load()
            self.assertEqual(a.missing_model(), [])

    def test_photos_saved_and_deleted(self):
        with tempfile.TemporaryDirectory() as d:
            s = PeopleStore(Path(d) / "p.json", model="arcface_r50")
            imgs = [np.full((60, 50, 3), i * 40, np.uint8) for i in range(3)]
            s.add("1", "a", np.vstack([unit(RNG.normal(size=512))] * 3), photos=imgs)
            self.assertEqual(len(s.photos("1")), 3)
            s.delete("1")
            self.assertEqual(s.photos("1"), [])

    def test_parse_roi(self):
        self.assertEqual(app.parse_roi("10,20,300,200"), (10, 20, 300, 200))
        self.assertIsNone(app.parse_roi(""))
        with self.assertRaises(SystemExit):
            app.parse_roi("10,20")


# ====================================================================== real models
IMG_DIR = Path(os.environ.get("TEST_IMG_DIR", "/tmp/imgs"))


def windshield(img, rng, face_box):
    """Driver seen through the windshield: steering wheel + hand over the lower face, glare band, haze."""
    out = img.copy()
    x, y, w, h = [int(v) for v in face_box]
    top = int(y + h * (1 - rng.uniform(0.25, 0.35)))      # wheel rim hides the chin and mouth
    t = int(h * 0.35)
    r = int(w * 1.5)
    cv2.circle(out, (x + w // 2 + int(rng.uniform(-0.15, 0.15) * w), top + r + t // 2), r, (30, 30, 35), t)
    f = out.astype(np.float32) * 0.7 + 60
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]].astype(np.float32)
    band = np.exp(-((xx - (x + w * rng.uniform(0.2, 0.8)) + 0.5 * (yy - y)) / (w * 0.35)) ** 2) * 0.5
    f = f * (1 - band[..., None]) + 255 * band[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


class FakeCam:
    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        f = self.frames[self.i]
        self.i += 1
        if f is None:
            time.sleep(0.05)
            return True, np.zeros((480, 640, 3), np.uint8)
        return True, f.copy()

    def release(self):
        pass


@unittest.skipUnless((IMG_DIR / "lena.jpg").exists() and (IMG_DIR / "messi5.jpg").exists(),
                     "sample images not available")
class TestRealParking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = app.FaceEngine()
        cls.lena = cv2.imread(str(IMG_DIR / "lena.jpg"))
        cls.messi = cv2.resize(cv2.imread(str(IMG_DIR / "messi5.jpg")), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PeopleStore(Path(self.tmp.name) / "p.json")
        self.log = ExcelLog(Path(self.tmp.name) / "a.xlsx")
        self.log.ensure_exists()
        self.saved = (config.LEAVE_SECONDS, config.MIN_GAP_SECONDS)
        config.LEAVE_SECONDS, config.MIN_GAP_SECONDS = 0.3, 0

    def tearDown(self):
        config.LEAVE_SECONDS, config.MIN_GAP_SECONDS = self.saved
        self.tmp.cleanup()

    def enroll(self, pid, img):
        variants = [img, cv2.convertScaleAbs(img, alpha=1.1, beta=10), cv2.convertScaleAbs(img, alpha=0.9, beta=-10),
                    cv2.GaussianBlur(img, (3, 3), 0)]
        s = app.embed_photos(self.engine, variants, verbose=False)
        self.assertEqual(len(s), 4)
        self.assertTrue(app.finalize_enrollment(self.store, pid, pid, s))

    def test_landmark_order(self):
        f = self.engine.detect(self.lena)
        self.assertEqual(len(f), 1)
        lm = f[0][4:14].reshape(5, 2)
        self.assertLess(lm[0, 0], lm[1, 0])                 # image-left eye first
        self.assertTrue(lm[0, 0] < lm[2, 0] < lm[1, 0])     # nose between the eyes
        self.assertGreater(lm[3, 1], lm[2, 1])              # mouth below the nose

    def test_driver_behind_windshield_is_logged(self):
        self.enroll("lena", self.lena)
        self.enroll("messi", self.messi)
        box = self.engine.detect(self.lena)[0][:4]
        rng = np.random.default_rng(5)
        frames = []
        for _ in range(8):     # car waiting at the barrier: same driver, slightly different every frame
            fr = windshield(self.lena, rng, box)
            frames.append(cv2.copyMakeBorder(cv2.resize(fr, None, fx=0.45, fy=0.45), 150, 150, 300, 300,
                                             cv2.BORDER_CONSTANT, value=(90, 90, 90)))
        tracker = AttendanceTracker(self.log, gate="entry")
        app.run_loop(self.engine, self.store, tracker, FakeCam(frames), show=False,
                     review_dir=Path(self.tmp.name) / "review")
        evs = self.log.read_events()
        self.assertEqual([(e.person_id, e.kind) for e in evs], [("lena", ENTRY)])

    def test_stranger_in_car_is_not_logged_but_reviewed(self):
        self.enroll("lena", self.lena)
        box = self.engine.detect(self.messi)[0][:4]
        rng = np.random.default_rng(6)
        frames = [windshield(self.messi, rng, box) for _ in range(6)]
        tracker = AttendanceTracker(self.log)
        app.run_loop(self.engine, self.store, tracker, FakeCam(frames), show=False,
                     review_dir=Path(self.tmp.name) / "review")
        self.assertEqual(self.log.read_events(), [])
        rows = self.log.read_reviews()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], "Unknown")
        self.assertTrue((Path(self.tmp.name) / "review").exists())

    def test_reindex_from_saved_photos(self):
        self.enroll("lena", self.lena)
        photos = self.store.photos("lena")
        self.assertEqual(len(photos), 4)
        again = app.embed_photos(self.engine, photos, verbose=False)
        self.assertEqual(len(again), 4)
        pid, score = self.store.identify(again[0])
        self.assertEqual(pid, "lena")

    def test_roi_finds_small_face(self):
        small = cv2.resize(self.lena, None, fx=0.12, fy=0.12, interpolation=cv2.INTER_AREA)   # ~25 px face
        frame = cv2.copyMakeBorder(small, 600, 300, 900, 900, cv2.BORDER_CONSTANT, value=(100, 100, 100))
        roi = (880, 580, 110, 110)
        with_roi = self.engine.detect(frame, roi=roi)
        self.assertGreaterEqual(len(with_roi), 1)
        x, y = with_roi[0][:2]
        self.assertTrue(880 <= x <= 990 and 580 <= y <= 690)


if __name__ == "__main__":
    unittest.main(verbosity=2)
