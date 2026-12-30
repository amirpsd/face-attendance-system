# -*- coding: utf-8 -*-
"""Automated tests:  python -m unittest -v test_project
The "Real" tests use the real models and OpenCV sample images (they are skipped if the images are missing).
Put lena.jpg and messi5.jpg (from opencv/samples/data) in TEST_IMG_DIR to run them."""
import os
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import config
import main as app
from attendance import REGISTERED, TOO_SOON, AttendanceTracker
from excel_log import ENTRY, EXIT, Event, ExcelLog, ExcelLogError, summarize
from jalali import jalali_str
from people_store import PeopleStore, PeopleStoreError, validate_id, validate_name

T0 = datetime(2026, 11, 24, 9, 0, 0)


class TestJalali(unittest.TestCase):
    def test_known_dates(self):
        self.assertEqual(jalali_str(date(2026, 3, 21)), "1405/01/01")
        self.assertEqual(jalali_str(date(2026, 11, 24)), "1405/09/03")
        self.assertEqual(jalali_str(date(2025, 3, 20)), "1403/12/30")   # leap year
        self.assertEqual(jalali_str(date(2024, 3, 20)), "1403/01/01")


class TestValidation(unittest.TestCase):
    def test_id_and_name(self):
        self.assertEqual(validate_id(" 40112345 "), "40112345")
        for bad in ("", "\u0639\u0644\u06cc", "a b", "x" * 21, "a/b"):   # non-ASCII ID is rejected
            with self.assertRaises(PeopleStoreError):
                validate_id(bad)
        self.assertEqual(validate_name("  Ali   Rezaei "), "Ali Rezaei")
        for bad in ("", "   ", "=cmd()", "+1"):
            with self.assertRaises(PeopleStoreError):
                validate_name(bad)


class TestExcel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "a.xlsx"
        self.log = ExcelLog(self.path)
        self.log.ensure_exists()

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_and_summary(self):
        # the first name is Persian on purpose: verifies Unicode round-trips through Excel
        evs = [Event("1", "\u0639\u0644\u06cc \u0631\u0636\u0627\u06cc\u06cc", T0, ENTRY, 0.7),
               Event("1", "\u0639\u0644\u06cc \u0631\u0636\u0627\u06cc\u06cc", T0 + timedelta(hours=2, minutes=30), EXIT, 0.8),
               Event("1", "\u0639\u0644\u06cc \u0631\u0636\u0627\u06cc\u06cc", T0 + timedelta(hours=3), ENTRY, 0.8),
               Event("2", "sara", T0 + timedelta(minutes=5), ENTRY, 0.6)]
        self.log.append_events(evs[:2])
        self.log.append_events(evs[2:])
        back = self.log.read_events()
        self.assertEqual([(e.person_id, e.dt, e.kind) for e in back], [(e.person_id, e.dt, e.kind) for e in evs])
        self.assertEqual(back[0].name, "\u0639\u0644\u06cc \u0631\u0636\u0627\u06cc\u06cc")
        rows = summarize(back)
        self.assertEqual(rows[0][0], "1")
        self.assertEqual(rows[0][2], "1405/09/03")
        self.assertEqual(rows[0][4:], ["09:00:00", "11:30:00", "02:30:00", "No exit recorded"])
        self.assertEqual(rows[1][7], "No exit recorded")
        from openpyxl import load_workbook
        wb = load_workbook(self.path)
        self.assertEqual(wb["Summary"].max_row, 3)
        self.assertEqual(wb["Log"].max_row, 5)

    def test_complete_day_status(self):
        rows = summarize([Event("1", "a", T0, ENTRY), Event("1", "a", T0 + timedelta(hours=1), EXIT)])
        self.assertEqual(rows[0][7], "Complete")
        self.assertEqual(rows[0][6], "01:00:00")

    def test_locked_file_keeps_original_intact(self):
        self.log.append_events([Event("1", "a", T0, ENTRY)])
        with mock.patch("excel_log.os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(ExcelLogError):
                self.log.append_events([Event("1", "a", T0 + timedelta(hours=1), EXIT)])
        self.assertEqual(len(self.log.read_events()), 1)
        self.assertFalse((Path(self.tmp.name) / "a.tmp.xlsx").exists())

    def test_corrupt_file_is_moved_not_lost(self):
        self.path.write_bytes(b"this is not xlsx")
        ExcelLog(self.path).ensure_exists()
        self.assertEqual(len(ExcelLog(self.path).read_events()), 0)
        self.assertEqual(len(list(Path(self.tmp.name).glob("a.corrupt-*.xlsx"))), 1)


class TestTracker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = ExcelLog(Path(self.tmp.name) / "a.xlsx")
        self.log.ensure_exists()
        self.t = AttendanceTracker(self.log)

    def tearDown(self):
        self.tmp.cleanup()

    def confirm(self, pid, now):
        ready = []
        for i in range(config.CONFIRM_FRAMES):
            ready = self.t.update_frame({pid}, now + timedelta(milliseconds=30 * i))
        return ready

    def test_needs_stable_frames(self):
        for i in range(config.CONFIRM_FRAMES - 1):
            self.assertEqual(self.t.update_frame({"1"}, T0 + timedelta(milliseconds=30 * i)), [])
        self.assertEqual(self.t.update_frame({"1"}, T0 + timedelta(seconds=1)), ["1"])

    def test_flicker_resets_streak(self):
        for i in range(config.CONFIRM_FRAMES - 1):
            self.t.update_frame({"1"}, T0)
        self.t.update_frame(set(), T0)             # one frame without the face
        self.assertEqual(self.t.update_frame({"1"}, T0), [])

    def test_entry_then_exit_then_entry(self):
        self.assertEqual(self.confirm("1", T0), ["1"])
        r = self.t.register("1", "a", 0.7, T0)
        self.assertEqual((r.status, r.event.kind), (REGISTERED, ENTRY))
        t1 = T0 + timedelta(hours=1)
        self.assertEqual(self.confirm("1", t1), ["1"])
        self.assertEqual(self.t.register("1", "a", 0.7, t1).event.kind, EXIT)
        t2 = t1 + timedelta(hours=1)
        self.assertEqual(self.t.register("1", "a", 0.7, t2).event.kind, ENTRY)
        self.assertEqual([e.kind for e in self.log.read_events()], [ENTRY, EXIT, ENTRY])

    def test_standing_in_front_does_not_toggle(self):
        self.confirm("1", T0)
        self.t.register("1", "a", 0.7, T0)
        later = T0 + timedelta(minutes=5)           # the person is still standing in front of the camera
        ready = []
        for i in range(200):
            ready = self.t.update_frame({"1"}, T0 + timedelta(milliseconds=33 * i))
            self.assertEqual(ready, [])
        # walks away and comes back after 5 minutes
        self.t.update_frame(set(), later)
        later += timedelta(seconds=config.LEAVE_SECONDS + 1)
        self.assertEqual(self.confirm("1", later), ["1"])

    def test_min_gap(self):
        self.t.register("1", "a", 0.7, T0)
        r = self.t.register("1", "a", 0.7, T0 + timedelta(seconds=config.MIN_GAP_SECONDS - 1))
        self.assertEqual(r.status, TOO_SOON)
        self.assertEqual(len(self.log.read_events()), 1)

    def test_new_day_starts_with_entry_even_if_no_exit_yesterday(self):
        self.t.register("1", "a", 0.7, T0)
        r = self.t.register("1", "a", 0.7, T0 + timedelta(days=1))
        self.assertEqual(r.event.kind, ENTRY)

    def test_state_restored_after_restart(self):
        self.t.register("1", "a", 0.7, T0)
        t2 = AttendanceTracker(self.log)
        t2.load_state(self.log.read_events())
        self.assertEqual(t2.register("1", "a", 0.7, T0 + timedelta(hours=1)).event.kind, EXIT)

    def test_two_people_independent(self):
        self.t.register("1", "a", 0.7, T0)
        self.assertEqual(self.t.register("2", "b", 0.7, T0).event.kind, ENTRY)

    def test_pending_when_excel_locked_then_flushed(self):
        with mock.patch("excel_log.os.replace", side_effect=PermissionError("locked")):
            r = self.t.register("1", "a", 0.7, T0)
            self.assertTrue(r.pending)
            self.assertEqual(len(self.t.pending), 1)
        self.assertTrue(self.t.flush_pending())
        self.assertEqual(len(self.log.read_events()), 1)
        self.assertEqual(self.t.pending, [])

    def test_csv_dump(self):
        with mock.patch("excel_log.os.replace", side_effect=PermissionError("locked")):
            self.t.register("1", "\u0639\u0644\u06cc", 0.7, T0)   # Persian name
        out = Path(self.tmp.name) / "x.csv"
        self.t.dump_pending_csv(out)
        self.assertIn("\u0639\u0644\u06cc", out.read_text(encoding="utf-8-sig"))


class TestPeopleStore(unittest.TestCase):
    def test_save_load_identify(self):
        rng = np.random.default_rng(0)
        a, b = [v / np.linalg.norm(v) for v in rng.normal(size=(2, 128)).astype(np.float32)]
        with tempfile.TemporaryDirectory() as d:
            s = PeopleStore(Path(d) / "p.json")
            s.add("1", "Ali", np.vstack([a, a, a]))
            s.add("2", "sara", np.vstack([b, b, b]))
            s2 = PeopleStore(Path(d) / "p.json")
            s2.load()
            self.assertEqual(s2.identify(a)[0], "1")
            self.assertEqual(s2.identify(b)[0], "2")
            self.assertIsNone(s2.identify(-a)[0])
            with self.assertRaises(PeopleStoreError):
                s2.add("1", "x", np.vstack([a]))
            self.assertTrue(s2.delete("1"))
            self.assertFalse(s2.delete("1"))
            (Path(d) / "p.json").write_text("{bad", encoding="utf-8")
            with self.assertRaises(PeopleStoreError):
                PeopleStore(Path(d) / "p.json").load()


# ------------------------------------------------------------------ tests with real models and images
IMG_DIR = Path(os.environ.get("TEST_IMG_DIR", "/tmp/imgs"))


def variants(img):
    """Several variants of one photo (lighting, size, blur) standing in for different photos of one person."""
    out = [img]
    out.append(cv2.convertScaleAbs(img, alpha=1.15, beta=10))
    out.append(cv2.convertScaleAbs(img, alpha=0.85, beta=-10))
    out.append(cv2.GaussianBlur(img, (3, 3), 0))
    out.append(cv2.resize(img, None, fx=0.85, fy=0.85, interpolation=cv2.INTER_AREA))
    return out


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


@unittest.skipUnless((IMG_DIR / "lena.jpg").exists() and (IMG_DIR / "messi5.jpg").exists()
                     and config.RECOGNIZER_MODEL.exists(), "sample images / models not available")
class TestRealPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = app.FaceEngine()
        cls.lena = cv2.imread(str(IMG_DIR / "lena.jpg"))
        messi = cv2.imread(str(IMG_DIR / "messi5.jpg"))
        cls.messi = cv2.resize(messi, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PeopleStore(Path(self.tmp.name) / "p.json")
        self.log = ExcelLog(Path(self.tmp.name) / "a.xlsx")
        self.log.ensure_exists()
        self.saved = (config.LEAVE_SECONDS, config.MIN_GAP_SECONDS, config.ENROLL_INTERVAL)
        config.LEAVE_SECONDS, config.MIN_GAP_SECONDS, config.ENROLL_INTERVAL = 0.3, 0, 0

    def tearDown(self):
        config.LEAVE_SECONDS, config.MIN_GAP_SECONDS, config.ENROLL_INTERVAL = self.saved
        self.tmp.cleanup()

    def enroll(self, pid, name, img):
        cam = FakeCam(variants(img) * 3)
        samples = app.collect_from_camera(self.engine, cam, show=False, auto_start=True)
        self.assertIsNotNone(samples)
        self.assertTrue(app.finalize_enrollment(self.store, pid, name, samples))

    def test_enroll_identify_and_unknown(self):
        self.enroll("1001", "Lena", self.lena)
        self.enroll("1002", "Messi", self.messi)
        for img, expect in ((self.lena, "1001"), (self.messi, "1002")):
            for v in variants(img):
                faces = self.engine.detect(v)
                self.assertEqual(len(faces), 1)
                pid, score = self.store.identify(self.engine.embed(v, faces[0]))
                self.assertEqual(pid, expect, f"score={score}")
        # unknown person: remove Messi; he must not be recognized as Lena
        self.store.delete("1002")
        f = self.engine.detect(self.messi)[0]
        self.assertIsNone(self.store.identify(self.engine.embed(self.messi, f))[0])

    def test_duplicate_person_rejected(self):
        self.enroll("1001", "Lena", self.lena)
        samples = app.collect_from_camera(self.engine, FakeCam(variants(self.lena) * 3), show=False, auto_start=True)
        self.assertFalse(app.finalize_enrollment(self.store, "9999", "Copy", samples))

    def test_enroll_from_image_folder_with_unicode_path(self):
        d = Path(self.tmp.name) / "\u0639\u06a9\u0633\u200c\u0647\u0627"   # Persian folder name on purpose
        d.mkdir()
        for i, v in enumerate(variants(self.lena)):
            ok, buf = cv2.imencode(".jpg", v)
            (d / f"{i}.jpg").write_bytes(buf.tobytes())
        ok, buf = cv2.imencode(".jpg", np.zeros((200, 200, 3), np.uint8))   # photo without a face
        (d / "empty.jpg").write_bytes(buf.tobytes())
        samples = app.collect_from_images(self.engine, d)
        self.assertEqual(len(samples), 5)

    def test_camera_rejects_mixed_faces(self):
        # first sample is Lena, then another person enters the frame: the second person's samples must be rejected
        frames = [self.lena, self.lena] + [self.messi] * 30
        cam = FakeCam(frames)
        with mock.patch.object(config, "ENROLL_SAMPLES", 4):
            res = app.collect_from_camera(self.engine, cam, show=False, auto_start=True)
        self.assertIsNone(res)     # the camera ran out of frames without enough valid samples

    def test_end_to_end_entry_exit(self):
        self.enroll("1001", "Lena", self.lena)
        tracker = AttendanceTracker(self.log)
        # 40 frames of presence -> exactly one ENTRY (standing there must not create an EXIT)
        app.run_loop(self.engine, self.store, tracker, FakeCam([self.lena] * 40), show=False)
        self.assertEqual([e.kind for e in self.log.read_events()], [ENTRY])
        # walk away (empty frames) and come back -> EXIT
        frames = [None] * 12 + [self.lena] * 15      # 12 x 0.05 s > LEAVE_SECONDS
        app.run_loop(self.engine, self.store, tracker, FakeCam(frames), show=False)
        evs = self.log.read_events()
        self.assertEqual([e.kind for e in evs], [ENTRY, EXIT])
        self.assertEqual(evs[0].name, "Lena")
        self.assertEqual(summarize(evs)[0][7], "Complete")

    def test_unknown_face_never_logged(self):
        self.enroll("1001", "Lena", self.lena)
        tracker = AttendanceTracker(self.log)
        app.run_loop(self.engine, self.store, tracker, FakeCam([self.messi] * 30), show=False)
        self.assertEqual(self.log.read_events(), [])

    def test_small_face_ignored(self):
        self.enroll("1001", "Lena", self.lena)
        tracker = AttendanceTracker(self.log)
        small = cv2.resize(self.lena, None, fx=0.2, fy=0.2)
        small = cv2.copyMakeBorder(small, 190, 190, 270, 270, cv2.BORDER_CONSTANT)
        app.run_loop(self.engine, self.store, tracker, FakeCam([small] * 30), show=False)
        self.assertEqual(self.log.read_events(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
