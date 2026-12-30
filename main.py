# -*- coding: utf-8 -*-
"""
Face recognition system with automatic entry/exit logging (office door or parking gate)

  python main.py enroll --id 40112345 --name "Ali Rezaei"               enroll using the webcam
  python main.py enroll --id 40112345 --name "Ali Rezaei" --images DIR  enroll from a folder of photos
  python main.py enroll --id 40112345 --name "Ali Rezaei" --add --source car.mp4
                                                                        add more samples (e.g. sitting in the car)
  python main.py run                                                    run the attendance system
  python main.py run --source rtsp://... --gate entry --roi 400,150,600,400   parking: IP camera of the entry lane
  python main.py reindex                                                rebuild embeddings after changing the model
  python main.py list                                                   list enrolled people
  python main.py delete --id 40112345                                   remove a person
"""
import argparse
import sys
import threading
import time as time_mod
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
from attendance import GATES, REGISTERED, AttendanceTracker
from excel_log import ExcelLog, ExcelLogError, ReviewItem
from face_engine import FaceEngine
from passage import KNOWN, REVIEW, UNKNOWN, PassageTracker
from people_store import PeopleStore, PeopleStoreError, validate_id, validate_name

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, YELLOW, GRAY, WHITE, ORANGE = (0, 200, 0), (0, 0, 230), (0, 215, 255), (160, 160, 160), (255, 255, 255), (0, 140, 255)


def put_text(img, text, org, color=WHITE, scale=0.6, thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


# ====================================================================== video sources
class LatestFrameReader:
    """Network cameras (RTSP/HTTP) buffer frames; if processing is slower than the camera, the picture lags
    further and further behind. This reader always hands out the newest frame."""

    def __init__(self, cap) -> None:
        self.cap, self.frame, self.ok, self.stopped = cap, None, True, False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame if ok else self.frame
            if not ok:
                time_mod.sleep(0.05)

    def read(self):
        with self.lock:
            frame, self.frame = self.frame, None
            ok = self.ok
        if frame is None:
            time_mod.sleep(0.01)
            return ok, None
        return True, frame

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1)
        self.cap.release()


def open_camera(source):
    """source: camera number (0, 1, ...), a video file, or a stream URL (rtsp://..., http://...)."""
    src = str(source).strip()
    if src.isdigit():
        index = int(src)
        cap = cv2.VideoCapture(index)
        if not cap.isOpened() and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise SystemExit(f"Error: could not open camera number {index}. "
                             f"Check the camera or try another number, e.g. --source 1.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        return cap
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Error: could not open the video source: {src}")
    if "://" in src:
        return LatestFrameReader(cap)
    return cap


def parse_roi(text):
    if not text:
        return None
    try:
        x, y, w, h = [int(v) for v in text.split(",")]
    except ValueError:
        raise SystemExit("Error: --roi must look like x,y,width,height (pixels), e.g. 400,150,600,400")
    if w <= 0 or h <= 0:
        raise SystemExit("Error: --roi width and height must be positive")
    return (x, y, w, h)


def resize_max(img, max_side=1280):
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def normalize(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def face_crop(frame, row, margin=0.5):
    """Face with some context, saved at enrollment so embeddings can be rebuilt for another model later."""
    x, y, w, h = [int(v) for v in row[:4]]
    H, W = frame.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    return frame[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)].copy()


class Samples(list):
    """List of embeddings that also carries the face photos they came from."""

    def __init__(self, items=(), photos=()):
        super().__init__(items)
        self.photos = list(photos)


# ====================================================================== enrollment
def collect_from_camera(engine, cap, show=True, auto_start=False):
    samples, photos, capturing, last_cap, fails = [], [], auto_start, 0.0, 0
    win = "Enroll"
    while len(samples) < config.ENROLL_SAMPLES:
        ok, frame = cap.read()
        if not ok or frame is None:
            fails += 1
            if fails >= 30:
                print("Error: no image is being received from the camera.")
                return None
            time_mod.sleep(0.05)
            continue
        fails = 0
        faces = engine.detect(frame)
        good, hint = None, ""
        if len(faces) == 0:
            hint = "No face"
        elif len(faces) > 1 and sorted(faces[:, 14])[-2] > config.ENROLL_MIN_SCORE:
            hint = "One person only"
        else:
            f = faces[int(np.argmax(faces[:, 14]))]
            if min(f[2], f[3]) < config.ENROLL_MIN_FACE_SIZE:
                hint = "Move closer"
            elif f[14] < config.ENROLL_MIN_SCORE:
                hint = "Look at the camera"
            else:
                good = f
        if capturing and good is not None and time_mod.time() - last_cap >= config.ENROLL_INTERVAL:
            try:
                emb = engine.embed(frame, good)
            except cv2.error:
                emb = None
            if emb is not None:
                if samples and float(samples[0] @ emb) < config.ENROLL_SAME_PERSON_MIN:
                    hint = "Different face detected"
                else:
                    samples.append(emb)
                    photos.append(face_crop(frame, good))
                    last_cap = time_mod.time()
        if show:
            disp = frame.copy()
            for f in faces:
                x, y, w, h = [int(v) for v in f[:4]]
                cv2.rectangle(disp, (x, y), (x + w, y + h), GREEN if good is not None else RED, 2)
            title = (f"Capturing {len(samples)}/{config.ENROLL_SAMPLES} - turn head slightly"
                     if capturing else "Press SPACE to start | ESC to cancel")
            put_text(disp, title, (10, 25), YELLOW)
            if hint:
                put_text(disp, hint, (10, 55), RED)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cv2.destroyWindow(win)
                return None
            if key == 32:
                capturing = True
    if show:
        cv2.destroyWindow(win)
    return Samples(samples, photos)


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # works with non-ASCII paths


def embed_photos(engine, images, names=None, verbose=True):
    """Embeddings of a list of photos (exactly one clear face each). Returns Samples."""
    samples, photos = [], []
    for i, img in enumerate(images):
        label = names[i] if names else f"photo {i + 1}"
        if img is None:
            if verbose:
                print(f"  Skipped (cannot be read): {label}")
            continue
        img = resize_max(img)
        faces, used, _ = engine.detect_hard(img)
        faces = faces[faces[:, 14] >= 0.5] if len(faces) else faces
        if len(faces) != 1:
            if verbose:
                print(f"  Skipped ({len(faces)} faces found, exactly one is required): {label}")
            continue
        try:
            samples.append(engine.embed(used, faces[0]))
            photos.append(face_crop(img, faces[0]))
        except cv2.error:
            if verbose:
                print(f"  Skipped (face processing failed): {label}")
    return Samples(samples, photos)


def collect_from_images(engine, folder):
    folder = Path(folder)
    if not folder.is_dir():
        print(f"Error: folder not found: {folder}")
        return None
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in exts]
    found = embed_photos(engine, [read_image(p) for p in paths], [p.name for p in paths])
    if len(found) < 3:
        print(f"Error: at least 3 valid photos are required (only {len(found)} valid). "
              f"Provide 5-10 photos with different angles/lighting.")
        return None
    mean = normalize(np.mean(found, axis=0))
    keep = [i for i, s in enumerate(found) if float(s @ mean) >= config.ENROLL_SAME_PERSON_MIN]
    if len(keep) < len(found):
        print(f"  {len(found) - len(keep)} photo(s) removed: too different from the others (probably another person).")
    if len(keep) < 3:
        print("Error: the photos do not look like the same person.")
        return None
    return Samples([found[i] for i in keep], [found.photos[i] for i in keep])


def finalize_enrollment(store, pid, name, samples, replace=False, force=False, add=False):
    photos = getattr(samples, "photos", None)
    if add:
        if pid not in store.people:
            print(f"Error: {pid} is not enrolled yet (enroll without --add first).")
            return False
        old = store.people[pid]["embeddings"]
        mean_old = normalize(np.mean(old, axis=0)) if old.size else None
        if mean_old is not None and float(normalize(np.mean(samples, axis=0)) @ mean_old) < config.ENROLL_SAME_PERSON_MIN:
            print(f"Error: the new samples do not look like {store.name_of(pid)} ({pid}).")
            return False
        merged = np.vstack([old, np.vstack(samples)]) if old.size else np.vstack(samples)
        store.set_embeddings(pid, merged)
        if photos:
            store.save_photos(pid, store.photos(pid) + photos)
        print(f"Added {len(samples)} samples to {pid} - {store.name_of(pid)} (now {len(merged)} samples)")
        return True
    mean = normalize(np.mean(samples, axis=0))
    other, score = store.closest(mean, ignore_id=pid)
    if other is not None and score >= config.MATCH_THRESHOLD and not force:
        print(f"Error: this face is very similar to '{store.name_of(other)}' (ID {other}), who is already enrolled. "
              f"If you are sure this is a new person, use --force.")
        return False
    store.add(pid, name, np.vstack(samples), replace=replace, photos=photos)
    print(f"Enrolled: {pid} - {name} ({len(samples)} samples)")
    return True


def cmd_enroll(args):
    pid = validate_id(args.id)
    store = PeopleStore()
    store.load()
    name = store.name_of(pid) if args.add and pid in store.people else validate_name(args.name)
    if pid in store.people and not (args.replace or args.add):
        raise PeopleStoreError(f"ID {pid} is already enrolled (use --replace to overwrite it, or --add to add samples).")
    engine = FaceEngine()
    if args.images:
        samples = collect_from_images(engine, args.images)
    else:
        cap = open_camera(args.source)
        try:
            samples = collect_from_camera(engine, cap)
        finally:
            cap.release()
            cv2.destroyAllWindows()
    if not samples:
        print("Enrollment was not completed.")
        return 1
    return 0 if finalize_enrollment(store, pid, name, samples, args.replace, args.force, args.add) else 1


def cmd_reindex(_args):
    """Rebuild every person's embeddings for the current model from the saved enrollment photos."""
    store = PeopleStore()
    store.load()
    if not store.people:
        print("Nobody is enrolled.")
        return 0
    engine = FaceEngine()
    failed = []
    for pid in sorted(store.people):
        photos = store.photos(pid)
        found = embed_photos(engine, photos, verbose=False)
        if len(found) < 3:
            failed.append(pid)
            print(f"  {pid} - {store.name_of(pid)}: no usable saved photos; enroll again with --replace")
            continue
        store.set_embeddings(pid, np.vstack(found))
        print(f"  {pid} - {store.name_of(pid)}: {len(found)} samples for {store.model}")
    return 1 if failed else 0


# ====================================================================== main run
def save_review_photo(decision, review_dir: Path):
    if decision.snapshot is None:
        return ""
    day = review_dir / decision.at.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    name = f"{decision.at:%H%M%S}_{decision.status}_{decision.person_id or 'x'}_{decision.track_id}.jpg"
    ok, buf = cv2.imencode(".jpg", decision.snapshot, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return ""
    (day / name).write_bytes(buf.tobytes())
    try:
        return str((day / name).relative_to(config.BASE_DIR))
    except ValueError:
        return str(day / name)


def run_loop(engine, store, tracker, cap, show=True, max_frames=None, roi=None, review_dir=None, passages=None):
    win, banner, fails, frames, last_flush = "Attendance", None, 0, 0, time_mod.time()
    passages = passages or PassageTracker(store)
    review_dir = Path(review_dir or config.REVIEW_DIR)
    pending_reviews = []
    stream_end = False
    while max_frames is None or frames < max_frames:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails >= 30:
                if not isinstance(cap, LatestFrameReader):
                    stream_end = True
                print("Error: no image is being received from the camera." if not stream_end else "End of video.")
                break
            time_mod.sleep(0.05)
            continue
        if frame is None:          # network camera: no new frame yet
            continue
        fails = 0
        frames += 1
        now = datetime.now()
        faces = engine.analyze(frame, roi=roi)
        tracks, decisions = passages.update(faces, frame, now)

        new_reviews = False
        for d in decisions:
            if d.status in (REVIEW, UNKNOWN):
                new_reviews = True
                who = f"{d.person_id} - {store.name_of(d.person_id)}" if d.person_id else "-"
                print(f"[{d.at:%Y-%m-%d %H:%M:%S}] {'NEEDS REVIEW' if d.status == REVIEW else 'UNKNOWN'}: "
                      f"guess {who}  score {d.score:.2f}  frames {d.frames}  ({d.reason})")
                pending_reviews.append(ReviewItem(d.at.replace(microsecond=0), d.status, d.person_id or "",
                                                  store.name_of(d.person_id) if d.person_id else "",
                                                  d.score, d.frames, d.reason, save_review_photo(d, review_dir)))
                if d.status == REVIEW:
                    banner = (f"CHECK: {d.person_id} ?  ({d.score:.2f})", ORANGE, time_mod.time() + config.BANNER_SECONDS)

        for pid in tracker.update_frame(passages.present_ids(), now, confirm_frames=1):
            score = max((t.score for t in tracks if t.person_id == pid and t.status == KNOWN), default=0.0)
            res = tracker.register(pid, store.name_of(pid), score, now)
            if res.status == REGISTERED:
                e = res.event
                print(f"[{e.dt:%Y-%m-%d %H:%M:%S}] {e.person_id} - {e.name}: {e.kind}  (score {score:.2f})"
                      + ("   (queued, waiting to be saved to Excel)" if res.pending else ""))
                banner = (f"{e.kind.upper()}  {e.person_id}  {e.dt:%H:%M:%S}",
                          GREEN, time_mod.time() + config.BANNER_SECONDS)
            else:
                banner = (f"{pid}: wait {res.wait:.0f}s", YELLOW, time_mod.time() + 1.0)

        if new_reviews:
            pending_reviews = _flush_reviews(tracker.log, pending_reviews)
        if (tracker.pending or pending_reviews) and time_mod.time() - last_flush > 3:   # retry when Excel was open
            tracker.flush_pending()
            pending_reviews = _flush_reviews(tracker.log, pending_reviews)
            last_flush = time_mod.time()

        if show:
            disp = frame
            if roi is not None:
                x, y, w, h = roi
                cv2.rectangle(disp, (x, y), (x + w, y + h), GRAY, 1)
            for t in tracks:
                x, y, w, h = t.box
                color = {KNOWN: GREEN, REVIEW: ORANGE, UNKNOWN: RED}.get(t.status, YELLOW)
                cv2.rectangle(disp, (x, y), (x + w, y + h), color, 2)
                put_text(disp, t.label(), (x, max(18, y - 8)), color, 0.55)
            if banner and time_mod.time() < banner[2]:
                cv2.rectangle(disp, (0, 0), (disp.shape[1], 40), (0, 0, 0), -1)
                put_text(disp, banner[0], (10, 28), banner[1], 0.8)
            if tracker.pending:
                put_text(disp, "Excel file is open! Close attendance.xlsx", (10, disp.shape[0] - 40), RED, 0.6)
            put_text(disp, f"{now:%H:%M:%S}  gate: {tracker.gate}   Q / ESC = quit", (10, disp.shape[0] - 12), WHITE, 0.5, 1)
            cv2.imshow(win, disp)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                break

    # final answer for people still in view when the program / video ends
    for d in passages.close_all(datetime.now()):
        if d.status in (REVIEW, UNKNOWN):
            pending_reviews.append(ReviewItem(d.at.replace(microsecond=0), d.status, d.person_id or "",
                                              store.name_of(d.person_id) if d.person_id else "",
                                              d.score, d.frames, d.reason, save_review_photo(d, review_dir)))
    _flush_reviews(tracker.log, pending_reviews)
    return passages


def _flush_reviews(log, items):
    if not items:
        return []
    try:
        log.append_reviews(items)
        return []
    except ExcelLogError:
        return items


def check_models(store):
    missing = store.missing_model()
    if not missing:
        return True
    print(f"Warning: {len(missing)} enrolled people have no data for the current model ({store.model}): "
          + ", ".join(missing))
    print("  Run  python main.py reindex   (uses the saved enrollment photos), or enroll them again with --replace.")
    return len(missing) < len(store.people)


def cmd_run(args):
    if args.fast:
        use_fast_models()
    store = PeopleStore()
    store.load()
    if not store.people:
        print("Nobody is enrolled yet. Enroll people first with the enroll command.")
        return 1
    if not check_models(store):
        return 1
    log = ExcelLog(config.EXCEL_FILE)
    log.ensure_exists()
    tracker = AttendanceTracker(log, gate=args.gate)
    tracker.load_state(log.read_events())
    engine = FaceEngine()
    roi = parse_roi(args.roi)
    cap = open_camera(args.source)
    print(f"System ready ({len(store.people)} people enrolled, models {engine.detector_name} + {engine.model_key}, "
          f"gate: {args.gate}). Press Q or ESC to quit.")
    try:
        run_loop(engine, store, tracker, cap, show=not args.no_window, roi=roi)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if tracker.pending and not tracker.flush_pending():
            out = config.BASE_DIR / f"unsaved_events_{datetime.now():%Y%m%d_%H%M%S}.csv"
            tracker.dump_pending_csv(out)
            print(f"Warning: could not save to Excel; {len(tracker.pending)} event(s) were saved to {out.name}.")
    print("Finished.")
    return 0


def cmd_list(_args):
    store = PeopleStore()
    store.load()
    if not store.people:
        print("Nobody is enrolled.")
    for pid, p in sorted(store.people.items()):
        models = ", ".join(f"{m}:{len(e)}" for m, e in p["models"].items())
        print(f"{pid}\t{p['name']}\t({models}; {len(store.photos(pid))} photos)")
    return 0


def cmd_delete(args):
    store = PeopleStore()
    store.load()
    pid = args.id.strip()
    if store.delete(pid):
        print(f"{pid} removed. (Existing records in the Excel file are left untouched.)")
        return 0
    print("No such ID found.")
    return 1


def use_fast_models():
    """Lighter models for slow computers (less accurate on hard faces)."""
    config.DETECTOR, config.RECOGNIZER = "scrfd_500m", "arcface_mbf"
    config.MATCH_THRESHOLD = config.THRESHOLDS["arcface_mbf"]["match"]
    config.MIN_MARGIN = config.THRESHOLDS["arcface_mbf"]["margin"]


def build_parser():
    ap = argparse.ArgumentParser(description="Face recognition system with automatic entry/exit logging")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll", help="enroll a new person")
    e.add_argument("--id", required=True)
    e.add_argument("--name", default="")
    e.add_argument("--images", help="folder of photos (instead of the webcam)")
    e.add_argument("--replace", action="store_true", help="overwrite an existing person")
    e.add_argument("--add", action="store_true", help="add samples to an enrolled person (e.g. in the car)")
    e.add_argument("--force", action="store_true", help="ignore the warning that the face is similar to another enrolled person")
    e.add_argument("--source", "--camera", dest="source", default=str(config.CAMERA_INDEX),
                   help="camera number, video file or stream URL")
    e.set_defaults(func=cmd_enroll)
    r = sub.add_parser("run", help="run the attendance system")
    r.add_argument("--source", "--camera", dest="source", default=str(config.CAMERA_INDEX),
                   help="camera number, video file or stream URL (rtsp://...)")
    r.add_argument("--gate", choices=GATES, default="auto",
                   help="auto = alternate entry/exit; entry / exit = this camera watches one lane only")
    r.add_argument("--roi", help="x,y,width,height: area where drivers' faces appear (searched at higher resolution)")
    r.add_argument("--fast", action="store_true", help="lighter models for slow computers")
    r.add_argument("--no-window", action="store_true", help="do not show the video window")
    r.set_defaults(func=cmd_run)
    sub.add_parser("reindex", help="rebuild embeddings for the current model from saved photos").set_defaults(func=cmd_reindex)
    sub.add_parser("list", help="list enrolled people").set_defaults(func=cmd_list)
    d = sub.add_parser("delete", help="remove a person")
    d.add_argument("--id", required=True)
    d.set_defaults(func=cmd_delete)
    return ap


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (PeopleStoreError, ExcelLogError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
