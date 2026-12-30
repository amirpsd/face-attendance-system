"""Storage of enrolled people in a JSON file (face embeddings + name). No database is used.

Embeddings are stored per recognition model ("arcface_r50", "sface", ...): embeddings from different models
can never be compared. Old files (one "embeddings" list made by SFace) are still read.
The enrollment face photos are kept in data/faces/<id>/ so `python main.py reindex` can rebuild the
embeddings for a new model without enrolling everybody again."""
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

import config

ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")
LEGACY_MODEL = "sface"      # model that produced the old single "embeddings" list


class PeopleStoreError(Exception):
    pass


def validate_id(person_id: str) -> str:
    person_id = (person_id or "").strip()
    if not ID_RE.match(person_id):
        raise PeopleStoreError("ID must contain only English letters, digits, _ or - (max 20 characters), "
                               "because it is drawn on the video. Example: 40112345")
    return person_id


def validate_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise PeopleStoreError("Name cannot be empty.")
    if name[0] in "=+-@":
        raise PeopleStoreError("Name must not start with = + - @ (to keep the Excel file safe).")
    return name


class PeopleStore:
    def __init__(self, path: Path = config.PEOPLE_FILE, model: str = None, faces_dir: Path = None) -> None:
        self.path = Path(path)
        self.model = model or config.RECOGNIZER
        self.faces_dir = Path(faces_dir) if faces_dir else self.path.parent / "faces"
        # id -> {"name": str, "models": {model: ndarray (k,d)}, "embeddings": ndarray for self.model (or empty)}
        self.people = {}

    # ---------------------------------------------------------- file
    def load(self) -> None:
        self.people = {}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for pid, info in raw.items():
                models = {}
                if "models" in info:
                    for m, emb in info["models"].items():
                        models[m] = np.asarray(emb, dtype=np.float32)
                else:
                    models[LEGACY_MODEL] = np.asarray(info["embeddings"], dtype=np.float32)
                for m, emb in models.items():
                    if emb.ndim != 2 or len(emb) == 0:
                        raise ValueError(f"invalid embeddings for {pid} ({m})")
                self.people[str(pid)] = {"name": str(info["name"]), "models": models}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PeopleStoreError(f"The file {self.path} is corrupted ({exc}). "
                                   f"Delete it and enroll the people again.") from exc
        for p in self.people.values():
            p["embeddings"] = p["models"].get(self.model, np.empty((0, 0), np.float32))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = {pid: {"name": p["name"], "models": {m: e.tolist() for m, e in p["models"].items()}}
               for pid, p in self.people.items()}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)   # atomic replace

    # ---------------------------------------------------------- people
    def add(self, person_id: str, name: str, embeddings, replace: bool = False, photos=None) -> None:
        if person_id in self.people and not replace:
            raise PeopleStoreError(f"ID {person_id} is already enrolled (use --replace to overwrite it).")
        emb = np.asarray(embeddings, dtype=np.float32)
        self.people[person_id] = {"name": name, "models": {self.model: emb}, "embeddings": emb}
        self.save()
        if photos is not None:
            self.save_photos(person_id, photos)

    def set_embeddings(self, person_id: str, embeddings) -> None:
        emb = np.asarray(embeddings, dtype=np.float32)
        p = self.people[person_id]
        p["models"][self.model] = emb
        p["embeddings"] = emb
        self.save()

    def delete(self, person_id: str) -> bool:
        if person_id not in self.people:
            return False
        del self.people[person_id]
        self.save()
        shutil.rmtree(self.faces_dir / person_id, ignore_errors=True)
        return True

    def name_of(self, person_id: str) -> str:
        return self.people[person_id]["name"]

    def missing_model(self):
        """IDs of people that have no embeddings for the current model (they must be re-indexed / re-enrolled)."""
        return sorted(pid for pid, p in self.people.items() if self.model not in p["models"])

    # ---------------------------------------------------------- photos
    def save_photos(self, person_id: str, images) -> int:
        d = self.faces_dir / person_id
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for i, img in enumerate(images):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                (d / f"{i:02d}.jpg").write_bytes(buf.tobytes())   # works with non-ASCII paths
                n += 1
        return n

    def photos(self, person_id: str):
        d = self.faces_dir / person_id
        if not d.is_dir():
            return []
        out = []
        for p in sorted(d.glob("*.jpg")):
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                out.append(img)
        return out

    # ---------------------------------------------------------- matching
    def _ranked(self, embedding: np.ndarray, ignore_id: str = None):
        scores = []
        for pid, info in self.people.items():
            emb = info["embeddings"]
            if pid == ignore_id or emb.size == 0 or emb.shape[1] != embedding.shape[0]:
                continue
            sims = np.sort(emb @ embedding)[::-1]
            scores.append((float(np.mean(sims[:config.TOP_N_SAMPLES])), pid))
        scores.sort(reverse=True)
        return scores

    def ranked(self, embedding: np.ndarray, ignore_id: str = None):
        """[(score, id), ...] best first."""
        return self._ranked(embedding, ignore_id)

    def closest(self, embedding: np.ndarray, ignore_id: str = None):
        """Most similar person without applying any threshold: (id or None, score)."""
        ranked = self._ranked(embedding, ignore_id)
        if not ranked:
            return None, 0.0
        return ranked[0][1], ranked[0][0]

    def identify(self, embedding: np.ndarray, threshold: float = None, margin: float = None):
        """Return (id or None, best score). A person's score is the mean of their best sample similarities."""
        threshold = config.MATCH_THRESHOLD if threshold is None else threshold
        margin = config.MIN_MARGIN if margin is None else margin
        ranked = self._ranked(embedding)
        if not ranked:
            return None, 0.0
        best, pid = ranked[0]
        if best < threshold:
            return None, best
        if len(ranked) > 1 and best - ranked[1][0] < margin:
            return None, best  # two people look too similar; refuse to risk a wrong identity
        return pid, best
