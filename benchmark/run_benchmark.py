# -*- coding: utf-8 -*-
"""Accuracy benchmark on LFW with simulated "driver behind the wheel" conditions.

    pip install scikit-learn            (only needed to download LFW, ~200 MB, once)
    python benchmark/run_benchmark.py --pairs 300 --workers 3

Gallery = a clean photo of the person (like enrollment). Probe = another photo of the same person under one
condition: clean, occluded (steering wheel + hand over the lower face), glare (windshield reflection + haze),
dark, far (small face in a 1280x720 frame), car (all of these together). "car_fused5" = the car condition
with 5 different frames of the same passage fused by quality, like the program does at a parking gate.
Impostor scores = every gallery against every probe of a different person.
Reported: share of genuine pairs accepted (TAR) when the threshold lets through 1 in 1000 (FAR 1e-3) or
1 in 10000 (FAR 1e-4) impostors, and how often no face was found at all."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config  # noqa: E402
from degrade import CONDITIONS, apply  # noqa: E402

PIPES = {
    "baseline":   dict(det="yunet", rec="sface", thr=0.85, enh=False, flip=False, label="old version (YuNet + SFace)"),
    "sface_plus": dict(det="yunet", rec="sface", thr=0.60, enh=True, flip=True, label="old models + enhancement"),
    "mbf":        dict(det="scrfd_500m", rec="arcface_mbf", thr=0.40, enh=True, flip=True, label="new, --fast (SCRFD + ArcFace MBF)"),
    "r50":        dict(det="scrfd_500m", rec="arcface_r50", thr=0.40, enh=True, flip=True, label="new, default (SCRFD + ArcFace R50)"),
    "r50_plain":  dict(det="scrfd_500m", rec="arcface_r50", thr=0.40, enh=False, flip=False, label="new models, no enhancement / flip"),
}
FUSE_K = 5
COLS = ["clean", "occluded", "glare", "dark", "far", "car", "car_fused5"]


def lfw_dir(data_home):
    try:
        from sklearn.datasets._lfw import _check_fetch_lfw
    except ImportError:
        raise SystemExit("Install scikit-learn to download LFW:  pip install scikit-learn")
    lfw_home, folder = _check_fetch_lfw(data_home=data_home, funneled=True, download_if_missing=True)
    return Path(lfw_home), Path(folder)


def load_pairs(lfw_home):
    out = []
    for ln in (lfw_home / "pairs.txt").read_text().split("\n")[1:]:
        p = ln.split("\t")
        if len(p) == 3:
            out.append((p[0], int(p[1]), int(p[2])))
    rng = np.random.default_rng(7)
    rng.shuffle(out)
    seen, res = set(), []
    for name, a, b in out:              # one pair per person -> clean impostor set
        if name not in seen:
            seen.add(name)
            res.append((name, a, b))
    return res


def pick(faces, ref):
    if len(faces) == 0:
        return None
    rx, ry, rw, rh = ref
    c = np.array([rx + rw / 2, ry + rh / 2])
    d = np.linalg.norm(faces[:, :2] + faces[:, 2:4] / 2 - c, axis=1)
    i = int(np.argmin(d))
    return faces[i] if d[i] < max(rw, rh) * 0.6 else None


def central(faces, img):
    h, w = img.shape[:2]
    c = faces[:, :2] + faces[:, 2:4] / 2
    return tuple(faces[int(np.argmin(np.linalg.norm(c - [w / 2, h / 2], axis=1)))][:4])


def run_chunk(args):
    pipe, pairs, folder = args
    from face_engine import FaceEngine, face_quality
    p = PIPES[pipe]
    config.DETECT_SCORE_THRESHOLD = p["thr"]
    config.ENHANCE_RETRY = config.ENHANCE_FACE = p["enh"]
    config.FLIP_TTA = p["flip"]
    eng = FaceEngine(p["det"], p["rec"])
    ref = FaceEngine("scrfd_10g", "arcface_mbf").detector
    res = []
    for idx, name, a, b in pairs:
        rng = np.random.default_rng(1000 + idx)
        A = cv2.imread(str(folder / name / f"{name}_{a:04d}.jpg"))
        Bi = cv2.imread(str(folder / name / f"{name}_{b:04d}.jpg"))
        rA, rB = ref.detect(A, 0.5), ref.detect(Bi, 0.5)
        if len(rA) == 0 or len(rB) == 0:
            continue
        refA, refB = central(rA, A), central(rB, Bi)
        fa = pick(eng.detect(A), refA)
        if fa is None:
            res.append({"idx": idx, "name": name, "gallery": None})
            continue
        item = {"idx": idx, "name": name, "gallery": eng.embed(A, fa).tolist(), "probe": {}}
        for cond in CONDITIONS:
            frames = []
            for _ in range(FUSE_K if cond == "car" else 1):
                img, box = apply(cond, Bi, refB, rng)
                faces, used, _ = eng.detect_hard(img)
                f = pick(faces, box)
                if f is None:
                    frames.append(None)
                    continue
                q = face_quality(f, eng.align(used, f))["quality"]
                frames.append({"e": eng.embed(used, f).tolist(), "q": q})
            item["probe"][cond] = frames
        res.append(item)
    return res


def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def scores(items, cond, fused=False):
    G, P, names = [], [], []
    for it in items:
        if it.get("gallery") is None:
            continue
        frames = it["probe"][cond]
        good = [f for f in frames if f]
        if fused:
            p = norm(sum(np.array(f["e"]) * f["q"] for f in good)) if good else None
        else:
            p = np.array(frames[0]["e"]) if frames[0] else None
        G.append(np.array(it["gallery"]))
        P.append(p)
        names.append(it["name"])
    G = np.array(G)
    Pm = np.array([p if p is not None else np.zeros(G.shape[1]) for p in P])
    S = Pm @ G.T
    miss = np.array([p is None for p in P])
    S[miss, :] = -1                                  # no face found = rejected
    names = np.array(names)
    return np.diag(S).copy(), S[names[:, None] != names[None, :]], float(miss.mean())


def summarize(items):
    out = {}
    for col in COLS:
        cond, fused = ("car", True) if col == "car_fused5" else (col, False)
        gen, imp, miss = scores(items, cond, fused)
        row = {"no_face": round(miss, 3)}
        for far in (1e-3, 1e-4):
            thr = float(np.quantile(imp, 1 - far))
            row[f"tar@{far:g}"] = round(float((gen > thr).mean()), 3)
            row[f"thr@{far:g}"] = round(thr, 3)
        out[col] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pipelines", default="baseline,sface_plus,mbf,r50")
    ap.add_argument("--data", default=str(HERE / "lfw_data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    lfw_home, folder = lfw_dir(args.data)
    pairs = [(i, *p) for i, p in enumerate(load_pairs(lfw_home)[:args.pairs])]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    summary = {}
    for pipe in args.pipelines.split(","):
        f = out / f"{pipe}_{args.pairs}.json"
        if not f.exists():
            t0 = time.time()
            n = max(1, args.workers)
            chunks = [(pipe, pairs[i::n], folder) for i in range(n)]
            items = []
            with ProcessPoolExecutor(n) as ex:
                for r in ex.map(run_chunk, chunks):
                    items += r
            f.write_text(json.dumps(items))
            print(f"{pipe}: {len(items)} pairs in {time.time() - t0:.0f} s")
        summary[pipe] = summarize(json.loads(f.read_text()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nTAR at FAR 1e-3 (share of the right person accepted when 1 in 1000 strangers would pass)")
    print("| pipeline | " + " | ".join(COLS) + " |")
    print("|---" * (len(COLS) + 1) + "|")
    for pipe, s in summary.items():
        print(f"| {PIPES[pipe]['label']} | " + " | ".join(f"{100 * s[c]['tar@0.001']:.1f}%" for c in COLS) + " |")


if __name__ == "__main__":
    main()
