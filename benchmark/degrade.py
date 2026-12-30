"""Synthetic 'driver behind the wheel' conditions, applied relative to the face box."""
import cv2
import numpy as np


def _clip(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def occlude_lower(img, box, rng):
    """Steering wheel rim + hand over the lower face (chin / mouth), like a driver seen through the windshield."""
    out = img.copy()
    x, y, w, h = box
    frac = rng.uniform(0.25, 0.40)                 # part of the face height that is hidden (from the chin up)
    top = int(y + h * (1 - frac))                  # upper edge of the wheel rim
    t = max(3, int(h * 0.35))                      # rim thickness
    cx = int(x + w / 2 + rng.uniform(-0.2, 0.2) * w)
    r = int(w * rng.uniform(1.2, 1.8))
    color = tuple(int(c) for c in rng.integers(15, 60, 3))
    cv2.circle(out, (cx, top + r + t // 2), r, color, thickness=t)
    cv2.rectangle(out, (int(x - w), top + t), (int(x + 2 * w), int(y + 2 * h)), color, -1)   # dashboard below
    hx = int(x + w * rng.uniform(0.0, 0.8))
    skin = tuple(int(c) for c in (rng.integers(90, 160), rng.integers(120, 180), rng.integers(160, 220)))
    cv2.ellipse(out, (hx, top + int(h * 0.08)), (int(w * 0.2), int(h * 0.14)), rng.uniform(0, 180), 0, 360, skin, -1)
    return out


def glare(img, box, rng):
    """Windshield: bright sky reflection band + haze (lower contrast)."""
    f = img.astype(np.float32)
    f = f * rng.uniform(0.55, 0.75) + rng.uniform(50, 80)          # haze
    hgt, wid = img.shape[:2]
    yy, xx = np.mgrid[:hgt, :wid].astype(np.float32)
    ang = rng.uniform(-0.8, 0.8)
    x, y, w, h = box
    c = (xx - (x + w * rng.uniform(0.2, 0.8))) * np.cos(ang) + (yy - (y + h * 0.5)) * np.sin(ang)
    band = np.exp(-(c / (w * rng.uniform(0.25, 0.5))) ** 2) * rng.uniform(0.45, 0.7)
    f = f * (1 - band[..., None]) + 255 * band[..., None]
    return _clip(f)


def dark(img, box, rng):
    """Dark car interior / dusk: low light, sensor noise."""
    f = (img.astype(np.float32) / 255.0) ** rng.uniform(1.6, 2.2) * 255 * rng.uniform(0.35, 0.55)
    f += rng.normal(0, rng.uniform(4, 8), f.shape)
    return _clip(f)


def far(img, box, rng, face_px=None, canvas=(1280, 720)):
    """The car is a few meters away: small face in a large frame, slight motion blur."""
    x, y, w, h = box
    target = face_px or rng.uniform(34, 46)
    s = target / max(w, h)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = int(rng.integers(3, 6))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    small = cv2.filter2D(small, -1, kernel)
    W, H = canvas
    bg = cv2.resize(_clip(rng.normal(110, 35, (H // 16, W // 16, 3))), (W, H), interpolation=cv2.INTER_LINEAR)
    ox, oy = int(rng.integers(0, W - small.shape[1])), int(rng.integers(0, H - small.shape[0]))
    bg[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    new_box = (ox + x * s, oy + y * s, w * s, h * s)
    return bg, new_box


def car(img, box, rng):
    """Everything together, the realistic parking-gate case."""
    out = occlude_lower(img, box, rng)
    out = glare(out, box, rng)
    if rng.random() < 0.5:
        out = _clip(out.astype(np.float32) * rng.uniform(0.55, 0.8))
    return far(out, box, rng, face_px=rng.uniform(55, 75))


CONDITIONS = {"clean": None, "occluded": occlude_lower, "glare": glare, "dark": dark, "far": far, "car": car}


def apply(name, img, box, rng):
    fn = CONDITIONS[name]
    if fn is None:
        return img.copy(), box
    out = fn(img, box, rng)
    return out if isinstance(out, tuple) else (out, box)
