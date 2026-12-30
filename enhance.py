# -*- coding: utf-8 -*-
"""Image enhancement for hard conditions (inside a car, behind a windshield, low light, backlight, IR cameras)."""
import cv2
import numpy as np

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Grayscale / IR / BGRA frames -> 3-channel BGR (the models need 3 channels)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def brightness_contrast(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(gray.mean()), float(gray.std())


def needs_enhancement(img: np.ndarray, dark=70.0, low_contrast=35.0) -> bool:
    mean, std = brightness_contrast(img)
    return mean < dark or std < low_contrast or mean > 200


def enhance(img: np.ndarray) -> np.ndarray:
    """Local contrast (CLAHE on the L channel) + automatic gamma.
    Lifts dark faces inside the car and recovers detail under windshield glare / haze."""
    img = to_bgr(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    mean = float(l.mean())
    if mean > 1:
        # exponent that maps the current mean brightness to mid-gray (< 1 brightens, > 1 darkens)
        gamma = float(np.clip(np.log(0.5) / np.log(min(mean, 254.0) / 255.0), 0.45, 2.0))
        if abs(gamma - 1.0) > 0.05:
            lut = np.clip(np.linspace(0, 1, 256) ** gamma * 255 + 0.5, 0, 255).astype(np.uint8)
            l = cv2.LUT(l, lut)
    l = _CLAHE.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
