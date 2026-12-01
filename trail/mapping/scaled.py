"""The whole pipeline at one smaller image size (mapping.scale; 0.6941 = 871 x 640, the detector's own working size).

TRAIL's detector already resizes its input to a short side of 640. Making that the size of everything removes work
from every stage: alignment, composite, XFeat, overlap removal, NDVI / PRI, saving. On the Orin (Jetson-side summary,
2026-11-30) this gave the same crowns (hand labels F1 0.803 vs 0.798) and 16-28% more geometric inliers.

- Raw bands: radiance at full size (the vignetting and row terms are per raw pixel), then one area downsample per band
  to round(1280 s) x round(960 s).
- Alignment: maps.npz sampled at the small frame's pixel centres and converted to downsampled-raw coordinates, so
  alignment and crop are one remap at the small size (scaled_calib writes <run>/calib_scaled/).
- Camera: fx, fy, cx, cy and the frame scaled (pixel centres kept: c' = (c + 0.5) s - 0.5).
- Settings in pixels (settings.PIXEL_SETTINGS), given on the pages at full size, scaled here: areas by s^2, the
  rest by s.
- Evaluation only: the offline reference crowns (full-size RLEs) resized to the small frame (scaled_reference).
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .settings import INT_KEYS, PIXEL_SETTINGS

MIN_AREA_FULL = 1600  # trail.core.postprocess.MIN_AREA (overlap removal: smallest crown kept, px at full size)


def frame_size(W, H, s):
    return int(round(W * s)), int(round(H * s))


def scale_settings(s, scale=None):
    """The mapping settings at the run's image size: a copy of s with the pixel settings (PIXEL_SETTINGS, full-size
    values) scaled by s['scale'] (or `scale`): areas by scale^2, the rest by scale. Returns (settings, {key: (full,
    scaled)})."""
    out, changed = dict(s), {}
    f = float(scale if scale is not None else (s.get("scale") or 1.0))
    if f == 1.0:
        return out, changed
    for key, p in PIXEL_SETTINGS.items():
        if out.get(key) is None:
            continue
        v = out[key] * f ** p
        v = max(1, int(round(v))) if key in INT_KEYS else round(float(v), 3)
        changed[key] = (out[key], v)
        out[key] = v
    return out, changed


def scaled_calib(calib, out, s, raw_size):
    """calib/{camera.json, meta.json, maps.npz} at scale s -> out/ (the same files). raw_size: (W, H) of a raw band.
    Returns the scaled camera dict."""
    calib, out = Path(calib), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cam = json.loads((calib / "camera.json").read_text())
    W, H = cam["frame"]
    W2, H2 = frame_size(W, H, s)
    sx, sy = W2 / W, H2 / H
    Wr, Hr = raw_size
    Wr2, Hr2 = frame_size(Wr, Hr, s)
    rx, ry = Wr2 / Wr, Hr2 / Hr
    cam2 = dict(cam, fx=cam["fx"] * sx, fy=cam["fy"] * sy, cx=(cam["cx"] + 0.5) * sx - 0.5,
                cy=(cam["cy"] + 0.5) * sy - 0.5, frame=[W2, H2],
                scale=dict(s=s, sx=sx, sy=sy, frame_full=[W, H], raw_full=[Wr, Hr], raw_scaled=[Wr2, Hr2],
                           source=str(calib)))
    (out / "camera.json").write_text(json.dumps(cam2, indent=1))
    shutil.copy(calib / "meta.json", out / "meta.json")
    # output pixel centres of the small frame in full-frame coordinates
    U, V = np.meshgrid((np.arange(W2) + 0.5) / sx - 0.5, (np.arange(H2) + 0.5) / sy - 0.5)
    U, V = U.astype(np.float32), V.astype(np.float32)
    maps = {}
    with np.load(calib / "maps.npz") as m:
        for k in m.files:
            full = m[k].astype(np.float32)
            v = cv2.remap(full, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            maps[k] = ((v + 0.5) * (rx if k.endswith("_x") else ry) - 0.5).astype(np.float32)
    np.savez(out / "maps.npz", **maps)
    return cam2


def scaled_reference(ref, out, size):
    """Offline reference crowns (crowns.json: {capture: [RLE, ...]} at full size) resized to size (W, H), for the
    label-free evaluation's crown agreement. test_frames.txt is copied."""
    from pycocotools import mask as mu
    ref, out = Path(ref), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (ref / "test_frames.txt").exists():
        shutil.copy(ref / "test_frames.txt", out / "test_frames.txt")
    p = ref / "crowns.json"
    if not p.exists():
        return out
    W, H = size
    res = {}
    for name, rles in json.loads(p.read_text()).items():
        lst = []
        for r in rles:
            m = mu.decode(dict(size=r["size"], counts=r["counts"].encode()))
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            e = mu.encode(np.asfortranarray(m))
            lst.append(dict(r, size=e["size"], counts=e["counts"].decode()))
        res[name] = lst
    (out / "crowns.json").write_text(json.dumps(res))
    return out


def run_calib(run, flight_paths, scale):
    """The calibration folder a run used: <run>/calib_scaled for a run at a smaller size (made again from the flight's
    calibration if the run was packed without it), else the flight's own."""
    run = Path(run)
    if not scale or float(scale) == 1.0:
        return Path(flight_paths["calib"])
    out = run / "calib_scaled"
    if not (out / "camera.json").exists():
        from trail.core.tiff import parse_tiff
        tif = next(p for p in sorted(Path(flight_paths["raw"]).rglob("*.tif")))
        img, _ = parse_tiff(tif.read_bytes())
        scaled_calib(flight_paths["calib"], out, float(scale), (img.shape[1], img.shape[0]))
    return out
