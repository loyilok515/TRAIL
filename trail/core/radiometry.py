"""Raw bands -> reflectance-like values -> aligned bands -> composites (network input) and per-crown health.

- radiance: L = V(r) R(y) max(DN - black, 0) a1 / (gain t_e 2^bits), every constant from the TIFF;
- reflectance-like: pi L / E_dls, E_dls = running median of recent near-level sunlight-sensor readings (online), or the
  flight median stored in meta.json (the scale the training frames used);
- fixed undistort + alignment remap tables (maps.npz, 1/32 px fixed point);
- RGB composite (the detector's input): 528 / 570 / 645 nm (B / G / R; there is no true blue band) x bare-ground
  gains / one white point, sRGB through a 4096-entry table, like a camera photo;
- precise variants for the offline image sets (`trail images`): float64 radiance, float remap tables and the exact sRGB
  curve, the arithmetic of the scripts that made the training images, which they reproduce bit for bit. The online
  path differs from them by at most 1 level on ~7% of the values (its speed matters on the Jetson);
- 5-band composite (comparison study only): the same three bands plus 680 / 900 nm with their own gain and white point;
- per crown: mask centroid, outline, edge flag, NDVI over the whole crown, PRI over its sunlit foliage.
"""
import math
from collections import deque

import cv2
import numpy as np

WLS = (528, 570, 645, 900)  # bands the pipeline uses (680 nm only for the 5-band composite)
ALL_WLS = (528, 570, 645, 680, 900)


class Radiometry:
    def __init__(self):
        self._vig = {}

    def radiance(self, img, m, precise=False):
        if precise:  # float64, as the training images were made (prep_frames.py), then float32
            raw = img.astype(np.float64)
            h, w = raw.shape
            y, x = np.mgrid[0:h, 0:w]
            vig = 1.0 / np.polyval(list(m.vp[::-1]) + [1.0], np.hypot(x - m.vc[0], y - m.vc[1]))
            row = 1.0 / (1.0 + m.a2 * y / m.exposure - m.a3 * y)
            L = np.clip(vig * row * (raw - m.black), 0, None)
            return (L / (m.gain * m.exposure) * m.a1 / 2 ** m.bits).astype(np.float32)
        key = (m.wl, m.vc, m.vp, img.shape)
        if key not in self._vig:
            h, w = img.shape
            y, x = np.mgrid[0:h, 0:w]
            self._vig[key] = (1.0 / np.polyval(list(m.vp[::-1]) + [1.0],
                                               np.hypot(x - m.vc[0], y - m.vc[1]))).astype(np.float32)
        yy = np.arange(img.shape[0], dtype=np.float64)[:, None]
        row = (m.a1 / (m.gain * m.exposure * 2.0 ** m.bits) / (1.0 + m.a2 * yy / m.exposure - m.a3 * yy))
        return np.maximum(img.astype(np.float32) - np.float32(m.black), 0) * self._vig[key] * row.astype(np.float32)


class Illumination:
    """Sunlight-sensor reference per band: median of the last `window` readings with tilt <= max_tilt (falls back
    to recent readings, then to the stored flight median). mode 'flight' always uses the stored flight median."""

    def __init__(self, mode, window, max_tilt, flight_median, wls=WLS):
        self.mode, self.max_tilt, self.flight = mode, max_tilt, {int(k): v for k, v in flight_median.items()}
        self.good = {wl: deque(maxlen=window) for wl in wls}
        self.recent = {wl: deque(maxlen=max(window, 30)) for wl in wls}

    def update(self, metas):
        for wl, m in metas.items():
            if wl in self.good and m.irradiance and m.irradiance > 0:
                self.recent[wl].append(m.irradiance)
                if m.tilt <= self.max_tilt:
                    self.good[wl].append(m.irradiance)

    def E(self, wl):
        if self.mode == "flight":
            return float(self.flight[wl]), "flight"
        if self.good[wl]:
            return float(np.median(self.good[wl])), "level"
        if self.recent[wl]:
            return float(np.median(self.recent[wl])), "tilted"
        return float(self.flight[wl]), "flight"


class Aligner:
    """Fixed undistortion + band-alignment remap per band (maps.npz from `trail calibrate`)."""

    def __init__(self, maps_path, wls=WLS, precise=False):
        with np.load(maps_path) as m:  # precise: the float tables; else 1/32 px fixed point (faster)
            self.maps = {wl: (m[f"{wl}_x"], m[f"{wl}_y"]) if precise else
                         cv2.convertMaps(m[f"{wl}_x"], m[f"{wl}_y"], cv2.CV_16SC2) for wl in wls}

    def __call__(self, img, wl):
        return cv2.remap(img, *self.maps[wl], cv2.INTER_LINEAR)


def _srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


SRGB_LUT = (_srgb(np.arange(4096) / 4095) * 255 + 0.5).astype(np.uint8)


class RGBComposite:
    """RGB composite (BGR uint8, 528 / 570 / 645 nm) from aligned reflectance: reflectance x bare-ground gain / one
    white point, clipped, sRGB. Constants in the flight's meta.json "rgb" (`trail calibrate`)."""

    def __init__(self, meta):
        e = meta["rgb"]
        self.bands = e["bands_bgr_nm"]
        self.gain, self.white = np.array(e["gain"], np.float32), float(e["white"])
        self.scale = {w: np.float32(4095 * g / e["white"]) for w, g in zip(self.bands, e["gain"])}

    def __call__(self, rho):
        return np.dstack([SRGB_LUT[(np.clip(rho[w] * self.scale[w], 0, 4095) + 0.5).astype(np.int32)]
                          for w in self.bands])

    def precise(self, rho):
        """Exact sRGB in float32, as the training images were made (bit-identical to them)."""
        lin = np.dstack([rho[w] * g for w, g in zip(self.bands, self.gain)]) / self.white
        return (_srgb(np.clip(lin, 0, 1)) * 255 + 0.5).astype(np.uint8)


class MS5Composite:
    """5-band composite (uint8, bands in wavelength order 528 / 570 / 645 / 680 / 900 nm) for the comparison study:
    the RGB composite's rendering per band, 680 / 900 nm with their own gain and white point (meta.json "ms5")."""

    def __init__(self, meta):
        e = meta["ms5"]
        self.bands = e["bands_nm"]
        self.gain, self.white = [float(g) for g in e["gain"]], [float(w) for w in e["white"]]
        self.scale = {w: np.float32(4095 * g / wt) for w, g, wt in zip(self.bands, e["gain"], e["white"])}

    def __call__(self, rho):
        return np.stack([SRGB_LUT[(np.clip(rho[w] * self.scale[w], 0, 4095) + 0.5).astype(np.int32)]
                         for w in self.bands])

    def precise(self, rho):
        """Exact sRGB in float32, as the 5-band training images were made (bit-identical to them)."""
        return np.stack([(_srgb(np.clip(rho[w] * g / wt, 0, 1)) * 255 + 0.5).astype(np.uint8)
                         for w, g, wt in zip(self.bands, self.gain, self.white)])


def otsu(v, bins=256):
    h, e = np.histogram(v, bins)
    c, w = (e[:-1] + e[1:]) / 2, np.cumsum(h)
    m = np.cumsum(h * c)
    return c[np.argmax(((m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w) + 1e-12))[:-1])]


def crown_records(rho, scores, kept, veg_ndvi=0.3, min_pri_px=50, min_sun_frac=0.3, edge_px=2, pri_on=True):
    """Per crown: centroid, outline (pixel polygon, col / row), edge flag, health. kept = clean_masks output.
    pri_on False: the camera has no 531 / 570 nm pair, PRI is left empty."""
    ndvi = (rho[900] - rho[645]) / (rho[900] + rho[645] + 1e-9)
    pri = (rho[528] - rho[570]) / (rho[528] + rho[570] + 1e-9)
    veg = ndvi > veg_ndvi
    nir_veg = rho[900][veg]
    t_sun = float(otsu(nir_veg)) if nir_veg.size >= 100 else math.inf
    sun = veg & (rho[900] > t_sun)
    H, W = ndvi.shape
    recs = []
    for s, (y0, y1, x0, x1, m) in zip(scores, kept):
        ys, xs = np.nonzero(m)
        n = int(len(ys))
        v = ndvi[y0:y1, x0:x1][m]
        sm = sun[y0:y1, x0:x1] & m
        ns = int(sm.sum())
        p = pri[y0:y1, x0:x1][sm] if pri_on and ns >= min_pri_px else None
        cs, _ = cv2.findContours(np.ascontiguousarray(m, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)[:, 0, :].astype(np.float32) + [x0, y0]
        r0, r1, c0, c1 = ys.min() + y0, ys.max() + y0, xs.min() + x0, xs.max() + x0
        recs.append(dict(
            score=round(float(s), 4), row=float(ys.mean() + y0), col=float(xs.mean() + x0), area_px=n,
            edge=bool(r0 <= edge_px or c0 <= edge_px or r1 >= H - 1 - edge_px or c1 >= W - 1 - edge_px),
            outline=c, ndvi=float(v.mean()), ndvi_median=float(np.median(v)), ndvi_std=float(v.std()),
            veg_frac=float((v > veg_ndvi).mean()), n_sun=ns, sun_frac=ns / n,
            pri=float(p.mean()) if p is not None else None, pri_median=float(np.median(p)) if p is not None else None,
            pri_std=float(p.std()) if p is not None else None,
            pri_reliable=bool(p is not None and ns / n >= min_sun_frac)))
    return recs, t_sun
