"""Shared pieces of the ground-truth tools (config section `groundtruth`).

- The Pix4D orthomosaic of flights 0010 / 0011 rendered as an RGB composite, like the detector's input: the 528 / 570 /
  645 nm bands (B / G / R) each divided by its median over bare ground (mosaic NDVI < bare_ndvi), one white point,
  optionally a per-band linear gain so the mosaic is as bright as the training composites (model.json "match_linear")
  or as a flight's composites, then sRGB. Pix4D names its band files by band name sorted alphabetically, so files
  1-5 hold 570, 528, 645, 680, 900 nm ("Center 570" has a space).
- RGB composites of a flight's raw captures (sunlight-sensor flight median, like the training composites) and their
  GPS poses.
- A mapper run's outputs (history.pkl, captures.csv), the frame-to-mosaic registration CSV, a robust 2D similarity.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

SECTION_DEFAULTS = dict(
    mosaic=None,
    band_files="bands/IMG_0000_{i}.tif",
    band_order=[570, 528, 645, 680, 900],
    coverage_band=900,
    bare_ndvi=0.1,
    white=None,
    match_brightness="model",
    match_step=5,
    crowns=None,
    registration=None,
    out=None,
)

# sRGB 8-bit -> linear
INV_SRGB = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92,
                    ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4)


def section(cfg):
    return cfg.section("groundtruth", SECTION_DEFAULTS)


def mosaic_dir(cfg):
    sec = section(cfg)
    return cfg.path(sec["mosaic"]) if sec["mosaic"] else cfg.dir("mosaic")


def out_dir(cfg, *parts):
    """<groundtruth out>/<parts> (created); default out = <paths.results>/groundtruth."""
    sec = section(cfg)
    base = cfg.path(sec["out"]) if sec["out"] else cfg.dir("results") / "groundtruth"
    p = base.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def crowns_path(cfg):
    sec = section(cfg)
    return cfg.path(sec["crowns"]) if sec["crowns"] else mosaic_dir(cfg) / "crowns.geojson"


def registration_path(cfg, flight):
    sec = section(cfg)
    if sec["registration"]:
        return cfg.path(str(sec["registration"]).format(flight=flight))
    return mosaic_dir(cfg) / f"registration_{flight}.csv"


def model_info(cfg, name=None):
    return json.loads((cfg.model_dir(name) / "model.json").read_text())


# ---- the mosaic ----------------------------------------------------------------------------------------------------
class Mosaic:
    """The orthomosaic's bands (float32 by wavelength), coverage, georeference (UTM; transform of rasterio)."""

    def __init__(self, cfg, wls=(528, 570, 645, 900)):
        import rasterio
        sec = section(cfg)
        d = mosaic_dir(cfg)
        self.bands, alpha = {}, {}
        for i, wl in enumerate(sec["band_order"], 1):
            if wl not in wls and wl != sec["coverage_band"]:
                continue
            with rasterio.open(d / sec["band_files"].format(i=i)) as r:
                if wl in wls:
                    self.bands[wl] = r.read(1).astype(np.float32)
                alpha[wl] = r.read(r.count) > 0 if r.count > 1 else np.ones(r.shape, bool)  # last band = alpha
                self.transform, self.crs = r.transform, r.crs
        # coverage: one band's alpha (900 nm reproduces the reference crowns), or pixels covered by every band read
        # (the bands' footprints differ by ~0.3% of the pixels at the borders)
        cb = sec["coverage_band"]
        self.valid = alpha[cb] if cb else np.logical_and.reduce(list(alpha.values()))
        self.res = float(self.transform.a)
        self.zone = int(str(self.crs.to_epsg())[-2:])  # EPSG:326zz (UTM north)

    def render(self, cfg):
        """RGB composite of the mosaic (BGR uint8, 0 outside the coverage) and the rendering constants."""
        from ..core.radiometry import SRGB_LUT
        sec = section(cfg)
        info = model_info(cfg)
        rgb = info["rgb"]
        bgr = rgb["bands_bgr_nm"]
        b = self.bands
        ndvi = (b[900] - b[645]) / (b[900] + b[645] + 1e-6)
        bare = self.valid & (ndvi < sec["bare_ndvi"])
        white = float(sec["white"] if sec["white"] is not None else rgb["white"])
        med = {wl: float(np.median(b[wl][bare])) for wl in bgr}
        lin = {wl: np.clip(b[wl] / med[wl] / white, 0, 1) for wl in bgr}
        target = brightness_target(cfg, sec["match_brightness"], info)
        gains = {wl: 1.0 for wl in bgr}
        if target is not None:
            for i, wl in enumerate(bgr):
                gains[wl] = float(target[i] / lin[wl][self.valid].mean())
                lin[wl] = np.clip(lin[wl] * gains[wl], 0, 1)
        img = np.dstack([SRGB_LUT[(lin[wl] * 4095 + 0.5).astype(np.int32)] for wl in bgr])
        img[~self.valid] = 0
        return img, dict(bare_share=round(float(bare.mean()), 4), bare_median=med, white=white,
                         brightness_matched_to=sec["match_brightness"], linear_gains=gains,
                         brightness_target_linear=None if target is None else [round(float(v), 5) for v in target])

    def to_pixel(self):
        """2 x 3 affine UTM (E, N) -> mosaic pixel (col, row)."""
        T = ~self.transform
        return np.array([[T.a, T.b, T.c], [T.d, T.e, T.f]])

    def covered(self, xy):
        """Is the UTM point inside the mosaic's coverage?"""
        T = self.transform
        col, row = int((xy[0] - T.c) / T.a), int((xy[1] - T.f) / T.e)
        return 0 <= row < self.valid.shape[0] and 0 <= col < self.valid.shape[1] and bool(self.valid[row, col])


def brightness_target(cfg, match, info):
    """Mean linear value per composite band (B, G, R) to match: model.json "match_linear" (match 'model'), the mean
    over every match_step-th RGB composite of a flight (match = flight name), or None (off)."""
    if not match:
        return None
    if match == "model":
        return np.asarray(info["match_linear"]["rgb"], float)
    fc = FlightCaptures(cfg, match)
    acc = np.zeros(3)
    names = fc.names[::int(section(cfg)["match_step"])]
    for n in names:
        acc += INV_SRGB[fc.composite(n)[0]].reshape(-1, 3).mean(0)
    return acc / len(names)


def load_crowns(path):
    """Mosaic crowns: [(k, 2) UTM polygon], properties."""
    gj = json.loads(Path(path).read_text())
    return ([np.array(f["geometry"]["coordinates"][0], float)[:, :2] for f in gj["features"]],
            [f["properties"] for f in gj["features"]])


# ---- a flight's raw captures -----------------------------------------------------------------------------------------
class FlightCaptures:
    """Raw captures of one flight -> RGB composites (the precise path of `trail images`: bit-identical to the image
    set, reflectance with the stored flight-median sunlight-sensor irradiance) and the GPS pose inputs of each
    capture."""

    def __init__(self, cfg, flight):
        from ..core.geometry import Camera
        from ..core.radiometry import Aligner, Illumination, Radiometry, RGBComposite
        from ..mapping.replay import scan
        paths = cfg.flight_paths(flight)
        meta = json.loads((paths["calib"] / "meta.json").read_text())
        self.flight = flight
        self.cam = Camera(json.loads((paths["calib"] / "camera.json").read_text()))
        self.files = {name: files for name, files, _ in scan(paths["raw"], flight)}
        self.names = sorted(self.files)
        self.roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
        self.composer = RGBComposite(meta)
        self.radio = Radiometry()
        self.illum = Illumination("flight", 1, 90.0, meta["dls_median"])
        self.align = Aligner(paths["calib"] / "maps.npz", precise=True)

    def composite(self, name):
        """(RGB composite BGR uint8, metadata of the 900 nm role band: GPS, altitude, DLS yaw)."""
        from ..core.tiff import parse_tiff
        images, metas = {}, {}
        for p in self.files[name].values():
            img, m = parse_tiff(p.read_bytes())
            images[m.wl], metas[m.wl] = img, m
        src = lambda wl: self.roles.get(wl, wl)  # noqa: E731
        rho = {}
        for wl in self.composer.bands:
            m = metas[src(wl)]
            rho[wl] = self.align(np.pi * self.radio.radiance(images[src(wl)], m, precise=True) / self.illum.E(wl)[0], wl)
        return self.composer.precise(rho), metas[src(900)]


# ---- runs and registrations --------------------------------------------------------------------------------------------
def load_run(run):
    """A mapper run's history.pkl (caps, final poses, crown tree IDs, camera, zone) and captures.csv rows."""
    import pickle
    run = Path(run)
    with open(run / "history.pkl", "rb") as fh:
        h = pickle.load(fh)
    rows = list(csv.DictReader(open(run / "captures.csv")))
    return h, rows


def run_flight(rows):
    return rows[0]["image"].split("_IMG_")[0]


def read_registration(path):
    """Accepted frame-to-mosaic registrations: {image: (E, N, psi, H)}; H = registered camera-to-canopy distance (m),
    from reg_scale x H0_m (or reg_scale alone, in units of the run's H0, for CSVs without H0_m)."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["accepted"] != "True":
            continue
        H = float(r["reg_scale"]) * (float(r["H0_m"]) if r.get("H0_m") else math.nan)
        out[r["image"]] = (float(r["reg_east"]), float(r["reg_north"]), math.radians(float(r["reg_heading_deg"])),
                           float(r["reg_scale"]), H)
    return out


def ref_pose(reg, H0):
    """Registered pose (E, N, psi, s) for a capture whose camera model uses H0."""
    E, N, psi, s, H = reg
    return np.array([E, N, psi, H / H0 if math.isfinite(H) else s])


def umeyama(X, Y):
    """Least-squares similarity Y ~ s R X + t (2D)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / Xc.var(0).sum())
    return s, R, my - s * R @ mx


def robust_similarity(X, Y, iterations=4):
    """Umeyama refitted on the points whose residual is < max(3 x 1.4826 x median residual, 1 m). Returns
    (s, R, t, kept mask)."""
    keep = np.ones(len(X), bool)
    for _ in range(iterations):
        s, R, t = umeyama(X[keep], Y[keep])
        r = np.linalg.norm(Y - (s * X @ R.T + t), axis=1)
        keep = r < max(3.0 * np.median(r[keep]) * 1.4826, 1.0)
    return s, R, t, keep
