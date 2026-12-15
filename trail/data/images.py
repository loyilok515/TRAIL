"""images: composite image sets for labelling, training and evaluation (config section `images`).

For every capture of each listed flight (data/flights/<flight>/raw, calibrated by `trail calibrate`):
raw DN -> radiance (vignetting, row gradient, gain / exposure, all from the TIFF metadata) -> reflectance-like values
(pi L / E, E = the flight median of the sunlight-sensor irradiance: the scale the model was trained on) -> the fixed
undistortion + band-alignment remap -> composites. The code is the online pipeline's (trail.core.radiometry) in its
precise variant (float64 radiance, float remap tables, exact sRGB): it reproduces the images the models were trained
and tested on bit for bit, and differs from what the detector sees in flight by at most 1 level (the online path uses
fixed-point tables and an sRGB lookup table for speed).
- rgb: the RGB composite, the detector's input: 528 / 570 / 645 nm as B / G / R (there is no true blue band),
  bare-ground white balance, one white point, sRGB, like a camera photo -> <images>/rgb/<flight>_IMG_xxxx.png.
- ms5: the 5-band composite, for the comparison study only (the 5-band model was no better): the same rendering for
  528 / 570 / 645 / 680 / 900 nm, 680 / 900 nm with their own gain and white point -> <images>/ms5/<name>.tif
  (uint8, 5 bands in wavelength order).
Also writes <images>/manifest.csv (name, flight, capture, lat, lon, alt, time).
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..core.radiometry import ALL_WLS, Aligner, MS5Composite, Radiometry, RGBComposite
from ..core.tiff import parse_tiff

SECTION_DEFAULTS = dict(flights=["0010SET", "0011SET", "0012SET"], kinds=["rgb"], out=None, workers=6, overwrite=False)


def _captures(raw):
    groups = {}
    for p in Path(raw).rglob("IMG_*_*.tif"):
        stem, suf = p.stem.rsplit("_", 1)
        groups.setdefault(stem, {})[suf] = p
    return sorted(groups.items())


_W = {}


def _init(calib, kinds):
    meta = json.loads((Path(calib) / "meta.json").read_text())
    roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
    wls = ALL_WLS if "ms5" in kinds else (528, 570, 645, 900)
    _W.update(meta=meta, roles={wl: roles.get(wl, wl) for wl in wls}, wls=wls, radio=Radiometry(),
              align=Aligner(Path(calib) / "maps.npz", wls, precise=True), rgb=RGBComposite(meta),
              ms5=MS5Composite(meta) if "ms5" in kinds else None,
              dls={int(k): float(v) for k, v in meta["dls_median"].items()})


def _one(job):
    flight, stem, files, out, kinds, overwrite = job
    name = f"{flight}_{stem}"
    targets = {"rgb": Path(out) / "rgb" / f"{name}.png", "ms5": Path(out) / "ms5" / f"{name}.tif"}
    imgs, metas = {}, {}
    for p in files.values():
        img, m = parse_tiff(p.read_bytes())
        imgs[m.wl], metas[m.wl] = img, m
    src = _W["roles"]
    if not all(s in metas for s in src.values()):
        return None
    ref = metas[src[900]]
    row = dict(name=name, flight=flight, capture=stem, lat=ref.lat, lon=ref.lon, alt=ref.alt, time=ref.time)
    if not overwrite and all(targets[k].exists() for k in kinds):
        return row
    rho = {}
    for wl, s in src.items():
        refl = np.pi * _W["radio"].radiance(imgs[s], metas[s], precise=True) / _W["dls"][wl]
        rho[wl] = _W["align"](refl, wl)
    if "rgb" in kinds:
        cv2.imwrite(str(targets["rgb"]), _W["rgb"].precise(rho))
    if "ms5" in kinds:
        import rasterio
        a = _W["ms5"].precise(rho)
        with rasterio.open(targets["ms5"], "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0],
                           dtype="uint8", compress="deflate") as dst:
            dst.write(a)
            dst.descriptions = tuple(f"{w}nm" for w in _W["ms5"].bands)
    return row


def run(cfg):
    import warnings
    warnings.filterwarnings("ignore", message=".*geotransform.*")
    sec = cfg.section("images", SECTION_DEFAULTS)
    out = cfg.path(sec["out"]) or cfg.dir("images")
    kinds = list(sec["kinds"])
    for k in kinds:
        if k not in ("rgb", "ms5"):
            raise SystemExit(f"images.kinds: rgb and / or ms5, not {k}")
        d = out / k
        if d.is_symlink():
            raise SystemExit(f"{d} is a symlink; remove it before writing a new image set there")
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for flight in sec["flights"]:
        p = cfg.flight_paths(flight)
        caps = _captures(p["raw"])
        jobs = [(flight, stem, files, str(out), kinds, sec["overwrite"]) for stem, files in caps]
        with ProcessPoolExecutor(sec["workers"], initializer=_init, initargs=(str(p["calib"]), kinds)) as ex:
            got = [r for r in ex.map(_one, jobs, chunksize=4) if r]
        rows += got
        print(f"{flight}: {len(got)} of {len(caps)} captures -> {', '.join(kinds)}", flush=True)
    man = out / "manifest.csv"
    old = {r["name"]: r for r in csv.DictReader(open(man))} if man.exists() else {}
    old.update({r["name"]: r for r in rows})
    with open(man, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "flight", "capture", "lat", "lon", "alt", "time"])
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])
    print(f"{len(rows)} captures written under {out} (manifest {man})")
