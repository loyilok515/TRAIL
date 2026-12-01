"""The mosaic of a run, drawn after the flight for evaluation (python -m trail mosaic; never live).

The run's final 6-DoF poses (poses.npz) project its RGB composites (frames/) onto its own canopy surface (the height
field of its final points), at gsd_m per cell; each cell takes the view closest to nadir (OpenREALM's rule).
-> <run>/mosaic/ortho.tif (RGB + alpha, UTM), ortho_preview.jpg.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .features3d import Surface

SECTION_DEFAULTS = dict(run=None, gsd_m=0.05, margin_m=2.0)


def draw_mosaic(run, calib, gsd=0.05, margin=2.0):
    """calib: the calibration folder the run used (scaled.run_calib)."""
    import rasterio
    from rasterio.transform import Affine
    run = Path(run)
    d = np.load(run / "poses.npz")
    cam = json.loads((Path(calib) / "camera.json").read_text())
    zone = json.loads((run / "calibration.json").read_text())["camera"]["utm_zone"]
    W, H = cam["frame"]
    K = np.array([[1 / cam["fx"], 0, -cam["cx"] / cam["fx"]], [0, 1 / cam["fy"], -cam["cy"] / cam["fy"]], [0, 0, 1]])
    surf = Surface(float(d["z_canopy"])).build(d["X"])
    zc = float(d["z_canopy"])
    names = [str(n) for n in d["names"]]

    def plane_foot(C, R, z):
        M = R @ K
        G = np.array([C[0] * M[2] + (z - C[2]) * M[0], C[1] * M[2] + (z - C[2]) * M[1], M[2]])
        P = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T
        Q = G @ P
        return (Q[:2] / Q[2]).T
    bounds = {n: np.vstack([plane_foot(d["final_C"][k], d["final_R"][k], zc + dz) for dz in (-25.0, 15.0)])
              for k, n in enumerate(names)}
    fp = np.vstack(list(bounds.values()))
    x0 = math.floor((fp[:, 0].min() - margin) / gsd) * gsd
    x1 = math.ceil((fp[:, 0].max() + margin) / gsd) * gsd
    y0 = math.floor((fp[:, 1].min() - margin) / gsd) * gsd
    y1 = math.ceil((fp[:, 1].max() + margin) / gsd) * gsd
    nx, ny = int(round((x1 - x0) / gsd)), int(round((y1 - y0) / gsd))
    mos = np.zeros((ny, nx, 3), np.uint8)
    best = np.full((ny, nx), -1.0, np.float32)
    drawn = 0
    for k, n in enumerate(names):
        img = cv2.imread(str(run / "frames" / f"{n}.jpg"))
        if img is None:
            continue
        C, R = d["final_C"][k], d["final_R"][k]
        f = bounds[n]
        u0, u1 = max(0, int((f[:, 0].min() - x0) / gsd) - 1), min(nx, int((f[:, 0].max() - x0) / gsd) + 2)
        v0, v1 = max(0, int((y1 - f[:, 1].max()) / gsd) - 1), min(ny, int((y1 - f[:, 1].min()) / gsd) + 2)
        EE, NN = np.meshgrid(x0 + gsd * (np.arange(u0, u1) + 0.5), y1 - gsd * (np.arange(v0, v1) + 0.5))
        Z = surf(EE.ravel(), NN.ravel())
        xc = (np.c_[EE.ravel(), NN.ravel(), Z] - C) @ R
        ok = xc[:, 2] > 1e-6
        zs = np.where(ok, xc[:, 2], 1)
        mu = np.where(ok, cam["fx"] * xc[:, 0] / zs + cam["cx"], -1).astype(np.float32).reshape(EE.shape)
        mv = np.where(ok, cam["fy"] * xc[:, 1] / zs + cam["cy"], -1).astype(np.float32).reshape(EE.shape)
        warped = cv2.remap(img, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = (mu >= 0) & (mv >= 0) & (mu <= W - 1) & (mv <= H - 1)
        elev = np.arctan2(C[2] - Z.reshape(EE.shape), np.hypot(EE - C[0], NN - C[1])).astype(np.float32)
        sub = best[v0:v1, u0:u1]
        take = valid & (elev > sub)
        sub[take] = elev[take]
        mos[v0:v1, u0:u1][take] = warped[take]
        drawn += 1
    out = run / "mosaic"
    out.mkdir(exist_ok=True)
    with rasterio.open(out / "ortho.tif", "w", driver="GTiff", width=nx, height=ny, count=4, dtype="uint8",
                       crs=f"EPSG:326{int(zone):02d}", transform=Affine(gsd, 0, x0, 0, -gsd, y1),
                       compress="deflate") as dst:
        for i, ch in enumerate((2, 1, 0)):
            dst.write(mos[:, :, ch], i + 1)
        dst.write(((best >= 0) * 255).astype(np.uint8), 4)
    s = 1600 / max(nx, ny)
    cv2.imwrite(str(out / "ortho_preview.jpg"), cv2.resize(mos, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return dict(captures=drawn, size_px=[nx, ny], gsd_m=gsd, path=str(out / "ortho.tif"))


def run(cfg):
    """python -m trail mosaic: the mosaic of the page's run (section `mosaic`: run, default the replay's output)."""
    from .run import replay_out, run_paths
    sec = cfg.section("mosaic", SECTION_DEFAULTS)
    r = cfg.path(sec["run"]) if sec["run"] else replay_out(cfg)
    paths = run_paths(cfg, r)
    res = draw_mosaic(r, paths["calib"], sec["gsd_m"], sec["margin_m"])
    print(json.dumps(res), flush=True)
    return res
