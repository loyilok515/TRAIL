"""register-mosaic: each capture registered to the Pix4D orthomosaic -> reference poses for checking a map.

Per capture (config section `register_mosaic`; the mosaic rendering is the `groundtruth` section's):
1. The view expected from the GPS pose (GPS position, sunlight-sensor yaw + mount offset, scale 1; camera.json) is
   rendered from the mosaic's RGB composite on the frame's pixel grid plus a margin of margin_px. Captures whose view
   covers < min_view_coverage of mosaic are skipped (outside the mosaic).
2. The capture's RGB composite, made from its raw bands (flight-median sunlight-sensor irradiance, like the training
   composites), is matched to that view with XFeat (3 channels pooled, 8000 keypoints); RANSAC similarity (ransac_px).
   Accepted with >= min_inliers inliers, scale within max_scale_err and rotation within max_rot_deg.
3. The registered pose is read from that similarity: position = ground point of the principal point, heading = the
   direction of the image's +x axis, H = camera-to-canopy distance (reg_scale = H / H0, H0 = GPS altitude - canopy
   plane).
4. The GPS pose always comes from the capture's own tags and the flight's camera.json, so the registration does not
   depend on any run. With a run (register_mosaic.run), its captures are registered and its fitted poses (history.pkl,
   final) are compared too; without one, every capture of the page's `flight`, GPS poses only.
   Pix4D georeferences from the same GPS tags with its own bundle adjustment, so a common offset between the two is
   possible: errors are also given after removing the median offset (compare-mosaic fits one similarity instead).

Outputs in <groundtruth out>/registration_<flight>/ (flight mode) or <groundtruth out>/<run name>/registration/:
registration.csv (one row per capture: accepted, reason, matches, inliers, H0_m, reg_east / reg_north (UTM),
reg_heading_deg, reg_scale, reg_H_m, and per pose kind gps / fitted: _de, _dn, _dheading_deg, _scale_ratio) and
summary.json. Point groundtruth.registration at registration.csv to use it in compare-mosaic (default: the shipped
data/mosaic/registration_<flight>.csv).
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..core.geometry import ll_to_utm, wrap
from .common import FlightCaptures, Mosaic, load_run, out_dir, run_flight

SECTION_DEFAULTS = dict(
    run=None,
    margin_px=300,
    min_view_coverage=0.5,
    min_inliers=30,
    max_scale_err=0.2,
    max_rot_deg=15.0,
    ransac_px=4.0,
    xfeat_topk=8000,
    xfeat_channels="rgb",
    xfeat_min_cossim=0.82,
    out=None,
)


def ground_affine(cam, pose, H0):
    """Frame pixel (u, v, 1) -> UTM (E, N) as a 2 x 3 affine (the camera model is a similarity of the pixel grid)."""
    E, N, psi, s = pose
    c, sn = np.cos(psi), np.sin(psi)
    A = s * H0 * np.array([[c / cam.fx, -sn / cam.fy], [-sn / cam.fx, -c / cam.fy]])
    return np.hstack([A, (np.array([E, N]) - A @ np.array([cam.cx, cam.cy]))[:, None]])


def compose(A, B):
    """A o B for 2 x 3 affines."""
    return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])


def pose_from(cam, G, H0):
    """Pose (E, N, psi, s) of the camera model whose pixel -> ground affine is G."""
    E, N = G @ [cam.cx, cam.cy, 1]
    v = G[:, :2] @ [100.0, 0.0]
    return np.array([E, N, np.arctan2(-v[1], v[0]), np.linalg.norm(v) / (100.0 / cam.fx * H0)])


def run_captures(cfg, sec, mos):
    """With a run: (its captures as [(name, line, fitted pose, run's H0)], flight, run name); else (None, flight, None)."""
    if not sec["run"]:
        return None, cfg["flight"], None
    run = cfg.path(sec["run"])
    h, rows = load_run(run)
    if h["zone"] != mos.zone:
        raise ValueError(f"run in UTM zone {h['zone']}, mosaic in zone {mos.zone}")
    fitted = np.asarray(h["final"]["poses"], float)
    return ([(c["name"], c["line"], fitted[k], float(c["H0"])) for k, c in enumerate(h["caps"])], run_flight(rows),
            run.name)


def summarise(recs, kinds):
    ok = [r for r in recs if r["accepted"]]
    s = dict(captures=len(recs), outside_mosaic=sum(r["reason"] == "outside the mosaic" for r in recs),
             registered=len(ok), median_inliers=float(np.median([r["inliers"] for r in ok])) if ok else None)
    if not ok:
        return s
    s["registered_scale_median"] = round(float(np.median([r["reg_scale"] for r in ok])), 4)
    s["implied_H_m_median"] = round(float(np.median([r["reg_H_m"] for r in ok])), 2)
    for kind in kinds:
        d = np.array([[r[f"{kind}_de"], r[f"{kind}_dn"]] for r in ok])
        off = np.median(d, axis=0)
        e_raw, e_rel = np.linalg.norm(d, axis=1), np.linalg.norm(d - off, axis=1)
        hd = np.array([r[f"{kind}_dheading_deg"] for r in ok])
        q = lambda e: dict(median=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2))  # noqa: E731
        s[kind] = dict(median_offset_m=[round(float(v), 2) for v in off], position_error_m=q(e_raw),
                       position_error_after_median_offset_m=q(e_rel),
                       heading_error_deg=dict(median=round(float(np.median(hd)), 2),
                                              abs_median=round(float(np.median(np.abs(hd))), 2)),
                       scale_ratio_median=round(float(np.median([r[f"{kind}_scale_ratio"] for r in ok])), 4))
    return s


def run(cfg):
    from ..core.features import XFeatMatcher
    sec = cfg.section("register_mosaic", SECTION_DEFAULTS)
    t0 = time.time()
    mos = Mosaic(cfg)
    img, render = mos.render(cfg)
    caps, flight, run_name = run_captures(cfg, sec, mos)
    fc = FlightCaptures(cfg, flight)
    cam = fc.cam
    if caps is None:  # flight mode: every raw capture
        caps = [(n, None, None, None) for n in fc.names]
    out = cfg.path(sec["out"]) if sec["out"] else (out_dir(cfg, run_name, "registration") if run_name
                                                  else out_dir(cfg, f"registration_{flight}"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(caps)} captures of {flight} ({'run ' + run_name if run_name else 'GPS poses only'}) -> {out}", flush=True)
    xf = XFeatMatcher(sec["xfeat_topk"], sec["xfeat_channels"], cfg["device"], sec["xfeat_min_cossim"])
    to_mos = mos.to_pixel()
    m = int(sec["margin_px"])
    shift = np.array([[1, 0, -m], [0, 1, -m]], float)  # view pixel -> frame pixel
    recs = []
    for name, line, p_fit, H0_fit in caps:
        frame, meta = fc.composite(name)  # GPS pose from the capture's own tags and the flight's camera.json
        E, N = (float(v) for v in ll_to_utm(meta.lat, meta.lon, mos.zone))
        H0 = cam.H0(meta.alt)
        rec = dict(image=name, line=line, accepted=False, reason="", H0_m=round(H0, 3))
        recs.append(rec)
        p_gps = cam.initial_pose(E, N, meta.yaw)
        G0 = ground_affine(cam, p_gps, H0)
        view = cv2.warpAffine(img, compose(to_mos, compose(G0, shift)), (cam.W + 2 * m, cam.H + 2 * m),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        if (view.max(2) > 0).mean() < sec["min_view_coverage"]:
            rec["reason"] = "outside the mosaic"
            continue
        pa, pb = xf.match(xf.extract(xf.channel_images(frame)), xf.extract(xf.channel_images(view)))
        rec["matches"] = len(pa)
        if len(pa) < sec["min_inliers"]:
            rec["reason"] = "too few matches"
            continue
        M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=sec["ransac_px"],
                                             maxIters=5000, confidence=0.999)
        if M is None:
            rec["reason"] = "no fit"
            continue
        n = int(inl.sum())
        sc = float(np.hypot(M[0, 0], M[1, 0]))
        rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        rec.update(inliers=n, scale=round(sc, 4), rot_deg=round(rot, 2))
        if n < sec["min_inliers"] or abs(sc - 1) > sec["max_scale_err"] or abs(rot) > sec["max_rot_deg"]:
            rec["reason"] = ("too few inliers" if n < sec["min_inliers"]
                             else "scale off" if abs(sc - 1) > sec["max_scale_err"] else "rotation off")
            continue
        G = compose(G0, compose(shift, M))  # frame pixel -> view pixel -> ground
        p_reg = pose_from(cam, G, H0)
        rec.update(accepted=True, reason="registered", reg_east=round(p_reg[0], 3), reg_north=round(p_reg[1], 3),
                   reg_heading_deg=round(float(np.degrees(p_reg[2])), 3), reg_scale=round(float(p_reg[3]), 5),
                   reg_H_m=round(float(p_reg[3] * H0), 3))
        for kind, p, h0 in (("gps", p_gps, H0), ("fitted", p_fit, H0_fit)):
            if p is None:
                continue
            rec[f"{kind}_de"], rec[f"{kind}_dn"] = round(float(p[0] - p_reg[0]), 3), round(float(p[1] - p_reg[1]), 3)
            rec[f"{kind}_dheading_deg"] = round(float(np.degrees(wrap(p[2] - p_reg[2]))), 3)
            rec[f"{kind}_scale_ratio"] = round(float(p[3] * h0 / (p_reg[3] * H0)), 4)  # ratio of the H's
        print(f"{name}: {n} inliers, scale {sc:.3f}, rot {rot:.1f} deg; GPS pose off "
              f"{np.hypot(rec['gps_de'], rec['gps_dn']):.1f} m"
              + (f", fitted off {np.hypot(rec['fitted_de'], rec['fitted_dn']):.1f} m" if p_fit is not None else ""),
              flush=True)
    keys = list(dict.fromkeys(k for r in recs for k in r))
    with open(out / "registration.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)
    summary = dict(flight=flight, run=str(cfg.path(sec["run"])) if run_name else None,
                   **summarise(recs, ("gps", "fitted") if run_name else ("gps",)),
                   settings={k: v for k, v in sec.items() if k != "out"}, rendering=render,
                   seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("settings", "rendering")}, indent=1), flush=True)
    print(f"-> {Path(out) / 'registration.csv'}", flush=True)
