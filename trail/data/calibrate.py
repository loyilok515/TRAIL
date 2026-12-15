"""calibrate: a new flight's calibration folder (config section `calibrate`) -> data/flights/<flight>/calib/.

Input: raw MicaSense captures (IMG_xxxx_<band>.tif, any folder layout) with their TIFF metadata; nothing else.
1. Altitude gate: captures within `below_max_m` of the flight's highest GPS altitude (drops take-off, landing and
   panel captures). With `raw` outside the flight folder, the kept captures are hard-linked into
   data/flights/<flight>/raw/000/.
2. Lens and band alignment: each band's lens model from its XMP (PerspectiveFocalLength, PrincipalPoint,
   PerspectiveDistortion; pixel pitch from FocalPlaneXResolution). The reference band (role 900) defines K_new
   (alpha 0); every band is undistorted to K_new and aligned to the reference by an ECC homography on gradient images
   (4-level pyramid; median over the 8 most textured captures of the middle 80% of the flight). Undistortion and
   homography are folded into one remap per band, cropped to the largest rectangle valid in every band -> maps.npz
   (keys <role>_x / <role>_y).
3. Reflectance scale: flight median of the sunlight-sensor irradiance per band (dls_median; the replay uses a running
   median online).
4. Composite constants (meta.json "rgb" and "ms5"), `composite`:
   - model: the constants the model was trained with (models/<model>/model.json); use for the same camera.
   - bare: each band / its bare-ground median (NDVI < 0.1), one white point for the three RGB bands and one each for
     680 / 900 nm (99.5th percentile), sRGB. Needs some bare ground in the flight.
   - match: per-band linear gains so the flight's mean equals the model's training composites (model.json
     "match_linear"); for another camera or a closed canopy.
5. Heading offset and scale: XFeat (RGB composite, 3 channels) similarities between capture pairs whose GPS
   positions are `baselines_m` apart (long baselines, since 1 s GPS steps are as small as the GPS noise, but short
   enough for the frames to overlap; no gap or turn in between) vs their GPS motion. Grid search over the yaw offset
   (full 360 deg: the camera mounting is unknown) and the ground resolution, with the sunlight-sensor yaw and with the
   GPS-track bearing; the better heading source is kept. Canopy plane = mean GPS altitude - GSD x fx.
Writes calib/: meta.json, maps.npz, camera.json, fit.json, qa/ (aligned / unaligned samples).
"""
import json
import math
import os
import re
import struct
from pathlib import Path

import cv2
import numpy as np

from ..core.geometry import ll_to_utm, utm_zone
from ..core.radiometry import SRGB_LUT, Radiometry
from ..core.tiff import _read_ifd, _xmp, parse_tiff

SECTION_DEFAULTS = dict(
    raw=None, out=None, overwrite=False, below_max_m=8.0,
    band_roles={528: 528, 570: 570, 645: 645, 680: 680, 900: 900},
    composite="model", pairs=80, baselines_m=[5.0, 10.0], max_turn_deg=20.0, scale_from="grid",
)
REF = 900
RGB_ROLES = [528, 570, 645]


def lens(buf):
    """K (3 x 3), OpenCV distortion (k1, k2, p1, p2, k3) and pixels per mm of one band from its TIFF tags."""
    bo = "<" if buf[:2] == b"II" else ">"
    ifd0 = _read_ifd(buf, struct.unpack_from(bo + "I", buf, 4)[0], bo)
    exif = _read_ifd(buf, ifd0[34665][0], bo) if 34665 in ifd0 else {}
    xmp = ifd0[700].decode("utf-8", "ignore") if 700 in ifd0 else ""
    f_mm = float(_xmp(xmp, "Camera:PerspectiveFocalLength"))
    cx_mm, cy_mm = (float(v) for v in re.split(r"[ ,]+", _xmp(xmp, "Camera:PrincipalPoint").strip()))
    d = [float(v) for v in _xmp(xmp, "Camera:PerspectiveDistortion")]
    res = exif.get(41486, [None])[0] if 41486 in exif else None  # FocalPlaneXResolution, px per mm
    res = float(res) if res else 1 / 0.00375
    K = np.array([[f_mm * res, 0, cx_mm * res], [0, f_mm * res, cy_mm * res], [0, 0, 1]])
    return K, np.array([d[0], d[1], d[3], d[4], d[2]]), res


def grad(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return gm / (np.percentile(gm, 99) + 1e-9)


def ecc(template, moving):
    """Homography W with moving(W x) ~ template(x), coarse to fine (None if ECC fails)."""
    Wp = np.eye(3, dtype=np.float32)
    for lvl in (3, 2, 1, 0):
        s = 2 ** lvl
        t_ = cv2.resize(template, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
        m_ = cv2.resize(moving, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
        S = np.diag([s, s, 1]).astype(np.float32)
        Wl = np.linalg.inv(S) @ Wp @ S
        try:
            _, Wl = cv2.findTransformECC(t_, m_, Wl.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
        except cv2.error:
            return None
        Wp = S @ Wl @ np.linalg.inv(S)
    return Wp / Wp[2, 2]


def largest_rectangle(mask):
    """Largest axis-aligned all-True rectangle (x0, y0, x1, y1): histogram + stack, row by row."""
    h = np.zeros(mask.shape[1], int)
    best = (0, 0, 0, 0, 0)
    for y in range(mask.shape[0]):
        h = np.where(mask[y], h + 1, 0)
        stack = []
        for x in range(len(h) + 1):
            cur = h[x] if x < len(h) else 0
            start = x
            while stack and stack[-1][1] >= cur:
                s0, hh = stack.pop()
                if hh * (x - s0) > best[0]:
                    best = (hh * (x - s0), s0, y - hh + 1, x, y + 1)
                start = s0
            stack.append((start, cur))
    return best[1:]


def _srgb_inv(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def run(cfg):
    sec = cfg.section("calibrate", SECTION_DEFAULTS)
    paths = cfg.flight_paths()
    roles = {int(k): int(v) for k, v in sec["band_roles"].items()}
    raw = cfg.path(sec["raw"]) or paths["raw"]
    out = cfg.path(sec["out"]) or paths["calib"]
    if (out / "maps.npz").exists() and not sec["overwrite"]:
        raise SystemExit(f"{out} already holds a calibration; set calibrate.overwrite: true (or calibrate.out) to redo it")
    (out / "qa").mkdir(parents=True, exist_ok=True)
    radio = Radiometry()

    # ---- 1. captures and altitude gate --------------------------------------------------------------------------------
    groups = {}
    for p in raw.rglob("IMG_*_*.tif"):
        stem, suf = p.stem.rsplit("_", 1)
        groups.setdefault(stem, {})[suf] = p
    caps = []
    for stem, files in sorted(groups.items()):
        metas = {}
        for p in files.values():
            _, m = parse_tiff(p.read_bytes(), image=False)
            metas[m.wl] = (p, m)
        if not all(w in metas for w in roles.values()):
            continue
        ref = metas[roles[REF]][1]
        caps.append(dict(stem=stem, files={w: metas[w][0] for w in metas}, metas={w: metas[w][1] for w in metas},
                         lat=ref.lat, lon=ref.lon, alt=ref.alt, t=ref.time, yaw=ref.yaw))
    if not caps:
        raise SystemExit(f"no complete captures (bands {sorted(roles.values())} nm) under {raw}")
    caps.sort(key=lambda c: (c["t"], c["stem"]))
    alt_max = max(c["alt"] for c in caps)
    keep = [c for c in caps if c["alt"] >= alt_max - sec["below_max_m"]]
    if raw.resolve() != paths["raw"].resolve():  # bring the kept captures into the flight folder (hard links)
        gdir = paths["raw"] / "000"
        gdir.mkdir(parents=True, exist_ok=True)
        for c in keep:
            for p in c["files"].values():
                dst = gdir / p.name
                if not dst.exists():
                    try:
                        os.link(p, dst)
                    except OSError:
                        dst.symlink_to(p.resolve())
    zone = utm_zone(keep[0]["lon"])
    for c in keep:
        c["E"], c["N"] = (float(v) for v in ll_to_utm(c["lat"], c["lon"], zone))
    dt = np.diff([c["t"] for c in keep])
    print(f"{len(caps)} captures, {len(keep)} within {sec['below_max_m']} m of the top altitude ({alt_max:.1f} m); "
          f"time step median {np.median(dt):.2f} s", flush=True)

    # ---- 2. lens models, undistortion, band alignment -----------------------------------------------------------------
    c0 = keep[len(keep) // 2]
    lenses = {r: lens(c0["files"][w].read_bytes()) for r, w in roles.items()}
    H_img, W_img = parse_tiff(c0["files"][roles[REF]].read_bytes())[0].shape
    K_ref, d_ref, _ = lenses[REF]
    K_new, _ = cv2.getOptimalNewCameraMatrix(K_ref, d_ref, (W_img, H_img), 0)
    und = {r: cv2.initUndistortRectifyMap(lenses[r][0], lenses[r][1], None, K_new, (W_img, H_img), cv2.CV_32FC1)
           for r in roles}

    def band_img(c, role):
        img, m = parse_tiff(c["files"][roles[role]].read_bytes())
        return radio.radiance(img, m), m

    mid = keep[len(keep) // 10: -len(keep) // 10] or keep
    texture = []
    for c in mid[::max(1, len(mid) // 40)]:
        texture.append((float(grad(cv2.remap(band_img(c, REF)[0], *und[REF], cv2.INTER_LINEAR)).mean()), c["stem"]))
    best = [s for _, s in sorted(texture, reverse=True)[:8]]
    by_stem = {c["stem"]: c for c in keep}
    Hs = {REF: np.eye(3)}
    for r in roles:
        if r == REF:
            continue
        found = []
        for s in best:
            c = by_stem[s]
            Wp = ecc(grad(cv2.remap(band_img(c, REF)[0], *und[REF], cv2.INTER_LINEAR)),
                     grad(cv2.remap(band_img(c, r)[0], *und[r], cv2.INTER_LINEAR)))
            if Wp is not None:
                found.append(Wp)
        if not found:
            raise SystemExit(f"band alignment failed for {roles[r]} nm")
        Hs[r] = np.median(np.array(found), axis=0)
        Hs[r] /= Hs[r][2, 2]
        print(f"band {roles[r]} nm (role {r}): {len(found)} ECC fits; shift at the centre "
              f"{np.round((Hs[r] @ [W_img / 2, H_img / 2, 1])[:2] - [W_img / 2, H_img / 2], 1)} px", flush=True)
    yy, xx = np.mgrid[0:H_img, 0:W_img].astype(np.float32)
    maps, valid = {}, np.ones((H_img, W_img), bool)
    for r in roles:
        P = np.stack([xx, yy, np.ones_like(xx)], -1) @ Hs[r].T
        qx, qy = (P[..., 0] / P[..., 2]).astype(np.float32), (P[..., 1] / P[..., 2]).astype(np.float32)
        mx = cv2.remap(und[r][0], qx, qy, cv2.INTER_LINEAR, borderValue=-1)
        my = cv2.remap(und[r][1], qx, qy, cv2.INTER_LINEAR, borderValue=-1)
        maps[r] = (mx, my)
        valid &= (mx >= 0) & (my >= 0) & (mx <= W_img - 1) & (my <= H_img - 1)
    x0, y0, x1, y1 = (int(v) for v in largest_rectangle(valid))
    np.savez(out / "maps.npz", **{f"{r}_{a}": m[y0:y1, x0:x1] for r, (mx, my) in maps.items()
                                  for a, m in (("x", mx), ("y", my))})
    W, H = x1 - x0, y1 - y0
    print(f"aligned frame {W} x {H} (crop x {x0}-{x1}, y {y0}-{y1})", flush=True)

    # ---- 3. reflectance scale ----------------------------------------------------------------------------------------
    dls = {r: float(np.median([c["metas"][w].irradiance for c in keep if c["metas"][w].irradiance]))
           for r, w in roles.items()}

    def aligned(c):
        al = {}
        for r in roles:
            img, _ = band_img(c, r)
            al[r] = cv2.remap(img * np.float32(math.pi / dls[r]), maps[r][0][y0:y1, x0:x1], maps[r][1][y0:y1, x0:x1],
                              cv2.INTER_LINEAR)
        return al

    # ---- 4. composite constants --------------------------------------------------------------------------------------
    sample = keep[::max(1, len(keep) // 20)]
    st = {r: [] for r in roles}
    for c in sample:
        al = aligned(c)
        for r in roles:
            st[r].append(al[r][::4, ::4].ravel())
    st = {r: np.concatenate(v) for r, v in st.items()}
    ndvi = (st[900] - st[645]) / (st[900] + st[645] + 1e-9)
    bare = ndvi < 0.1
    ms5_roles = [r for r in (528, 570, 645, 680, 900) if r in roles]
    mode = sec["composite"]
    info = json.loads((cfg.model_dir() / "model.json").read_text())
    if mode == "model":
        rgb = dict(info["rgb"])
        ms5 = dict(info["ms5"]) if "ms5" in info else None
    elif mode == "match":
        tgt = info["match_linear"]  # mean linear (inverse-sRGB) value per band of the training composites
        rgb = dict(bands_bgr_nm=RGB_ROLES, gain=[float(tgt["rgb"][i] / st[r].mean()) for i, r in enumerate(RGB_ROLES)],
                   white=1.0, transfer="sRGB")
        ms5 = dict(bands_nm=ms5_roles, gain=[float(tgt["ms5"][str(r)] / st[r].mean()) for r in ms5_roles],
                   white=[1.0] * len(ms5_roles), transfer="sRGB") if "ms5" in tgt else None
    elif mode == "bare":
        if bare.mean() < 0.001:
            raise SystemExit(f"only {bare.mean():.2%} bare ground (NDVI < 0.1): use composite: match")
        gains = {r: 1 / float(np.median(st[r][bare])) for r in roles}
        white = float(np.percentile(np.concatenate([st[r] * gains[r] for r in RGB_ROLES]), 99.5))
        rgb = dict(bands_bgr_nm=RGB_ROLES, gain=[gains[r] for r in RGB_ROLES], white=white, transfer="sRGB")
        ms5 = dict(bands_nm=ms5_roles, gain=[gains[r] for r in ms5_roles],
                   white=[white if r in RGB_ROLES else float(np.percentile(st[r] * gains[r], 99.5)) for r in ms5_roles],
                   transfer="sRGB")
    else:
        raise SystemExit(f"calibrate.composite must be model, bare or match, not {mode}")
    rgb["source"] = f"calibrate (composite: {mode})"
    meta = dict(flight=paths["flight"], band_roles={str(k): v for k, v in roles.items()},
                pri=bool(roles[528] != roles[570]), stack_wl=ms5_roles, dls_median={str(r): v for r, v in dls.items()},
                crop=[x0, y0, x1, y1], rgb=rgb, bare_share=round(float(bare.mean()), 4))
    if ms5:
        meta["ms5"] = ms5
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    scale = {r: np.float32(4095 * g / rgb["white"]) for r, g in zip(RGB_ROLES, rgb["gain"])}

    def composite(al):
        return np.dstack([SRGB_LUT[(np.clip(al[r] * scale[r], 0, 4095) + 0.5).astype(np.int32)] for r in RGB_ROLES])

    print(f"composite ({mode}): gains {np.round(rgb['gain'], 3)}, white {rgb['white']:.3f}; bare ground "
          f"{bare.mean():.1%} of sampled pixels; NDVI p5/50/95 {np.percentile(ndvi, [5, 50, 95]).round(2)}", flush=True)
    for c in (keep[len(keep) // 4], keep[len(keep) // 2]):
        cv2.imwrite(str(out / "qa" / f"{c['stem']}_rgb.jpg"), composite(aligned(c)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        rawu = {r: cv2.remap(band_img(c, r)[0], *und[REF], cv2.INTER_LINEAR) for r in RGB_ROLES}
        before = np.dstack([np.clip(rawu[r] / np.percentile(rawu[r], 99) * 255, 0, 255) for r in RGB_ROLES])
        cv2.imwrite(str(out / "qa" / f"{c['stem']}_unaligned.jpg"), before.astype(np.uint8)[y0:y1, x0:x1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    # ---- 5. heading offset and scale ---------------------------------------------------------------------------------
    from ..core.features import XFeatMatcher
    xf = XFeatMatcher(8000, "rgb", cfg["device"])
    fx, fy, cx, cy = K_new[0, 0], K_new[1, 1], K_new[0, 2] - x0, K_new[1, 2] - y0
    feats, pairs = {}, []

    def feat(c):
        if c["stem"] not in feats:
            feats[c["stem"]] = xf.extract(xf.channel_images(composite(aligned(c))))
        return feats[c["stem"]]
    step = float(np.median(dt)) if len(dt) else 1.0

    def partner(i, base):
        """First capture after i at least `base` m away by GPS, with no gap and no turn on the way (else None)."""
        for j in range(i + 1, len(keep)):
            if keep[j]["t"] - keep[j - 1]["t"] > 3 * max(step, 1.0):
                return None
            if abs((keep[j]["yaw"] - keep[i]["yaw"] + 180) % 360 - 180) > sec["max_turn_deg"]:
                return None
            if np.hypot(keep[j]["E"] - keep[i]["E"], keep[j]["N"] - keep[i]["N"]) >= base:
                return j
        return None
    idx = np.linspace(0, len(keep) - 2, min(sec["pairs"], len(keep) - 1)).astype(int)
    for i, base in [(i, b) for i in idx for b in sec["baselines_m"]]:
        j = partner(i, base)
        if j is None:
            continue
        a, b = keep[i], keep[j]
        d = np.array([b["E"] - a["E"], b["N"] - a["N"]])
        pa, pb = xf.match(feat(a), feat(b))
        if len(pa) < 30:
            continue
        M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000)
        if M is None or inl.sum() < 30:
            continue
        pairs.append(dict(t=M[:, :2] @ [cx, cy] + M[:, 2] - [cx, cy], d=d, yaw=a["yaw"],
                          track=math.degrees(math.atan2(d[0], d[1])), inliers=int(inl.sum())))
    if len(pairs) < 5:
        raise SystemExit(f"only {len(pairs)} capture pairs registered: cannot fit the heading offset / scale")
    print(f"{len(pairs)} capture pairs registered for the heading / scale fit", flush=True)
    T = np.array([p["t"] for p in pairs])
    D = np.array([p["d"] for p in pairs])

    def cost(head, delta, gsd):
        psi = np.radians(head + delta)
        right = np.stack([np.cos(psi), -np.sin(psi)], 1)
        fwd = np.stack([np.sin(psi), np.cos(psi)], 1)
        pred = np.stack([-(D * right).sum(1), (D * fwd).sum(1)], 1) / gsd
        return float(np.median(np.linalg.norm(T - pred, axis=1)))

    fits = {}
    ratio_gsd = float(np.median([np.linalg.norm(p["d"]) / np.linalg.norm(p["t"]) for p in pairs]))
    for src in ("dls", "gps_track"):
        head = np.array([p["yaw"] if src == "dls" else p["track"] for p in pairs])
        if sec["scale_from"] == "ratio":
            dd0 = min(np.arange(-180, 180, 1.0), key=lambda dd: cost(head, dd, ratio_gsd))
            fine = min((cost(head, dd, ratio_gsd), dd, ratio_gsd) for dd in np.arange(dd0 - 1, dd0 + 1.01, 0.05))
        else:
            _, dd0, g0 = min((cost(head, dd, g), dd, g) for dd in np.arange(-180, 180, 2.0)
                             for g in np.arange(0.005, 0.08, 0.001))
            fine = min((cost(head, dd, g), dd, g) for dd in np.arange(dd0 - 2, dd0 + 2.01, 0.1)
                       for g in np.arange(g0 - 0.001, g0 + 0.00101, 0.00002))
        fits[src] = dict(residual_px=round(fine[0], 1), yaw_offset_deg=round(float((fine[1] + 180) % 360 - 180), 2),
                         gsd_m=float(fine[2]))
        print(f"heading from {src}: yaw offset {fits[src]['yaw_offset_deg']} deg, GSD {100 * fine[2]:.3f} cm/px, "
              f"median residual {fine[0]:.1f} px", flush=True)
    src = min(fits, key=lambda k: fits[k]["residual_px"])
    gsd = fits[src]["gsd_m"]
    alts = np.array([c["alt"] for c in keep])
    cam = dict(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), frame=[int(W), int(H)],
               yaw_offset_deg=fits[src]["yaw_offset_deg"], canopy_plane_alt_m=round(float(alts.mean() - gsd * fx), 2),
               gsd_cm_mean=round(100 * gsd, 3), H_mean_m=round(float(gsd * fx), 2), calibration_pairs=len(pairs),
               heading_source=src, source="trail calibrate (XFeat registrations vs GPS motion)")
    (out / "camera.json").write_text(json.dumps(cam, indent=1))
    (out / "fit.json").write_text(json.dumps(dict(
        raw=str(raw), captures=len(caps), kept=len(keep), alt_max=alt_max, roles=roles, K_new=K_new.tolist(),
        lens={str(r): dict(K=v[0].tolist(), dist=v[1].tolist(), px_per_mm=v[2]) for r, v in lenses.items()},
        homographies={str(r): v.tolist() for r, v in Hs.items()}, crop=[x0, y0, x1, y1], heading_fits=fits,
        scale_from=sec["scale_from"], ratio_gsd_m=ratio_gsd, baselines_m=sec["baselines_m"],
        time_step_s=dict(median=float(np.median(dt)), p90=float(np.percentile(dt, 90)))), indent=1, default=float))
    if src == "gps_track":
        print("note: the GPS-track bearing fitted better than the sunlight-sensor yaw; set mapping.heading: gps_track "
              "for this flight (flight_settings)", flush=True)
    print(json.dumps(cam, indent=1))
    print(f"calibration written to {out}")
