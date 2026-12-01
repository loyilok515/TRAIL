"""mosaic-crowns: tree crowns on the Pix4D orthomosaic (the reference for checking the online tree maps).

Method (config sections `groundtruth` for the rendering, `mosaic_crowns` for the detection):
1. The mosaic is rendered as an RGB composite (common.Mosaic.render: bare-ground white balance, one white point,
   brightness matched to the training composites by default, sRGB).
2. Tiles of a frame's size (1255 x 922 px; the mosaic's 3.3 cm/px is close to the frames') overlapping by 300 px. The
   crown detector (score cut-off inside the model, 1000 proposals) and overlap removal (clean_masks) per tile. Each tile
   keeps the crowns whose mask centroid lies in its core (the tile minus overlap / 2 per side, the mosaic's border
   excepted), so no crown is counted twice. Tiles with < min_valid mosaic coverage are skipped.
3. Crowns touching the mosaic's no-data area or border (within edge_px) are flagged edge.

Outputs in <groundtruth out>/mosaic/ (default results/groundtruth/mosaic/):
- crowns.geojson: UTM polygons (the mosaic's CRS, named in "crs"), properties score, edge, area_m2;
- rgb.png: the rendered mosaic at 1/3 size; crowns.png: the same with the crowns (yellow, edge crowns orange);
- summary.json: counts, rendering constants, detection settings.
Point groundtruth.crowns at crowns.geojson to use these crowns in compare-mosaic (default: data/mosaic/crowns.geojson).
"""
import json
import time

import cv2
import numpy as np

from .common import Mosaic, out_dir

SECTION_DEFAULTS = dict(
    model=None,
    threshold=None,
    proposals=1000,
    detections=100,
    tile=[1255, 922],
    overlap=300,
    min_valid=0.05,
    edge_px=3,
    preview_scale=3,
    out=None,
)


def tile_starts(n, size, step):
    """Tile origins along one axis: every `step`, plus one flush with the far border."""
    s = list(range(0, max(n - size, 0) + 1, step))
    if (n - size) % step:
        s.append(n - size)
    return s


def run(cfg):
    from ..core.detector import CrownDetector
    sec = cfg.section("mosaic_crowns", SECTION_DEFAULTS)
    out = cfg.path(sec["out"]) if sec["out"] else out_dir(cfg, "mosaic")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mos = Mosaic(cfg)
    img, render = mos.render(cfg)
    T, valid = mos.transform, mos.valid
    print(f"mosaic {valid.shape[1]} x {valid.shape[0]} px at {mos.res * 100:.2f} cm/px, coverage {valid.mean():.1%}; "
          f"bare ground {render['bare_share']:.1%}; linear gains {render['linear_gains']} ({time.time() - t0:.0f} s)",
          flush=True)
    k = int(sec["preview_scale"])
    preview = cv2.resize(img, (img.shape[1] // k, img.shape[0] // k), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "rgb.png"), preview)

    det = CrownDetector(cfg.model_dir(sec["model"]), sec["threshold"], sec["proposals"], cfg["device"],
                        sec["detections"])
    TW, TH = sec["tile"]
    OV, E = int(sec["overlap"]), int(sec["edge_px"])
    H, W = valid.shape
    nodata_near = cv2.dilate((~valid).astype(np.uint8), np.ones((2 * E + 1, 2 * E + 1), np.uint8)) > 0
    xs, ys = tile_starts(W, TW, TW - OV), tile_starts(H, TH, TH - OV)
    crowns, raw_max, tiles_run = [], 0, 0
    for ty in ys:
        for tx in xs:
            if valid[ty:ty + TH, tx:tx + TW].mean() < sec["min_valid"]:
                continue
            tiles_run += 1
            inst = det.detect(np.ascontiguousarray(img[ty:ty + TH, tx:tx + TW]))
            raw_max = max(raw_max, len(inst))
            scores, kept = det.clean(inst)
            cx0, cy0 = (0 if tx == 0 else OV // 2), (0 if ty == 0 else OV // 2)
            cx1, cy1 = (TW if tx + TW >= W else TW - OV // 2), (TH if ty + TH >= H else TH - OV // 2)
            for s, (y0, y1, x0, x1, m) in zip(scores, kept):
                rr, cc = np.nonzero(m)
                if not (cx0 <= cc.mean() + x0 < cx1 and cy0 <= rr.mean() + y0 < cy1):
                    continue  # another tile's core owns it
                cs, _ = cv2.findContours(np.ascontiguousarray(m, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)[:, 0, :].astype(float) + [tx + x0, ty + y0]
                ring = [list(T * (float(u) + 0.5, float(v) + 0.5)) for u, v in c]
                Y0, X0 = ty + y0, tx + x0
                edge = bool(nodata_near[Y0:ty + y1, X0:tx + x1][m].any() or X0 <= E - 1 or Y0 <= E - 1
                            or tx + x1 >= W - E or ty + y1 >= H - E)
                crowns.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ring + ring[:1]]),
                                   properties=dict(score=round(float(s), 4), edge=edge,
                                                   area_m2=round(len(rr) * mos.res ** 2, 2))))
            print(f"tile ({tx}, {ty}): {len(crowns)} crowns so far", flush=True)
    (out / "crowns.geojson").write_text(json.dumps(dict(type="FeatureCollection", crs=str(mos.crs), features=crowns)))

    # preview with the crowns
    for f in crowns:
        ring = np.array(f["geometry"]["coordinates"][0])
        px = np.array([~T * tuple(p) for p in ring]) / k
        cv2.polylines(preview, [np.round(px).astype(np.int32)], True,
                      (0, 140, 255) if f["properties"]["edge"] else (0, 230, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "crowns.png"), preview)
    summary = dict(crowns=len(crowns), interior=sum(not f["properties"]["edge"] for f in crowns),
                   model=str(cfg.model_dir(sec["model"])), threshold=det.threshold, proposals_per_tile=sec["proposals"],
                   detections_per_tile_cap=sec["detections"], max_raw_detections_in_a_tile=raw_max,
                   tiles=len(xs) * len(ys), tiles_run=tiles_run, tile=[TW, TH], overlap=OV, res_m=mos.res,
                   crs=str(mos.crs), rendering=render, seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['crowns']} crowns ({summary['interior']} not cut) -> {out}", flush=True)
