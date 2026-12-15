"""results-mapping: the tree maps of flights 0011SET and 0010SET against the Pix4D mosaic (config section
`results`, mapping_flights).

Each flight's replay (`trail replay -c configs/replay_<flight>.yaml` -> results/mapping/<flight>/, in real time) is
compared with the mosaic after the flight:
  <flight>/mosaic_comparison/   compare-mosaic: capture positions vs their registration to the mosaic (residual, pass
                                offset), tree IDs vs the crowns detected on the mosaic (cross-pass, split, merged),
                                map_on_mosaic.png (the map's confident trees on the mosaic, matched one-to-one)
  <flight>/mosaic/              the run's own mosaic: its frames projected with its final 6-DoF poses onto its canopy
                                surface (drawn here, never live)
Writes results/mapping/summary.md, summary.json: both flights side by side (map, against the mosaic, runtime).
"""
import json
from pathlib import Path

from .detection import SECTION_DEFAULTS


def headline(run):
    """Headline numbers of a replay: its label-free evaluation, the comparison with the mosaic, its runtime."""
    run = Path(run)
    ev = json.loads((run / "evaluation.json").read_text())["map"]
    rep = json.loads((run / "mosaic_comparison" / "report.json").read_text())
    rt = run / "runtime" / "runtime.json"
    rt = json.loads(rt.read_text()) if rt.exists() else {}
    info = json.loads((run / "run_info.json").read_text())
    fit = rep["capture_positions"]["fitted"]
    ids, nad = rep["tree_ids"]["all"], rep["tree_ids"]["near_nadir"]
    mom = rep["map_on_mosaic"]
    lat = (rt.get("latency_ms") or {}).get("all") or {}
    cl = rt.get("cleared_in_transitions") or {}
    return {
        "captures": info["captures"],
        "flight s / replay s": f"{info['flight_s']} / {info['replay_wall_s']}",
        "tree IDs": ev["ids"], "confident": ev["confident"], "seen once": ev["once"],
        "wrong merges cross-line (label-free proxy)": ev["wrong_cross"],
        "capture position residual median / p90 m": f"{fit['residual_m']['median']:.2f} / {fit['residual_m']['p90']:.2f}",
        "pass offset m": fit["pass_offset_m"],
        "consecutive motion error median m": fit["consecutive_motion_error_m"]["median"],
        "cross-pass sightings on a different crown (all / near nadir)":
            f"{ids['cross_pass']['different_crown_share']:.3f} / {nad['cross_pass']['different_crown_share']:.3f}",
        "noise floor: consecutive sightings on a different crown": ids["consecutive"]["different_crown_share"],
        "IDs per mosaic crown (all / near nadir)": f"{ids['split']['ids_per_crown']:.2f} / {nad['split']['ids_per_crown']:.2f}",
        "merged: sightings off the main crown": ids["merged"]["off_main_crown_share"],
        "confident trees matched 1:1 to a mosaic crown (chance)":
            f"{mom['confident_matched_share']:.3f} ({mom['confident_matched_chance']:.3f})",
        "sightings on a mosaic crown, the map's poses": mom["sightings_on_mosaic_crown_fitted_pose_plus_similarity"],
        "latency median / max s": (f"{lat['median'] / 1000:.2f} / {lat['max'] / 1000:.2f}" if lat.get("median") else None),
        "transitions where the matching queue / mapper inbox emptied":
            (f"{cl.get('frontend_queue')} / {cl.get('mapper_inbox')} of {cl['transitions']}" if cl.get("transitions")
             else None),
        "device": (info.get("device") or {}).get("gpu"),
    }


def run(cfg):
    from ..config import Config
    from ..groundtruth.compare import run as compare_run
    from ..mapping.mosaic import draw_mosaic
    from ..mapping.run import run_paths
    sec = cfg.section("results", SECTION_DEFAULTS)
    root = (cfg.path(sec["out"]) if sec["out"] else cfg.dir("results")) / "mapping"
    done = {}
    for flight in sec["mapping_flights"]:
        r = root / flight
        if not (r / "run_info.json").exists():
            print(f"{flight}: no replay in {r} (trail replay -c configs/replay_{flight}.yaml): skipped", flush=True)
            continue
        c = Config(dict(cfg, compare_mosaic=dict(cfg.get("compare_mosaic") or {}, run=str(r),
                                                 out=str(r / "mosaic_comparison"))), cfg.root)
        c.page = cfg.page
        compare_run(c)
        print(json.dumps(draw_mosaic(r, run_paths(cfg, r)["calib"])), flush=True)
        done[flight] = headline(r)
    if not done:
        raise SystemExit("no replays to summarise")
    keys = list(next(iter(done.values())))
    L = ["# Tree maps against the Pix4D mosaic (live 3D mapping, scalable version)", "",
         "Each flight replayed in real time (`trail replay -c configs/replay_<flight>.yaml`); the map compared after the "
         "flight with the Pix4D orthomosaic: capture positions vs their registration to the mosaic, tree IDs vs the "
         "crowns detected on the mosaic (`<flight>/mosaic_comparison/report.md`, `map_on_mosaic.png`). The run's own "
         "mosaic from its final poses: `<flight>/mosaic/ortho_preview.jpg`.", "",
         "| | " + " | ".join(done) + " |", "|---" * (len(done) + 1) + "|"]
    for k in keys:
        vals = [done[f][k] for f in done]
        L.append(f"| {k} | " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in vals) + " |")
    (root / "summary.md").write_text("\n".join(L) + "\n")
    (root / "summary.json").write_text(json.dumps(done, indent=1))
    print("\n".join(L))
    print(f"-> {root / 'summary.md'}")
    return done
