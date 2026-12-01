"""The Jetson test: a code-only tarball (python -m trail bundle), the preflight (python -m trail preflight), and the
results folder + zip to send back (python -m trail.bundle pack ...). scripts/JETSON_TEST.md has the steps.

bundle (config section `bundle`): the tarball holds, under TRAIL/: the trail package, config.yaml, README.md, configs/,
scripts/ (run_jetson.sh, JETSON_TEST.md) and scripts/EXPECTED_DATA.json, a manifest of the data the run needs that
the tarball does not hold: each flight's raw captures (count and size of the band files the pipeline reads),
calibration and reference crowns (checksums), and the model (sizes, checksum of model.pth). The flights and the model
are copied on the Jetson from an earlier extraction (they have not changed since the 2026-11-25 tarball); the
preflight checks them against the manifest. raw / data / with_model put them in the tarball instead.
Output: dist/trail_<tag>.tar.gz (gitignored), compressed with pigz -1 when available, and dist/JETSON_TEST.md.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

SECTION_DEFAULTS = dict(
    flights=["0011SET"],     # the Jetson test (scripts/JETSON_TEST.md)
    model=None,              # None = the page's model
    raw=False,               # include the flights' raw captures (bands 1, 2, 3, 5), calibration and reference
    data=False,              # include the flights' calibration and reference only
    with_model=False,        # include the model folder
    tag=None,                # tarball name: trail_<tag>.tar.gz (default: <date>_code, or the flights with raw)
    out=None,                # default dist/
)
RAW_BANDS = {"1", "2", "3", "5"}  # file suffixes the replay reads (680 nm, suffix 4, is not used)
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts" / "EXPECTED_DATA.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _raw_files(cfg, flight):
    raw = cfg.flight_paths(flight)["raw"]
    return [p for p in sorted(raw.rglob("*.tif")) if p.stem.rsplit("_", 1)[-1] in RAW_BANDS]


def expected_data(cfg, flights, model):
    """What a replay needs that a code-only tarball does not hold (paths relative to the TRAIL folder)."""
    out = dict(flights={}, model=dict(name=model, files={}))
    for fl in flights:
        p = cfg.flight_paths(fl)
        fs = _raw_files(cfg, fl)
        fd = p["root"]
        small = {str(q.relative_to(fd)): dict(bytes=q.stat().st_size, sha256=_sha256(q))
                 for sub in ("calib", "reference") for q in sorted((fd / sub).rglob("*")) if q.is_file()}
        out["flights"][fl] = dict(raw_dir=str(p["raw"].relative_to(cfg.root)), tiffs=len(fs),
                                  bytes=sum(q.stat().st_size for q in fs), bands=sorted(RAW_BANDS),
                                  dir=str(fd.relative_to(cfg.root)), files=small)
    md = cfg.model_dir(model)
    for q in sorted(md.rglob("*")):
        if q.is_file():
            out["model"]["files"][str(q.relative_to(md))] = dict(bytes=q.stat().st_size,
                                                                 sha256=_sha256(q) if q.suffix == ".pth" else None)
    out["model"]["dir"] = str(md.relative_to(cfg.root))
    return out


def run(cfg):
    sec = cfg.section("bundle", SECTION_DEFAULTS)
    flights, model = sec["flights"], sec["model"] or cfg["model"]
    root = cfg.root
    tag = sec["tag"] or ("_".join(flights) if sec["raw"] else f"{datetime.now():%Y%m%d}_code")
    out_dir = cfg.path(sec["out"]) if sec["out"] else root / "dist"
    out = out_dir / f"trail_{tag}.tar.gz"
    out_dir.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(expected_data(cfg, flights, model), indent=1))
    files = []

    def tree(src, arc, skip_dirs=()):
        for p in sorted(Path(src).rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix == ".pyc" or set(p.parts) & set(skip_dirs):
                continue
            files.append((p, f"{arc}/{p.relative_to(src)}"))
    tree(root / "trail", "trail")
    tree(root / "configs", "configs")
    tree(root / "scripts", "scripts")
    for f in ("config.yaml", "README.md"):
        files.append((root / f, f))
    if sec["with_model"]:
        tree(cfg.model_dir(model), f"models/{model}")
    for fl in flights:
        p = cfg.flight_paths(fl)
        if sec["data"] or sec["raw"]:
            tree(p["calib"], f"data/flights/{fl}/calib")
            if p["reference"].is_dir():
                tree(p["reference"], f"data/flights/{fl}/reference")
        if sec["raw"]:
            for q in _raw_files(cfg, fl):
                files.append((q, f"data/flights/{fl}/raw/{q.relative_to(p['raw'])}"))
    raw = sum(1 for _, arc in files if "/raw/" in arc)
    size = sum(p.stat().st_size for p, _ in files)
    info = dict(built=datetime.now().isoformat(timespec="seconds"), host=platform.node(), flights=flights, model=model,
                files=len(files), raw_tiffs=raw, model_included=sec["with_model"], bytes_uncompressed=size,
                pipeline="TRAIL live 3D mapping (the package of 2026-11-30: scalable version)", run="scripts/JETSON_TEST.md")
    info_path = out_dir / "BUILD_INFO.json"
    info_path.write_text(json.dumps(info, indent=1))
    files.append((info_path, "BUILD_INFO.json"))
    print(f"{len(files)} files ({raw} raw TIFFs, model {'in' if sec['with_model'] else 'not in'} it, "
          f"{size / 2 ** 20:.1f} MB uncompressed) -> {out}", flush=True)
    t0 = time.time()
    pigz = shutil.which("pigz")
    with open(out, "wb") as fh:
        if pigz:
            proc = subprocess.Popen([pigz, "-1"], stdin=subprocess.PIPE, stdout=fh)
            tar = tarfile.open(fileobj=proc.stdin, mode="w|")
        else:
            proc, tar = None, tarfile.open(fileobj=fh, mode="w:gz", compresslevel=1)
        with tar:
            for p, arc in files:
                tar.add(str(p), arcname=f"TRAIL/{arc}", recursive=False)
        if proc:
            proc.stdin.close()
            if proc.wait() != 0:
                raise SystemExit("pigz failed")
    shutil.copy(root / "scripts" / "JETSON_TEST.md", out_dir / "JETSON_TEST.md")
    print(f"{out}: {out.stat().st_size / 2 ** 20:.1f} MB in {time.time() - t0:.0f} s; steps: {out_dir / 'JETSON_TEST.md'}",
          flush=True)
    return out


# ---- preflight (on the Jetson) ----------------------------------------------------------------------------------------
def _meminfo():
    m = {}
    with open("/proc/meminfo") as fh:
        for ln in fh:
            k, v = ln.split(":", 1)
            m[k] = int(v.split()[0]) / 1024
    return m


def check_data(root=ROOT):
    """The raw captures, calibration, reference and model a replay needs, against scripts/EXPECTED_DATA.json. Returns
    True when they are all there (or when there is no manifest)."""
    if not MANIFEST.exists():
        print("  no scripts/EXPECTED_DATA.json (made by `trail bundle`): data not checked")
        return True
    exp, ok = json.loads(MANIFEST.read_text()), True
    for fl, e in exp["flights"].items():
        d = root / e["raw_dir"]
        fs = [p for p in d.rglob("*.tif") if p.stem.rsplit("_", 1)[-1] in set(e["bands"])] if d.is_dir() else []
        n, b = len(fs), sum(p.stat().st_size for p in fs)
        good = n == e["tiffs"] and b == e["bytes"]
        ok &= good
        print(f"  {e['raw_dir']}: {n} TIFFs, {b / 2 ** 20:.0f} MB "
              + ("ok" if good else f"MISMATCH (expected {e['tiffs']} TIFFs, {e['bytes'] / 2 ** 20:.0f} MB)"))
        bad = [rel for rel, f in (e.get("files") or {}).items()
               if not (root / e["dir"] / rel).exists() or (root / e["dir"] / rel).stat().st_size != f["bytes"]
               or (f.get("sha256") and _sha256(root / e["dir"] / rel) != f["sha256"])]
        ok &= not bad
        print(f"  {e['dir']}: calib / reference " + ("ok (checksums)" if not bad else f"MISSING or different: {bad}"))
    m = exp["model"]
    for rel, f in m["files"].items():
        p = root / m["dir"] / rel
        good = p.exists() and p.stat().st_size == f["bytes"] and (not f.get("sha256") or _sha256(p) == f["sha256"])
        ok &= good
        if not good or f.get("sha256"):
            print(f"  {m['dir']}/{rel}: " + ("ok (checksum)" if good else "MISSING or different"))
    if not ok:
        print("  -> copy them from the earlier extraction (scripts/JETSON_TEST.md, step 2)")
    return ok


def preflight(cfg=None):
    """Check the Python packages, the GPU and the data; print versions. Returns 0 when a replay can start."""
    ok = True
    ld = [e for e in os.environ.get("LD_LIBRARY_PATH", "").split(":") if "torch" in e]
    if ld:
        print(f"  LD_LIBRARY_PATH holds torch libraries: {ld} (another environment's torch breaks this one's; "
              "run_jetson.sh drops them)")
    if os.environ.get("PYTHONPATH"):
        print(f"  PYTHONPATH is set ({os.environ['PYTHONPATH']}): it can put another numpy / cv2 first "
              "(run_jetson.sh clears it)")
    print(f"python {platform.python_version()} on {platform.machine()}")
    for mod in ("numpy", "cv2", "yaml", "torch", "detectron2", "pycocotools"):
        try:
            m = __import__(mod)
            print(f"  {mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod}: MISSING ({e})")
            ok = False
    try:
        import cv2
        if not hasattr(cv2, "USAC_FAST"):
            print("  cv2 has no USAC_FAST (OpenCV >= 4.5 needed for the 3D pair checks)")
            ok = False
    except ImportError:
        pass
    try:
        import torch
        print(f"  torch from {Path(torch.__file__).parent}; CUDA available: {torch.cuda.is_available()}"
              + (f" ({torch.cuda.get_device_name()})" if torch.cuda.is_available() else ""))
        if not torch.cuda.is_available():
            ok = False
    except Exception as e:  # noqa: BLE001 (a broken torch raises AttributeError, OSError, ...)
        print(f"  torch failed to load: {e}")
        ok = False
    try:
        import matplotlib  # noqa: F401
        print("  matplotlib: yes (runtime.png)")
    except ImportError:
        print("  matplotlib: no (runtime.md only)")
    m = _meminfo()
    print(f"  RAM available {m['MemAvailable']:.0f} of {m['MemTotal']:.0f} MB; swap free {m['SwapFree']:.0f} MB")
    try:
        from .mapping import frontend, mapper  # noqa: F401
        print("  trail.mapping: import ok")
    except Exception as e:  # noqa: BLE001
        print(f"  trail.mapping import failed: {e}")
        ok = False
    print("  data and model:")
    ok &= check_data()
    print("preflight " + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


# ---- results folder + zip ---------------------------------------------------------------------------------------------
SKIP = {"calib_scaled", "reference_scaled", "kf_features", "video", "__pycache__"}
SKIP_SMALL = {"matches.pkl", "frames"}


def pack(results, runs, small=False):
    """Each run folder -> <results>/<run name>/, then <results>.zip next to it. Left out: calib_scaled/,
    reference_scaled/ (made again from the flight's calibration), kf_features/ (temporary), video/; with small also
    matches.pkl (remap and video on the desktop) and frames/ (mosaic and video)."""
    res = Path(results).resolve()
    res.mkdir(parents=True, exist_ok=True)
    skip = SKIP | (SKIP_SMALL if small else set())
    for r in runs:
        src = Path(r).resolve()
        if not (src / "run_info.json").exists():
            print(f"skipped {src}: not a finished run (no run_info.json)")
            continue
        shutil.copytree(src, res / src.name, ignore=lambda d, names: [n for n in names if n in skip],
                        dirs_exist_ok=True)
        print(f"copied {src.name}")
    z = shutil.make_archive(str(res), "zip", root_dir=res.parent, base_dir=res.name)
    print(f"results folder: {res}")
    print(f"send back: {z} ({Path(z).stat().st_size / 2 ** 20:.0f} MB)")
    return z


def main(argv=None):
    """python -m trail.bundle out <page>                 the replay's output folder of a page (run_jetson.sh)
    python -m trail.bundle pack <results> <run> ... [--small]   results folder + zip"""
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("out")
    o.add_argument("page")
    p = sub.add_parser("pack")
    p.add_argument("results")
    p.add_argument("runs", nargs="+")
    p.add_argument("--small", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "out":
        from .config import load
        from .mapping.run import replay_out
        print(replay_out(load(a.page)))
        return 0
    pack(a.results, a.runs, a.small)
    return 0


if __name__ == "__main__":
    sys.exit(main())
