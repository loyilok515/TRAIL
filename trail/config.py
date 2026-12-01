"""The configuration page (config.yaml): loading, defaults, paths.

Every command reads one YAML page (default: config.yaml in the TRAIL folder). Each section belongs to a command or a
module; a key missing from the page takes the default given here (or in the module's own SECTION_DEFAULTS). Relative
paths in any page are relative to the TRAIL folder (or to the page's top-level `root:` if it sets one), so a page can
live anywhere, e.g. configs/.
"""
import copy
import difflib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Top-level defaults. Section defaults of a module live in that module (SECTION_DEFAULTS) and are merged by section().
DEFAULTS = dict(
    paths=dict(flights="data/flights", labels="data/labels", images="data/images", mosaic="data/mosaic",
               models="models", results="results"),
    flight="0012SET",
    model="trail_rgb",
    device="cuda",
    flight_settings={},
)

# Sections a page may hold (each read by its command with the module's SECTION_DEFAULTS); `mapping` and
# `flight_settings` are checked against trail/mapping/settings.py.
SECTIONS = ("calibrate", "images", "preannotate", "label_package", "train", "evaluate", "predict",
            "replay", "remap", "video", "evaluate_map", "runtime", "mosaic", "mapping", "groundtruth", "mosaic_crowns",
            "register_mosaic", "compare_mosaic", "results", "bundle")


def _check_keys(keys, known, where):
    """Unknown keys are an error (a typo on the page must not fall back to a default silently)."""
    unknown = [k for k in keys if k not in known]
    if unknown:
        hints = []
        for k in unknown:
            close = difflib.get_close_matches(str(k), [str(x) for x in known], n=1)
            hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise KeyError(f"unknown key(s) in {where}: {', '.join(hints)}")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config(dict):
    """The loaded page: a dict with the page's folder (`root`) and helpers for paths and sections."""

    def __init__(self, data, root):
        super().__init__(data)
        self.root = Path(root)

    def path(self, p):
        """A path from the page: absolute as is, else relative to the TRAIL folder (or the page's `root`). None stays
        None."""
        if p is None or p == "":
            return None
        p = Path(str(p)).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    def dir(self, key):
        """One of the `paths` entries (flights, labels, images, mosaic, models, results)."""
        return self.path(self["paths"][key])

    def section(self, name, defaults=None):
        """A section of the page merged over the module's defaults (unknown keys are an error)."""
        if defaults:
            _check_keys(self.get(name) or {}, defaults, f"section `{name}` of {getattr(self, 'page', 'the page')}")
        return _merge(defaults or {}, self.get(name) or {})

    def flight_paths(self, flight=None):
        """Folders of one flight: raw captures, calibration, reference, plus the model folder."""
        name = flight or self["flight"]
        fd = self.dir("flights") / name
        return dict(flight=name, root=fd, raw=fd / "raw", calib=fd / "calib", reference=fd / "reference",
                    model=self.dir("models") / self["model"])

    def model_dir(self, name=None):
        return self.dir("models") / (name or self["model"])

    def results(self, *parts):
        p = self.dir("results").joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def load(path=None):
    """Load a configuration page (default ROOT/config.yaml) over the defaults."""
    path = Path(path) if path else ROOT / "config.yaml"
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    data = data or {}
    _check_keys(data, list(DEFAULTS) + ["root"] + list(SECTIONS), f"{path} (top level)")
    _check_keys(data.get("paths") or {}, DEFAULTS["paths"], f"`paths` of {path}")
    from .mapping.settings import DEFAULTS as MAPPING
    _check_keys(data.get("mapping") or {}, MAPPING, f"section `mapping` of {path}")
    for fl, over in (data.get("flight_settings") or {}).items():
        _check_keys(over or {}, MAPPING, f"`flight_settings: {fl}` of {path}")
    root = Path(data["root"]).expanduser() if data.get("root") else ROOT
    if not root.is_absolute():
        root = (path.resolve().parent / root).resolve()
    cfg = Config(_merge(DEFAULTS, data), root)
    cfg.page = path.resolve()
    return cfg
