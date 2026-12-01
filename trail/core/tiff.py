"""Raw MicaSense RedEdge TIFFs: image + every constant from the file's own tags (no exiftool).

From neural_micasense_analyser.py (parse_tiff), unchanged except that capture times are read as UTC and the sunlight
sensor's millisecond clock is read too. The band is identified by its CentralWavelength tag, so the camera's file
suffixes never matter.

Capture time: EXIF DateTimeOriginal has 1 s resolution, and SubSecTime is not a fraction of a second on these cameras
(a counter, ~200 per second, that reads as a constant .7997...). The sunlight sensor's XMP DLS:TimeStamp (ms since
the camera booted) is in every capture of flights 0010-0012 and the Chile survey; CaptureClock anchors it to the EXIF
time. With it the GPS tags move smoothly between captures (2026-11-24: tag vs the position interpolated in time from
its neighbours, along-track p90 1.4-1.6 m instead of 6-7 m with the EXIF time).
"""
import math
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np

_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
_FMT = {3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d"}


def _read_ifd(buf, off, bo):
    tags = {}
    for i in range(struct.unpack_from(bo + "H", buf, off)[0]):
        tag, typ, cnt, val = struct.unpack_from(bo + "HHI4s", buf, off + 2 + 12 * i)
        if typ not in _SIZE:
            continue
        n = _SIZE[typ] * cnt
        if n <= 4:
            data = val[:n]
        else:
            p = struct.unpack(bo + "I", val)[0]
            data = buf[p:p + n]
        if typ == 2:
            tags[tag] = data.split(b"\0")[0].decode("latin-1")
        elif typ in (1, 7):
            tags[tag] = bytes(data)
        elif typ in (5, 10):
            r = struct.unpack(bo + ("I" if typ == 5 else "i") * (2 * cnt), data)
            tags[tag] = [a / b if b else 0.0 for a, b in zip(r[0::2], r[1::2])]
        else:
            tags[tag] = list(struct.unpack(bo + _FMT[typ] * cnt, data))
    return tags


def _xmp(xmp, key):
    m = re.search(rf"<{key}>(.*?)</{key}>", xmp, re.S)
    if m is None:
        m = re.search(rf'{key}="([^"]*)"', xmp)
        return m.group(1).strip() if m else None
    items = re.findall(r"<rdf:li>\s*([^<]*?)\s*</rdf:li>", m.group(1))
    return items if items else m.group(1).strip()


def _nums(v):
    if v is None:
        return None
    if isinstance(v, list):
        return tuple(float(x) for x in v)
    return tuple(float(x) for x in re.split(r"[ ,]+", v.strip()) if x)


@dataclass
class BandMeta:
    wl: int
    black: float
    bits: int
    exposure: float
    gain: float
    a1: float
    a2: float
    a3: float
    vc: tuple
    vp: tuple
    irradiance: float | None
    yaw: float
    pitch: float
    roll: float
    lat: float
    lon: float
    alt: float
    pressure_alt: float | None
    time: float              # EXIF DateTimeOriginal (+ SubSecTime as read; 1 s resolution in practice)
    capture_id: str
    clock: float | None = None  # sunlight sensor's clock, s since the camera booted (XMP DLS:TimeStamp / 1000)

    @property
    def tilt(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(self.pitch)) *
                                                     math.cos(math.radians(self.roll))))))


def parse_tiff(buf, image=True):
    """Raw MicaSense TIFF bytes -> (uint16 image or None, BandMeta)."""
    bo = "<" if buf[:2] == b"II" else ">"
    ifd0 = _read_ifd(buf, struct.unpack_from(bo + "I", buf, 4)[0], bo)
    exif = _read_ifd(buf, ifd0[34665][0], bo) if 34665 in ifd0 else {}
    gps = _read_ifd(buf, ifd0[34853][0], bo) if 34853 in ifd0 else {}
    xmp = ifd0[700].decode("utf-8", "ignore") if 700 in ifd0 else ""
    w, h, bits = ifd0[256][0], ifd0[257][0], ifd0.get(258, [16])[0]
    img = None
    if image:
        if ifd0.get(259, [1])[0] == 1 and 273 in ifd0 and bits == 16:  # uncompressed strips: no decoder needed
            raw = b"".join(buf[o:o + c] for o, c in zip(ifd0[273], ifd0[279]))
            img = np.frombuffer(raw, dtype=np.dtype(bo + "u2"), count=w * h).reshape(h, w)
        else:
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)

    wl, rc = _xmp(xmp, "Camera:CentralWavelength"), _nums(_xmp(xmp, "MicaSense:RadiometricCalibration"))
    if wl is None or rc is None or 33434 not in exif:
        raise ValueError("TIFF has no MicaSense calibration metadata (wavelength / radiometric calibration / exposure)")

    def num(key, default=None):
        v = _xmp(xmp, key)
        return float(v) if v is not None and not isinstance(v, list) else default

    irr = num("Camera:Irradiance", num("DLS:SpectralIrradiance"))
    yaw, pitch, roll = num("Camera:IrradianceYaw"), num("Camera:IrradiancePitch"), num("Camera:IrradianceRoll")
    if yaw is None:  # DLS block stores radians
        yaw, pitch, roll = (math.degrees(num(f"DLS:{k}", 0.0)) for k in ("Yaw", "Pitch", "Roll"))

    def dms(v):
        return v[0] + v[1] / 60 + v[2] / 3600

    lat = dms(gps[2]) * (-1 if gps.get(1, "N").startswith("S") else 1) if 2 in gps else float("nan")
    lon = dms(gps[4]) * (-1 if gps.get(3, "E").startswith("W") else 1) if 4 in gps else float("nan")
    alt = gps[6][0] * (-1 if gps.get(5, b"\0")[:1] == b"\x01" else 1) if 6 in gps else float("nan")
    t = float("nan")
    if 36867 in exif:
        t = datetime.strptime(exif[36867], "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        t += float("0." + exif[37520]) if exif.get(37520, "").isdigit() else 0.0
    return img, BandMeta(
        wl=int(float(wl)), black=float(np.mean(ifd0[50714])) if 50714 in ifd0 else 0.0, bits=int(bits),
        exposure=float(exif[33434][0]), gain=float(exif.get(34867, exif.get(34855, [100]))[0]) / 100.0,
        a1=rc[0], a2=rc[1], a3=rc[2], vc=_nums(_xmp(xmp, "Camera:VignettingCenter")),
        vp=_nums(_xmp(xmp, "Camera:VignettingPolynomial")), irradiance=irr, yaw=yaw, pitch=pitch, roll=roll,
        lat=lat, lon=lon, alt=alt, pressure_alt=num("MicaSense:PressureAlt"), time=t,
        capture_id=str(_xmp(xmp, "MicaSense:CaptureId") or ""),
        clock=num("DLS:TimeStamp") / 1000.0 if num("DLS:TimeStamp") is not None else None)


class CaptureClock:
    """Capture times (UTC epoch seconds) from the sunlight sensor's millisecond clock, anchored to the EXIF time.

    Feed captures in capture order. The first capture anchors the clock at its EXIF second + 0.5 s (the EXIF time is
    truncated to the second), so absolute times are within ~0.5 s and intervals within milliseconds. The clock is
    re-anchored when it is missing, runs backwards (camera restart) or drifts more than max_drift_s from the EXIF
    time (over a flight the two drift apart by ~0.2 s). Without the clock the EXIF time is returned as read."""

    def __init__(self, max_drift_s=1.5):
        self.max_drift = max_drift_s
        self.offset = self.prev = None
        self.reanchors = 0

    def __call__(self, exif_time, clock):
        if clock is None or not math.isfinite(clock) or not math.isfinite(exif_time):
            self.prev = None
            return float(exif_time)
        sec = math.floor(exif_time) + 0.5
        if (self.offset is None or (self.prev is not None and clock <= self.prev)
                or abs(clock + self.offset - sec) > self.max_drift):
            if self.offset is not None:
                self.reanchors += 1
            self.offset = sec - clock
        self.prev = clock
        return clock + self.offset
