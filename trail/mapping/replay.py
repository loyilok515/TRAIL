"""Replay of stored captures at their recorded time intervals (the stand-in for the camera).

The folder is a MicaSense SD-card flight folder (<flight>/000/IMG_xxxx_<n>.tif). Only the band files the pipeline uses
are kept (528 / 570 / 645 / 900 nm, or the camera bands that fill those roles), so other files (e.g. 680 nm) are
neither read nor allowed to change anything. Capture times come from the sunlight sensor's millisecond clock (mean
over those band files; the files of one capture differ by up to ~60 ms) anchored to the EXIF time
(tiff.CaptureClock), as the front-end computes them. A thread releases capture i at
t0 + (t_i - t_first) / speed (speed 0: immediately), reading its TIFF bytes at that moment like a camera download,
and puts it on a queue. With max_backlog > 0 the oldest waiting capture is dropped when the queue is longer.
"""
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np

from ..core.tiff import CaptureClock, parse_tiff

END = "END"


def scan(folder, flight=None, bands=None):
    """[(name, {suffix: path}, capture time)], sorted by time. name = <flight>_IMG_xxxx (flight = folder name without
    a leading 'flight_'). bands: the camera wavelengths (nm) to keep; None = every band file."""
    folder = Path(folder)
    flight = flight or re.sub(r"^flight_", "", folder.name)
    groups = {}
    for p in folder.rglob("IMG_*_*.tif"):
        stem, suf = p.stem.rsplit("_", 1)
        groups.setdefault(stem, {})[suf] = p
    caps = []
    for stem, files in groups.items():
        exif, clocks, kept = [], [], {}
        for suf in sorted(files):  # EXIF time of the 900 nm band if present, else any band
            _, m = parse_tiff(files[suf].read_bytes(), image=False)
            if bands is not None and m.wl not in bands:
                continue
            kept[suf] = files[suf]
            exif.append((m.wl != 900, m.time))
            if m.clock is not None:
                clocks.append(m.clock)
        if kept:
            caps.append((f"{flight}_{stem}", kept, sorted(exif)[0][1], float(np.mean(clocks)) if clocks else None))
    # EXIF times have 1 s resolution (SubSecTime is not a fraction on these cameras), so two captures can share a
    # time: the capture number breaks the tie
    caps.sort(key=lambda c: (c[2], c[0]))
    clock = CaptureClock()
    return [(name, files, clock(t_exif, c)) for name, files, t_exif, c in caps]


def transect_bearing(caps, bin_deg=2.5):
    """Transect bearing (deg, 0-180) of a back-and-forth flight from the sunlight sensor's yaws: the mode of the yaws
    taken as axes (opposite headings are the same transect), refined by the axial mean within 15 deg of the mode.
    Stands in for the mission plan's bearing. Also returns the share of captures within 15 deg."""
    yaw = []
    for _, files, _ in caps:
        _, m = parse_tiff(files[sorted(files)[0]].read_bytes(), image=False)  # one fixed band file per capture
        yaw.append(m.yaw)
    a = np.radians(np.asarray(yaw, float)) * 2  # axial -> circular
    h, e = np.histogram(np.degrees(a) % 360, bins=int(360 / (2 * bin_deg)), range=(0, 360))
    mode = np.radians(e[np.argmax(h)] + bin_deg)
    near = np.abs((np.degrees(a - mode) + 180) % 360 - 180) <= 30
    b = float(np.degrees(np.arctan2(np.sin(a[near]).mean(), np.cos(a[near]).mean())) / 2 % 180)
    return b, float(near.mean())


class Replay(threading.Thread):
    def __init__(self, caps, out_q, speed=1.0, max_backlog=0):
        super().__init__(daemon=True)
        self.caps, self.q, self.speed, self.max_backlog = caps, out_q, speed, max_backlog
        self.dropped = []
        self.t0 = None

    def run(self):
        self.t0 = time.time()
        t_first = self.caps[0][2]
        for i, (name, files, t_cap) in enumerate(self.caps):
            if self.speed > 0:
                wait = self.t0 + (t_cap - t_first) / self.speed - time.time()
                if wait > 0:
                    time.sleep(wait)
            release = time.time()
            blobs = {suf: p.read_bytes() for suf, p in sorted(files.items())}
            if self.max_backlog > 0:
                while self.q.qsize() >= self.max_backlog:
                    try:
                        old = self.q.get_nowait()
                        self.dropped.append(old["name"])
                    except queue.Empty:
                        break
            self.q.put(dict(index=i, name=name, blobs=blobs, t_capture=t_cap, t_release=release,
                            t_read=time.time() - release))
        self.q.put(END)
