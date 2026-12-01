"""Coordinates and the camera model (numpy only: no pyproj, no shapely).

UTM: WGS84 transverse Mercator (Snyder 1987, series to e^6; well below 1 mm within a zone).
Camera: pinhole on a flat canopy plane, camera looking straight down. For a pixel (col, row) of the undistorted,
cropped frame and a pose (E, N, psi, s):
    x = (col - cx) / fx,  y = (row - cy) / fy,  H = s * H0,  H0 = GPS altitude - canopy-plane altitude
    east  = E + H ( x cos psi - y sin psi)
    north = N + H (-x sin psi - y cos psi)          (image up = heading psi = DLS yaw + mount offset)
The 2 x 2 matrix [[cos, -sin], [-sin, -cos]] is its own inverse, which gives pixel() directly.
"""
import math

import cv2
import numpy as np

_A, _F, _K0 = 6378137.0, 1 / 298.257223563, 0.9996
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)


def utm_zone(lon):
    return int((lon + 180) // 6) + 1


def _lam0(zone):
    return math.radians(-183 + 6 * zone)


def ll_to_utm(lat, lon, zone):
    """Degrees -> UTM easting / northing (m) in the given zone (northern hemisphere)."""
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    e2, ep2 = _E2, _EP2
    n = _A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = ep2 * np.cos(phi) ** 2
    a = np.cos(phi) * (lam - _lam0(zone))
    m = _A * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
              - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
              + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
              - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
    x = _K0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * a ** 5 / 120) + 500000.0
    y = _K0 * (m + n * np.tan(phi) * (a ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * a ** 4 / 24
                                       + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * a ** 6 / 720))
    return x, y


def utm_to_ll(x, y, zone):
    """UTM easting / northing (m) -> (lat, lon) degrees (northern hemisphere)."""
    x, y = np.asarray(x, float) - 500000.0, np.asarray(y, float)
    e2, ep2 = _E2, _EP2
    m = y / _K0
    mu = m / (_A * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    n1 = _A / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    t1 = np.tan(phi1) ** 2
    c1 = ep2 * np.cos(phi1) ** 2
    r1 = _A * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * _K0)
    phi = phi1 - (n1 * np.tan(phi1) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                             + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lam = _lam0(zone) + (d - (1 + 2 * t1 + c1) * d ** 3 / 6
                         + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / np.cos(phi1)
    return np.degrees(phi), np.degrees(lam)


def wrap(a):
    """Angle(s) in radians wrapped to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class Camera:
    """Calibrated camera of the undistorted, cropped frame (data/camera.json)."""

    def __init__(self, cam):
        self.fx, self.fy, self.cx, self.cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        self.W, self.H = cam["frame"]
        self.z_canopy = cam["canopy_plane_alt_m"]
        self.yaw_offset = cam["yaw_offset_deg"]
        self.corners = np.array([[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]], float)

    def H0(self, alt):
        return alt - self.z_canopy

    def initial_pose(self, E, N, yaw_deg):
        return np.array([E, N, math.radians(yaw_deg + self.yaw_offset), 1.0])

    def ground(self, pose, H0, cols, rows):
        """Pixels of one capture -> (k, 2) UTM east / north."""
        x = (np.asarray(cols, float) - self.cx) / self.fx
        y = (np.asarray(rows, float) - self.cy) / self.fy
        E, N, psi, s = pose
        H = s * H0
        c, sn = math.cos(psi), math.sin(psi)
        return np.stack([E + H * (c * x - sn * y), N + H * (-sn * x - c * y)], -1)

    def ground_pts(self, pose, H0, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return self.ground(pose, H0, pts[:, 0], pts[:, 1])

    def pixel(self, pose, H0, east, north):
        """UTM east / north -> (k, 2) (col, row) of one capture (inverse of ground)."""
        E, N, psi, s = pose
        H = s * H0
        c, sn = math.cos(psi), math.sin(psi)
        de, dn = np.asarray(east, float) - E, np.asarray(north, float) - N
        x, y = (c * de - sn * dn) / H, (-sn * de - c * dn) / H
        return np.stack([x * self.fx + self.cx, y * self.fy + self.cy], -1)

    def map_pixels(self, pose_a, H0a, pose_b, H0b, pts):
        """(col, row) of capture a -> (col, row) of capture b through the ground (prediction from the poses)."""
        g = self.ground_pts(pose_a, H0a, pts)
        return self.pixel(pose_b, H0b, g[:, 0], g[:, 1])

    def footprint(self, pose, H0):
        return self.ground_pts(pose, H0, self.corners)

    def gsd(self, H0, s=1.0):
        return s * H0 / self.fx


def ground_and_jacobian(cam, poses, H0, cols, rows):
    """Vectorised ground positions (m, 2) and their Jacobians w.r.t. (E, N, psi, s): (m, 2, 4).
    poses: (m, 4), H0 / cols / rows: (m,)."""
    x = (np.asarray(cols, float) - cam.cx) / cam.fx
    y = (np.asarray(rows, float) - cam.cy) / cam.fy
    E, N, psi, s = poses[:, 0], poses[:, 1], poses[:, 2], poses[:, 3]
    c, sn = np.cos(psi), np.sin(psi)
    H = s * H0
    u, v = c * x - sn * y, -sn * x - c * y          # ground offset per metre of H
    du, dv = -sn * x - c * y, -c * x + sn * y       # derivative w.r.t. psi
    g = np.stack([E + H * u, N + H * v], -1)
    J = np.zeros((len(x), 2, 4))
    J[:, 0, 0] = 1.0
    J[:, 1, 1] = 1.0
    J[:, 0, 2], J[:, 1, 2] = H * du, H * dv
    J[:, 0, 3], J[:, 1, 3] = H0 * u, H0 * v
    return g, J


def convex_overlap(quad_a, quad_b):
    """Area of the intersection of two convex polygons (k, 2) and the intersection polygon (or None)."""
    area, poly = cv2.intersectConvexConvex(np.float32(quad_a), np.float32(quad_b))
    return float(area), (None if poly is None else poly.reshape(-1, 2).astype(float))


def polygon_area(p):
    p = np.asarray(p, float)
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
