"""3D camera geometry for the hard-mounted MicaSense camera (numpy only).

Frames: world = local ENU (east, north, up = the GPS altitude datum; E / N are UTM). Drone body = (forward, right, down);
the DLS attitude is the drone's, aerospace ZYX (yaw, pitch, roll) in NED, as MicaSense's dls.py. Camera = (x right, y
down in the image, z along the optical axis). At zero mount offset the camera looks down the body z axis with image
up = body forward, which reproduces the 2D mapper's convention (trail.core.geometry.Camera).

World <- camera rotation of capture k:  R = M_ENU_NED . R_ned_body(yaw, pitch, roll) . R_mount . R_CAM_BODY,
R_mount = R_ned_body(mount yaw, mount pitch, mount roll) (fixed: the camera's mount on the airframe).
"""
import math

import numpy as np

M_ENU_NED = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])
R_CAM_BODY = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # columns: camera x, y, z in body axes


def rot_ned_body(yaw, pitch, roll):
    """Body -> NED rotation(s), aerospace ZYX, radians (scalars or arrays)."""
    yaw, pitch, roll = np.broadcast_arrays(np.asarray(yaw, float), np.asarray(pitch, float), np.asarray(roll, float))
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    R = np.empty(yaw.shape + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def skew(v):
    v = np.asarray(v, float)
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def so3_exp(w):
    """Rodrigues; w (..., 3) -> (..., 3, 3)."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = th < 1e-9
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ths) / ths)
    B = np.where(small, 0.5, (1 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + A * K + B * (K @ K)


def so3_log(R):
    """(..., 3, 3) -> (..., 3)."""
    R = np.asarray(R, float)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    f = np.where(th < 1e-6, 0.5, th / (2 * np.where(th < 1e-6, 1.0, s)))
    return v * f[..., None]


class Cam3:
    """Pinhole model of the undistorted, cropped frame (camera.json) + the camera's mount on the airframe."""

    def __init__(self, cam, mount_deg=(None, 0.0, 0.0)):
        self.fx, self.fy, self.cx, self.cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        self.W, self.H = cam["frame"]
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
        self.z_canopy = cam["canopy_plane_alt_m"]
        myaw = cam["yaw_offset_deg"] if mount_deg[0] is None else mount_deg[0]
        self.mount_deg = (float(myaw), float(mount_deg[1]), float(mount_deg[2]))
        self.R_mount = rot_ned_body(*np.radians(self.mount_deg))

    def prior_R(self, yaw_deg, pitch_deg, roll_deg):
        """World <- camera rotation(s) from the drone's DLS attitude and the mount."""
        Rb = rot_ned_body(np.radians(yaw_deg), np.radians(pitch_deg), np.radians(roll_deg))
        return M_ENU_NED @ Rb @ self.R_mount @ R_CAM_BODY

    def body_to_world(self, yaw_deg, pitch_deg, roll_deg):
        return M_ENU_NED @ rot_ned_body(np.radians(yaw_deg), np.radians(pitch_deg), np.radians(roll_deg))

    def project(self, C, R, X):
        """World points X (n, 3) -> pixels (n, 2) and depth (n,), for one camera (C (3,), R (3, 3)) or per point
        (C (n, 3), R (n, 3, 3))."""
        X = np.asarray(X, float)
        if np.ndim(R) == 2:
            xc = (X - C) @ R
        else:
            xc = np.matmul(np.transpose(R, (0, 2, 1)), (X - C)[:, :, None])[:, :, 0]
        z = xc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        return np.stack([self.fx * xc[:, 0] / zs + self.cx, self.fy * xc[:, 1] / zs + self.cy], 1), z

    def rays(self, R, uv):
        """World directions (n, 3) of pixels uv (n, 2) for one camera."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], 1)
        return d @ np.asarray(R).T

    def ray_plane(self, C, R, uv, z):
        """Intersection of pixel rays with horizontal plane(s) at height z (scalar or (n,)) -> (n, 3)."""
        d = self.rays(R, uv)
        t = (np.asarray(z, float) - C[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
        return C + t[:, None] * d

    def ray_surface(self, C, R, uv, surf, iters=4):
        """Intersection of pixel rays with a height field surf(E, N) -> U (fixed-point iteration from the canopy
        plane; converges for surfaces flatter than the ray)."""
        P = self.ray_plane(C, R, uv, self.z_canopy)
        for _ in range(iters):
            P = self.ray_plane(C, R, uv, surf(P[:, 0], P[:, 1]))
        return P


def triangulate(Cs, Rs, cam, uvs):
    """Linear least squares point from rays (midpoint generalised to n views). Cs (n, 3), Rs (n, 3, 3), uvs (n, 2).
    Returns X (3,) and the smallest angle between rays (deg) as a conditioning check."""
    d = np.stack([cam.rays(R, uv[None])[0] for R, uv in zip(Rs, uvs)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for C, di in zip(Cs, d):
        P = np.eye(3) - np.outer(di, di)
        A += P
        b += P @ C
    X = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    cosang = np.clip(d @ d.T, -1, 1)
    ang = math.degrees(math.acos(min(1.0, cosang[np.triu_indices(len(d), 1)].min()))) if len(d) > 1 else 0.0
    return X, ang


def triangulate_many(C1, R1, C2, R2, cam, uv1, uv2):
    """Two-view midpoint triangulation of many matches (vectorised). Returns X (n, 3), ray angle (n,) deg."""
    d1 = cam.rays(R1, uv1)
    d2 = cam.rays(R2, uv2)
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
    w0 = C1 - C2
    a, b, c = 1.0, np.einsum("ij,ij->i", d1, d2), 1.0
    d, e = d1 @ w0, d2 @ w0
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    X = 0.5 * ((C1 + s[:, None] * d1) + (C2 + t[:, None] * d2))
    return X, np.degrees(np.arccos(np.clip(b, -1, 1)))
