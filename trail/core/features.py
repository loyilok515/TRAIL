"""XFeat features on the RGB composite.

- Features: XFeat sparse keypoints per channel of the RGB composite (rgb: the three channels as one batch of 3; grey: their
  mean). XFeat is not rotation invariant, so for a pair with different headings capture b is turned by quarter turns
  to a's heading (np.rot90, lossless) and its keypoints are mapped back to b's own pixels.
- Matching: mutual nearest neighbours with cosine >= min_cossim per channel; matches pooled over channels, coincident
  ones (both ends in the same 2 px cell) counted once. The pipeline matches with mapping.frontend.match_ids (the same
  matches, keeping keypoint identities for feature tracks); the mapper checks each pair in 3D.
"""
from pathlib import Path

import numpy as np


def _unrot(pts, k, W0, H0):
    """(x, y) in an image turned by k quarter turns (np.rot90) -> (x, y) in the original W0 x H0 image."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    widths = [W0 if j % 2 == 0 else H0 for j in range(k)]
    for j in range(k, 0, -1):
        pts = np.stack([widths[j - 1] - 1 - pts[:, 1], pts[:, 0]], 1)
    return np.float32(pts)


class XFeatMatcher:
    rotation_invariant = False

    def __init__(self, top_k=8000, channels="rgb", device="cuda", min_cossim=0.82):
        import torch
        from .xfeat import XFeat
        self.torch = torch
        self.xf = XFeat(weights=str(Path(__file__).parent / "xfeat" / "weights" / "xfeat.pt"), top_k=top_k)
        self.dev = torch.device(device)
        self.xf.dev = self.dev
        self.xf.net.to(self.dev)
        self.top_k, self.channels, self.min_cossim = top_k, channels, min_cossim

    def channel_images(self, e_bgr):
        if self.channels == "grey":
            return [np.round(e_bgr.mean(axis=2)).astype(np.uint8)]
        return [np.ascontiguousarray(e_bgr[:, :, i]) for i in range(3)]

    def extract(self, imgs, k=0):
        """Features of the channel images turned by k quarter turns: list of (keypoints in original pixels
        (N, 2) float32, descriptors (N, 64) float16 on the CPU)."""
        H0, W0 = imgs[0].shape
        x = np.stack([np.rot90(im, k) for im in imgs]).astype(np.float32) / 255.0
        x = self.torch.from_numpy(np.ascontiguousarray(x))[:, None].to(self.dev)
        out = []
        for f in self.xf.detectAndCompute(x, top_k=self.top_k):
            out.append((_unrot(f["keypoints"].cpu().numpy(), k, W0, H0), f["descriptors"].half().cpu()))
        return out

    def match(self, fa, fb, return_sim=False):
        """Pooled, de-duplicated matches: (points in a, points in b), both (n, 2) float32 (+ each match's cosine
        similarity with return_sim)."""
        torch = self.torch
        pa, pb, ss = [], [], []
        with torch.inference_mode():
            for (ka, da), (kb, db) in zip(fa, fb):
                if len(ka) < 2 or len(kb) < 2:
                    continue
                da, db = da.to(self.dev).float(), db.to(self.dev).float()
                sim = da @ db.t()
                best, m12 = sim.max(dim=1)
                m21 = sim.argmax(dim=0)
                i0 = torch.arange(len(m12), device=self.dev)
                ok = (m21[m12] == i0) & (best > self.min_cossim)
                i0, i1 = i0[ok].cpu().numpy(), m12[ok].cpu().numpy()
                pa.append(ka[i0])
                pb.append(kb[i1])
                ss.append(best[ok].float().cpu().numpy())
        if not pa:
            z = np.zeros((0, 2), np.float32)
            return (z, z, np.zeros(0, np.float32)) if return_sim else (z, z)
        pa, pb, ss = np.concatenate(pa), np.concatenate(pb), np.concatenate(ss)
        keys = np.concatenate([pa // 2, pb // 2], 1).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        first.sort()
        return (pa[first], pb[first], ss[first]) if return_sim else (pa[first], pb[first])


def rot_k(predict, cx, cy):
    """Quarter turns that bring capture b to capture a's heading; predict maps a-pixels to b-pixels."""
    p = predict(np.array([[cx, cy], [cx + 300.0, cy]]))
    v = p[1] - p[0]
    return int(np.round(np.degrees(np.arctan2(v[1], v[0])) / 90)) % 4
