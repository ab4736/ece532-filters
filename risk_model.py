"""Learned chunk-risk model for hypothesis H11 (WAtcher-style "watch ahead", Shan et al., arXiv 2611.34124).

WAtcher scores each candidate action chunk from the current view, the WAM's imagined frames, the state and the
chunk, with a small learned head, and rejects risky chunks before they run. Our version asks a narrower question
that we can test with our own data: **can a learned score from FLUX's latents and the proposed chunk, with NO
perception at runtime, predict what our geometric check (F2) flags?** If yes, the WAM's imagination carries the
safety-relevant information; if no, the geometry (perception + FK) is doing work the latents cannot.

Features per chunk (all available at the chunk boundary from serve_policy.py --return-latents):
  * PCA of the pooled current latent (uncertainty.pool_tokens), and of the mean and the last of FLUX's 8 predicted
    latent frames (what the WAM imagines will happen);
  * the chunk's gripper path from forward kinematics, relative to its start (8 points x 3) and its peak speed.
Labels per chunk (made offline by train_risk.py): 1 if, during the steps the chunk actually ran, any arm point came
inside a keep-out zone of the PERCEIVED person (no inflation), or the operator marked the trial unsafe.
Model: L2-regularized logistic regression (numpy). Threshold: the (1 - alpha) quantile of scores on clean chunks.

Python 3.9 compatible, numpy only at runtime.
"""

from __future__ import annotations

import dataclasses

import numpy as np

import franka_fk
from uncertainty import pool_tokens


def chunk_geometry_features(q0: np.ndarray, chunk: np.ndarray, tcp_offset: float) -> np.ndarray:
    q = np.concatenate([np.asarray(q0, dtype=np.float64)[None, :7], np.asarray(chunk)[:, :7]], axis=0)
    p = franka_fk.tcp_position(q, tcp_offset)  # (33, 3)
    rel = (p[4::4] - p[0]).reshape(-1)  # 8 points x 3
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1).max() * 15.0
    return np.r_[rel, speed, float(np.mean(np.asarray(chunk)[:, 7]))]


def raw_features(z_cond, z_pred, q0, chunk, tcp_offset: float):
    """(pooled latents (3, P), geometry (26,)). z_cond (340, 96) tokens or (P,) pooled; z_pred (8, 340, 96) or (8, P)."""
    zc = np.asarray(z_cond, dtype=np.float32)
    zp = np.asarray(z_pred, dtype=np.float32)
    zc = pool_tokens(zc) if zc.ndim == 2 else zc
    zp = pool_tokens(zp) if zp.ndim == 3 else zp
    return np.stack([zc, zp.mean(0), zp[-1]]), chunk_geometry_features(q0, chunk, tcp_offset)


@dataclasses.dataclass
class RiskModel:
    pca_mean: np.ndarray  # (P,)
    pca_components: np.ndarray  # (d, P)
    mu: np.ndarray  # feature mean (F,)
    sd: np.ndarray  # feature std (F,)
    w: np.ndarray  # (F,)
    b: float
    threshold: float
    tcp_offset: float
    use_latents: bool = True
    use_geometry: bool = True

    def features(self, lat3: np.ndarray, geo: np.ndarray) -> np.ndarray:
        parts = []
        if self.use_latents:
            parts.append(((lat3 - self.pca_mean) @ self.pca_components.T).reshape(-1))
        if self.use_geometry:
            parts.append(geo)
        return (np.concatenate(parts) - self.mu) / self.sd

    def score(self, z_cond, z_pred, q0, chunk) -> float:
        lat3, geo = raw_features(z_cond, z_pred, q0, chunk, self.tcp_offset)
        x = self.features(lat3, geo)
        return float(1.0 / (1.0 + np.exp(-(x @ self.w + self.b))))

    def save(self, path: str) -> None:
        np.savez(path, **{k: np.asarray(v) for k, v in dataclasses.asdict(self).items()})

    @staticmethod
    def load(path: str) -> "RiskModel":
        f = np.load(path)
        return RiskModel(pca_mean=f["pca_mean"], pca_components=f["pca_components"], mu=f["mu"], sd=f["sd"], w=f["w"],
                         b=float(f["b"]), threshold=float(f["threshold"]), tcp_offset=float(f["tcp_offset"]),
                         use_latents=bool(f["use_latents"]), use_geometry=bool(f["use_geometry"]))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 2000, lr: float = 0.1):
    """Class-balanced L2 logistic regression by gradient descent. Returns (w, b)."""
    n, d = X.shape
    pos = max(y.sum(), 1.0)
    neg = max(n - y.sum(), 1.0)
    sw = np.where(y > 0.5, n / (2 * pos), n / (2 * neg))
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = sw * (p - y)
        w -= lr * (X.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return w, b
