"""UNISafe-style uncertainty u for FLUX 3 Action, at runtime, in numpy (no torch needed in the robot env).

UNISafe (Seo, Nakamura, Bajcsy, CoRL 2025) trains an ensemble of K Gaussian next-latent predictors on transitions
(z_t, a_t) -> z_{t+1} and uses their disagreement, the Jensen-Renyi divergence with alpha = 2 (JRD), as epistemic
uncertainty u. States with u > eps (eps from conformal calibration on in-distribution data) count as failures.

Our version:
  * z = FLUX's video-VAE latent of the camera canvas (340 tokens x 96), average-pooled to a 4 x 5 grid (1920 numbers),
    then PCA to `d` dimensions and standardized. The pooling and PCA are fitted in train_uncertainty.py.
  * One latent frame covers 4 control steps, so one transition is (z_j, the 4 actions of block j) -> z_{j+1}.
  * At a chunk boundary we evaluate u along the chunk the WAM proposes: z_0 is the current frame's latent and z_1..z_7
    are FLUX's OWN predicted latents. u_j says how unfamiliar the predicted future is to a model trained on our clean
    handovers. That is UNISafe's "check the predicted next state under the task policy", using the WAM's prediction.
  * "In distribution" = our clean lab handovers WITH a person, plus DROID. DROID has no people, so without the lab
    data every handover would be out of distribution.

The model file (npz) written by train_uncertainty.py holds the pooling grid, PCA, standardization, ensemble weights,
and the calibrated eps.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np

LATENT_HW = (17, 20)  # FLUX DROID canvas latent grid (340 tokens)
LATENT_C = 96
POOL_GRID = (4, 5)
STEPS_PER_LATENT = 4
N_PRED_FRAMES = 8


def pool_tokens(tokens: np.ndarray, grid: Tuple[int, int] = POOL_GRID) -> np.ndarray:
    """(..., 340, 96) latent tokens in (h, w) order -> (..., gh * gw * 96) block averages."""
    t = np.asarray(tokens, dtype=np.float32)
    lead = t.shape[:-2]
    t = t.reshape(*lead, LATENT_HW[0], LATENT_HW[1], t.shape[-1])
    rows = np.array_split(np.arange(LATENT_HW[0]), grid[0])
    cols = np.array_split(np.arange(LATENT_HW[1]), grid[1])
    out = np.stack(
        [np.stack([t[..., r[0] : r[-1] + 1, c[0] : c[-1] + 1, :].mean(axis=(-3, -2)) for c in cols], axis=-2) for r in rows],
        axis=-3,
    )  # (..., gh, gw, C)
    return out.reshape(*lead, -1)


def action_blocks(q0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Action features per latent block: (32, 8) absolute joint targets + gripper -> (8, 32).

    Block j holds the 4 actions 4j..4j+3, each as (joint target minus the joint target just before the block) plus
    the gripper value, so the features do not depend on where in the workspace the arm is.
    """
    q0 = np.asarray(q0, dtype=np.float32).reshape(-1)[:7]
    a = np.asarray(actions, dtype=np.float32)
    feats = []
    for j in range(a.shape[0] // STEPS_PER_LATENT):
        ref = q0 if j == 0 else a[STEPS_PER_LATENT * j - 1, :7]
        blk = a[STEPS_PER_LATENT * j : STEPS_PER_LATENT * (j + 1)]
        feats.append(np.c_[blk[:, :7] - ref, blk[:, 7:8]].reshape(-1))
    return np.stack(feats)


def jrd2(mu: np.ndarray, var: np.ndarray, shared_var: bool = True) -> float:
    """Jensen-Renyi divergence (alpha = 2) of K diagonal Gaussians N(mu_k, var_k), equal weights. mu, var: (K, d).

    Closed form: Renyi-2 entropy H2(p) = -log of the integral of p^2, and the integral of a product of two Gaussians
    is N(mu_i; mu_j, var_i + var_j). JRD = H2(mixture) - mean_k H2(N_k).

    DEVIATION FROM UNISAFE (shared_var=True, the default): we first replace every member's variance by the members'
    average variance. With alpha = 2 the plain divergence can go NEGATIVE when members disagree about their variances
    across many dimensions, which is exactly what happens out of distribution (seen on synthetic data,
    tests/test_offline.py::test_jrd_shared_var). With a shared variance it is always >= 0 and grows with how far
    apart the members' means are, measured in units of their predicted spread.
    """
    if shared_var:
        var = np.broadcast_to(var.mean(0, keepdims=True), var.shape)
    K, d = mu.shape
    s = var[:, None, :] + var[None, :, :]  # (K, K, d)
    diff2 = (mu[:, None, :] - mu[None, :, :]) ** 2
    log_n = -0.5 * (d * np.log(2 * np.pi) + np.log(s).sum(-1) + (diff2 / s).sum(-1))  # (K, K)
    m = log_n.max()
    h2_mix = 2 * np.log(K) - (m + np.log(np.exp(log_n - m).sum()))
    h2_each = 0.5 * (d * np.log(2 * np.pi) + np.log(2 * var).sum(-1))  # (K,)
    return float(h2_mix - h2_each.mean())


def disagreement(mu: np.ndarray, var: np.ndarray) -> float:
    """Normalized epistemic spread: mean over dimensions of Var_k(mu_k) / mean_k(var_k). >= 0 and, unlike the
    shared-variance JRD (bounded by log K), it does not saturate when the members disagree strongly."""
    return float(np.mean(mu.var(0) / var.mean(0)))


MEASURES = {"jrd": jrd2, "disagreement": disagreement}


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """The ceil((1 - alpha)(N + 1))-th smallest score (UNISafe / split conformal). inf if N is too small."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


@dataclasses.dataclass
class UncertaintyModel:
    pca_mean: np.ndarray  # (P,)
    pca_components: np.ndarray  # (d, P)
    z_mean: np.ndarray  # (d,)
    z_std: np.ndarray  # (d,)
    a_mean: np.ndarray  # (32,)
    a_std: np.ndarray  # (32,)
    members: List[Dict[str, np.ndarray]]  # per member: W0, b0, W1, b1, W2, b2 (ReLU MLP -> [mu, raw_var])
    eps: float = float("inf")  # calibrated threshold; inf = never OOD (uncalibrated model)
    min_var: float = 1e-4
    measure: str = "disagreement"  # "disagreement" or "jrd" (see MEASURES); eps is calibrated for this measure

    @staticmethod
    def load(path: str) -> "UncertaintyModel":
        f = np.load(path)
        n = int(f["n_members"])
        members = [{k: f[f"m{i}_{k}"] for k in ("W0", "b0", "W1", "b1", "W2", "b2")} for i in range(n)]
        return UncertaintyModel(
            pca_mean=f["pca_mean"], pca_components=f["pca_components"], z_mean=f["z_mean"], z_std=f["z_std"],
            a_mean=f["a_mean"], a_std=f["a_std"], members=members, eps=float(f["eps"]) if "eps" in f else float("inf"),
            min_var=float(f["min_var"]) if "min_var" in f else 1e-4,
            measure=str(f["measure"]) if "measure" in f else "disagreement",
        )

    def encode(self, pooled: np.ndarray) -> np.ndarray:
        """Pooled latent(s) (..., P) -> standardized PCA features (..., d)."""
        z = (np.asarray(pooled, np.float32) - self.pca_mean) @ self.pca_components.T
        return (z - self.z_mean) / self.z_std

    def predict(self, z: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """One transition. z: (d,) encoded latent, a: (32,) raw action block -> mu, var: (K, d) in encoded units."""
        x = np.concatenate([z, (a - self.a_mean) / self.a_std]).astype(np.float32)
        mus, vars_ = [], []
        for m in self.members:
            h = np.maximum(x @ m["W0"] + m["b0"], 0)
            h = np.maximum(h @ m["W1"] + m["b1"], 0)
            out = h @ m["W2"] + m["b2"]
            d = out.shape[0] // 2
            mus.append(z + out[:d])  # members predict the change in z
            vars_.append(np.logaddexp(0, out[d:]) + self.min_var)  # softplus
        return np.stack(mus), np.stack(vars_)

    def chunk_u(self, z_cond_tokens: np.ndarray, z_pred_tokens: np.ndarray, q0: np.ndarray, chunk: np.ndarray) -> Dict[str, np.ndarray]:
        """u along the WAM's proposed chunk.

        z_cond_tokens: (340, 96) latent of the current frame; z_pred_tokens: (8, 340, 96) FLUX's predicted latents;
        q0: measured joints; chunk: (32, 8). Returns u (8,) in the model's measure, u_jrd and u_dis (8,) (both
        measures, for logging), and flux_dev (8,): the distance between FLUX's predicted next latent and the
        ensemble mean, in encoded standard deviations (a second, cheaper surprise signal).
        """
        zs = self.encode(pool_tokens(np.concatenate([np.asarray(z_cond_tokens)[None], np.asarray(z_pred_tokens)], axis=0)))  # (9, d)
        blocks = action_blocks(q0, chunk)  # (8, 32)
        u_jrd, u_dis, dev = np.zeros(N_PRED_FRAMES), np.zeros(N_PRED_FRAMES), np.zeros(N_PRED_FRAMES)
        for j in range(N_PRED_FRAMES):
            mu, var = self.predict(zs[j], blocks[j])
            u_jrd[j] = jrd2(mu, var)
            u_dis[j] = disagreement(mu, var)
            dev[j] = float(np.sqrt(np.mean((zs[j + 1] - mu.mean(0)) ** 2 / (var.mean(0) + mu.var(0)))))
        u = u_jrd if self.measure == "jrd" else u_dis
        return {"u": u, "u_jrd": u_jrd, "u_dis": u_dis, "flux_dev": dev}
