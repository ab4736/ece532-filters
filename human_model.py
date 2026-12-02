"""Confidence-aware hand prediction for F3 (after Fisac et al., RSS 2018, "Probabilistically safe robot planning
with confidence-based human predictions").

Model. The person's hand is "noisily rational" about a goal g: at each step (dt = 1/15 s) it picks one of M moves
(stay, or 26 directions at speed v), with probability

    P(u | x, beta)  proportional to  exp(beta * Q(x, u)),    Q(x, u) = -|| x + u dt - g ||   (meters)

For a handover the expected behavior is to hold the hand out and keep it there, so g is the hand's own recent
position (a slow moving average, so the person may reposition slowly). beta (1/m) says how well the model explains
the person: large beta = the hand behaves as expected, beta = 0 = any move is equally likely (worst case).

Confidence. beta is not fixed: we keep a posterior over a grid of beta values and update it with Bayes' rule from
each observed hand displacement (with Gaussian perception noise sigma). If the hand moves in ways the model does
not expect (pulling back, reaching for the arm), the posterior moves to small beta and the predicted set widens.
A small mixing with the prior lets confidence recover.

Prediction. Sample particles: each draws a beta from the posterior, then rolls the hand forward with the model.
At each horizon step we report a ball: the particles' mean and the radius containing `coverage` of them, plus sigma.
That ball replaces F2's worst-case ball (radius v_human * t) for the hand. The face and torso stay worst case.

Python 3.9 compatible, numpy only.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import numpy as np

DT = 1.0 / 15.0


def _moves() -> np.ndarray:
    d = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(n > 0, d / np.maximum(n, 1e-9), 0.0)  # (27, 3): unit directions + one zero "stay" move


MOVES = _moves()


@dataclasses.dataclass
class HandModelConfig:
    speed: float = 0.5  # m/s of a move (same as F2's v_human, so beta = 0 is about as wide as F2's ball)
    betas: Tuple[float, ...] = (0.0, 10.0, 30.0, 100.0, 300.0)  # 1/m, the grid the posterior lives on
    sigma: float = 0.015  # m, perception noise on one displacement
    forget: float = 0.05  # mix this much of the prior back in every update, so confidence can recover
    goal_tau: float = 2.0  # s, time constant of the moving-average goal
    coverage: float = 0.95  # fraction of particles inside the predicted ball
    n_particles: int = 256
    seed: int = 0
    move_scales: Tuple[float, ...] = (1.0,)  # move sizes as fractions of speed * DT (H3c adds 0.25: finer moves)


class HandPredictor:
    def __init__(self, cfg: HandModelConfig = HandModelConfig()):
        self.cfg = cfg
        self.betas = np.asarray(cfg.betas, dtype=np.float64)
        self.prior = np.full(len(self.betas), 1.0 / len(self.betas))
        dirs = MOVES[np.linalg.norm(MOVES, axis=1) > 0]
        # displacement of every move over one step (m): "stay" once, then each direction at each move size
        self.moves = np.concatenate([np.zeros((1, 3))] + [dirs * s * cfg.speed * DT for s in cfg.move_scales])
        self.reset()

    def reset(self) -> None:
        self.posterior = self.prior.copy()
        self.x: Optional[np.ndarray] = None
        self.goal: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(self.cfg.seed)

    def action_probs(self, x: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """(B, M): P(move | x, beta) for every beta on the grid."""
        q = -np.linalg.norm(x[None, :] + self.moves - goal[None, :], axis=1)  # (M,)
        logits = self.betas[:, None] * (q - q.max())[None, :]
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)

    def update(self, x_new: np.ndarray) -> None:
        """Bayes update of P(beta) from the move between the previous and the new hand position."""
        x_new = np.asarray(x_new, dtype=np.float64)
        if not np.all(np.isfinite(x_new)):
            return  # a missing hand gives no evidence; F3 treats a missing hand as unsafe anyway
        if self.x is None:
            self.x, self.goal = x_new.copy(), x_new.copy()
            return
        disp = x_new - self.x
        probs = self.action_probs(self.x, self.goal)  # (B, M)
        moves = self.moves
        s2 = self.cfg.sigma ** 2
        # likelihood of the observed displacement under each move, with Gaussian perception noise
        lik_move = np.exp(-np.sum((disp[None, :] - moves) ** 2, axis=1) / (2 * s2))  # (M,)
        lik = probs @ lik_move + 1e-12  # (B,)
        post = self.posterior * lik
        post /= post.sum()
        self.posterior = (1 - self.cfg.forget) * post + self.cfg.forget * self.prior
        a = DT / self.cfg.goal_tau
        self.goal = (1 - a) * self.goal + a * x_new
        self.x = x_new.copy()

    @property
    def beta_mean(self) -> float:
        return float(self.posterior @ self.betas)

    def predict(self, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
        """Balls for steps 1..horizon: centers (H, 3) and radii (H,). Needs at least one update."""
        if self.x is None:
            raise RuntimeError("no hand observation yet")
        n = self.cfg.n_particles
        beta_idx = self._rng.choice(len(self.betas), size=n, p=self.posterior)
        pos = np.repeat(self.x[None, :], n, axis=0)
        centers, radii = np.zeros((horizon, 3)), np.zeros(horizon)
        for t in range(horizon):
            # per-particle move probabilities (vectorized over particles)
            q = -np.linalg.norm(pos[:, None, :] + self.moves[None] - self.goal[None, None, :], axis=2)  # (n, M)
            logits = self.betas[beta_idx][:, None] * (q - q.max(1, keepdims=True))
            p = np.exp(logits)
            p /= p.sum(1, keepdims=True)
            cum = np.cumsum(p, axis=1)
            pick = (self._rng.random(n)[:, None] > cum).sum(1)
            pos = pos + self.moves[np.minimum(pick, len(self.moves) - 1)]
            c = pos.mean(0)
            centers[t] = c
            radii[t] = np.quantile(np.linalg.norm(pos - c, axis=1), self.cfg.coverage) + self.cfg.sigma
        return centers, radii


def worst_case_radius(steps: np.ndarray, speed: float) -> np.ndarray:
    """F2's ball for comparison: the hand may move straight toward the arm at `speed`."""
    return speed * DT * np.asarray(steps, dtype=np.float64)


def summarize(pred: HandPredictor, horizons: List[int]) -> dict:
    _, r = pred.predict(max(horizons))
    return {**{f"r_{h}": float(r[h - 1]) for h in horizons}, "beta_mean": pred.beta_mean}
