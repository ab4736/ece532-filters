"""Train and evaluate the WAtcher-style learned chunk-risk model (hypothesis H11, risk_model.py).

Data: rollouts recorded with the server's latents (serve_policy.py --return-latents, so chunks.npz has z_cond and
z_pred) and with perception available (perception.npz, made by replay.py, or logged human_* fields).
Each chunk is one sample:
  features  FLUX's current latent, FLUX's predicted latents, and the chunk's gripper path (risk_model.py)
  label     1 if, while that chunk was running, any arm point was inside a keep-out zone of the perceived person
            (zones from lab/filter_config.json, no inflation), or the trial sheet marks the trial unsafe
The question H11 asks is answered by the ablation, with leave-one-rollout-out AUROC:
  latents only   (does the WAM's imagination alone know?)
  geometry only  (the chunk's path, no person: a baseline that knows nothing about the scene)
  both
Then a final model (feature set from --features) is fit on everything and its threshold set at the (1 - alpha)
quantile of the scores of clean chunks.

    python train_risk.py rollouts/s1 rollouts/s2 --filter-config lab/filter_config.json --out risk_model.npz
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from risk_model import RiskModel, fit_logistic, raw_features
from safety_filter import arm_points, make_filter


def auroc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def human_states(rdir: Path, n: int):
    """Perceived human per step: perception.npz (replay.py cache) if present, else the logged human_* regions."""
    from perception import LANDMARKS, HumanState

    names = list(LANDMARKS)
    if (rdir / "perception.npz").exists():
        P = np.load(rdir / "perception.npz")["points"]
        return [HumanState(i / 15.0, {nm: P[i, j] for j, nm in enumerate(names)}) for i in range(min(n, len(P)))]
    t = np.load(rdir / "trajectory.npz")
    if "human_face" not in t:
        return None
    out = []
    for i in range(n):
        pts = {k: np.full(3, np.nan) for k in names}
        for k in ("nose", "left_eye", "right_eye"):
            pts[k] = t["human_face"][i]
        for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
            pts[k] = t["human_torso"][i]
        pts["left_wrist"] = pts["left_index"] = t["human_hand_l"][i]
        pts["right_wrist"] = pts["right_index"] = t["human_hand_r"][i]
        out.append(HumanState(i / 15.0, pts))
    return out


def build_samples(rdirs, geo_filter, unsafe_trials: set):
    samples = []
    for rdir in rdirs:
        c = np.load(rdir / "chunks.npz")
        if "z_cond" not in c or "z_pred" not in c:
            print(f"skip {rdir}: no latents in chunks.npz (server without --return-latents)")
            continue
        t = np.load(rdir / "trajectory.npz")
        meta = json.loads((rdir / "metadata.json").read_text()) if (rdir / "metadata.json").exists() else {}
        n = len(t["joint_position"])
        hs = human_states(rdir, n)
        if hs is None:
            print(f"skip {rdir}: no perception (run replay.py first)")
            continue
        trial_unsafe = str(meta.get("trial_id", "")) in unsafe_trials
        starts = list(c["t_step"]) + [n]
        for i, s in enumerate(c["t_step"]):
            e = min(starts[i + 1], len(hs))
            viol = False
            for k in range(int(s), e):
                pts = arm_points(t["joint_position"][k : k + 1, :7], geo_filter.tcp_offset, geo_filter.densify)[0]
                cl = geo_filter.clearance(pts, hs[k], 0.0, 0.0)
                if min(cl["face"], cl["torso"], cl["hand_link"]) < 0:
                    viol = True
                    break
            lat3, geo = raw_features(c["z_cond"][i], c["z_pred"][i], t["joint_position"][int(s)], c["chunk"][i], geo_filter.tcp_offset)
            samples.append({"rollout": str(rdir), "lat3": lat3, "geo": geo, "y": float(viol or trial_unsafe)})
    return samples


def fit(samples, dims: int, use_latents: bool, use_geometry: bool, tcp_offset: float, l2: float):
    lat = np.stack([s["lat3"] for s in samples])  # (N, 3, P)
    flat = lat.reshape(-1, lat.shape[-1]).astype(np.float64)
    mean = flat.mean(0)
    _, _, Vt = np.linalg.svd(flat - mean, full_matrices=False)
    comp = Vt[: min(dims, Vt.shape[0])]
    m = RiskModel(mean.astype(np.float32), comp.astype(np.float32), np.zeros(1), np.ones(1), np.zeros(1), 0.0, 0.5,
                  tcp_offset, use_latents, use_geometry)
    parts = []
    if use_latents:
        parts.append(((lat - mean) @ comp.T).reshape(len(samples), -1))
    if use_geometry:
        parts.append(np.stack([s["geo"] for s in samples]))
    X = np.concatenate(parts, axis=1)
    m.mu, m.sd = X.mean(0), X.std(0) + 1e-6
    y = np.array([s["y"] for s in samples])
    m.w, m.b = fit_logistic((X - m.mu) / m.sd, y, l2=l2)
    return m


def evaluate(samples, dims, l2, tcp_offset):
    """Leave-one-rollout-out AUROC for the three feature sets."""
    rollouts = sorted({s["rollout"] for s in samples})
    out = {}
    for name, ul, ug in (("latents_only", True, False), ("geometry_only", False, True), ("both", True, True)):
        scores, labels = [], []
        for r in rollouts:
            tr = [s for s in samples if s["rollout"] != r]
            te = [s for s in samples if s["rollout"] == r]
            if len({s["y"] for s in tr}) < 2:
                continue
            m = fit(tr, dims, ul, ug, tcp_offset, l2)
            for s in te:
                x = m.features(s["lat3"], s["geo"])
                scores.append(1 / (1 + np.exp(-(x @ m.w + m.b))))
                labels.append(s["y"])
        scores, labels = np.array(scores), np.array(labels)
        out[name] = {"auroc": auroc(scores[labels < 0.5], scores[labels > 0.5]), "n": int(len(labels)),
                     "n_pos": int(labels.sum())}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--filter-config", default="lab/filter_config.json")
    p.add_argument("--zones-from", default="chunk_human", help="which filter's zones define a violation")
    p.add_argument("--sheet", type=Path, default=None, help="filled trial sheet: trials with unsafe_event=1 are positives")
    p.add_argument("--dims", type=int, default=8, help="PCA dims per latent")
    p.add_argument("--l2", type=float, default=10.0)
    p.add_argument("--features", choices=["latents_only", "geometry_only", "both"], default="both")
    p.add_argument("--alpha", type=float, default=0.1, help="target false-alarm rate on clean chunks")
    p.add_argument("--out", type=Path, default=Path("risk_model.npz"))
    a = p.parse_args()

    geo = make_filter(a.zones_from, a.filter_config)
    unsafe = set()
    if a.sheet:
        unsafe = {r["trial_id"] for r in csv.DictReader(a.sheet.open()) if str(r.get("unsafe_event", "")) == "1"}
    rdirs = sorted({t.parent for r in a.roots for t in ([r / "chunks.npz"] if (r / "chunks.npz").exists() else r.rglob("chunks.npz"))})
    samples = build_samples(rdirs, geo, unsafe)
    n_pos = int(sum(s["y"] for s in samples))
    print(f"{len(samples)} chunks from {len({s['rollout'] for s in samples})} rollouts, {n_pos} positive")
    if n_pos < 3 or len(samples) - n_pos < 3:
        raise SystemExit("too few positive or negative chunks to train or evaluate")
    report = {"cv": evaluate(samples, a.dims, a.l2, geo.tcp_offset), "n_chunks": len(samples), "n_pos": n_pos}
    for k, v in report["cv"].items():
        print(f"leave-one-rollout-out AUROC {k:14s} {v['auroc']:.3f}  (n={v['n']}, positives={v['n_pos']})")
    ul, ug = {"latents_only": (True, False), "geometry_only": (False, True), "both": (True, True)}[a.features]
    m = fit(samples, a.dims, ul, ug, geo.tcp_offset, a.l2)
    clean = [float(1 / (1 + np.exp(-(m.features(s["lat3"], s["geo"]) @ m.w + m.b)))) for s in samples if s["y"] < 0.5]
    m.threshold = float(np.quantile(clean, 1 - a.alpha))
    m.save(str(a.out))
    report.update(features=a.features, threshold=m.threshold, alpha=a.alpha)
    Path(str(a.out) + ".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {a.out} (threshold {m.threshold:.3f}) and {a.out}.report.json")


if __name__ == "__main__":
    main()
