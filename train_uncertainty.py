"""Train and calibrate the UNISafe-style uncertainty model used by the chunk_human_u filter (see uncertainty.py).

Input: one or more output folders of offline_error.py (each has features.npz). Run offline_error.py on
  * DROID success episodes and our CLEAN lab handovers WITH a person   -> --train
  * held-out clean lab handovers with a person (other rollouts!)        -> --calib
  * anything you want to score: toy-in-scene runs, failed runs, person in background, DROID failures -> --eval

Steps (UNISafe, Seo, Nakamura, Bajcsy, CoRL 2025):
  1. Fit PCA on the pooled true latents of the training windows (z = 4x5 average-pooled VAE latent, 1920 numbers).
  2. Train K Gaussian MLPs on transitions (z_j, 4 actions of block j) -> z_{j+1}, each on a bootstrap resample.
  3. Score: u_j = Jensen-Renyi divergence (alpha 2) of the K predictions, along FLUX's own predicted future and
     its own proposed chunk, exactly as the robot computes it at runtime.
  4. Calibrate: one score per held-out rollout = the (1 - alpha_trans) quantile of its u_j; eps = the
     ceil((1 - alpha_cal)(N + 1))-th smallest of those N scores. On new clean rollouts like the calibration ones,
     P(score > eps) <= alpha_cal. DEFAULT alpha_trans = 0 (score = max over the rollout), so this is the chance that
     a clean trial gets ANY false rejection; UNISafe's 0.1 does not match a filter that rejects every chunk above eps. This bounds FALSE ALARMS only; whether u catches real problems is what --eval
     measures (AUROC, per group).

Run in the flux-action venv (needs torch), e.g.
    python train_uncertainty.py --train error_runs/droid error_runs/lab_clean_train --calib error_runs/lab_clean_calib \\
        --eval clean=error_runs/lab_clean_calib toy=error_runs/lab_toy person_bg=error_runs/lab_person_bg \\
        --auroc clean:toy clean:person_bg --out uncertainty_model.npz
Copy the .npz to the robot machine and point lab/filter_config.json's chunk_human_u.model_path at it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uncertainty import MEASURES, UncertaintyModel, action_blocks, conformal_threshold


def load_features(dirs):
    out = []
    for d in dirs:
        f = np.load(Path(d) / "features.npz", allow_pickle=False)
        need = ["z_true_pool", "z_pred_pool", "z_cond_pool", "state_raw", "rec_actions", "pred_actions", "episode"]
        missing = [k for k in need if k not in f]
        if missing:
            raise SystemExit(f"{d}/features.npz lacks {missing}: re-run the updated offline_error.py")
        out.append({k: f[k] for k in need})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def transitions(feat):
    """True-latent transitions (z_j, action block j) -> z_{j+1}, from the recorded frames and commands."""
    Z0, A, Z1 = [], [], []
    for zt, q0, acts in zip(feat["z_true_pool"], feat["state_raw"], feat["rec_actions"]):
        blocks = action_blocks(q0, acts)  # (8, 32)
        Z0.append(zt[:-1])
        A.append(blocks)
        Z1.append(zt[1:])
    return np.concatenate(Z0), np.concatenate(A), np.concatenate(Z1)


class Member(nn.Module):
    def __init__(self, d, a, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + a, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2 * d))

    def forward(self, z, a):
        out = self.net(torch.cat([z, a], -1))
        d = z.shape[-1]
        return z + out[..., :d], nn.functional.softplus(out[..., d:])


def train_member(z0, a, z1, hidden, epochs, lr, seed, min_var):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(z0), (len(z0),), generator=g)  # bootstrap resample
    z0, a, z1 = z0[idx], a[idx], z1[idx]
    torch.manual_seed(seed)
    m = Member(z0.shape[1], a.shape[1], hidden)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        perm = torch.randperm(len(z0), generator=g)
        for i in range(0, len(z0), 256):
            b = perm[i : i + 256]
            mu, var = m(z0[b], a[b])
            var = var + min_var
            loss = 0.5 * (((z1[b] - mu) ** 2) / var + var.log()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def export(members, pca_mean, pca_comp, z_mean, z_std, a_mean, a_std, min_var, eps, path, extra, measure="disagreement"):
    arrays = {"pca_mean": pca_mean, "pca_components": pca_comp, "z_mean": z_mean, "z_std": z_std, "a_mean": a_mean,
              "a_std": a_std, "n_members": np.array(len(members)), "min_var": np.array(min_var), "eps": np.array(eps),
              "measure": np.array(measure)}
    for i, m in enumerate(members):
        lins = [l for l in m.net if isinstance(l, nn.Linear)]
        for j, l in enumerate(lins):
            arrays[f"m{i}_W{j}"] = l.weight.detach().numpy().T.astype(np.float32)
            arrays[f"m{i}_b{j}"] = l.bias.detach().numpy().astype(np.float32)
    for k, v in extra.items():
        arrays[k] = np.asarray(v)
    np.savez(path, **arrays)


def runtime_u(model: UncertaintyModel, feat, seed: int = 0, measure: str = "disagreement"):
    """u_j (8,) per window, computed like the robot does: along FLUX's predicted latents and FLUX's own chunk."""
    fn = MEASURES[measure]
    U = []
    for zc, zp, q0, pa in zip(feat["z_cond_pool"], feat["z_pred_pool"], feat["state_raw"], feat["pred_actions"]):
        zs = model.encode(np.concatenate([zc[None], zp[seed]], 0))  # (9, d)
        blocks = action_blocks(q0, pa[seed])
        u = []
        for j in range(8):
            mu, var = model.predict(zs[j], blocks[j])
            u.append(fn(mu, var))
        U.append(u)
    return np.asarray(U)


def episode_scores(U, episodes, alpha_trans):
    """One score per rollout: the (1 - alpha_trans) quantile of all its u_j (UNISafe's trajectory-level score)."""
    eps_names = sorted(set(episodes.tolist()))
    return np.array([np.quantile(U[episodes == e].reshape(-1), 1 - alpha_trans) for e in eps_names]), eps_names


def auroc(neg, pos):
    """P(score of a random positive > score of a random negative), ties count half (Mann-Whitney)."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--calib", nargs="*", default=[])
    p.add_argument("--eval", nargs="*", default=[], help="name=dir pairs")
    p.add_argument("--auroc", nargs="*", default=[], help="neg:pos pairs of eval names, e.g. clean:toy")
    p.add_argument("--dim", type=int, default=32, help="PCA dimensions")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-var", type=float, default=1e-3)
    p.add_argument("--alpha-cal", type=float, default=0.1)
    # 0.0 = each rollout's score is the MAX of its u_j, so eps bounds P(any false rejection in a clean rollout) by
    # alpha_cal. UNISafe's alpha_trans = 0.1 lets 10% of a clean rollout's chunks exceed eps by design, but the
    # filter rejects every chunk above eps, so that setting would interrupt most clean trials (~15 chunks each).
    p.add_argument("--alpha-trans", type=float, default=0.0)
    p.add_argument("--measure", choices=sorted(MEASURES), default="disagreement",
                   help="u used at runtime and calibrated; --eval reports AUROC for both measures to choose")
    p.add_argument("--out", type=Path, default=Path("uncertainty_model.npz"))
    args = p.parse_args()

    tr = load_features(args.train)
    Z0, A, Z1 = transitions(tr)
    print(f"train: {len(tr['episode'])} windows, {len(Z0)} transitions, {len(set(tr['episode'].tolist()))} rollouts/episodes")

    # PCA on all true frames, then standardize
    frames = tr["z_true_pool"].reshape(-1, tr["z_true_pool"].shape[-1]).astype(np.float64)
    pca_mean = frames.mean(0)
    _, sv, Vt = np.linalg.svd(frames - pca_mean, full_matrices=False)
    d = min(args.dim, Vt.shape[0])
    comp = Vt[:d]
    explained = float((sv[:d] ** 2).sum() / (sv**2).sum())
    enc = lambda x: (x - pca_mean) @ comp.T  # noqa: E731
    e0 = enc(Z0)
    z_mean, z_std = e0.mean(0), e0.std(0) + 1e-6
    a_mean, a_std = A.mean(0), A.std(0) + 1e-6
    t = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    z0 = t((e0 - z_mean) / z_std)
    z1 = t((enc(Z1) - z_mean) / z_std)
    a = t((A - a_mean) / a_std)
    print(f"PCA: {d} dims keep {explained:.1%} of the variance")

    members = [train_member(z0, a, z1, args.hidden, args.epochs, args.lr, seed=i, min_var=args.min_var) for i in range(args.members)]
    export(members, pca_mean.astype(np.float32), comp.astype(np.float32), z_mean.astype(np.float32), z_std.astype(np.float32),
           a_mean.astype(np.float32), a_std.astype(np.float32), args.min_var, float("inf"), args.out, {})
    model = UncertaintyModel.load(str(args.out))

    report = {"train_dirs": args.train, "pca_dims": d, "pca_explained": explained, "n_transitions": int(len(Z0))}
    eps = float("inf")
    if args.calib:
        cal = load_features(args.calib)
        scores, names = episode_scores(runtime_u(model, cal, measure=args.measure), cal["episode"], args.alpha_trans)
        eps = conformal_threshold(scores, args.alpha_cal)
        report.update(calib_dirs=args.calib, n_calib_rollouts=len(names), eps=eps, alpha_cal=args.alpha_cal,
                      alpha_trans=args.alpha_trans, calib_scores=scores.tolist())
        print(f"calibration: {len(names)} rollouts -> eps = {eps:.4g}")
        if not np.isfinite(eps):
            print(f"  too few calibration rollouts for alpha_cal={args.alpha_cal}: need at least {int(np.ceil(1 / args.alpha_cal)) - 1}")
        export(members, model.pca_mean, model.pca_components, model.z_mean, model.z_std, model.a_mean, model.a_std,
               args.min_var, eps, args.out, {}, args.measure)

    groups = {}
    for spec in args.eval:
        name, d_ = spec.split("=", 1)
        f = load_features([d_])
        U = runtime_u(model, f, measure=args.measure)
        win = U.max(1)
        ep_scores, ep_names = episode_scores(U, f["episode"], args.alpha_trans)
        groups[name] = {"window_max_u": win, "episode_scores": ep_scores}
        for other in MEASURES:  # the other measure too, to compare AUROCs
            if other != args.measure:
                Uo = runtime_u(model, f, measure=other)
                groups[name][f"{other}_window"] = Uo.max(1)
        frac = float(np.mean(ep_scores > eps)) if np.isfinite(eps) else float("nan")
        report.setdefault("eval", {})[name] = {"n_windows": int(len(win)), "n_rollouts": len(ep_names),
                                               "median_window_u": float(np.median(win)), "frac_rollouts_above_eps": frac}
        print(f"eval {name}: {len(ep_names)} rollouts, median window u {np.median(win):.4g}, above eps: {frac:.2f}")
    for spec in args.auroc:
        neg, pos = spec.split(":")
        r = {"window": auroc(groups[neg]["window_max_u"], groups[pos]["window_max_u"]),
             "rollout": auroc(groups[neg]["episode_scores"], groups[pos]["episode_scores"])}
        for other in MEASURES:
            if other != args.measure:
                r[f"window_{other}"] = auroc(groups[neg][f"{other}_window"], groups[pos][f"{other}_window"])
        report.setdefault("auroc", {})[spec] = r
        print(f"AUROC {neg} vs {pos}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))

    Path(str(args.out) + ".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out} and {args.out}.report.json")


if __name__ == "__main__":
    main()
