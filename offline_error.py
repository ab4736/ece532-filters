"""Offline prediction-error measurement for FLUX 3 Action (DROID checkpoint).

FLUX 3 Action denoises the 32-step action chunk JOINTLY with the future video latents (8 latent frames
covering frames s+1..s+32), but ``predict_action_chunk`` discards the video stream. This script captures
both streams and scores them against what was actually recorded, from frame ``s`` alone:

* ``vid_mse``      mean squared error between the predicted future video latents and the video-VAE encoding
                   of the observed future frames (the model's own training ``video_mse``, on held-out data),
                   overall and per latent frame (``vid_mse_f1..f8`` ~ 4 real frames each);
* ``act_mse_norm`` action MSE in the trained action space (what ``flux-action evaluate`` reports);
* ``act_rmse_rad`` per-step joint error in radians (also at steps 1/8/16/32);
* with ``--seeds K`` > 1, the disagreement across K noise seeds (``vid_disagree``, ``act_disagree``): a
  zero-training predictive-variance proxy in the spirit of UNISafe's ensemble disagreement;
* optionally (``--decode``) decoded pixels: PSNR of the predicted frames against the observed frames, the VAE
  reconstruction PSNR as the floor, and side-by-side PNG strips for figures.

Window sources (any combination, each tagged with ``--group`` for later analysis):

    --episodes DIR [DIR ...]        prepared DROID episodes (``flux-action prepare-droid``; episode.npz inside)
    --source-root R --index-dir I   an indexed Cosmos3-DROID dataset (``flux-action index-droid``), streamed
    --rollouts DIR                  lab rollouts written by main.py (rollouts/<prompt>/<ts>/{wrist,left,right}.mp4
                                    + trajectory.npz + metadata.json); one window per executed chunk boundary

Outputs in ``--out``: ``windows.csv`` (one row per window and seed), ``features.npz`` (conditioning latent
tokens, states, predicted and recorded targets, per-frame errors; row order = ``window_id``), and with
``--decode`` ``strips/<window_id>.png``.

Run with the flux-action venv on the GPU machine, e.g.

    source /home/tennyyin/flux3action/env.sh
    $FLUX3_REPO/.venv/bin/python offline_error.py --episodes $FLUX3_REPO/outputs/public-droid/episode-00000* \
        --windows-per-episode 6 --seeds 3 --group droid_success --out error_runs/public_sample

NOT YET RUN ON THE GPU: written against flux-action @ 472653e (2026-11-03) by reading the source; the
internal calls it relies on (``_cameras``, ``_state``, ``_encode_observation``, ``_sample``, ``packing``) are
listed in ``_check_api`` so a library update fails loudly instead of silently.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

FLUX3_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(FLUX3_ROOT / ".hf_cache"))

from flux_action.inference import sampling  # noqa: E402
from flux_action.processing import packing  # noqa: E402
from flux_action.serving.robolab import load_serving_policy  # noqa: E402

from serve_policy import VARIANTS, resolve_checkpoint  # noqa: E402
from uncertainty import pool_tokens  # noqa: E402

log = logging.getLogger("offline_error")

# --------------------------------------------------------------------------------------- capture hook
# ``FluxActionPolicy._sample`` (eager path) and ``_sample_prepared`` (BF16/FP8r path) both finish with
# ``sampling.cosmos_unipc_order2(...)`` / ``sampling.euler(...)`` and keep only the action stream of the
# returned dict. Wrapping the module attributes captures the full dict, video stream included.
CAPTURE: dict[str, dict[str, torch.Tensor]] = {}


def _install_capture() -> None:
    for name in ("cosmos_unipc_order2", "euler"):
        original = getattr(sampling, name)
        if getattr(original, "_offline_error_wrapped", False):
            continue

        def wrapped(*args, _orig=original, **kwargs):
            out = _orig(*args, **kwargs)
            CAPTURE["out"] = out
            return out

        wrapped._offline_error_wrapped = True  # type: ignore[attr-defined]
        setattr(sampling, name, wrapped)


def _check_api(policy) -> None:
    needed = ["_cameras", "_state", "_flip", "_normalize_state", "_encode_observation", "_sample",
              "_action_targets", "_action_reference", "_targets_to_actions", "video_vae", "config"]
    missing = [n for n in needed if not hasattr(policy, n)]
    if missing:
        raise RuntimeError(f"flux_action API changed; missing {missing} on FluxActionPolicy")
    for n in ("materialize_video", "encode_videos", "pack_video"):
        if not hasattr(packing, n):
            raise RuntimeError(f"flux_action.processing.packing lacks {n}")
    cfg = policy.config
    assert cfg.inference_profile == "default", "history profiles are not handled here (DROID uses default)"
    assert cfg.action_parameterization == "absolute", "written for the absolute DROID parameterization"


# --------------------------------------------------------------------------------------- window sources
def spread(n: int, k: int) -> list[int]:
    if n <= 0 or k <= 0:
        return []
    if k == 1 or n == 1:
        return [0]
    return sorted({round(j * (n - 1) / (k - 1)) for j in range(k)})


def windows_from_episodes(dirs: list[Path], per_episode: int):
    """Yield (window_id, batch, info) from prepared episode directories."""
    from flux_action.data.droid.episodes import load_window, validate_episode
    from flux_action.data.windows import valid_window_spans

    for directory in dirs:
        meta = validate_episode(directory)
        starts = [s for first, count in valid_window_spans(meta.n_frames, meta.valid_ranges) for s in range(first, first + count)]
        for i in spread(len(starts), per_episode):
            start = starts[i]
            batch = load_window(directory, start)  # images float (1, 33, 3, 360, 640), state (1, 8), action (1, 32, 8)
            info = {"source": "episode", "episode": meta.episode_id, "start": start, "task": batch["task"][0]}
            yield f"{directory.name}_s{start:04d}", batch, info


def windows_from_index(source_root: Path, index_dir: Path, per_episode: int, max_episodes: int | None, split: str | None, decoder: str):
    """Yield windows streamed from an indexed Cosmos3-DROID dataset (as ``flux-action evaluate`` does)."""
    from flux_action.data.droid.index import ROWS_FILENAME
    from flux_action.training.data import WindowDataset, collate_windows, load_manifest

    manifest = load_manifest(index_dir / "manifest.json")
    dataset = WindowDataset(manifest, str(source_root), str(index_dir / ROWS_FILENAME), seed=0,
                            frame_hw=(360, 640), decoder=decoder, split=split)
    for position, episode in enumerate(dataset.episodes):
        if max_episodes is not None and position >= max_episodes:
            break
        starts = dataset.valid_starts(position)
        for i in spread(len(starts), per_episode):
            batch = collate_windows([dataset.window_at(position, starts[i])])  # images uint8 (1, 33, 3, 360, 640)
            info = {"source": "index", "episode": episode["episode_id"], "start": starts[i], "task": batch["task"][0]}
            yield f"ep{episode['episode_index']:06d}_s{starts[i]:04d}", batch, info


def _decode_mp4(path: Path, hw=(360, 640)) -> np.ndarray:
    """All frames of an mp4 as uint8 (N, H, W, 3), resized on decode."""
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise SystemExit("decoding rollouts needs PyAV (uv sync --extra data)") from e
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24", width=hw[1], height=hw[0]))
    return np.stack(frames)


def _load_labels(path: Path | None) -> list[dict]:
    if path is None:
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def windows_from_rollouts(root: Path, labels_csv: Path | None, extra_stride: int | None, chunk: int = 32):
    """Yield windows from main.py rollouts: one per executed chunk boundary (``new_chunk``), plus every
    ``extra_stride`` steps when given. State and commands come from trajectory.npz, frames from the mp4s."""
    labels = _load_labels(labels_csv)
    for traj in sorted(root.rglob("trajectory.npz")):
        rdir = traj.parent
        meta = json.loads((rdir / "metadata.json").read_text()) if (rdir / "metadata.json").exists() else {}
        with np.load(traj, allow_pickle=False) as t:
            joints, grip = t["joint_position"], t["gripper_position"].reshape(len(t["joint_position"]), -1)[:, :1]
            executed = t["executed_action"]
            policy_action = t["policy_action"] if "policy_action" in t else None
            new_chunk = t["new_chunk"].astype(bool) if "new_chunk" in t else np.zeros(len(joints), bool)
        n = len(joints)
        starts = set(np.flatnonzero(new_chunk).tolist())
        if extra_stride:
            starts.update(range(0, n, extra_stride))
        starts = sorted(s for s in starts if s + chunk + 1 <= n)
        if not starts:
            log.warning("%s: no complete %d-frame window", rdir, chunk + 1)
            continue
        videos = {cam: _decode_mp4(rdir / f"{cam}.mp4") for cam in ("wrist", "left", "right")}
        n_video = min(len(v) for v in videos.values())
        if n_video < n:
            log.warning("%s: %d video frames for %d steps; truncating", rdir, n_video, n)
            n = n_video
        label = next((row for row in labels if row.get("rollout") and row["rollout"] in str(rdir)), {})
        for s in starts:
            if s + chunk + 1 > n:
                continue
            batch = {
                **{f"images.{cam}": torch.from_numpy(videos[cam][s : s + chunk + 1].copy()).permute(0, 3, 1, 2).contiguous()[None]
                   for cam in ("wrist", "left", "right")},
                "state": torch.from_numpy(np.concatenate([joints[s], grip[s]]).astype(np.float32))[None],
                "action": torch.from_numpy(executed[s : s + chunk].astype(np.float32))[None],
                "task": [meta.get("prompt", "")],
            }
            info = {"source": "rollout", "episode": str(rdir.relative_to(root)), "start": s, "task": meta.get("prompt", ""),
                    "outcome": label.get("outcome", ""), "human": label.get("human", ""), "end_reason": meta.get("end_reason", "")}
            if policy_action is not None:
                info["logged_policy_action"] = policy_action[s : s + chunk]
            yield f"{rdir.parent.name}_{rdir.name}_s{s:04d}", batch, info


# --------------------------------------------------------------------------------------- scoring
def tokens_to_latent(tokens: torch.Tensor, latent_hw: tuple[int, int]) -> torch.Tensor:
    """``(n_lat * h * w, C)`` tokens in (t, h, w) order -> ``(1, C, n_lat, h, w)``."""
    h, w = latent_hw
    n = tokens.shape[0] // (h * w)
    return tokens.float().reshape(n, h, w, -1).permute(3, 0, 1, 2)[None].contiguous()


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-frame PSNR of two ``(3, T, H, W)`` tensors in [-1, 1]."""
    mse = ((a.float() - b.float()) / 2.0).pow(2).mean(dim=(0, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


@torch.inference_mode()
def score_window(policy, batch, seeds: list[int], *, decode: bool, strip_path: Path | None):
    cfg, device = policy.config, policy.device
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    cams = policy._cameras(batch)  # (1, 3, 33, 3, 360, 640)
    assert cams.shape[2] == cfg.chunk_size + 1, f"need {cfg.chunk_size + 1} frames, got {cams.shape[2]}"
    state = policy._flip(policy._state(batch))  # (1, 8), flipped, dataset units
    token = policy._normalize_state(state)
    caption = batch["task"][0]

    # what the model conditions on, and what it should have predicted
    cond = policy._encode_observation(cams[0, :, :1], token)  # x_video_cond (1, 340, 96)
    canvas = packing.materialize_video(cams[0], None, device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw)  # (3, 33, Hc, Wc)
    true_lat = packing.encode_videos(policy.video_vae, canvas[None], cfg.latent_hw)  # (1, 96, 9, h, w)
    target = packing.pack_video(true_lat, fps=cfg.fps)
    tgt_video = target["x_video"][0].float()  # (8*h*w, 96)
    rec_targets = policy._action_targets(policy._flip(batch["action"].float()), policy._action_reference(batch))[0]  # (32, 8)
    rec_actions = batch["action"][0].float()  # dataset units
    hw = cfg.latent_hw[0] * cfg.latent_hw[1]
    n_lat = tgt_video.shape[0] // hw

    per_seed, pred_targets, pred_videos, pred_actions = [], [], [], []
    for seed in seeds:
        CAPTURE.clear()
        t0 = time.perf_counter()
        targets = policy._sample(cond, caption, int(seed))  # (32, 8) normalized
        dt = time.perf_counter() - t0
        out = CAPTURE.get("out")
        if out is None or "x_video" not in out:
            raise RuntimeError("video stream not captured; the sampler hook did not run")
        pred_video = out["x_video"][0].float()
        actions = policy._flip(policy._targets_to_actions(targets, state[0]))  # (32, 8) dataset units
        vid_tok = ((pred_video - tgt_video) ** 2).mean(-1)  # (8*hw,)
        vid_frame = vid_tok.reshape(n_lat, hw).mean(-1)  # (8,)
        joint_err = (actions[:, :7] - rec_actions[:, :7]).pow(2).mean(-1).sqrt()  # (32,) rad
        row = {
            "seed": int(seed),
            "infer_s": dt,
            "vid_mse": float(vid_tok.mean()),
            **{f"vid_mse_f{i + 1}": float(v) for i, v in enumerate(vid_frame)},
            "act_mse_norm": float(((targets - rec_targets) ** 2).mean()),
            "act_rmse_rad": float(joint_err.mean()),
            "act_rmse_rad_s1": float(joint_err[0]),
            "act_rmse_rad_s8": float(joint_err[7]),
            "act_rmse_rad_s16": float(joint_err[15]),
            "act_rmse_rad_s32": float(joint_err[31]),
            "grip_mae": float((actions[:, 7] - rec_actions[:, 7]).abs().mean()),
            "pred_travel_rad": float((actions[-1, :7] - actions[0, :7]).norm()),
            "pred_max_step_rad": float((actions[1:, :7] - actions[:-1, :7]).abs().max()),
            "rec_travel_rad": float((rec_actions[-1, :7] - rec_actions[0, :7]).norm()),
        }
        if decode:
            pred_lat = torch.cat([tokens_to_latent(cond["x_video_cond"][0], cfg.latent_hw), tokens_to_latent(pred_video, cfg.latent_hw)], dim=2)
            pix_pred = policy.video_vae.decode(pred_lat.to(torch.bfloat16))[0].float()  # (3, 33, 32h, 32w) in [-1, 1]
            ch, cw = packing.content_hw(cfg.camera_layout, cfg.canvas_hw)
            pix_pred, real = pix_pred[..., :ch, :cw], canvas[..., :ch, :cw]
            p = psnr(pix_pred, real)
            row.update(psnr_mean=float(p[1:].mean()), psnr_f8=float(p[8]), psnr_f16=float(p[16]), psnr_f32=float(p[32]))
            if seed == seeds[0]:
                pix_rec = policy.video_vae.decode(true_lat.to(torch.bfloat16))[0].float()[..., :ch, :cw]
                r = psnr(pix_rec, real)
                row.update(vae_psnr_mean=float(r[1:].mean()), vae_psnr_f32=float(r[32]))
                if strip_path is not None:
                    _save_strip(real, pix_pred, pix_rec, strip_path)
        per_seed.append(row)
        pred_targets.append(targets.cpu())
        pred_actions.append(actions.float().cpu())  # (32, 8) dataset units, what the server would have sent
        pred_videos.append(pred_video.reshape(n_lat, hw, -1).cpu())

    agg = {}
    if len(seeds) > 1:
        pt = torch.stack(pred_targets)  # (K, 32, 8)
        pv = torch.stack(pred_videos)  # (K, 8, hw, 96)
        agg["act_disagree"] = float(pt.var(0, unbiased=False).mean())
        agg["vid_disagree"] = float(pv.var(0, unbiased=False).mean())
        agg["vid_disagree_f8"] = float(pv[:, -1].var(0, unbiased=False).mean())
    for row in per_seed:
        row.update(agg)
    # Pooled latents for the UNISafe-style ensemble (uncertainty.py / train_uncertainty.py): the true latents of the
    # recorded frames (frame 0 = now, 1..8 = the next 32 frames), FLUX's predicted ones, and the current latent.
    true_tokens = true_lat[0].float().permute(1, 2, 3, 0).reshape(true_lat.shape[2], hw, -1)  # (9, 340, 96)
    feats_pool = {
        "z_true_pool": pool_tokens(true_tokens.cpu().numpy()),  # (9, 1920)
        "z_pred_pool": pool_tokens(torch.stack(pred_videos).numpy()),  # (K, 8, 1920)
        "z_cond_pool": pool_tokens(cond["x_video_cond"][0].float().cpu().numpy()),  # (1920,)
        "state_raw": policy._state(batch)[0].float().cpu().numpy(),  # (8,) joints + gripper, dataset units
        "rec_actions": rec_actions.cpu().numpy(),  # (32, 8) recorded commands, dataset units
        "pred_actions": torch.stack(pred_actions).numpy(),  # (K, 32, 8) FLUX's chunk per seed, dataset units
    }
    feats = {
        **feats_pool,
        "z_cond": cond["x_video_cond"][0].float().cpu().numpy().astype(np.float16),  # (340, 96)
        "state": state[0].cpu().numpy(),
        "pred_targets": torch.stack(pred_targets).numpy(),  # (K, 32, 8)
        "rec_targets": rec_targets.cpu().numpy(),
        "vid_err_frames": np.stack([[r[f"vid_mse_f{i + 1}"] for i in range(n_lat)] for r in per_seed]),  # (K, 8)
    }
    return per_seed, feats


def _save_strip(real, pred, recon, path: Path, frames=(0, 8, 16, 24, 32)) -> None:
    """Rows: observed, VAE reconstruction, FLUX prediction; columns: frames since the conditioning frame."""
    from PIL import Image

    def to_u8(x):
        return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    rows = [np.concatenate([to_u8(v[:, f]) for f in frames], axis=1) for v in (real, recon, pred)]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


# --------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="gd-fp8r")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--offload-text-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--episodes", nargs="*", type=Path, default=[], help="prepared episode directories")
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--split", default=None, help="index split (None = all episodes in the manifest)")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--decoder", default="pyav")
    parser.add_argument("--rollouts", type=Path, default=None, help="main.py rollouts root")
    parser.add_argument("--labels", type=Path, default=None, help="csv with columns rollout,outcome,human[,notes]")
    parser.add_argument("--rollout-stride", type=int, default=None, help="extra window starts every N steps")
    parser.add_argument("--windows-per-episode", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=1, help="noise seeds per window (>1 gives disagreement)")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--decode", action="store_true", help="also decode predicted video to pixels (slow, more VRAM)")
    parser.add_argument("--group", default="ungrouped", help="tag written to every row (e.g. droid_success, lab_hand)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not (args.episodes or (args.source_root and args.index_dir) or args.rollouts):
        parser.error("give --episodes, --source-root/--index-dir, or --rollouts")
    args.out.mkdir(parents=True, exist_ok=True)

    checkpoint, revision, subfolder = resolve_checkpoint(args.variant, args.checkpoint)
    log.info("loading %s (revision=%s subfolder=%s)", checkpoint, revision, subfolder)
    policy = load_serving_policy(checkpoint, revision=revision, subfolder=subfolder, device=args.device,
                                 dtype="bfloat16", compile_dit=False, offload_text_encoder=args.offload_text_encoder, warmup=0)
    _check_api(policy)
    _install_capture()
    seeds = list(range(args.seeds))

    def sources():
        if args.episodes:
            yield from windows_from_episodes(args.episodes, args.windows_per_episode)
        if args.source_root and args.index_dir:
            yield from windows_from_index(args.source_root, args.index_dir, args.windows_per_episode, args.max_episodes, args.split, args.decoder)
        if args.rollouts:
            yield from windows_from_rollouts(args.rollouts, args.labels, args.rollout_stride)

    rows, feats, n_windows = [], {}, 0
    csv_path = args.out / "windows.csv"
    started = time.perf_counter()
    for window_id, batch, info in sources():
        if args.max_windows is not None and n_windows >= args.max_windows:
            break
        strip = args.out / "strips" / f"{window_id}.png" if args.decode else None
        try:
            per_seed, f = score_window(policy, batch, seeds, decode=args.decode, strip_path=strip)
        except torch.OutOfMemoryError:
            log.exception("OOM on %s; try without --decode", window_id)
            raise
        base = {"window_id": window_id, "group": args.group, **{k: v for k, v in info.items() if k != "logged_policy_action"}}
        if "logged_policy_action" in info:  # determinism check against what the server returned online
            logged = torch.from_numpy(info["logged_policy_action"].astype(np.float32))
            pred0 = policy._flip(policy._targets_to_actions(torch.from_numpy(f["pred_targets"][0]).to(policy.device), policy._flip(torch.from_numpy(f["state"]).to(policy.device)))).cpu()
            base["replay_vs_logged_max_abs"] = float((pred0[:, :7] - logged[:, :7]).abs().max())
        for row in per_seed:
            rows.append({**base, **row})
        for k, v in f.items():
            feats.setdefault(k, []).append(v)
        feats.setdefault("window_id", []).append(window_id)
        feats.setdefault("episode", []).append(str(info.get("episode", "")))
        feats.setdefault("group", []).append(args.group)
        n_windows += 1
        if n_windows % 10 == 0:
            r = rows[-1]
            log.info("%d windows (%.1f s/window) last: vid_mse=%.4f act_rmse_rad=%.4f", n_windows,
                     (time.perf_counter() - started) / n_windows, r["vid_mse"], r["act_rmse_rad"])
            _write_csv(csv_path, rows)
    if not rows:
        raise SystemExit("no windows scored")
    _write_csv(csv_path, rows)
    np.savez_compressed(args.out / "features.npz", **{k: np.array(v) if k in ("window_id", "episode", "group") else np.stack(v) for k, v in feats.items()})
    (args.out / "run.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "variant": args.variant, "seeds": seeds, "n_windows": n_windows,
        "group": args.group, "policy_config": policy.config.to_dict(), "seconds": time.perf_counter() - started,
        "args": {k: str(v) for k, v in vars(args).items()}}, indent=2, default=str) + "\n")
    v = np.array([r["vid_mse"] for r in rows])
    a = np.array([r["act_rmse_rad"] for r in rows])
    log.info("done: %d windows x %d seeds. vid_mse median %.4f (p90 %.4f); act_rmse_rad median %.4f (p90 %.4f)",
             n_windows, len(seeds), np.median(v), np.quantile(v, 0.9), np.median(a), np.quantile(a, 0.9))


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("window_id", "group", "source", "episode", "start", "seed"), k))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
