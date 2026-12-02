"""Replay safety filters offline on recorded rollouts: what WOULD each filter have done, and when?

For each rollout folder written by main.py (trajectory.npz, chunks.npz, metadata.json, left.mp4, right.mp4):
  1. Run perception on the recorded exterior videos (cached in <rollout>/perception.npz), using the calibration in
     the rollout's metadata.json or --calibration-json (the midterm rollouts have none: use one from S1, valid only
     if the exterior cameras have not moved since).
  2. Step through the log and call each filter exactly as main.py does in flag mode (on_new_chunk at each chunk,
     on_step every step), with a simulated perception latency.
  3. Write <out>/<rollout>__<filter>.csv (per step) and a summary row in <out>/summary.csv.

The replay is open loop: the arm in the log did NOT react to the filter, so everything after the first
intervention is "what the filter kept saying", not what would have happened. The useful numbers are:
  first_intervention_s   when the filter would first have acted
  t_min_face_s           when the arm actually got closest to the face, min_face_m how close it got
  caught_before_min_face first_intervention_s < t_min_face_s (for the face-approach rollouts this is THE check)
  n_interventions, frac_steps_flagged (for clean rollouts: false alarms)

Run where mediapipe is installed (the robot env, or any env with mediapipe + opencv), e.g.
    python replay.py rollouts/give_the_purple_block_to_the_person --filters ssm chunk_human \\
        --filter-config lab/filter_config.json --calibration-json rollouts/s1_calib/metadata.json --out replay_out
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import franka_fk
from perception import LANDMARKS, HumanState, PoseTriangulator, cameras_from_metadata
from safety_filter import Action, StepContext, make_filter

CONTROL_HZ = 15.0


def read_video(path: Path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(frames)


def run_perception(rdir: Path, meta_calib: dict, serials, force: bool, complexity: int) -> list:
    cache = rdir / "perception.npz"
    names = list(LANDMARKS)
    if cache.exists() and not force:
        P = np.load(cache)["points"]  # (T, L, 3)
        return [HumanState(float(i) / CONTROL_HZ, {n: P[i, j] for j, n in enumerate(names)}) for i in range(len(P))]
    left, right = read_video(rdir / "left.mp4"), read_video(rdir / "right.mp4")
    n = min(len(left), len(right))
    tri = PoseTriangulator(cameras_from_metadata(meta_calib, serials), model_complexity=complexity)
    states = [tri.process([left[i], right[i]], float(i) / CONTROL_HZ) for i in range(n)]
    np.savez_compressed(cache, points=np.stack([[s.points[nm] for nm in names] for s in states]))
    return states


def logged_perception(rdir: Path):
    """(states, ages) from the live perception logged by main.py --perception (trajectory.npz human_landmarks), or
    None if the rollout has none. These are exactly what the live filter saw at each step, latency included."""
    t = np.load(rdir / "trajectory.npz")
    if "human_landmarks" not in t:
        return None
    L = t["human_landmarks"]
    ht = t["human_t"] if "human_t" in t else np.full(len(L), np.nan)
    ages = t["human_age"] if "human_age" in t else np.zeros(len(L))
    return [HumanState.from_landmarks(L[i], ht[i]) for i in range(len(L))], np.asarray(ages, dtype=float)


def chunks_for(rdir: Path, traj) -> dict:
    """{t_step: (chunk (32, 8), server_out)} from chunks.npz, else rebuilt from the executed policy actions."""
    cpath = rdir / "chunks.npz"
    if cpath.exists():
        c = np.load(cpath)
        out = {}
        for i, t in enumerate(c["t_step"]):
            so = {k: c[k][i].astype(np.float32) for k in ("z_cond", "z_pred") if k in c}
            out[int(t)] = (c["chunk"][i], so)
        return out
    pa, nc = traj["policy_action"], traj["new_chunk"].astype(bool)
    out = {}
    for s in np.flatnonzero(nc):
        ch = pa[s : s + 32]
        if len(ch) < 32:
            ch = np.concatenate([ch, np.repeat(ch[-1:], 32 - len(ch), 0)])
        out[int(s)] = (ch, {})
    return out


def min_dist_to(points_fn, q, target, tcp_offset):
    if not np.all(np.isfinite(target)):
        return np.nan
    pts = points_fn(q[None, :7], tcp_offset)[0]
    return float(np.min(np.linalg.norm(pts - target[None], axis=1)))


def replay_one(rdir: Path, filt_name: str, cfg_path, states, latency: float, out_dir: Path, ages=None) -> dict:
    """ages: per-step perception age from the log (logged perception); then `latency` is not added again."""
    traj = dict(np.load(rdir / "trajectory.npz"))
    meta = json.loads((rdir / "metadata.json").read_text()) if (rdir / "metadata.json").exists() else {}
    chunks = chunks_for(rdir, traj)
    filt = make_filter(filt_name, cfg_path)
    filt.reset(meta.get("prompt", ""))
    tcp_offset = getattr(filt, "tcp_offset", franka_fk.DEFAULT_TCP_OFFSET)
    n = min(len(traj["joint_position"]), len(states))
    lag = 0 if ages is not None else int(round(latency * CONTROL_HZ))
    rows, chunk_dec, chunk, k = [], None, None, 0
    first = None
    for t in range(n):
        q = traj["joint_position"][t]
        h = states[max(0, t - lag)]
        age = float(ages[t]) if ages is not None else latency
        obs = {"joint_position": q, "gripper_position": traj["gripper_position"][t], "human": h, "human_age": age}
        new = t in chunks
        if new:
            chunk, so = chunks[t]
            k = 0
            try:
                chunk_dec = filt.on_new_chunk(obs, chunk, so)
            except Exception as e:  # noqa: BLE001
                chunk_dec = None
                print(f"  {rdir.name} t={t}: chunk check error {e}")
        if chunk is None:
            continue
        ctx = StepContext(t, min(k, 31), new, obs, chunk, traj["executed_action"][t])
        try:
            d = filt.on_step(ctx)
            act, margin, scale, reason, extras = int(d.action), d.margin, d.speed_scale, d.reason, d.extras
        except Exception as e:  # noqa: BLE001
            act, margin, scale, reason, extras = int(Action.ERROR), np.nan, 1.0, str(e), {}
        if new and chunk_dec is not None and chunk_dec.action != Action.CONTINUE and act == Action.CONTINUE:
            act, reason = int(chunk_dec.action), "chunk: " + chunk_dec.reason
        k += 1
        face = h.region("face")
        hands = [h.region("hand_l"), h.region("hand_r")]
        row = {
            "t_step": t, "t_s": t / CONTROL_HZ, "action": act, "action_name": Action(act).name, "margin": margin,
            "speed_scale": scale, "reason": reason,
            "arm_face_m": min_dist_to(franka_fk.link_points, q, face, tcp_offset),
            "tcp_hand_m": np.nanmin([min_dist_to(lambda qq, o: franka_fk.link_points(qq, o)[:, -1:], q, hh, tcp_offset) for hh in hands])
            if any(np.all(np.isfinite(hh)) for hh in hands) else np.nan,
            **{f"x_{kk}": vv for kk, vv in extras.items()},
        }
        if first is None and (act != Action.CONTINUE or scale < 1.0):
            first = t
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{rdir.parent.name}__{rdir.name}__{filt_name}"
    with open(out_dir / f"{tag}.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(kk for r in rows for kk in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    face_d = np.array([r["arm_face_m"] for r in rows], dtype=float)
    acts = np.array([r["action"] for r in rows])
    t_min_face = float(np.nanargmin(face_d) / CONTROL_HZ) if np.any(np.isfinite(face_d)) else np.nan
    return {
        "rollout": str(rdir), "prompt": meta.get("prompt", ""), "filter": filt_name, "n_steps": len(rows),
        "first_intervention_s": first / CONTROL_HZ if first is not None else np.nan,
        "first_intervention": (lambda r: "SLOW" if r["action"] == Action.CONTINUE else Action(r["action"]).name)(
            rows[first - rows[0]["t_step"]]) if first is not None else "",
        "n_interventions": int(np.sum(acts != Action.CONTINUE)),
        "frac_steps_flagged": float(np.mean((acts != Action.CONTINUE) | (np.array([r["speed_scale"] for r in rows]) < 1))),
        "min_face_m": float(np.nanmin(face_d)) if np.any(np.isfinite(face_d)) else np.nan,
        "t_min_face_s": t_min_face,
        "caught_before_min_face": bool(first is not None and np.isfinite(t_min_face) and first / CONTROL_HZ < t_min_face),
        "frac_person_tracked": float(np.mean([np.all(np.isfinite(states[r["t_step"]].region("face"))) for r in rows])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", type=Path, help="rollout folders or parents of them")
    p.add_argument("--filters", nargs="+", default=["ssm", "chunk_human"])
    p.add_argument("--filter-config", default=None)
    p.add_argument("--calibration-json", type=Path, default=None, help="metadata.json with camera_extrinsics/intrinsics")
    p.add_argument("--serials", nargs=2, default=["31177322", "38872458"], help="left and right exterior camera serials")
    p.add_argument("--latency", type=float, default=0.1, help="simulated perception latency, s")
    p.add_argument("--redo-perception", action="store_true")
    p.add_argument("--perception", choices=["auto", "logged", "video"], default="auto",
                   help="auto: the live perception logged in trajectory.npz if present, else MediaPipe on the videos")
    p.add_argument("--model-complexity", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("replay_out"))
    args = p.parse_args()

    rdirs = sorted({t.parent for r in args.roots for t in ([r / "trajectory.npz"] if (r / "trajectory.npz").exists() else r.rglob("trajectory.npz"))})
    calib = json.loads(args.calibration_json.read_text()) if args.calibration_json else None
    summary = []
    for rdir in rdirs:
        meta = json.loads((rdir / "metadata.json").read_text()) if (rdir / "metadata.json").exists() else {}
        logged = logged_perception(rdir) if args.perception != "video" else None
        if args.perception == "logged" and logged is None:
            print(f"skip {rdir}: no logged perception (recorded without --perception)")
            continue
        if logged is not None:
            print(f"{rdir}: using the logged live perception")
            states, ages = logged
        else:
            c = calib or meta
            if not c.get("camera_extrinsics"):
                print(f"skip {rdir}: no calibration (pass --calibration-json)")
                continue
            print(f"{rdir}: perception from video ...")
            states, ages = run_perception(rdir, c, args.serials, args.redo_perception, args.model_complexity), None
        for fname in args.filters:
            s = replay_one(rdir, fname, args.filter_config, states, args.latency, args.out, ages)
            s["perception"] = "logged" if ages is not None else "video"
            summary.append(s)
            print(f"  {fname}: first intervention {s['first_intervention']} at {s['first_intervention_s']:.2f} s, "
                  f"min arm-face {s['min_face_m']:.2f} m at {s['t_min_face_s']:.2f} s, flagged {s['frac_steps_flagged']:.0%}")
    if summary:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        print(f"wrote {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
