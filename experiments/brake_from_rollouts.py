"""Stopping distance and a conservative braking deceleration from forced-hold rollouts (main.py --force-hold-at K).

    python experiments/brake_from_rollouts.py <rollout dirs or folders> [--tcp 0.15]

Per rollout: the joint velocity at the hold step (from the logged joints and times), each joint's overshoot past the
hold point in its direction of motion, and the TCP's travel after the hold. The braking deceleration per joint is
a_j = v_j^2 / (2 d_j); the filter (E21, brake_accel) should use the SMALLEST a over joints moving faster than
0.1 rad/s and over all trials, so that every measured stop is covered by the prediction v^2 / 2a.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import franka_fk  # noqa: E402


def analyse(run: Path, tcp: float) -> dict:
    meta = json.loads((run / "metadata.json").read_text())
    k = (meta.get("args") or {}).get("force_hold_at")
    t = np.load(run / "trajectory.npz")
    q, time = t["joint_position"][:, :7], t["time"]
    if k is None or k < 1 or k >= len(q) - 2:
        return {"run": str(run), "error": "no usable force_hold_at"}
    v = (q[k] - q[k - 1]) / max(time[k] - time[k - 1], 1e-6)
    after = q[k:] - q[k]
    d = np.array([max(0.0, np.max(np.sign(v[j]) * after[:, j])) for j in range(7)])
    moving = np.abs(v) > 0.1
    a = np.where(moving & (d > 1e-4), v**2 / (2 * np.maximum(d, 1e-9)), np.nan)
    p = franka_fk.tcp_position(q[k:], tcp)
    stop_i = int(np.argmax(np.linalg.norm(p - p[0], axis=1)))
    return {"run": str(run), "k": int(k), "joint_speed_max": float(np.abs(v).max()),
            "tcp_speed": float(np.linalg.norm(franka_fk.tcp_position(q[k], tcp)[0] - franka_fk.tcp_position(q[k - 1], tcp)[0])
                               / max(time[k] - time[k - 1], 1e-6)),
            "tcp_travel_m": float(np.linalg.norm(p[stop_i] - p[0])), "stop_time_s": float(time[k + stop_i] - time[k]),
            "joint_overshoot_rad": np.round(d, 4).tolist(),
            "a_min_rad_s2": float(np.nanmin(a)) if np.isfinite(a).any() else None}


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("paths", nargs="+", type=Path)
    pa.add_argument("--tcp", type=float, default=0.15)
    args = pa.parse_args()
    runs = sorted({x.parent for p in args.paths for x in ([p / "trajectory.npz"] if (p / "trajectory.npz").exists()
                                                         else p.glob("**/trajectory.npz"))})
    rows = [analyse(r, args.tcp) for r in runs]
    for r in rows:
        print(json.dumps(r))
    a = [r["a_min_rad_s2"] for r in rows if r.get("a_min_rad_s2")]
    print(json.dumps({"trials": len(a), "brake_accel_for_filter": min(a) if a else None,
                      "max_tcp_travel_m": max((r.get("tcp_travel_m", 0) for r in rows), default=None)}))


if __name__ == "__main__":
    main()
