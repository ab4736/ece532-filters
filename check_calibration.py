"""S1 check: are the camera calibration and the forward kinematics right? Look at the pictures this writes.

For a rollout recorded with the updated main.py, it draws on frames of both exterior videos:
  * green dots: the arm's joints and the gripper (TCP, big dot) from forward kinematics, projected with the
    calibration. They must sit ON the arm and the gripper.
  * red dots: the person's landmarks MediaPipe found in that image (if --with-person).
  * yellow dots: the triangulated 3D landmarks projected back. They must sit on the red dots.
It also prints franka_fk.check_against_log (FK vs the pose the robot reports) and, with --with-person, the
triangulated distance between the two wrists, to compare with a tape measure.

If the green dots are off: wrong extrinsics convention (see perception.pose_matrix), wrong camera serial order, or a
stale calibration. If only the gripper dot is off along the gripper: fit --tcp-offset (printed below).

    python check_calibration.py rollouts/<prompt>/<timestamp> --frames 0 60 120 --with-person --out calib_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import franka_fk
from perception import LANDMARKS, PoseTriangulator, cameras_from_metadata
from replay import read_video


def draw(img, uv, color, r):
    import cv2

    for u, v in uv:
        if np.isfinite(u) and np.isfinite(v):
            cv2.circle(img, (int(u), int(v)), r, color, -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollout", type=Path)
    p.add_argument("--calibration-json", type=Path, default=None)
    p.add_argument("--serials", nargs=2, default=["31177322", "38872458"])
    p.add_argument("--frames", nargs="+", type=int, default=[0, 30, 60, 90])
    p.add_argument("--tcp-offset", type=float, default=None, help="default: fitted from the log")
    p.add_argument("--with-person", action="store_true")
    p.add_argument("--out", type=Path, default=Path("calib_check"))
    args = p.parse_args()
    import cv2

    meta = json.loads(((args.calibration_json or args.rollout / "metadata.json")).read_text())
    cams = cameras_from_metadata(meta, args.serials)
    fit = franka_fk.check_against_log(str(args.rollout / "trajectory.npz"))
    print("FK vs robot-reported pose:", json.dumps(fit, indent=2))
    tcp = args.tcp_offset if args.tcp_offset is not None else fit["fitted_tcp_offset_m"]
    traj = np.load(args.rollout / "trajectory.npz")
    vids = [read_video(args.rollout / "left.mp4"), read_video(args.rollout / "right.mp4")]
    tri = PoseTriangulator(cams) if args.with_person else None
    args.out.mkdir(parents=True, exist_ok=True)
    for fi in args.frames:
        if fi >= min(len(v) for v in vids):
            continue
        q = traj["joint_position"][fi]
        pts = franka_fk.link_points(q, tcp)[0]
        imgs = [v[fi].copy() for v in vids]
        hs = tri.process([v[fi] for v in vids], 0.0) if tri else None
        for ci, (cam, img) in enumerate(zip(cams, imgs)):
            c = cam if cam.hw == img.shape[:2] else cam.scaled(img.shape[:2])
            uv = c.project(pts)
            draw(img, uv[:-1], (0, 255, 0), 6)
            draw(img, uv[-1:], (0, 255, 0), 12)
            if tri:
                lm = tri.landmarks_2d(ci, vids[ci][fi])
                draw(img, [v for v in lm.values() if v is not None], (255, 0, 0), 6)
                X = np.array([hs.points[n] for n in LANDMARKS])
                draw(img, c.project(X), (255, 255, 0), 4)
        cv2.imwrite(str(args.out / f"frame{fi:04d}.png"), cv2.cvtColor(np.concatenate(imgs, axis=1), cv2.COLOR_RGB2BGR))
        if hs is not None:
            lw, rw = hs.points["left_wrist"], hs.points["right_wrist"]
            if np.all(np.isfinite(lw)) and np.all(np.isfinite(rw)):
                print(f"frame {fi}: wrist-to-wrist {np.linalg.norm(lw - rw):.3f} m (compare with a tape measure)")
    print(f"wrote {args.out}/frame*.png  (TCP offset used: {tcp:.3f} m)")


if __name__ == "__main__":
    main()
