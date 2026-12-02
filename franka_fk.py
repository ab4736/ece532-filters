"""Forward kinematics for the Franka Panda (FR3 has the same kinematic chain), in numpy, for the safety filter.

Uses the modified (Craig) DH parameters published in the Franka documentation:

    joint  a (m)     d (m)   alpha (rad)
    1      0         0.333   0
    2      0         0       -pi/2
    3      0         0.316   pi/2
    4      0.0825    0       pi/2
    5     -0.0825    0.384   -pi/2
    6      0         0       pi/2
    7      0.088     0       pi/2
    flange 0         0.107   0

Each link transform is RotX(alpha) TransX(a) RotZ(theta) TransZ(d). The gripper on the DROID rig is a Robotiq
2F-85, not the Franka Hand, so the tool-center-point (TCP) offset along the flange z axis is a parameter. Check it
against a logged rollout before trusting it (see ``check_against_log``): main.py logs ``cartesian_position`` (the
pose reported by the robot) next to the joints.

Works on a single configuration (7,) or a batch (N, 7). Python 3.9 compatible (robot env).
"""

from __future__ import annotations

import numpy as np

# (a, d, alpha) per joint, then the flange.
_DH = np.array(
    [
        [0.0, 0.333, 0.0],
        [0.0, 0.0, -np.pi / 2],
        [0.0, 0.316, np.pi / 2],
        [0.0825, 0.0, np.pi / 2],
        [-0.0825, 0.384, -np.pi / 2],
        [0.0, 0.0, np.pi / 2],
        [0.088, 0.0, np.pi / 2],
    ]
)
FLANGE_D = 0.107
# Unverified starting guess for the Robotiq 2F-85 fingertip center beyond the flange. Fit it with check_against_log.
DEFAULT_TCP_OFFSET = 0.15


def _link_transform(a: float, d: float, alpha: float, theta: np.ndarray) -> np.ndarray:
    """Modified DH transform for a batch of joint angles theta (N,) -> (N, 4, 4)."""
    num_configs = theta.shape[0]
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    transform = np.zeros((num_configs, 4, 4))
    transform[:, 0, 0] = cos_theta
    transform[:, 0, 1] = -sin_theta
    transform[:, 0, 3] = a
    transform[:, 1, 0] = sin_theta * cos_alpha
    transform[:, 1, 1] = cos_theta * cos_alpha
    transform[:, 1, 2] = -sin_alpha
    transform[:, 1, 3] = -sin_alpha * d
    transform[:, 2, 0] = sin_theta * sin_alpha
    transform[:, 2, 1] = cos_theta * sin_alpha
    transform[:, 2, 2] = cos_alpha
    transform[:, 2, 3] = cos_alpha * d
    transform[:, 3, 3] = 1.0
    return transform


def frames(q: np.ndarray, tcp_offset: float = DEFAULT_TCP_OFFSET) -> np.ndarray:
    """All frames in the robot base frame.

    q: (7,) or (N, 7) joint angles in rad (extra columns, e.g. the gripper, are ignored).
    Returns (N, 9, 4, 4): frames of joints 1..7, the flange, and the TCP.
    """
    joint_angles = np.atleast_2d(np.asarray(q, dtype=np.float64))[:, :7]
    num_configs = joint_angles.shape[0]
    all_frames = np.zeros((num_configs, 9, 4, 4))
    current_frame = np.tile(np.eye(4), (num_configs, 1, 1))
    for joint_index, (a, d, alpha) in enumerate(_DH):
        current_frame = current_frame @ _link_transform(a, d, alpha, joint_angles[:, joint_index])
        all_frames[:, joint_index] = current_frame
    no_rotation = np.zeros(num_configs)
    flange_frame = current_frame @ _link_transform(0.0, FLANGE_D, 0.0, no_rotation)
    all_frames[:, 7] = flange_frame
    all_frames[:, 8] = flange_frame @ _link_transform(0.0, tcp_offset, 0.0, no_rotation)
    return all_frames


def link_points(q: np.ndarray, tcp_offset: float = DEFAULT_TCP_OFFSET) -> np.ndarray:
    """Positions (N, 9, 3) of joints 1..7, the flange and the TCP, for distance checks against the human."""
    return frames(q, tcp_offset)[:, :, :3, 3]


def tcp_position(q: np.ndarray, tcp_offset: float = DEFAULT_TCP_OFFSET) -> np.ndarray:
    """TCP position (N, 3) in the robot base frame."""
    return frames(q, tcp_offset)[:, 8, :3, 3]


def check_against_log(trajectory_npz: str) -> dict:
    """Compare FK with the pose the robot logged, and fit the TCP offset along the flange z axis.

    Needs a rollout recorded by the updated main.py (it logs ``cartesian_position`` = [x, y, z, roll, pitch, yaw]).
    Returns the median position error for the flange and for the fitted TCP. If the fitted error is more than a
    few millimeters, the DH table, the base frame, or the meaning of cartesian_position is off: stop and report.
    """
    data = np.load(trajectory_npz)
    joint_angles = data["joint_position"][:, :7]
    logged_position = data["cartesian_position"][:, :3]
    robot_frames = frames(joint_angles, tcp_offset=0.0)
    flange_position = robot_frames[:, 7, :3, 3]
    flange_z_axis = robot_frames[:, 7, :3, 2]
    # logged_position ~ flange_position + offset * flange_z_axis  ->  least-squares offset
    fitted_offset = float(np.sum((logged_position - flange_position) * flange_z_axis) / np.sum(flange_z_axis * flange_z_axis))
    err_flange = np.linalg.norm(logged_position - flange_position, axis=1)
    err_fit = np.linalg.norm(logged_position - (flange_position + fitted_offset * flange_z_axis), axis=1)
    return {
        "n_steps": int(joint_angles.shape[0]),
        "median_err_flange_m": float(np.median(err_flange)),
        "fitted_tcp_offset_m": fitted_offset,
        "median_err_fitted_m": float(np.median(err_fit)),
        "max_err_fitted_m": float(np.max(err_fit)),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 2:
        print("usage: python franka_fk.py rollouts/<prompt>/<timestamp>/trajectory.npz")
        sys.exit(1)
    print(json.dumps(check_against_log(sys.argv[1]), indent=2))
