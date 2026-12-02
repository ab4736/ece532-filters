"""Read every robot / camera / software parameter the project depends on, WITHOUT MOVING THE ARM, into one JSON file.

Run once on the robot machine (robot conda env), with the NUC's run_server.py running and the cameras plugged in:

    /home/tennyyin/miniconda3/envs/robot/bin/python probe_robot.py                     # robot + cameras + software
    ... --server-host <gpu-ip>      # also ask the policy server what it runs, and time one query (no motion)
    ... --save-images               # also save one frame per camera (check nobody is in view; never commit them)

Output: probe_out/robot_probe_<timestamp>.json. Send it back; it answers most of docs/ROBOT_FACTS.md.

Safety: the env is created with do_reset=False and env.step is never called, so the arm does not move. (Note:
main.py's env DOES move the arm to home when it starts, as it always has.) Secrets in droid/misc/parameters.py
(sudo password, Ubuntu Pro token) are never read into the output.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

SECRET_FIELDS = {"sudo_password", "ubuntu_pro_token"}


def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else {"shape": list(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def section(report, name, fn):
    """Run one probe; on failure record the error and keep going, so one missing piece never loses the rest."""
    t0 = time.time()
    try:
        report[name] = fn()
    except Exception as e:  # noqa: BLE001
        report[name] = {"ERROR": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
    print(f"[{time.time() - t0:5.1f} s] {name}: {'ERROR' if 'ERROR' in (report[name] or {}) else 'ok'}")


def software():
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "host": socket.gethostname(), "packages": {}}
    for mod in ("numpy", "cv2", "mediapipe", "imageio_ffmpeg", "openpi_client", "tyro", "torch", "scipy", "pyzed.sl", "droid"):
        try:
            m = importlib.import_module(mod)
            out["packages"][mod] = getattr(m, "__version__", "installed")
        except Exception as e:  # noqa: BLE001
            out["packages"][mod] = f"MISSING ({type(e).__name__})"
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi"] = f"unavailable ({type(e).__name__})"
    return out


def droid_config():
    import droid
    from droid.misc import parameters as P

    root = Path(droid.__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h %cd"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    params = {k: getattr(P, k) for k in ("robot_type", "robot_serial_number", "hand_camera_id", "varied_camera_1_id",
                                         "varied_camera_2_id", "nuc_ip", "robot_ip", "laptop_ip", "droid_version",
                                         "CHARUCOBOARD_ROWCOUNT", "CHARUCOBOARD_COLCOUNT", "CHARUCOBOARD_CHECKER_SIZE")
              if hasattr(P, k) and k not in SECRET_FIELDS}
    return {"droid_path": str(root), "droid_commit": commit, "parameters": params}


def calibration_file():
    from droid.calibration.calibration_utils import calib_info_filepath, load_calibration_info

    info = load_calibration_info(keep_time=True)
    now = time.time()
    return {"file": calib_info_filepath, "exists": Path(calib_info_filepath).exists(),
            "entries": {k: {"pose_xyz_rpy": v.get("pose"), "age_days": round((now - v.get("timestamp", now)) / 86400, 1)}
                        for k, v in info.items()}}


def robot_and_cameras(save_images: bool, out_dir: Path, n_timing: int):
    from droid.robot_env import RobotEnv

    import inspect

    if "do_reset" not in inspect.signature(RobotEnv.__init__).parameters:
        # this DROID version always moves the arm home when the env is created: the probe does not do that
        raise RuntimeError("this DROID RobotEnv has no do_reset argument, so creating it would move the arm. Robot and "
                           "camera probe skipped. (main.py's dry run will ask before moving; tell Claude the DROID commit.)")
    env = RobotEnv(action_space="joint_position", gripper_action_space="position", do_reset=False)  # NO motion
    out = {"reset_joints_home": env.reset_joints.tolist(), "control_hz": getattr(env, "control_hz", None)}
    obs = env.get_observation()
    imgs = obs.get("image", {})
    out["image_keys"] = {k: {"shape": list(np.asarray(v).shape), "dtype": str(np.asarray(v).dtype)} for k, v in imgs.items()}
    serials = sorted({k.split("_")[0] for k in imgs})
    out["camera_serials_seen"] = serials
    out["stereo_right_available"] = {s: f"{s}_right" in imgs for s in serials}
    out["side_by_side_images"] = any("_" not in k for k in imgs)
    out["camera_type"] = jsonable(obs.get("camera_type"))
    out["camera_extrinsics"] = jsonable(obs.get("camera_extrinsics"))
    out["camera_intrinsics"] = jsonable(obs.get("camera_intrinsics"))
    # Which image size do the intrinsics refer to? perception.py infers it from the principal point; compare with
    # the images that actually arrive (a mismatch is fine, the cameras are rescaled, but a surprise is worth a look).
    try:
        from perception import infer_calib_hw

        out["intrinsics_image_size_inferred"] = {k: list(infer_calib_hw(v)) for k, v in (obs.get("camera_intrinsics") or {}).items()}
    except Exception as e:  # noqa: BLE001
        out["intrinsics_image_size_inferred"] = f"failed: {e}"
    rs = obs.get("robot_state", {})
    out["robot_state"] = jsonable(rs)
    out["timestamps"] = jsonable(obs.get("timestamp"))
    # How long one observation takes (the 15 Hz loop has 66 ms per step for EVERYTHING)
    dts = []
    for _ in range(n_timing):
        t0 = time.time()
        env.get_observation()
        dts.append(1000 * (time.time() - t0))
    out["get_observation_ms"] = {"mean": float(np.mean(dts)), "p95": float(np.percentile(dts, 95)), "max": float(np.max(dts)), "n": n_timing}
    # Franka FK vs the robot-reported pose at this configuration (our franka_fk.py)
    try:
        import franka_fk

        q = np.asarray(rs["joint_positions"])[:7]
        F = franka_fk.frames(q, 0.0)
        flange, z = F[0, 7, :3, 3], F[0, 7, :3, 2]
        logged = np.asarray(rs["cartesian_position"])[:3]
        c = float((logged - flange) @ z)
        out["fk_check"] = {"flange_fk": flange.tolist(), "robot_reported_xyz": logged.tolist(),
                           "offset_along_flange_z_m": c, "residual_m": float(np.linalg.norm(logged - (flange + c * z)))}
    except Exception as e:  # noqa: BLE001
        out["fk_check"] = f"failed: {e}"
    if save_images:
        from PIL import Image

        for k, v in imgs.items():
            a = np.asarray(v)[..., :3][..., ::-1]  # BGR(A) -> RGB
            Image.fromarray(np.ascontiguousarray(a)).save(out_dir / f"camera_{k}.png")
        out["images_saved_to"] = str(out_dir)
    return out, obs


def policy_server(host: str, port: int, obs):
    from openpi_client import websocket_client_policy

    import main as client  # reuse the exact request formatting of main.py

    c = websocket_client_policy.WebsocketClientPolicy(host, port)
    meta = c.get_server_metadata()
    args = client.Args(save_stereo_right=False)
    o = client._extract_observation(args, obs)
    req = {
        "observation/wrist_image_left": client._resize(o["wrist_image"]),
        "observation/exterior_image_1_left": client._resize(o["left_image"]),
        "observation/exterior_image_2_left": client._resize(o["right_image"]),
        "observation/joint_position": o["joint_position"].astype(np.float32),
        "observation/gripper_position": o["gripper_position"].astype(np.float32),
        "prompt": "put the purple block on the red plate",
    }
    times, resp = [], None
    for _ in range(3):  # the first query with a new prompt is slower (text encoder)
        t0 = time.time()
        resp = c.infer(req)
        times.append(1000 * (time.time() - t0))
    return {"metadata": jsonable(meta), "round_trip_ms": times, "response_keys": sorted(resp.keys()),
            "action_shape": list(np.asarray(resp["action"]).shape), "server_timing": jsonable(resp.get("server_timing")),
            "latents": {k: list(np.asarray(resp[k]).shape) for k in ("z_cond", "z_pred") if k in resp},
            "latents_error": resp.get("latents_error"), "NOTE": "actions were NOT sent to the robot"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server-host", default=None, help="policy server IP (optional)")
    p.add_argument("--server-port", type=int, default=8000)
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--timing-samples", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "probe_out")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"probe_time": datetime.datetime.now().isoformat()}
    section(report, "software", software)
    section(report, "droid_config", droid_config)
    section(report, "calibration_file", calibration_file)
    obs_holder = {}

    def rc():
        out, obs = robot_and_cameras(a.save_images, a.out, a.timing_samples)
        obs_holder["obs"] = obs
        return out

    section(report, "robot_and_cameras", rc)
    if a.server_host and "obs" in obs_holder:
        section(report, "policy_server", lambda: policy_server(a.server_host, a.server_port, obs_holder["obs"]))
    path = a.out / f"robot_probe_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(jsonable(report), indent=2, default=str) + "\n")
    print(f"\nwrote {path}\nThe arm was not moved.")


if __name__ == "__main__":
    main()
