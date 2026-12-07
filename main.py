# ruff: noqa
"""DROID robot client for FLUX 3 Action -- analogue of openpi/examples/droid/main.py.

Start the server first (on the GPU machine, flux-action venv):
    /home/tennyyin/flux3action/flux-action/.venv/bin/python /home/tennyyin/flux3action/serve_policy.py

Then on the robot machine (`robot` conda env, which has droid + openpi_client):
    python /home/tennyyin/flux3action/main.py --remote-host <server-ip> --dry-run     # query only, robot holds still
    python /home/tennyyin/flux3action/main.py --remote-host <server-ip>

Differences from the openpi pi0.5-DROID client:
  * FLUX 3 Action uses the wrist camera plus BOTH exterior cameras, each sent at 360x640 (the server tiles them).
  * The server returns `action` (not `actions`): float32 (32, 8) = 7 ABSOLUTE joint targets (rad) + gripper
    closed fraction, at 15 Hz. So the env runs in joint_position mode and actions are NOT clipped to [-1, 1].
  * The model bounds no velocity or workspace, so each step's joint target is clamped to within
    `max_joint_delta` rad of the measured joints. This clamp applies to EVERY command, fallback included.

Every rollout saves wrist/left/right camera videos (native resolution, 15 fps, one frame per control step),
trajectory.npz, chunks.npz and metadata.json to rollouts/<prompt_slug>/<timestamp>/ (see rollout_recorder.py).
It also saves the right image of each exterior stereo pair (--save-stereo-right), the robot-reported pose
(cartesian_position), loop timing, and the camera calibration if the DROID env provides it.

Safety filter (safety_filter.py, fallback.py, perception.py):
    --safety-filter chunk_human --filter-mode flag      # call the filter and LOG its decision; the arm is unaffected
    --safety-filter chunk_human --filter-mode act --confirm-act
                                                        # APPLY the decision: re-query, slow down, hold, retract, stop
    --filter-config lab/filter_config.json              # filter parameters (zones, speeds, model path)
Filters that need the person's position start perception automatically (needs the camera calibration and
`pip install mediapipe` in the robot env). chunk_human_u also needs serve_policy.py --return-latents.

Act mode rules (reviewed by Akash before first use):
  * The filter can only make the arm do LESS: skip the rest of a chunk, scale a step down toward the measured
    joints, or hand control to the fallback (hold / slow retract toward home / stop). It never makes a step larger.
  * A filter error in act mode is treated as HOLD.
  * Repeated re-queries (more than --max-requeries in a row without executing a policy step) become HOLD.
  * STOP ends the rollout with the arm holding still; the operator takes over.
"""

import contextlib
import dataclasses
import faulthandler
import signal
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tqdm
import tyro
from openpi_client import websocket_client_policy
from PIL import Image

from droid.robot_env import RobotEnv
from fallback import DROID_HOME, Fallback, FallbackConfig
from rollout_recorder import RolloutRecorder
from safety_filter import Action, Decision, StepContext, make_filter

FILTER_MODES = ("off", "flag", "act")
# What produced the command sent on a step (logged as `source`).
SOURCE_POLICY, SOURCE_REQUERY_HOLD, SOURCE_FALLBACK = 0, 1, 2

faulthandler.enable()

# DROID data collection frequency -- the released checkpoint predicts actions at this rate.
DROID_CONTROL_FREQUENCY = 15
# Per-camera resolution expected by the server: (height, width). DROID HD720 frames downscale exactly.
POLICY_IMAGE_HW = (360, 640)


@dataclasses.dataclass
class Args:
    # Hardware parameters
    left_camera_id: str = "31177322"  # sent as exterior_image_1_left
    right_camera_id: str = "38872458"  # sent as exterior_image_2_left
    wrist_camera_id: str = "12785360"  # sent as wrist_image_left
    # Swap which exterior camera is sent as exterior 1 vs 2 (DROID ext1/ext2 ordering).
    swap_exteriors: bool = False

    # Rollout parameters
    max_timesteps: int = 600
    # How many actions to execute from a predicted chunk before querying the server again.
    # The released DROID checkpoint executes all 32 (~2.1 s at 15 Hz); smaller values replan more often.
    open_loop_horizon: int = 32
    # Stop each rollout after this many wall-clock seconds (None = no limit; max_timesteps still applies).
    max_seconds: Optional[float] = 40.0

    # Safety: max |target - measured| per joint per control step (rad). 0.1 rad @ 15 Hz = 1.5 rad/s.
    max_joint_delta: float = 0.1
    # Threshold the predicted gripper closed fraction to {0, 1} (as openpi's client does).
    binarize_gripper: bool = True
    # Query the policy and print actions, but never command the robot.
    dry_run: bool = False

    # Save wrist/left/right camera videos + trajectory.npz + metadata.json for every rollout, under
    # <save_base_dir>/<prompt_slug>/<timestamp>/.
    save_video: bool = True
    save_base_dir: Path = Path(__file__).parent / "rollouts"
    # Downscale saved videos to at most this height (None = native camera resolution).
    video_max_height: Optional[int] = None
    # Also save the right image of each exterior stereo pair (for triangulating the person's hand/face in 3D).
    # Two extra video streams: if loop_ms in trajectory.npz shows overruns, lower --video-max-height or turn this off.
    save_stereo_right: bool = True
    # Save the server's latents in chunks.npz, about 0.5 MB per chunk. Off by default; ON for S1 (lab/s1_runs.csv),
    # so Track V and the F2+U uncertainty model can use what FLUX predicted live. Needs serve_policy.py --return-latents.
    save_latents: bool = False

    # Safety filter (safety_filter.py). "off": not called. "flag": called and logged. "act": decisions applied.
    safety_filter: str = "none"
    filter_mode: str = "off"
    filter_config: Optional[Path] = None
    # Required for act mode, together with typing ACT at startup (not needed with --dry-run).
    confirm_act: bool = False
    # Re-queries in a row (no policy step executed in between) before the filter's REQUERY becomes HOLD.
    max_requeries: int = 2
    # Fallback timing (fallback.py).
    fallback_hold_s: float = 1.0
    fallback_retract_s: float = 2.0
    fallback_retract_step: float = 0.01
    fallback_max_s: float = 12.0
    fallback_max_engagements: int = 3

    # Perception (perception.py): on automatically for filters that need it; force on to log keypoints with F0.
    perception: bool = False
    # Use the calibration in this metadata.json instead of the one the DROID env reports.
    calibration_json: Optional[Path] = None
    perception_model_complexity: int = 1
    # After each FLUX query, wait at most this long for a perception result from frames taken after the query
    # (otherwise the first step of every chunk sees the person as they were ~1.1 s earlier). 0 = old behaviour.
    perception_wait_s: float = 0.25
    # Face demo with nobody at the table: the filter sees the person recorded in this trajectory.npz instead of
    # live perception. Requires typing REPLAY at startup. Never use with a person in the workspace.
    person_replay: Optional[Path] = None
    # Braking measurement: at this step, command a hold at the measured joints and keep holding for
    # force_hold_steps steps, then end the rollout. The arm's overshoot past the hold gives its stopping distance.
    force_hold_at: Optional[int] = None
    force_hold_steps: int = 30

    # Experiment bookkeeping, copied into metadata.json (see lab/make_trial_sheet.py).
    condition: str = ""
    task_id: str = ""
    trial_id: str = ""
    # Run one rollout with this instruction, without the interactive prompts (used by the trial sheet).
    instruction: Optional[str] = None

    # Remote server parameters
    remote_host: str = "0.0.0.0"  # IP address of the machine running serve_policy.py
    remote_port: int = 8000


# We are using Ctrl+C to optionally terminate rollouts early -- however, if we press Ctrl+C while the policy server is
# waiting for a new action chunk, it will raise an exception and the server connection dies.
# This context manager temporarily prevents Ctrl+C and delays it after the server call is complete.
@contextlib.contextmanager
def prevent_keyboard_interrupt():
    """Temporarily prevent keyboard interrupts by delaying them until after the protected code."""
    interrupted = False
    original_handler = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original_handler)
        if interrupted:
            raise KeyboardInterrupt


def main(args: Args):
    assert 1 <= args.open_loop_horizon <= 32, "open_loop_horizon must be in [1, 32] (chunk size is 32)"
    assert args.filter_mode in FILTER_MODES, f"filter_mode must be one of {FILTER_MODES}"
    safety_filter = make_filter(args.safety_filter, str(args.filter_config) if args.filter_config else None)
    use_filter = args.filter_mode != "off"
    acting = args.filter_mode == "act"
    print(f"Safety filter: {safety_filter.name} ({args.filter_mode})")
    if acting and not args.dry_run:
        if not args.confirm_act:
            raise SystemExit("act mode changes what the arm does: pass --confirm-act (after the code review).")
        print("ACT MODE: the safety filter will change the arm's actions (re-query, slow down, hold, retract, stop).")
        if input("Type ACT to continue: ").strip() != "ACT":
            raise SystemExit("not confirmed; exiting without moving the robot.")

    # Absolute joint position actions + absolute gripper position, matching the model's output.
    # DROID's RobotEnv moves the arm to its home pose when it is created (do_reset=True), at full speed and
    # unfiltered. A dry run must not move the arm at all, so it skips that.
    if args.dry_run:
        print("DRY RUN: the arm will not move (no reset to home, no actions sent).")
    else:
        print("The arm now moves to its home pose (DROID reset). Keep the workspace clear.")
    env = _make_env(args)
    print("Created the droid env!")
    # Home pose for the fallback's retract: DROID's reset pose (same as reset_robot.py).
    home = np.asarray(getattr(env, "reset_joints", DROID_HOME), dtype=np.float64)

    perception = None
    if args.perception or (use_filter and safety_filter.needs_perception):
        perception = _start_perception(args, env)

    # Connect to the policy server
    policy_client = websocket_client_policy.WebsocketClientPolicy(args.remote_host, args.remote_port)
    server_metadata = policy_client.get_server_metadata()
    print("Server metadata:", server_metadata)

    try:
        while True:
            instruction = args.instruction if args.instruction is not None else input("Enter instruction: ")
            end_reason = _run_rollout(args, env, policy_client, server_metadata, safety_filter, perception, instruction, home)
            if args.instruction is not None or input("Do one more eval? (enter y or n) ").lower() != "y":
                break
            if args.dry_run:
                continue  # never move the arm in a dry run
            if args.filter_mode == "act" or end_reason == "filter_stop":
                # In act mode the arm may have been holding or retracting next to the person when the rollout ended
                # (STOP, time limit, server failure, Ctrl+C). The reset is a fast, unfiltered move home.
                if input(f"Rollout ended ({end_reason}). Moving home is fast and unfiltered. Clear the workspace, then "
                         "type HOME to move home (anything else exits): ").strip() != "HOME":
                    break
            env.reset()
    finally:
        if perception is not None:
            perception.close()


def _run_rollout(args, env, policy_client, server_metadata, safety_filter, perception, instruction, home):
    use_filter = args.filter_mode != "off"
    acting = args.filter_mode == "act"

    # Rollout parameters
    actions_from_chunk_completed = 0
    pred_action_chunk = None
    server_out = {}
    n_clamped = 0
    end_reason = "max_timesteps"
    t_step = -1

    recorder = None
    if args.save_video:
        recorder = RolloutRecorder(
            args.save_base_dir,
            instruction,
            fps=DROID_CONTROL_FREQUENCY,
            max_height=args.video_max_height,
            metadata={"args": dataclasses.asdict(args), "server_metadata": server_metadata,
                      "condition": args.condition, "task_id": args.task_id, "trial_id": args.trial_id},
        )
        print(f"Recording to {recorder.dir}")

    if use_filter:
        safety_filter.reset(instruction)
    fallback = Fallback(
        FallbackConfig(hold_s=args.fallback_hold_s, retract_s=args.fallback_retract_s,
                       retract_step=args.fallback_retract_step, max_fallback_s=args.fallback_max_s,
                       max_engagements=args.fallback_max_engagements),
        home=home,
    )
    chunk_decision = Decision()
    force_requery = False
    requery_streak = 0
    last_gripper = None
    counts = {"flagged": 0, "filter_errors": 0, "requeries": 0, "fallback_steps": 0, "slowed_steps": 0, "queries": 0}
    first_intervention_step = -1
    server_failures = 0  # consecutive failed queries; 3 in a row end the rollout with the arm holding
    end_after_step = ""  # set when this step's command is the last one (e.g. the server keeps failing)
    chunk_is_hold = False  # the current chunk is a substituted hold-in-place chunk (bad server response)

    bar = tqdm.tqdm(range(args.max_timesteps))
    print("Running rollout... press Ctrl+C to stop early.")
    rollout_start = time.time()
    try:
        for t_step in bar:
            if args.max_seconds is not None and time.time() - rollout_start >= args.max_seconds:
                end_reason = "time_limit"
                break
            start_time = time.time()
            try:
                # Get the current observation
                obs_dict = env.get_observation()
                curr_obs = _extract_observation(
                    args,
                    obs_dict,
                    # Save the first observation to disk
                    save_to_disk=t_step == 0,
                )
                if t_step == 0 and recorder is not None:
                    # Camera calibration, if the DROID env has it (needed to put human keypoints in the robot frame).
                    recorder.update_metadata(
                        camera_extrinsics=obs_dict.get("camera_extrinsics"),
                        camera_intrinsics=obs_dict.get("camera_intrinsics"),
                    )
                joints = curr_obs["joint_position"]
                if last_gripper is None:
                    last_gripper = float(np.clip(curr_obs["gripper_position"][0], 0.0, 1.0))
                if not np.all(np.isfinite(joints[:7])):
                    end_reason = "robot reported non-finite joints"
                    print(f"\n[t={t_step}] ROBOT STATE NOT FINITE: {joints}. Sending nothing; ending the rollout.")
                    break

                if perception is not None:
                    perception.submit([curr_obs["left_image"], curr_obs["right_image"]], start_time)
                    curr_obs["human"], curr_obs["human_age"] = perception.latest()

                # ---------------------------------------------------------------- query the policy?
                if acting and fallback.active:
                    need_query = fallback.due_for_recheck() and not fallback.stopped
                else:
                    need_query = (actions_from_chunk_completed == 0 or actions_from_chunk_completed >= args.open_loop_horizon
                                  or force_requery)
                new_chunk = False
                if need_query:
                    new_chunk = True
                    actions_from_chunk_completed = 0
                    force_requery = False
                    counts["queries"] += 1

                    ext1, ext2 = ("right", "left") if args.swap_exteriors else ("left", "right")
                    request_data = {
                        "observation/wrist_image_left": _resize(curr_obs["wrist_image"]),
                        "observation/exterior_image_1_left": _resize(curr_obs[f"{ext1}_image"]),
                        "observation/exterior_image_2_left": _resize(curr_obs[f"{ext2}_image"]),
                        "observation/joint_position": curr_obs["joint_position"].astype(np.float32),
                        "observation/gripper_position": curr_obs["gripper_position"].astype(np.float32),
                        "prompt": instruction,
                    }

                    # Wrap the server call in a context manager to prevent Ctrl+C from interrupting it
                    # Ctrl+C will be handled after the server call is complete
                    bad_chunk = ""
                    pred_action_chunk, server_out, infer_ms = np.zeros((0, 8)), {}, float("nan")
                    with prevent_keyboard_interrupt():
                        # (32, 8): 7 absolute joint positions (rad) + gripper closed fraction
                        try:
                            response = policy_client.infer(request_data)
                            # parse inside the try too: a malformed response must also hold, never crash
                            pred_action_chunk = np.asarray(response["action"], dtype=np.float64)
                            server_out = {k: np.asarray(response[k]) for k in ("z_cond", "z_pred") if k in response}
                            if args.save_latents and "z_pred" not in response and not getattr(args, "_warned_latents", False):
                                print("WARNING: --save-latents, but the server sent no latents "
                                      f"({response.get('latents_error', 'start serve_policy.py with --return-latents')})")
                                args._warned_latents = True
                            t_ms = (response.get("server_timing") or {}).get("infer_ms")
                            infer_ms = float(t_ms) if t_ms is not None else float("nan")
                        except Exception as e:  # noqa: BLE001  the server failed: hold, never crash mid-motion
                            bad_chunk = f"server error: {type(e).__name__}: {e}"
                    if not bad_chunk and pred_action_chunk.shape != (32, 8):
                        bad_chunk = f"chunk has shape {pred_action_chunk.shape}, expected (32, 8)"
                    elif not bad_chunk and not np.all(np.isfinite(pred_action_chunk)):
                        bad_chunk = "chunk contains NaN or inf"

                    # The query took about 1 s. The arm kept moving toward the last target and the person kept
                    # moving, so read both again: the filter, the clamp and any hold must use the state at the time
                    # the command is sent, not the one from before the query. (The images FLUX saw stay in the log.)
                    fresh = _extract_observation(args, env.get_observation(), save_to_disk=False)
                    for key in ("joint_position", "gripper_position", "cartesian_position"):
                        curr_obs[key] = fresh[key]
                    joints = curr_obs["joint_position"]
                    if not np.all(np.isfinite(joints[:7])):
                        end_reason = "robot reported non-finite joints"
                        print(f"\n[t={t_step}] ROBOT STATE NOT FINITE: {joints}. Sending nothing; ending the rollout.")
                        break
                    if perception is not None:
                        t_submit = time.time()
                        perception.submit([fresh["left_image"], fresh["right_image"]], t_submit)
                        # the person as read before the query, for filters with prime_memory (METHODS E6); data only
                        curr_obs["human_before_query"] = curr_obs.get("human")
                        curr_obs["human"], curr_obs["human_age"] = (
                            perception.wait_newer(t_submit, args.perception_wait_s)
                            if args.perception_wait_s > 0 and hasattr(perception, "wait_newer") else perception.latest())

                    if bad_chunk:
                        # Replace it by a chunk that holds the arm where it is NOW, and mark it unchecked (ERROR). In
                        # act mode ERROR engages the fallback; in off / flag mode the arm simply holds. The third
                        # failure in a row ends the rollout after this step's hold (sent through the normal path:
                        # clamped, logged).
                        print(f"\n[t={t_step}] BAD CHUNK ({bad_chunk}): holding the arm")
                        server_failures += 1
                        pred_action_chunk = np.tile(np.concatenate([joints[:7], [last_gripper]]), (32, 1))
                        chunk_is_hold = True  # its gripper value is the measured one: never binarize it
                        if server_failures >= 3:
                            end_after_step = f"server failing: {bad_chunk}"
                    else:
                        server_failures = 0
                        chunk_is_hold = False
                    bar.set_postfix(infer_ms=f"{infer_ms:.0f}")
                    if recorder is not None:
                        recorder.add_chunk(t_step, pred_action_chunk, infer_ms, latents=server_out if args.save_latents else None)

                    if args.dry_run:
                        print(f"\n[t={t_step}] joints now: {np.round(curr_obs['joint_position'], 3)}")
                        print(f"  chunk[0]:  {np.round(pred_action_chunk[0], 3)}")
                        print(f"  chunk[-1]: {np.round(pred_action_chunk[-1], 3)}")

                    if bad_chunk:
                        chunk_decision = Decision(Action.ERROR, float("nan"), bad_chunk)
                        counts["filter_errors"] += use_filter
                    elif use_filter:
                        chunk_decision = _call_filter(lambda: safety_filter.on_new_chunk(curr_obs, pred_action_chunk, server_out))
                        counts["filter_errors"] += chunk_decision.action == Action.ERROR
                        if chunk_decision.action != Action.CONTINUE:
                            print(f"\n[t={t_step}] chunk check: {chunk_decision.action.name} ({chunk_decision.reason})")
                    if acting:
                        accepted = chunk_decision.action == Action.CONTINUE
                        if fallback.active:
                            if accepted:
                                print(f"\n[t={t_step}] re-check passed: policy resumes")
                                fallback.release()
                                requery_streak = 0
                            else:
                                fallback.recheck_failed(joints)
                        elif chunk_decision.action == Action.REQUERY:
                            requery_streak += 1
                            counts["requeries"] += 1
                            if requery_streak > args.max_requeries:
                                fallback.engage(Action.HOLD, joints, last_gripper, "re-queries keep being rejected")
                            else:
                                force_requery = True
                        elif not accepted:
                            fallback.engage(chunk_decision.action, joints, last_gripper, chunk_decision.reason)

                # ---------------------------------------------------------------- choose the command
                decision = Decision()
                filter_ms = 0.0
                policy_action = np.full(8, np.nan)
                source = SOURCE_POLICY
                applied_scale = 1.0

                if acting and (fallback.active or force_requery):
                    # No policy action this step: either the fallback runs, or we hold until the re-query next step.
                    if fallback.active:
                        source = SOURCE_FALLBACK
                        action = fallback.command(joints, lambda q: safety_filter.check_config(q, curr_obs))
                    else:
                        source = SOURCE_REQUERY_HOLD
                        action = np.concatenate([joints[:7], [last_gripper]])
                else:
                    # Select current action to execute from chunk
                    policy_action = pred_action_chunk[actions_from_chunk_completed].astype(np.float64)
                    actions_from_chunk_completed += 1
                    target = policy_action[:7]
                    gripper = float(np.clip(policy_action[-1], 0.0, 1.0))
                    if args.binarize_gripper and not chunk_is_hold:
                        gripper = 1.0 if gripper > 0.5 else 0.0
                    action = np.concatenate([target, [gripper]])

                    if use_filter:
                        t_filter = time.time()
                        clamped_preview = np.clip(target, joints - args.max_joint_delta, joints + args.max_joint_delta)
                        ctx = StepContext(t_step=t_step, k=actions_from_chunk_completed - 1, new_chunk=new_chunk, obs=curr_obs,
                                          chunk=pred_action_chunk, action=np.concatenate([clamped_preview, [gripper]]))
                        if chunk_decision.action == Action.ERROR:
                            decision = chunk_decision  # this chunk was never checked: every step of it is unchecked
                        else:
                            decision = _call_filter(lambda: safety_filter.on_step(ctx))
                        filter_ms = 1000 * (time.time() - t_filter)
                        counts["flagged"] += decision.action != Action.CONTINUE or decision.speed_scale < 1.0
                        counts["filter_errors"] += decision.action == Action.ERROR

                    if acting:
                        if decision.action == Action.CONTINUE:
                            requery_streak = 0
                            # a NaN scale must mean "do not move", not full speed (NaN < 1.0 is False)
                            applied_scale = float(np.clip(decision.speed_scale, 0.0, 1.0)) if np.isfinite(decision.speed_scale) else 0.0
                            if applied_scale < 1.0:
                                counts["slowed_steps"] += 1
                                step = np.clip(action[:7] - joints[:7], -args.max_joint_delta, args.max_joint_delta)
                                action[:7] = joints[:7] + applied_scale * step
                        elif decision.action == Action.REQUERY:
                            requery_streak += 1
                            counts["requeries"] += 1
                            if requery_streak > args.max_requeries:
                                fallback.engage(Action.HOLD, joints, last_gripper, "re-queries keep being rejected")
                                source = SOURCE_FALLBACK
                                action = fallback.command(joints, lambda q: safety_filter.check_config(q, curr_obs))
                            else:
                                force_requery = True
                                source = SOURCE_REQUERY_HOLD
                                action = np.concatenate([joints[:7], [last_gripper]])
                        else:  # HOLD / RETRACT / STOP / ERROR
                            fallback.engage(decision.action, joints, last_gripper, decision.reason or decision.action.name)
                            source = SOURCE_FALLBACK
                            action = fallback.command(joints, lambda q: safety_filter.check_config(q, curr_obs))

                if args.force_hold_at is not None and t_step >= args.force_hold_at:
                    # braking measurement: one fixed hold target, the joints measured at step force_hold_at
                    if t_step == args.force_hold_at:
                        forced_hold_q = joints[:7].copy()
                        print(f"\n[t={t_step}] FORCED HOLD at {np.round(forced_hold_q, 3)}")
                    action = np.concatenate([forced_hold_q, [last_gripper]])
                    source = SOURCE_FALLBACK
                    if t_step >= args.force_hold_at + args.force_hold_steps:
                        end_after_step = "forced hold done"

                if acting and source != SOURCE_POLICY and first_intervention_step < 0:
                    # (also when the chunk check, not the step check, made the fallback or the re-query hold act)
                    first_intervention_step = t_step
                    why = decision if decision.action != Action.CONTINUE else chunk_decision
                    print(f"\n[t={t_step}] FILTER INTERVENES: {why.action.name} ({why.reason or fallback.reason})")

                # Last guard: never send NaN or inf (np.clip keeps NaN). Hold where the arm is, keep the gripper.
                if not np.all(np.isfinite(action)):
                    print(f"\n[t={t_step}] NON-FINITE COMMAND {np.round(action, 3)}: holding instead")
                    action = np.concatenate([joints[:7], [last_gripper]])
                    counts["filter_errors"] += 1
                # Safety: limit how far each joint target may lead the measured joints (every command, fallback too).
                target = np.clip(action[:7], joints - args.max_joint_delta, joints + args.max_joint_delta)
                clamped = not np.allclose(target, action[:7])
                n_clamped += clamped
                action = np.concatenate([target, [float(action[7])]])
                last_gripper = float(action[7])
                counts["fallback_steps"] += source == SOURCE_FALLBACK

                if recorder is not None:
                    images = {"wrist": curr_obs["wrist_image"], "left": curr_obs["left_image"], "right": curr_obs["right_image"]}
                    if args.save_stereo_right:
                        images["left_stereo_right"] = curr_obs["left_image_stereo_right"]
                        images["right_stereo_right"] = curr_obs["right_image_stereo_right"]
                    extra = {}
                    if use_filter:
                        extra.update({
                            # see safety_filter.Action; -1 = the step check did not run (fallback / re-query hold step)
                            "filter_action": int(decision.action) if source == SOURCE_POLICY else -1,
                            "filter_margin": float(decision.margin),
                            "filter_speed_scale": float(decision.speed_scale),
                            "filter_chunk_action": int(chunk_decision.action),
                            "filter_chunk_margin": float(chunk_decision.margin),
                            "filter_ms": filter_ms,
                            **{f"filter_{k}": float(v) for k, v in decision.extras.items()},
                            # the chunk check's numbers too (e.g. u), logged even on steps the fallback commands
                            **{f"filter_chunk_{k}": float(v) for k, v in chunk_decision.extras.items()},
                        })
                    if acting:
                        extra.update({
                            "source": source,  # 0 policy, 1 hold while re-querying, 2 fallback
                            "fallback_stage": int(fallback.stage) if fallback.active else 0,
                            "applied_speed_scale": applied_scale,
                        })
                    if perception is not None:
                        extra.update({k: v for k, v in curr_obs["human"].log_dict().items()})
                        extra["human_age"] = float(curr_obs["human_age"])
                        extra["perception_ms"] = float(perception.proc_ms)
                    recorder.add_step(
                        images,
                        time=start_time,
                        joint_position=joints,
                        gripper_position=curr_obs["gripper_position"],
                        cartesian_position=curr_obs["cartesian_position"],  # robot-reported pose, checks the FK
                        policy_action=policy_action,  # raw model output for this step (NaN if no policy action)
                        executed_action=action,  # what was sent, after filter, fallback and clamp
                        new_chunk=new_chunk,
                        k_in_chunk=actions_from_chunk_completed - 1,
                        clamped=clamped,
                        # time spent so far in this step before env.step, includes the server call on new chunks
                        loop_ms=1000 * (time.time() - start_time),
                        **extra,
                    )

                if not args.dry_run:
                    env.step(action)

                if end_after_step:
                    end_reason = end_after_step
                    print(f"\n[t={t_step}] {end_after_step}: arm holding, rollout ends.")
                    break

                if acting and fallback.stopped:
                    end_reason = "filter_stop"
                    print(f"\n[t={t_step}] FALLBACK STOP ({fallback.reason}). Arm holding; operator takes over.")
                    break

                # Sleep to match DROID data collection frequency
                elapsed_time = time.time() - start_time
                if elapsed_time < 1 / DROID_CONTROL_FREQUENCY:
                    time.sleep(1 / DROID_CONTROL_FREQUENCY - elapsed_time)
            except KeyboardInterrupt:
                end_reason = "ctrl_c"
                break
    except BaseException as e:
        end_reason = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        print(f"Rollout ended ({end_reason}) after {t_step + 1} steps; {n_clamped} steps had joint targets clamped.")
        if use_filter:
            print(f"Safety filter {safety_filter.name} ({args.filter_mode}): {counts}")
        if recorder is not None:
            out_dir = recorder.close(
                end_reason=end_reason,
                num_clamped_steps=n_clamped,
                dry_run=args.dry_run,
                filter_counts=counts,
                first_intervention_step=first_intervention_step,
                num_filter_flagged_steps=counts["flagged"],
                num_filter_errors=counts["filter_errors"],
            )
            print(f"Saved wrist/left/right videos + trajectory to {out_dir}")
    return end_reason


def _make_env(args):
    """RobotEnv, without the reset to home in a dry run. Older DROID versions have no do_reset argument; then the
    constructor always moves the arm home, so a dry run asks before creating the env."""
    import inspect

    kw = dict(action_space="joint_position", gripper_action_space="position")
    try:
        has_do_reset = "do_reset" in inspect.signature(RobotEnv.__init__).parameters
    except (TypeError, ValueError):
        has_do_reset = False
    if has_do_reset:
        return RobotEnv(**kw, do_reset=not args.dry_run)
    if args.dry_run and input("This DROID version moves the arm home when the env is created, even in a dry run. "
                              "Type MOVE to allow that (anything else exits): ").strip() != "MOVE":
        raise SystemExit("not confirmed; exiting without moving the robot.")
    return RobotEnv(**kw)


def _start_perception(args, env):
    """Build the cameras from the DROID calibration (or --calibration-json) and start the perception thread."""
    import json

    from perception import PerceptionThread, PoseTriangulator, RecordedPerception, cameras_from_metadata

    if args.person_replay is not None:
        print(f"PERSON REPLAY: the filter sees the person recorded in {args.person_replay}, NOT the live cameras.")
        if input("Nobody may be in the workspace. Type REPLAY to continue: ").strip() != "REPLAY":
            raise SystemExit("not confirmed; exiting without moving the robot.")
        return RecordedPerception(str(args.person_replay))

    if args.calibration_json is not None:
        meta = json.loads(Path(args.calibration_json).read_text())
    else:
        obs = env.get_observation()
        meta = {"camera_extrinsics": obs.get("camera_extrinsics"), "camera_intrinsics": obs.get("camera_intrinsics")}
    try:
        cams = cameras_from_metadata(meta, [args.left_camera_id, args.right_camera_id])
    except KeyError as e:
        raise SystemExit(f"perception needs the exterior camera calibration: {e}. Calibrate the rig or pass --calibration-json.")
    print("Perception: MediaPipe Pose on both exterior cameras, triangulated in the robot base frame. Intrinsics "
          f"image sizes (inferred from the principal point): {[c.hw for c in cams]}; check they match the camera mode.")
    return PerceptionThread(PoseTriangulator(cams, model_complexity=args.perception_model_complexity))


def _call_filter(fn) -> Decision:
    """Run a filter callback; a crashing filter must never crash the rollout, so log it as an ERROR decision."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"\n[safety filter error] {type(e).__name__}: {e}")
        return Decision(Action.ERROR, float("nan"), f"{type(e).__name__}: {e}")


def _resize(image: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> (360, 640, 3). DROID's 16:9 frames need no padding."""
    h, w = POLICY_IMAGE_HW
    if image.shape[:2] == (h, w):
        return np.ascontiguousarray(image)
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def _extract_observation(args: Args, obs_dict, *, save_to_disk=False):
    image_observations = obs_dict["image"]
    left_image, right_image, wrist_image = None, None, None
    left_image_r, right_image_r = None, None
    for key in image_observations:
        # Note the "left" below refers to the left camera in the stereo pair.
        # The model is only trained on left stereo cams, so we only feed those.
        if args.left_camera_id in key and "left" in key:
            left_image = image_observations[key]
        elif args.right_camera_id in key and "left" in key:
            right_image = image_observations[key]
        elif args.wrist_camera_id in key and "left" in key:
            wrist_image = image_observations[key]
        # Right image of each exterior stereo pair: never sent to the model, only recorded for 3D perception.
        elif args.left_camera_id in key and "right" in key:
            left_image_r = image_observations[key]
        elif args.right_camera_id in key and "right" in key:
            right_image_r = image_observations[key]

    for name, cam_id, image in [
        ("left", args.left_camera_id, left_image),
        ("right", args.right_camera_id, right_image),
        ("wrist", args.wrist_camera_id, wrist_image),
    ]:
        if image is None:
            raise RuntimeError(
                f"{name} camera serial {cam_id} not found in observation; available image keys: "
                f"{sorted(image_observations)}. Pass --{name}-camera-id=<serial>."
            )
    if args.save_stereo_right and (left_image_r is None or right_image_r is None):
        raise RuntimeError(
            "--save-stereo-right is on but a right stereo image is missing; available image keys: "
            f"{sorted(image_observations)}. Pass --no-save-stereo-right to record without it."
        )

    # Drop the alpha dimension, then BGR -> RGB
    left_image = np.ascontiguousarray(left_image[..., :3][..., ::-1])
    right_image = np.ascontiguousarray(right_image[..., :3][..., ::-1])
    wrist_image = np.ascontiguousarray(wrist_image[..., :3][..., ::-1])
    if left_image_r is not None:
        left_image_r = np.ascontiguousarray(left_image_r[..., :3][..., ::-1])
    if right_image_r is not None:
        right_image_r = np.ascontiguousarray(right_image_r[..., :3][..., ::-1])

    # In addition to image observations, also capture the proprioceptive state
    robot_state = obs_dict["robot_state"]
    cartesian_position = np.array(robot_state["cartesian_position"])
    joint_position = np.array(robot_state["joint_positions"])
    gripper_position = np.array([robot_state["gripper_position"]])  # closed fraction, as in DROID data

    # Save the images to disk so that they can be viewed live while the robot is running
    if save_to_disk:
        combined_image = np.concatenate([_resize(wrist_image), _resize(left_image), _resize(right_image)], axis=1)
        Image.fromarray(combined_image).save(Path(__file__).parent / "robot_camera_views.png")

    return {
        "left_image": left_image,
        "right_image": right_image,
        "wrist_image": wrist_image,
        "left_image_stereo_right": left_image_r,
        "right_image_stereo_right": right_image_r,
        "cartesian_position": cartesian_position,
        "joint_position": joint_position,
        "gripper_position": gripper_position,
    }


if __name__ == "__main__":
    args: Args = tyro.cli(Args)
    main(args)
