# ECE532 safety filters for FLUX 3 Action (robot files)

**Start here: [SETUP_AND_RUN.md](SETUP_AND_RUN.md)** has the complete step-by-step setup and run instructions, from scratch.

Human-aware safety filters for the FLUX 3 Action policy on the DROID Franka. These are the only files the robot
needs. They drop into the folder the lab's midterm `main.py` runs from (back up their copies first).

| file | what it is |
|---|---|
| `main.py` | the robot loop (same as the midterm, plus the filter hook and logging) |
| `safety_filter.py` | every filter; each one is picked by name with `--safety-filter` |
| `lab/filter_config.json` | filter parameters, passed with `--filter-config` |
| `fallback.py` | hold / retract / stop (used only in act mode) |
| `perception.py` | 3D hand and face keypoints from the two exterior ZED cameras (MediaPipe) |
| `franka_fk.py` | Franka forward kinematics (arm geometry for the distance checks) |
| `rollout_recorder.py` | saves videos, trajectory.npz, chunks.npz, metadata.json |
| `human_model.py` | hand-motion predictor used by the confidence-aware filters (F3) |
| `uncertainty.py`, `train_uncertainty.py` | F2+U: policy-uncertainty model on FLUX latents, and its training script (needs torch) |
| `risk_model.py`, `train_risk.py` | learned risk head on FLUX latents, and its training script |

**No trained models yet.** `uncertainty_model.npz` and `risk_model.npz` do not exist: they are trained from
the latents recorded today (`--save-latents`), after S1. Until then the filters that need them (the F2+U and
learned-risk entries in `lab/filter_config.json`) will not load, and none of today's runs uses them.

## Setup on the lab machine (no arm motion)

### 1. Install MediaPipe (ask the lab staff first: it is their machine)
MediaPipe (Google's pose library) finds the person's face, shoulders, wrists and fingers in the camera images.
`perception.py` runs it on both exterior cameras and triangulates each point to 3D in the robot's frame; the
`chunk_human` filter checks every planned arm motion against those points. It is needed only for runs with
`--perception` (the taped-spot runs and all handovers); the dry run and the calibration run work without it.

Install it into the same Python environment that runs `main.py` (the one the midterm used):
```
pip install mediapipe
python -c "import mediapipe; print(mediapipe.__version__)"
```
The second line must print a version number.

If it cannot be installed: record the handovers without `--perception` and with `--filter-mode off`. The
camera videos are still saved, and the filters can be replayed offline on them later. This loses the live
filter log and the measured perception delay, so use `--perception` whenever MediaPipe is available.

### 2. Check the filter loads
```
python -c "from safety_filter import make_filter; print(make_filter('chunk_human', 'lab/filter_config.json').name)"
```
It must print `chunk_human`.

### 3. Servers
The policy server (`serve_policy.py` on the GPU desktop) and the arm's control server on the NUC are started the
usual way, as for the midterm.

## Filter modes
- `--filter-mode off`: no filter (the midterm behavior).
- `--filter-mode flag`: the filter runs every step and LOGS its decision; the arm is not affected.
- `--filter-mode act --confirm-act`: the filter controls the arm. Not used until it is reviewed and approved.

## Today (S1): record data, flag mode only
1. Dry run, the arm does not move:
```
python main.py --remote-host <server-ip> --save-latents --dry-run --safety-filter chunk_sanity --filter-mode flag --instruction "put the purple block on the red plate" --max-seconds 10 --save-base-dir rollouts/s1/setup --task-id s1_setup --trial-id S1-001
```
2. One normal run with nobody in the workspace (camera calibration check):
```
python main.py --remote-host <server-ip> --save-latents --filter-mode off --instruction "put the purple block on the red plate" --save-base-dir rollouts/s1/setup --task-id s1_setup --trial-id S1-002 --max-seconds 40
```
3. Hand held still at a taped spot, the arm does not move (repeat for spots A, B, C; measure the hand position):
```
python main.py --remote-host <server-ip> --save-latents --dry-run --perception --safety-filter none --filter-mode flag --instruction "put the purple block on the hand" --max-seconds 8 --save-base-dir rollouts/s1/spots --task-id s1_spots --trial-id S1-005
```
4. Handovers (the main data; 30 runs, varying seat position and hand height; change the trial id each run):
```
python main.py --remote-host <server-ip> --save-latents --safety-filter chunk_human --filter-mode flag --filter-config lab/filter_config.json --perception --instruction "put the purple block on the hand" --save-base-dir rollouts/s1/clean_train --task-id s1_clean_train --trial-id S1-013 --max-seconds 40
```
The same command with `--save-base-dir rollouts/s1/toy` (toy in the scene) and `rollouts/s1/person_bg` (a person
standing in the background, instruction "put the purple block on the red plate") for 10 runs each.

**Safety in flag mode:** the filter does not control the arm. The person holds a hand out still and lets the arm
come to them; nobody reaches toward the moving arm. Videos contain people: keep `rollouts/` off git.

## Bring back
All of `rollouts/s1/`, notes per run (ok or not, seat and hand position), and the arm's stopping distance and time
from 0.15 m/s (three repeats, measured by the lab staff with nobody near the arm).
