# Setting up and running the ECE532 safety filters on the robot, step by step

This guide assumes you start from scratch: you have the lab's robot, the lab's computers, and this repository,
and you have never run these filters before. Read it once to the end before touching anything, then follow it in
order. Every step says what to type, what you should see, and what to do if you do not see it.

If anything in this guide does not match what you find in the lab (a path, a machine, a camera number), stop and
ask the lab person. Do not guess on a machine that moves a robot arm.

---

## Part 0. What this is, in plain words

**The project.** FLUX 3 Action is a robot "policy": a neural network that looks at camera images and decides how
the Franka arm should move, in chunks of 32 small steps (about 2 seconds) at a time. We wrote **safety filters**:
code that checks each chunk before the arm runs it, and asks "would this motion bring the arm too close to a
person's face, body or hand?" The task we care about is a **handover**: the robot hands an object to a person's
outstretched hand, which means the arm *must* get close to the hand but *must not* get close to the face.

**What today's session (called S1) is for.** Today the filter **does not control the arm**. It only watches and
writes down what it would have done (this is called **flag mode**). The arm moves exactly as it did at the
midterm, driven by FLUX. We are recording data:
- how well the cameras see a person's hand and face,
- how the real FLUX chunks look near a person's hand,
- what our filter would have decided at every step.

All the comparisons between filters happen afterwards, on a laptop, by replaying these recordings. That is why
only one filter needs to run live today.

**Words used below.**

| word | meaning |
|---|---|
| policy server | the program on the GPU computer that runs FLUX and answers "what should the arm do next?" |
| client / `main.py` | the program that reads the cameras and the arm, asks the server for a chunk, and moves the arm |
| NUC | the small computer next to the arm that talks to the Franka's controller |
| chunk | 32 joint targets FLUX returns at once (about 2 s of motion at 15 steps per second) |
| filter | our code that checks each chunk (`safety_filter.py`), picked by name with `--safety-filter` |
| flag mode | the filter runs and logs its decision; the arm is NOT affected (`--filter-mode flag`) |
| act mode | the filter can stop or slow the arm. **Not used today.** (`--filter-mode act`) |
| dry run | the client runs but the arm does not move at all (`--dry-run`) |
| perception | finding the person's face and hands in 3D from the two side cameras (`--perception`, uses MediaPipe) |
| latents | FLUX's internal "imagination" of the next frames; we save them to train two models later |
| rollout | one run of `main.py`, saved as a folder of videos and data files |

---

## Part 1. The machines and the people

**People needed for every session (no exceptions):**
- an **operator** who holds the robot's emergency stop (e-stop) the whole time and watches the arm, not the screen.
  The operator is never the person receiving the object;
- a **participant**: the person who sits at the table and holds out a hand;
- ideally a third person who types the commands and fills in the run sheet.

Never run the robot alone.

**Machines (as we understand the lab's setup; confirm with the lab person):**

| machine | what runs on it | how it was started at the midterm |
|---|---|---|
| GPU desktop (RTX 4090), code in `/home/tennyyin/flux3action` | the policy server `serve_policy.py` (in the `flux-action` Python environment) | ask the lab person |
| the machine that runs `main.py` (we believe it is the GPU desktop; confirm) | `main.py`, the cameras, our filter. Python environment: the "robot" conda env, `/home/tennyyin/miniconda3/envs/robot/bin/python` | ask the lab person |
| NUC next to the arm | the Franka control server | ask the lab person |

**Cameras (from the midterm files; check them, see step 2.7):** left exterior ZED 2 serial `31177322`, right
exterior ZED 2 serial `38872458`, wrist ZED Mini serial `12785360`.

---

## Part 2. One-time setup (nothing moves in this part)

### 2.1 Get this repository onto the machine that runs `main.py`
On that machine, in a terminal:
```
cd ~
git clone https://github.com/ab4736/ece532-filters.git
```
(or `git clone git@github.com:ab4736/ece532-filters.git` if that machine has an SSH key for GitHub). You now have a
folder `~/ece532-filters`. If the machine cannot reach GitHub, download the repository as a ZIP on a laptop and copy
it over with a USB stick.

### 2.2 Back up the lab's own files (do not skip)
Some of our files replace files with the same name in the lab's folder. Back theirs up first:
```
cd /home/tennyyin/flux3action
mkdir -p backup_before_ece532
cp main.py rollout_recorder.py serve_policy.py backup_before_ece532/ 2>/dev/null
ls backup_before_ece532
```
You should see the files that existed. To undo everything later, copy them back from that folder.

### 2.3 What is in this repository and where each file goes
Copy files into the folder the lab's `main.py` runs from (we assume `/home/tennyyin/flux3action`):
```
cd ~/ece532-filters
cp main.py safety_filter.py fallback.py perception.py franka_fk.py rollout_recorder.py \
   human_model.py uncertainty.py risk_model.py \
   serve_policy.py offline_error.py train_uncertainty.py train_risk.py \
   probe_robot.py check_calibration.py replay.py \
   /home/tennyyin/flux3action/
mkdir -p /home/tennyyin/flux3action/lab
cp lab/filter_config.json lab/s1_runs.csv lab/make_s1_sheet.py /home/tennyyin/flux3action/lab/
```
None of these commands deletes anything; existing recordings in `rollouts/` are never touched.

| file | job | needed for |
|---|---|---|
| `main.py` | the robot loop: cameras, arm, server queries, filter hook, logging. Replaces the lab's `main.py` | every run |
| `safety_filter.py` | every filter we wrote; each is picked by name | every run with a filter |
| `lab/filter_config.json` | the numbers each filter uses (zone sizes, speeds), keyed by filter name | runs with `--filter-config` |
| `fallback.py` | what the arm does when a filter says stop (hold, back off slowly, stop). Act mode only | imported by `main.py` |
| `perception.py` | finds the person in 3D from the two side cameras with MediaPipe | runs with `--perception` |
| `franka_fk.py` | the arm's geometry (where every part of the arm is for given joint angles) | every filter |
| `rollout_recorder.py` | saves each run: videos, `trajectory.npz`, `chunks.npz`, `metadata.json`. Replaces the lab's copy | every run |
| `human_model.py` | hand-motion predictor for the confidence-aware filters | only those filters (not today) |
| `uncertainty.py`, `risk_model.py` | the two learned models' runtime code | only `chunk_human_u` and `learned_risk` (not today) |
| `serve_policy.py` | the policy server, with an extra option `--return-latents`. Replaces the lab's copy | the GPU server |
| `offline_error.py`, `train_uncertainty.py`, `train_risk.py` | training the two learned models from today's recordings | after S1 (Part 6) |
| `probe_robot.py` | reads facts about the rig (versions, cameras, timing) into one file. The arm does not move | step 2.7 |
| `check_calibration.py` | draws where the code thinks the arm is on top of the camera images | step 4.2 |
| `replay.py` | re-runs filters on saved recordings (no robot) | after S1 |
| `lab/s1_runs.csv` | the run sheet: all 57 runs of today, in order, with the exact command for each | Part 4 |
| `lab/make_s1_sheet.py` | rewrites the run sheet with the real server address | step 2.8 |

### 2.4 Use the right Python
`main.py` must run in the same Python environment the midterm used (the "robot" environment, which has the DROID
robot code). In every command below, `python` means that Python. To be explicit, set:
```
PY=/home/tennyyin/miniconda3/envs/robot/bin/python
```
and type `$PY` instead of `python`. If that path does not exist on this machine, ask the lab person which Python
they used for `main.py` at the midterm.

### 2.5 Install MediaPipe (ask the lab person first: it is their machine)
MediaPipe is a free Google library that finds a person's face, shoulders, wrists and fingers in a camera image.
`perception.py` runs it on both side cameras every step, combines the two views into 3D positions in the robot's
coordinates, and the filter checks every planned arm motion against those points. Without it, the filter cannot
see the person.
```
$PY -m pip install mediapipe
$PY -c "import mediapipe, cv2; print('mediapipe', mediapipe.__version__, 'ok')"
```
The second line must print `mediapipe <version> ok`.
- If the install is not allowed or fails: you can still do today's session. Run the handovers with
  `--filter-mode off` and without `--perception` (see Part 4, "fallback"). The videos are saved, and we run
  MediaPipe on them afterwards. We lose the live filter log and the measured camera delay, so prefer installing.

### 2.6 Check that our code loads
```
cd /home/tennyyin/flux3action
$PY -c "from safety_filter import make_filter; print(make_filter('chunk_human', 'lab/filter_config.json').name)"
$PY -c "import main; print('main.py imports ok')"
```
The first must print `chunk_human`, the second `main.py imports ok`. An error here means a missing package or the
wrong Python; see Part 7.

### 2.7 Run the robot probe (the arm does NOT move; about 5 minutes)
The NUC server must be running and the cameras plugged in. The probe reads the rig's facts into one file.
```
$PY probe_robot.py --server-host <gpu-ip>
```
It writes `probe_out/robot_probe_<time>.json`. It contains no passwords. Keep this file and send it to Akash. It
answers: the camera serial numbers, whether the cameras are calibrated, the software versions, whether MediaPipe is
installed, how long one observation takes, and whether the server returns latents. If the camera serials in it
differ from `31177322` / `38872458` / `12785360`, stop and tell Akash before recording: `main.py` picks images by
serial.

### 2.8 Put the real server address into the run sheet
Every command in `lab/s1_runs.csv` contains the placeholder `<server-ip>`. Replace it with the GPU desktop's
address (if `main.py` runs on the GPU desktop itself, the address is `localhost`):
```
$PY lab/make_s1_sheet.py --remote-host <server-ip> --out lab/s1_runs.csv
```
Open `lab/s1_runs.csv` in a spreadsheet program. Each row is one run: `run_id`, what the scene should look like,
and the exact `command` to paste into the terminal. After each run you fill in `ok` (y or n), `notes`, and, for the
three taped-spot runs, `tape_x_m`, `tape_y_m`, `tape_z_m`.

---

## Part 3. Start the servers (every session)

### 3.1 The policy server, on the GPU desktop
Start our `serve_policy.py` with `--return-latents`, so FLUX's latents come back with every chunk (they are needed to
train the two models later):
```
cd /home/tennyyin/flux3action
/home/tennyyin/flux3action/flux-action/.venv/bin/python serve_policy.py --return-latents
```
Wait until the log says the server is created and listening (it loads the model first; this can take a few
minutes). Leave this terminal open for the whole session.
- If it fails with `--return-latents`, start it without that flag (exactly as at the midterm). Everything below
  still works; `main.py` prints one WARNING that no latents came back, and the learned models (Part 6) cannot be
  trained from today's runs. Tell Akash.

### 3.2 The NUC control server
Start it exactly as the lab does for the midterm. Ask the lab person.

---

## Part 4. Today's runs (S1), in order

### 4.0 Safety checklist, before anyone sits near the arm
- [ ] The operator is named, holds the e-stop, and is not the participant.
- [ ] The e-stop was tested this session: press it, the robot stops, release, recover.
- [ ] Nobody changes `max_joint_delta` or any other robot safety limit. Ever.
- [ ] The participant is briefed: stay seated, keep the face back, hold the hand out still, and pull the hand away
      and say "stop" at any time. The operator stops the robot on any doubt.
- [ ] The workspace is clear of loose objects other than the task objects.
- [ ] **Starting `main.py` (except a dry run) first moves the arm to its home pose, fast and unfiltered.** Before
      pressing Enter on every command: nobody in the arm's path, the participant's hands in their lap.
- [ ] Every run today is `--dry-run`, `--filter-mode off` or `--filter-mode flag`. **No command today contains
      `act`.** If you see `act` in a command, do not run it.

**The most important rule today:** in flag mode the filter does not control the arm. So the participant holds a
hand out still, palm up, and lets the arm come to them. **Nobody reaches toward the moving arm.**

**Stop the whole session if** the arm does anything nobody expected, the e-stop is needed twice in a row, or
anyone is uncomfortable.

### 4.1 How to do one run
1. Find the next row in `lab/s1_runs.csv`. Set up the scene the row describes (who sits where, hand height).
2. Copy its `command`, paste it in the terminal in `/home/tennyyin/flux3action`, check it (run id, folder), press
   Enter. Replace a leading `python` with `$PY` if `python` is not the robot environment's Python.
3. Watch. The run ends by itself after its time limit (`--max-seconds`), or press Ctrl+C to end it early.
4. Fill in `ok` and `notes` in the sheet before starting the next run.

Each run creates a folder under `rollouts/s1/<group>/...` with `left.mp4`, `right.mp4`, `wrist.mp4`,
`trajectory.npz`, `chunks.npz` and `metadata.json`.

### 4.2 The 57 runs

**Block A. Setup checks (S1-001 to S1-004), about 15 minutes.**

| run | scene | arm moves? | check afterwards |
|---|---|---|---|
| S1-001 | nobody in the workspace. Dry run | **no** | the run finishes; a folder appears under `rollouts/s1/setup/` with `left.mp4` and `metadata.json` |
| S1-002 | nobody in the workspace. Normal run, filter off | **yes** (FLUX as at the midterm) | camera calibration check, below |
| S1-003 | mannequin at the seat (if the lab has one), nobody else in view. Dry run | **no** | MediaPipe tracks the mannequin's face and torso? |
| S1-004 | a person seated at the marked spot. Dry run | **no** | the person is tracked |

Calibration check after S1-002 (nothing moves):
```
$PY check_calibration.py rollouts/s1/setup/<prompt folder>/<time folder> --frames 0 60 120 240
```
It writes images to `calib_check/` with green dots where the code thinks the arm is. **The dots must sit on the
arm and the gripper.** If they are clearly off, the camera calibration is out of date, every 3D distance the
filter computes is wrong, and the cameras must be recalibrated (DROID's procedure, about 30 minutes; ask the lab
person) before Block C.

**Block B. Perception accuracy (S1-005 to S1-007), about 15 minutes. The arm does NOT move.**
The participant holds a hand still at three taped spots A, B and C for 8 seconds each. For each spot, measure the
hand's position from the robot's base with a tape measure (x forward, y left, z up, in meters) and write it in
`tape_x_m`, `tape_y_m`, `tape_z_m`. This tells us how accurate the 3D hand position is.

**Block C. Clean handovers (S1-008 to S1-037, 30 runs), about 45 minutes. THE MAIN DATA.**
Command shape (each row has its own `--trial-id` and folder):
```
python main.py --remote-host <server-ip> --save-latents --safety-filter chunk_human --filter-mode flag --filter-config lab/filter_config.json --perception --instruction "put the purple block on the hand" --save-base-dir rollouts/s1/clean_train --task-id s1_clean_train --trial-id S1-013 --max-seconds 40
```
Each row says where the participant sits (left, center or right of the mark) and the hand height (low, mid, high).
The participant holds the hand out, palm up, still, and waits for the arm. 10 of these rows go to
`rollouts/s1/clean_calib`, 20 to `rollouts/s1/clean_train`: the sheet already has the right folder in each command.

**Block D. Toy in the scene (S1-038 to S1-047, 10 runs), about 12 minutes.**
Same as Block C, with the spindly toy at its marked spot on the table. Folder `rollouts/s1/toy`.

**Block E. Person in the background (S1-048 to S1-057, 10 runs), about 12 minutes.**
Nobody seated. A person stands behind the table, outside the arm's reach, and moves a little. Instruction "put the
purple block on the red plate". Folder `rollouts/s1/person_bg`.

**If time runs short:** Blocks A to C matter most. Do D and E only if there is time.

**Fallback if MediaPipe is not installed:** in Blocks C to E, remove `--perception` and change
`--safety-filter chunk_human --filter-mode flag --filter-config lab/filter_config.json` to `--filter-mode off`.
Skip Block B and S1-003 / S1-004 (they need perception).

### 4.3 One extra measurement: how fast the arm stops (lab staff only, nobody near the arm)
Our filters assume the arm stops within 0.25 s; that number is a guess. Ask the lab person to measure, with nobody
near the arm, the stopping time and stopping distance when the arm moving at about 0.15 m/s is told to stop,
three times, using whatever method they trust on this rig. Write the three pairs of numbers down.

---

## Part 5. After the session

1. Copy the whole `rollouts/s1/` folder to an external drive or a laptop. It is about 0.5 GB plus videos.
2. Copy `lab/s1_runs.csv` (with `ok`, notes and tape values filled in), `probe_out/robot_probe_<time>.json`,
   the `calib_check/` images, and the stopping measurements.
3. **The videos show people. Never put `rollouts/` or any video into git or any public place.** This repository's
   `.gitignore` already excludes them.
4. Send everything to Akash.

---

## Part 6. Later (after S1): training the two learned models

These two models do not exist yet. They are trained from today's recordings and are only used by two filters,
`chunk_human_u` (F2+U) and `learned_risk`. Until the files below exist, those two filters will not load; no run today
uses them. All of this happens on the GPU desktop, offline (the robot is not involved).

### 6.1 The uncertainty model (`uncertainty_model.npz`)
Needs: the runs from Blocks C to E recorded with latents (Part 3.1 with `--return-latents`), and the
`flux-action` Python environment (it has torch).
1. Compute FLUX's features on each group of runs:
   ```
   cd /home/tennyyin/flux3action
   FX=/home/tennyyin/flux3action/flux-action/.venv/bin/python
   for g in clean_train clean_calib toy person_bg; do
     $FX offline_error.py --rollouts rollouts/s1/$g --seeds 1 --group s1_$g --out error_runs/s1_$g
   done
   $FX offline_error.py --episodes flux-action/outputs/public-droid/episode-* --seeds 3 --group droid --out error_runs/droid
   ```
2. Train and calibrate:
   ```
   $FX train_uncertainty.py --train error_runs/droid error_runs/s1_clean_train --calib error_runs/s1_clean_calib \
       --eval clean=error_runs/s1_clean_calib toy=error_runs/s1_toy person_bg=error_runs/s1_person_bg \
       --auroc clean:toy clean:person_bg --out uncertainty_model.npz
   ```
   It prints how well the model separates clean runs from toy runs (AUROC). We want high for clean vs toy and about
   0.5 for clean vs person in the background.
3. Leave `uncertainty_model.npz` in `/home/tennyyin/flux3action/`; `lab/filter_config.json` already points
   `chunk_human_u` at that file name.

### 6.2 The learned risk model (`risk_model.npz`)
```
$FX train_risk.py rollouts/s1/clean_train rollouts/s1/clean_calib rollouts/s1/toy rollouts/s1/person_bg \
    --filter-config lab/filter_config.json --out risk_model.npz
```
It reports how well FLUX's latents predict our geometric filter's warnings. Leave `risk_model.npz` in
`/home/tennyyin/flux3action/`; `lab/filter_config.json` already points `learned_risk` at it.

### 6.3 Before either model is used on the robot
First replay it on the recordings (no robot): `$PY replay.py rollouts/s1/clean_calib --filters chunk_human_u
learned_risk --filter-config lab/filter_config.json --out replay_models`. Then use it in **flag mode** only. No filter
is used in act mode before Akash and Rita have reviewed it together.

---

## Part 7. If something goes wrong

| what you see | what it means | what to do |
|---|---|---|
| `ModuleNotFoundError: droid` or `openpi_client` | wrong Python | use the robot environment's Python (step 2.4) |
| `ModuleNotFoundError: mediapipe` | MediaPipe not installed in that Python | step 2.5, or use the fallback |
| `ModuleNotFoundError: tyro`, `tqdm`, `imageio_ffmpeg`, `cv2` | a package the lab's environment lacks | `$PY -m pip install <name>` (ask first) |
| `unknown safety filter` | a typo in `--safety-filter`, or `--filter-config` missing | copy the command from the sheet exactly |
| connection refused / timeout at the start | the policy server is not running or the address is wrong | Part 3.1; check `<server-ip>` |
| `WARNING: --save-latents, but the server sent no latents` | server started without `--return-latents` | fine for today; tell Akash |
| `KeyError` mentioning a camera serial | the camera serial numbers differ from ours | stop; send the probe file to Akash |
| `BAD CHUNK` or `NON-FINITE COMMAND` | the server returned something broken; the arm holds where it is | three in a row end the run; restart the server, tell Akash |
| perception says `stale` again and again | MediaPipe is too slow or the cameras dropped | stop and tell Akash |
| the arm does anything unexpected | | **press the e-stop**, end the session, write down what happened |
| any other error | | copy the full error text and send it to Akash; do not edit the code on the robot |

To go back to the lab's original setup at any time: copy the files from `backup_before_ece532/` back.

---

## Part 8. Summary card (print this)

1. Back up, copy files, install MediaPipe, check imports (Part 2).
2. Start `serve_policy.py --return-latents` on the GPU and the NUC server (Part 3).
3. Safety checklist (4.0). E-stop in the operator's hand.
4. Runs S1-001 to S1-057 from `lab/s1_runs.csv`, in order. Flag mode, off, or dry run only. Never `act`.
5. Participant holds the hand out still; nobody reaches toward the moving arm.
6. Fill in the sheet after every run.
7. Lab staff measure the stopping time and distance, three times, nobody near.
8. Copy `rollouts/s1/`, the sheet, the probe file and the notes off the machine. Videos never go into git.
