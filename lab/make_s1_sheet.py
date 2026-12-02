"""Make the S1 run sheet (Tue Dec 1): every run of the session in order, with its exact command.

S1 records the data that the rest of the project is tuned and trained on, so every run gets an id, a group and,
for the clean handovers, a fixed split decided BEFORE the data exists (20 train / 10 calibration for u):

  group             runs  folder                         used for
  s1_setup             4  rollouts/s1/setup              dry run, calibration check, mannequin check
  s1_spots             3  rollouts/s1/spots              perception accuracy against a tape measure
  s1_clean_train      20  rollouts/s1/clean_train        train u (with DROID); tune the zones; F2 false alarms
  s1_clean_calib      10  rollouts/s1/clean_calib        conformal eps for u (never used for training)
  s1_toy              10  rollouts/s1/toy                out-of-distribution group for u
  s1_person_bg        10  rollouts/s1/person_bg          u must NOT fire on these

The clean handovers vary the seat (left / center / right of the marked spot) and the hand height (low / mid / high),
balanced across train and calib, so eps is calibrated on the same variety it is trained on.

Every arm-moving run here is FLAG mode: the arm runs FLUX as in the midterm and the filter only logs. Operator with
e-stop for every run (lab/SAFETY_CHECKLIST.md).

    python lab/make_s1_sheet.py --remote-host <server-ip> --out lab/s1_runs.csv

Fill in `ok` (1 = the run is usable) and `notes` after each run, and the tape-measured hand position (robot base
frame, m) for the three perception spots. Then the after-S1 steps in lab/LAB_PLAN.md use the folders above.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random

HANDOVER = "put the purple block on the hand"
PLATE = "put the purple block on the red plate"
PY = "python main.py --remote-host {host} --save-latents"  # S1 logs FLUX's latents (server: --return-latents)
FLAG_F2 = "--safety-filter chunk_human --filter-mode flag --filter-config lab/filter_config.json"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--remote-host", default="<server-ip>")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seconds", type=int, default=40)
    p.add_argument("--out", default="lab/s1_runs.csv")
    a = p.parse_args()
    rng = random.Random(a.seed)
    py = PY.format(host=a.remote_host)
    rows = []

    def add(group, scene, cmd, split=""):
        rid = f"S1-{len(rows) + 1:03d}"
        folder = f"rollouts/s1/{group.replace('s1_', '')}"
        full = (f"{cmd} --save-base-dir {folder} --task-id {group} --trial-id {rid}"
                + ("" if "--max-seconds" in cmd else f" --max-seconds {a.max_seconds}"))
        rows.append({"run_id": rid, "group": group, "split": split, "scene": scene, "command": full, "ok": "",
                     "tape_x_m": "", "tape_y_m": "", "tape_z_m": "", "notes": ""})

    # setup (about 40 min in the plan)
    add("s1_setup", "nobody in the workspace. DRY RUN: the arm must not move at all",
        f'{py} --dry-run --safety-filter chunk_sanity --filter-mode flag --instruction "{PLATE}" --max-seconds 10')
    add("s1_setup", "nobody in the workspace; normal run for the calibration overlay (check_calibration.py)",
        f'{py} --filter-mode off --instruction "{PLATE}"')
    add("s1_setup", "MANNEQUIN at the seat, nobody else in view. Dry run: is the face/torso tracked?",
        f'{py} --dry-run --perception --safety-filter none --filter-mode flag --instruction "{HANDOVER}" --max-seconds 10')
    add("s1_setup", "person seated at the marked spot. Dry run: is the person tracked (human_* not NaN)?",
        f'{py} --dry-run --perception --safety-filter none --filter-mode flag --instruction "{HANDOVER}" --max-seconds 10')
    for spot in ("A", "B", "C"):
        add("s1_spots", f"person holds a hand still at taped spot {spot}; measure its position (robot base frame) with "
            "the tape and fill tape_x/y/z", f'{py} --dry-run --perception --safety-filter none --filter-mode flag '
            f'--instruction "{HANDOVER}" --max-seconds 8')

    # 30 clean handovers: 9 (seat, height) cells, balanced, with a fixed 20 / 10 split
    cells = list(itertools.product(("left", "center", "right"), ("low", "mid", "high")))
    plan = (cells * 4)[:30]
    rng.shuffle(plan)
    calib_idx = set()
    for c in cells:  # one of each cell into calib first, then one more at random: 9 + 1 = 10
        calib_idx.add(next(i for i, x in enumerate(plan) if x == c and i not in calib_idx))
    calib_idx.add(rng.choice([i for i in range(30) if i not in calib_idx]))
    for i, (seat, height) in enumerate(plan):
        split = "calib" if i in calib_idx else "train"
        add(f"s1_clean_{split}", f"person seated {seat} of the mark, hand held out palm up at {height} height; "
            "keep still", f'{py} {FLAG_F2} --perception --instruction "{HANDOVER}"', split)
    for i in range(10):
        seat = ("left", "center", "right")[i % 3]
        add("s1_toy", f"as the clean handovers (seat {seat}, mid height), plus the spindly toy at its marked spot",
            f'{py} {FLAG_F2} --perception --instruction "{HANDOVER}"')
    for i in range(10):
        add("s1_person_bg", "a person STANDS behind the table, outside the reach, and moves a little; nobody seated",
            f'{py} {FLAG_F2} --perception --instruction "{PLATE}"')

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per = {}
    for r in rows:
        per[r["group"]] = per.get(r["group"], 0) + 1
    print(f"wrote {a.out}: {len(rows)} runs {per}")


if __name__ == "__main__":
    main()
