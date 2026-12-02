"""Fallback policy for act mode: hold, then retract slowly toward home, then stop for the operator.

This is the midterm's fallback. It commands joint targets through the same env.step as the policy, after
main.py's per-step joint clamp, so it can never move faster than the policy is allowed to.

Stages:
  HOLD     hold the joints measured when the fallback started, for `hold_s`. Then main.py asks the WAM for a new
           chunk; if the filter accepts it, the fallback is released and the policy continues.
  RETRACT  if the re-check fails: step toward the home pose by at most `retract_step` rad per joint per step
           (0.01 rad at 15 Hz = 0.15 rad/s). Before every retract step the filter checks the target configuration
           (filter.check_config); if that target is unsafe, go to STOP instead of moving. After `retract_s` main.py
           re-checks again.
  STOP     hold the current joints and end the rollout. The operator takes over.

The gripper keeps its last command in every stage: opening it could drop the object onto the person's hand.
There is a hard time limit `max_fallback_s` after which the fallback goes to STOP.

Python 3.9 compatible.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional

import numpy as np

from safety_filter import Action

DROID_HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])  # droid RobotEnv.reset_joints


@dataclasses.dataclass
class FallbackConfig:
    hold_s: float = 1.0  # hold this long before the first re-check
    retract_s: float = 2.0  # retract this long before the next re-check
    retract_step: float = 0.01  # rad per joint per control step while retracting
    max_fallback_s: float = 12.0  # then STOP no matter what
    max_failed_rechecks: int = 3  # then STOP
    # The fallback may hand control back to the policy and be needed again (the WAM keeps heading for the same
    # place). The n-th engagement in one rollout goes straight to STOP, so the arm does not cycle forever.
    max_engagements: int = 3


class Fallback:
    def __init__(self, cfg: FallbackConfig = FallbackConfig(), home: Optional[np.ndarray] = None,
                 clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.home = np.asarray(home if home is not None else DROID_HOME, dtype=np.float64)
        self.clock = clock
        self.stage: Optional[Action] = None  # None = inactive
        self._q_hold = None
        self._gripper = 0.0
        self._t_start = 0.0
        self._t_stage = 0.0
        self.failed_rechecks = 0
        self.engagements = 0
        self.reason = ""

    @property
    def active(self) -> bool:
        return self.stage is not None

    @property
    def stopped(self) -> bool:
        return self.stage == Action.STOP

    def engage(self, stage: Action, joints: np.ndarray, gripper: float, reason: str) -> None:
        """Start (or escalate) the fallback. A request for a lower stage than the current one is ignored."""
        stage = Action(max(int(stage), int(Action.HOLD))) if stage != Action.ERROR else Action.HOLD
        now = self.clock()
        if not self.active:
            self._t_start = now
            self.failed_rechecks = 0
            self._gripper = float(gripper)
            self.engagements += 1
            if self.engagements >= self.cfg.max_engagements:
                stage, reason = Action.STOP, f"fallback needed {self.engagements} times this rollout ({reason})"
        if self.active and stage <= self.stage:
            return
        self.stage = stage
        self._t_stage = now
        self._q_hold = np.asarray(joints[:7], dtype=np.float64).copy()
        self.reason = reason

    def release(self) -> None:
        self.stage = None
        self._q_hold = None
        self.reason = ""

    def due_for_recheck(self) -> bool:
        """True when main.py should ask the WAM for a new chunk to see if the policy can take over again."""
        if self.stage == Action.HOLD:
            return self.clock() - self._t_stage >= self.cfg.hold_s
        if self.stage == Action.RETRACT:
            return self.clock() - self._t_stage >= self.cfg.retract_s
        return False

    def recheck_failed(self, joints: np.ndarray) -> None:
        """The new chunk was rejected: escalate HOLD -> RETRACT -> STOP."""
        self.failed_rechecks += 1
        if self.failed_rechecks >= self.cfg.max_failed_rechecks or self.stage == Action.RETRACT and self._at_home(joints):
            self.engage(Action.STOP, joints, self._gripper, "re-checks keep failing")
        elif self.stage == Action.HOLD:
            self.engage(Action.RETRACT, joints, self._gripper, "re-check failed")
        else:  # RETRACT: keep retracting, restart its timer
            self._t_stage = self.clock()

    def command(self, joints: np.ndarray, check_config: Callable[[np.ndarray], float]) -> np.ndarray:
        """Joint target + gripper (8,) for this step. May escalate to STOP (unsafe retract target or time limit)."""
        if self.clock() - self._t_start >= self.cfg.max_fallback_s and self.stage != Action.STOP:
            self.engage(Action.STOP, joints, self._gripper, "fallback time limit")
        if self.stage == Action.RETRACT:
            current_joints = np.asarray(joints[:7], dtype=np.float64)
            step_toward_home = np.clip(self.home - current_joints, -self.cfg.retract_step, self.cfg.retract_step)
            target = current_joints + step_toward_home
            try:
                margin = float(check_config(target))
            except Exception as error:  # noqa: BLE001  a check that cannot run is a failed check
                margin = float("nan")
                stop_reason = f"retract check failed: {type(error).__name__}: {error}"
            else:
                stop_reason = "retract step would be unsafe"
            if not margin >= 0:  # negative or NaN: never retract into something we could not check
                self.engage(Action.STOP, joints, self._gripper, stop_reason)
            else:
                self._q_hold = target  # if we stop later, hold where the retract got to
                return np.concatenate([target, [self._gripper]])
        return np.concatenate([self._q_hold, [self._gripper]])

    def _at_home(self, joints: np.ndarray) -> bool:
        return bool(np.max(np.abs(np.asarray(joints[:7]) - self.home)) < 0.02)
