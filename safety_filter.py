"""Safety filters for FLUX 3 Action on the DROID Franka, and the interface main.py calls.

How main.py uses a filter:

    filt.reset(instruction)                                    # once per rollout
    filt.on_new_chunk(obs, chunk, server_out) -> Decision      # each new 32-step chunk from the server
    filt.on_step(StepContext(...))            -> Decision      # every control step, before env.step
    filt.check_config(q, obs)                 -> margin        # used by the fallback before each retract step

Modes (main.py --filter-mode):
    off   the filter is not called.
    flag  the filter is called and its decision is LOGGED; the robot does what it would do without it.
    act   the decision is applied (main.py + fallback.py). Needs --confirm-act and a typed confirmation.

`obs` is main._extract_observation's dict plus, when perception runs, obs["human"] (perception.HumanState) and
obs["human_age"] (seconds since the frames it came from).

Filters (names for --safety-filter):
    none          never intervenes (F0 when used with --filter-mode act, so the logs have the same format).
    chunk_sanity  workspace box and gripper speed on the chunk; no human model. Tests the hook.
    ssm           F1, speed-and-separation monitoring: slow down near the person, hold below d_min.
    chunk_human   F2, the chunk check: is "the next action, then braking" safe against where the person could be
                  by then; and how far into the chunk does the arm stay clear of the person's keep-out zones.
    chunk_human_conf F3, F2 with a confidence-aware (Boltzmann, Bayesian beta) model of the hands.
    chunk_human_u F2+U, F2 combined with UNISafe's uncertainty term: margin = min(l_geo, kappa (eps - u)).
    learned_risk  H11, WAtcher-style learned chunk risk from FLUX's latents and the chunk, no perception.
Named variants of these (one changed choice each) live in lab/filter_config.json; see docs/HYPOTHESES.md.

All distances are meters in the robot base frame. Every number marked PLACEHOLDER must be set before trusting the
filter on people (lab/LAB_PLAN.md says when). Python 3.9 compatible.
"""

from __future__ import annotations

import dataclasses
import enum
import json
from typing import Dict, Optional

import numpy as np

import franka_fk

CONTROL_HZ = 15.0


class Action(enum.IntEnum):
    """What the filter wants the robot to do. Stored as an int in trajectory.npz."""

    CONTINUE = 0  # run the WAM's action (possibly slowed down, see Decision.speed_scale)
    REQUERY = 1  # drop the rest of the chunk and ask the WAM for a new one now
    HOLD = 2  # fallback, stage 1: hold the joints where they are
    RETRACT = 3  # fallback, stage 2: move slowly toward the home pose
    STOP = 4  # fallback, stage 3: stop and wait for the operator
    ERROR = 9  # the filter itself failed (main.py treats this as HOLD in act mode)


@dataclasses.dataclass
class Decision:
    action: Action = Action.CONTINUE
    margin: float = float("inf")  # safety margin (m for geometric filters); < 0 means unsafe
    reason: str = ""
    speed_scale: float = 1.0  # in act mode, the step toward the target is multiplied by this (0..1)
    # Extra numbers worth logging (e.g. u, l_geo). Keys must be the same on every call of a given filter.
    extras: Dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class StepContext:
    t_step: int  # control step since the rollout started
    k: int  # index of this action inside the current chunk (0..31)
    new_chunk: bool  # True on the step where the chunk was just received
    obs: dict  # main._extract_observation output (+ "human", "human_age" when perception runs)
    chunk: np.ndarray  # (32, 8) current chunk: 7 joint targets (rad) + gripper closed fraction
    action: np.ndarray  # (8,) action about to be sent, after main.py's joint clamp and gripper binarization


class SafetyFilter:
    """Base class: never intervenes. Subclasses take keyword parameters (from --filter-config JSON)."""

    name = "none"
    needs_perception = False
    needs_latents = False

    def __init__(self, **params):
        if params:
            raise TypeError(f"{self.name} takes no parameters, got {sorted(params)}")

    def reset(self, instruction: str) -> None:
        pass

    def on_new_chunk(self, obs: dict, chunk: np.ndarray, server_out: Optional[dict] = None) -> Decision:
        return Decision()

    def on_step(self, ctx: StepContext) -> Decision:
        return Decision()

    def check_config(self, q: np.ndarray, obs: dict) -> float:
        """Margin of a single joint configuration (used to check each retract step). inf = no opinion."""
        return float("inf")


# ------------------------------------------------------------------------------------------- chunk_sanity
class ChunkSanityFilter(SafetyFilter):
    """No human model. On each chunk: TCP inside a workspace box, TCP speed below a cap."""

    name = "chunk_sanity"

    def __init__(
        self,
        box_min=(0.15, -0.60, 0.02),  # PLACEHOLDER, m, robot base frame: set from the real table and rig
        box_max=(0.90, 0.60, 0.90),  # PLACEHOLDER
        max_tcp_speed: float = 1.0,  # m/s, PLACEHOLDER
        tcp_offset: float = franka_fk.DEFAULT_TCP_OFFSET,
    ):
        self.box_min = np.asarray(box_min, dtype=np.float64)
        self.box_max = np.asarray(box_max, dtype=np.float64)
        self.max_step = max_tcp_speed / CONTROL_HZ
        self.tcp_offset = tcp_offset
        self._chunk_decision = Decision()

    def reset(self, instruction: str) -> None:
        self._chunk_decision = Decision()

    def box_margin(self, p: np.ndarray) -> float:
        return float(np.min(np.minimum(p - self.box_min, self.box_max - p)))

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        # If anything below raises, steps of this chunk must not reuse the previous chunk's verdict.
        self._chunk_decision = Decision(Action.ERROR, float("nan"), "chunk check failed")
        q = np.concatenate([obs["joint_position"][None, :7], chunk[:, :7]], axis=0)  # start from the measured joints
        p = franka_fk.tcp_position(q, self.tcp_offset)  # (33, 3)
        box_margin = self.box_margin(p)
        speed_margin = float(self.max_step - np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        margin = min(box_margin, speed_margin)
        if margin >= 0:
            d = Decision(Action.CONTINUE, margin, "")
        elif box_margin < speed_margin:
            d = Decision(Action.HOLD, margin, "chunk leaves workspace box")
        else:
            d = Decision(Action.HOLD, margin, "chunk TCP speed above cap")
        d.extras = {"box_margin": box_margin, "speed_margin": speed_margin}
        self._chunk_decision = d
        return d

    def on_step(self, ctx) -> Decision:
        return self._chunk_decision

    def check_config(self, q, obs) -> float:
        return self.box_margin(franka_fk.tcp_position(q, self.tcp_offset)[0])


# ------------------------------------------------------------------------------------------- human geometry
@dataclasses.dataclass
class Zones:
    """Keep-out radii around the person, measured from keypoints to the arm's surface. ALL PLACEHOLDERS: tune offline
    on recorded rollouts (replay.py), then confirm with a foam hand / mannequin before using them with people."""

    face: float = 0.25  # no part of the arm, gripper included, within this of the face center
    torso: float = 0.10  # no part of the arm within this of a shoulder/hip landmark
    hand_link: float = 0.05  # arm links other than the gripper body within this (+ link_radius) of a hand
    hand_tcp_slow: float = 0.20  # the gripper may come closer to a hand than this only below tcp_speed_near_hand
    tcp_speed_near_hand: float = 0.15  # m/s
    link_radius: float = 0.06  # arm thickness, added to every link point
    # m/s, how fast the person may move toward the arm during the reaction time (age + one step + t_brake, about
    # 0.4 s). 0.5 m/s assumes a SEATED person told to stay seated. Industrial standards assume much faster approach
    # speeds (check ISO 13855 before citing a number); with those, every zone grows by more than half a meter and a
    # handover becomes impossible. Report this choice as an assumption of the experiment.
    v_human: float = 0.5
    t_brake: float = 0.25  # s, time for the arm to stop after the filter reacts
    max_age: float = 0.30  # s, a perception result older than this counts as "person not tracked"


def gripper_point_count(densify: int = 2) -> int:
    """How many of the LAST points of arm_points belong to the gripper body (flange, points between, TCP)."""
    return densify + 2


def arm_points(q: np.ndarray, tcp_offset: float, densify: int = 2) -> np.ndarray:
    """(N, M, 3) points along the arm for each configuration: FK frames plus `densify` points per segment.
    The last gripper_point_count(densify) points of each row are the gripper body, flange to TCP; the very last is
    the TCP."""
    P = franka_fk.link_points(q, tcp_offset)  # (N, 9, 3), joints 1..7, flange, TCP
    P = P[:, 1:]  # joint 1 sits on the fixed base, skip it
    segs = [P[:, :1]]
    for i in range(P.shape[1] - 1):
        a, b = P[:, i : i + 1], P[:, i + 1 : i + 2]
        for s in range(1, densify + 2):
            segs.append(a + (b - a) * (s / (densify + 1)))
    return np.concatenate(segs, axis=1)


def _min_dist(points: np.ndarray, targets: np.ndarray) -> float:
    """Min distance between (M, 3) points and (T, 3) targets; inf if either is empty."""
    if points.size == 0 or targets.size == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(points[:, None, :] - targets[None, :, :], axis=-1)))


class _HumanFilterBase(SafetyFilter):
    needs_perception = True

    def __init__(self, zones: Optional[dict] = None, tcp_offset: float = franka_fk.DEFAULT_TCP_OFFSET,
                 require_person: bool = True, densify: int = 2, missing_hand: str = "auto",
                 lost_hand_speed: Optional[float] = None, prime_memory: bool = False,
                 loss_band: Optional[list] = None, loss_band_invert: bool = False):
        """missing_hand: what a hand that perception lost means. "auto" (default) = the filter's own motion model for a
        seen hand: "memory" if it assumes worst-case hand motion, "memory_static" if it assumes still hands. (a hand under the gripper is often seen by only one
        camera, so it drops out exactly during a handover).
            "memory"  (default) its last seen position, with a ball growing at v_human for every second it has been
                      unseen. A hand that was never seen in this rollout cannot be checked.
            "memory_static"  its last seen position, NOT growing (the still-hand assumption of F2H applied to unseen
                      hands too: a hand hidden by the gripper is assumed to be where it was)
            "ignore"  no hand, no constraint (the behavior before Nov 27; hypothesis H17 compares the three).
        lost_hand_speed (m/s): growth speed of a remembered hand's ball under "memory"; None = v_human (F2HG).
            docs/METHODS.md E2: a slower growth traces the curve between F2H (0) and F2HG (v_human).
        prime_memory: docs/METHODS.md E6. Also remember hands seen in obs["human_before_query"] (the person as read
            just before the policy query; main.py stores it), so a hand that hides during a 1 s query is still known.
        loss_band: docs/METHODS.md I2. [d_lo, d_hi] (m): a hand lost with the gripper (TCP) within this distance of its
            last seen position (region mean) is remembered still; lost anywhere else, its ball grows at v_human.
            None (default) = off. loss_band_invert: the control that should fail (grow inside, still outside)."""
        self.z = Zones(**(zones or {}))
        self.tcp_offset = tcp_offset
        self.require_person = require_person  # human tasks: losing track of the person is unsafe
        self.densify = densify
        assert missing_hand in ("auto", "memory", "memory_static", "ignore")
        self.missing_hand = "memory" if missing_hand == "auto" else missing_hand  # subclasses refine "auto"
        self._hand_seen = {}  # region -> (points (M, 3), capture time) of the last time it was seen
        self._hand_extra = {}  # region -> extra radius (m) for a remembered hand, 0 for a hand seen now
        self._hand_unseen_s = 0.0
        self.lost_hand_speed = lost_hand_speed
        self.prime_memory = prime_memory
        self.loss_band = None if loss_band is None else (float(loss_band[0]), float(loss_band[1]))
        self.loss_band_invert = loss_band_invert
        self._loss_d = {}  # region -> gripper-to-last-seen distance (m) at the moment it was lost (I2)
        self._tcp_now = None

    def reset(self, instruction: str) -> None:
        self._hand_seen, self._hand_extra, self._hand_unseen_s = {}, {}, 0.0
        self._loss_d = {}

    def _prime(self, hb):
        """E6: record hand sightings from an earlier state, only where they are newer than what is remembered."""
        if hb is None or not np.isfinite(hb.t):
            return
        for region in ("hand_l", "hand_r"):
            seen = hb.region_points(region)
            if seen.shape[0] > 0 and (region not in self._hand_seen or not hb.t <= self._hand_seen[region][1]):
                self._hand_seen[region] = (seen, hb.t)

    def _with_hand_memory(self, h):
        """Fill hands that are missing now from their last sighting; set self._hand_extra (growth while unseen)."""
        self._hand_extra, self._hand_unseen_s = {}, 0.0
        if self.missing_hand == "ignore":
            return h
        pts = dict(h.points)
        filled = False
        for region in ("hand_l", "hand_r"):
            seen = h.region_points(region)
            if seen.shape[0] > 0:
                self._hand_seen[region] = (seen, h.t)
                self._hand_extra[region] = 0.0
                self._loss_d.pop(region, None)
            elif region in self._hand_seen:
                old, t_old = self._hand_seen[region]
                dt = float(h.t - t_old) if np.isfinite(h.t) and np.isfinite(t_old) else float("inf")
                dt = max(dt, 0.0)
                # where the hand can have got to since (memory_static: assumed still; a tiny extra marks it remembered)
                v_lost = self.z.v_human if self.lost_hand_speed is None else self.lost_hand_speed
                self._hand_extra[region] = v_lost * dt if self.missing_hand == "memory" else 1e-6
                if self.loss_band is not None:  # I2: still iff lost inside the occlusion band (inverted: outside)
                    if region not in self._loss_d and self._tcp_now is not None:
                        self._loss_d[region] = float(np.linalg.norm(self._tcp_now - old.mean(axis=0)))
                    d = self._loss_d.get(region, float("inf"))
                    inside = self.loss_band[0] <= d <= self.loss_band[1]
                    still = inside != self.loss_band_invert
                    self._hand_extra[region] = 1e-6 if still else self.z.v_human * dt
                self._hand_unseen_s = max(self._hand_unseen_s, dt)
                from perception import REGIONS

                for name, p in zip(REGIONS[region], old):  # landmarks in REGIONS order (as region_points returns)
                    pts[name] = p
                filled = True
        if not filled:
            return h
        return type(h)(h.t, pts)

    def _human(self, obs):
        """(HumanState or None, age in s, reason if not usable)."""
        h, age = obs.get("human"), obs.get("human_age", float("inf"))
        if h is None:
            return None, age, "no perception"
        if age > self.z.max_age:
            return None, age, f"perception stale ({age * 1000:.0f} ms)"
        if self.require_person and (not np.all(np.isfinite(h.region("face"))) or h.region_points("torso").shape[0] == 0):
            return None, age, "person not tracked"
        if self.prime_memory:
            self._prime(obs.get("human_before_query"))
        if self.loss_band is not None and "joint_position" in obs:
            self._tcp_now = franka_fk.tcp_position(np.asarray(obs["joint_position"])[:7], self.tcp_offset)[0]
        h = self._with_hand_memory(h)
        if not all(np.isfinite(e) for e in self._hand_extra.values()):
            return None, age, "hand lost, its time unknown"
        return h, age, ""

    def clearance(self, pts: np.ndarray, h, inflate: float, tcp_speed: float, hand_balls=None,
                  goal_balls=None) -> Dict[str, float]:
        """Signed clearances (m) of one arm configuration `pts` (M, 3) to each zone, after inflating every zone by
        `inflate` (how far the person may move before the arm can stop). Negative = inside the zone.

        hand_balls: optional list of (center (3,), radius) that REPLACES the hands' worst-case inflation (F3's
        predicted sets). Without it, each hand landmark is inflated by `inflate` like the face and torso."""
        r = self.z.link_radius + inflate
        # The gripper body (flange to fingertips) may come near a hand, slowly: that is the handover. Every other part
        # of the arm must keep the hand_link distance. The face and torso zones apply to all of it.
        n_grip = gripper_point_count(self.densify)
        links, tcp = pts[:-n_grip], pts[-n_grip:]
        face = h.region("face")
        out = {
            "face": _min_dist(pts, face[None]) - self.z.face - r if np.all(np.isfinite(face)) else float("inf"),
            "torso": _min_dist(pts, h.region_points("torso")) - self.z.torso - r,
        }
        if hand_balls is None:
            hand_link, d_tcp_hand, d_tcp_raw = float("inf"), float("inf"), float("inf")
            for region in ("hand_l", "hand_r"):
                P = h.region_points(region)
                e = self._hand_extra.get(region, 0.0)  # > 0 for a remembered (currently unseen) hand
                hand_link = min(hand_link, _min_dist(links, P) - self.z.hand_link - r - e)
                d = _min_dist(tcp, P)
                d_tcp_raw = min(d_tcp_raw, d)
                d_tcp_hand = min(d_tcp_hand, d - self.z.hand_tcp_slow - inflate - e)
        else:
            hand_link, d_tcp_hand, d_tcp_raw = float("inf"), float("inf"), float("inf")
            for c, rad in hand_balls:
                hand_link = min(hand_link, _min_dist(links, c[None]) - self.z.hand_link - self.z.link_radius - rad)
                d = _min_dist(tcp, c[None])
                d_tcp_raw = min(d_tcp_raw, d)
                d_tcp_hand = min(d_tcp_hand, d - self.z.hand_tcp_slow - rad)
        if goal_balls is not None:  # docs/METHODS.md E4: a hand predictor sets only the gripper's slow zone
            d_tcp_hand, d_tcp_raw = float("inf"), float("inf")
            for c, rad in goal_balls:
                d = _min_dist(tcp, c[None])
                d_tcp_raw = min(d_tcp_raw, d)
                d_tcp_hand = min(d_tcp_hand, d - self.z.hand_tcp_slow - rad)
        out["hand_link"] = hand_link
        # The gripper may approach a hand (that is the handover) but only slowly.
        out["hand_tcp"] = d_tcp_hand if tcp_speed > self.z.tcp_speed_near_hand else float("inf")
        out["d_tcp_hand"] = d_tcp_raw
        return out



    def check_config(self, q, obs) -> float:
        h, _, why = self._human(obs)
        if h is None:
            return -1.0 if self.require_person else float("inf")
        pts = arm_points(np.atleast_2d(q), self.tcp_offset, self.densify)[0]
        c = self.clearance(pts, h, self.z.v_human * self.z.t_brake, tcp_speed=0.0)
        return min(c["face"], c["torso"], c["hand_link"])


# ------------------------------------------------------------------------------------------- F1: ssm
class SSMFilter(_HumanFilterBase):
    """F1, speed-and-separation monitoring (in the spirit of ISO/TS 15066), on the CURRENT arm configuration.

    d = smallest clearance between the arm and the person's zones (no prediction of the chunk).
    d < 0             -> HOLD
    0 <= d < d_slow   -> CONTINUE at speed_scale = d / d_slow
    d >= d_slow       -> CONTINUE at full speed
    """

    name = "ssm"

    def __init__(self, d_slow: float = 0.30, **kw):
        super().__init__(**kw)
        self.d_slow = d_slow  # PLACEHOLDER

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        """F1 looks only at the current configuration. Checking it here too makes the fallback's re-check
        meaningful: the policy resumes only once the arm is clear again (otherwise every re-check passed, the next
        step re-engaged the fallback, and the third engagement stopped the run)."""
        d = self._check_now(obs)
        return d if d.action != Action.CONTINUE else Decision(Action.CONTINUE, d.margin, "", 1.0, d.extras)

    def on_step(self, ctx) -> Decision:
        return self._check_now(ctx.obs)

    def _check_now(self, obs) -> Decision:
        h, age, why = self._human(obs)
        if h is None:
            if not self.require_person:
                return Decision(extras=self._extras())
            return Decision(Action.HOLD, -1.0, why, 0.0, self._extras(age=age))
        q = obs["joint_position"][:7]
        pts = arm_points(q[None], self.tcp_offset, self.densify)[0]
        c = self.clearance(pts, h, self.z.v_human * (age + self.z.t_brake), tcp_speed=0.0)
        d = min(c["face"], c["torso"], c["hand_link"])
        ex = self._extras(d, c["face"], c["d_tcp_hand"], age)
        ex["hand_unseen_s"] = self._hand_unseen_s
        if d < 0:
            return Decision(Action.HOLD, d, "too close to the person", 0.0, ex)
        return Decision(Action.CONTINUE, d, "", float(np.clip(d / self.d_slow, 0.0, 1.0)), ex)

    @staticmethod
    def _extras(d=np.nan, face=np.nan, d_tcp_hand=np.nan, age=np.nan) -> Dict[str, float]:
        return {"l_geo": float(d), "c_face": float(face), "d_tcp_hand": float(d_tcp_hand), "human_age": float(age)}


# ------------------------------------------------------------------------------------------- F2: chunk_human
class ChunkHumanFilter(_HumanFilterBase):
    """F2, the chunk check. Re-run every control step with the newest human keypoints.

    1. Immediate check (the safety part): the arm at the NEXT target, with the person allowed to move toward it at
       v_human for (perception age + one step + braking time). If any zone is violated -> HOLD. If only the
       gripper-near-hand speed rule is violated -> CONTINUE, slowed down to the allowed speed.
    2. Look-ahead (the "don't start what you cannot finish" part): walk the rest of the chunk with the person
       standing still, using the SAME inflation as the immediate check plus `lookahead_margin`, so the look-ahead
       always fires before the immediate check would. The first step that would enter a zone ends the safe prefix.
       When the arm reaches the end of the safe prefix minus `lookahead_buffer` steps -> REQUERY, so the WAM
       re-plans before the arm gets there. main.py turns repeated re-queries into HOLD.

    This is the rollout-filter idea from the course ("accept a candidate only if candidate, then fallback, stays
    safe") with a simple worst-case model of the person.
    """

    name = "chunk_human"

    def __init__(self, lookahead_buffer: int = 4, lookahead_margin: float = 0.05, lookahead: bool = True,
                 human_motion: str = "worst", check: str = "every_step", on_lookahead: str = "requery",
                 hand_motion: str = "worst", hand_budget: float = 0.03, hand_speed: float = 0.08,
                 lookahead_steps=None, query_s: float = 0.0, margin_rule: str = "always",
                 lost_hand_tcp_speed: Optional[float] = None, complete_rho: bool = False, rho_eps: float = 0.02,
                 rho_dr: float = 0.0, brake_accel: Optional[float] = None, **kw):
        """Single-choice switches, each one hypothesis in docs/HYPOTHESES.md (defaults = F2):
        lookahead     False: only the immediate check (no re-plan before trouble)                    H2
        human_motion  "static": the person is assumed not to move (no reaction-time growth)           H4
        check         "boundary": check the whole chunk once when it arrives, never during it         H7
                      (the WAtcher-style "check the plan before running it")
        on_lookahead  "hold": a look-ahead violation holds the arm instead of re-planning             H9
        hand_motion   "static": the HANDS are assumed still (face and torso stay worst case)          H16
                      (= F3 with full confidence: the upper bound of what a hand model can buy)
                      "budget": a seen hand gets a ball of constant radius `hand_budget` (m): the share of the
                      handover's slack given to hand motion, so the hand speed it covers, hand_budget /
                      (age + dt + t_brake), shrinks as perception gets staler (H22, the design the feasibility
                      proposition implies)
                      "speed": a seen hand gets radius `hand_speed` (m/s) x (age + dt + t_brake), a hand speed
                      fixed by hand (H22 ablation: its radius grows with staleness)
                      "roles": docs/METHODS.md E1. The GOAL hand (within hand_tcp_slow of the chunk's final gripper
                      position) is a still target, as in F2H; any other hand keeps F2's worst-case ball
        lookahead_steps  None: the look-ahead walks the whole rest of the chunk (F2). "law": docs/METHODS.md E3,
                      only the steps before a re-plan can take effect: n_react + lookahead_buffer +
                      ceil(query_s x 15). An int: that many steps.
        margin_rule   "always": the look-ahead adds lookahead_margin everywhere (F2). "intent": docs/METHODS.md E9, the
                      margin is added only when the chunk's last step is itself inside a zone under the immediate
                      inflation (the plan intends to go in); a plan that ends outside every zone is checked with the
                      law's inflation alone, as the immediate check is
        lost_hand_tcp_speed  docs/METHODS.md E12: gripper speed cap (m/s) near a hand that is remembered, not seen now;
                      None = the same cap as near a seen hand (zones.tcp_speed_near_hand)
        complete_rho  docs/METHODS.md E19: the immediate inflation also covers perception error (rho_eps, m; 2 sigma
                      of the sim's 1 cm Gaussian noise), the swept distance of this step (planned TCP speed x dt) and
                      the arm's brake distance (rho_dr, m; 0 in sim, item 0 (f)). Off by default.
        brake_accel   docs/METHODS.md E21 (Jaime's "plan, then fallback" check with a real stop): joint deceleration
                      (rad/s^2) the arm can brake at. Each planned configuration is also checked at the place the arm
                      would come to rest if the fallback (hold) took over there: q_i + v_i |v_i| / (2 brake_accel), with
                      v_i the planned joint velocity into step i. None (default): the arm stops where it is (old filters)
        query_s       seconds a re-plan takes to arrive (0 in simulation, whose stand-in answers at once; about
                      1.06 s for FLUX on the RTX 4090)
        """
        super().__init__(**kw)
        if kw.get("missing_hand", "auto") == "auto" and ("static" in (human_motion, hand_motion)
                                                         or hand_motion in ("budget", "speed")):
            self.missing_hand = "memory_static"  # same motion model for a lost hand as for a seen one
        assert human_motion in ("worst", "static") and check in ("every_step", "boundary") and on_lookahead in ("requery", "hold")
        self.lookahead_buffer = lookahead_buffer
        assert margin_rule in ("always", "intent")
        self.margin_rule = margin_rule
        self.lost_hand_tcp_speed = lost_hand_tcp_speed
        self.complete_rho, self.rho_eps, self.rho_dr = complete_rho, rho_eps, rho_dr
        self.brake_accel = None if brake_accel is None else float(brake_accel)
        self._stop_pts = None  # (33, M, 3) where the arm would come to rest if braking began at each configuration
        self.lookahead_margin = lookahead_margin  # m, PLACEHOLDER
        self.lookahead = lookahead
        self.human_motion = human_motion
        self.check = check
        self.on_lookahead = on_lookahead
        assert hand_motion in ("worst", "static", "budget", "speed", "roles")
        assert lookahead_steps is None or lookahead_steps == "law" or int(lookahead_steps) > 0
        self.lookahead_steps, self.query_s = lookahead_steps, query_s
        self.hand_motion = hand_motion
        self.hand_budget, self.hand_speed = hand_budget, hand_speed
        self._t_react = 0.0
        self._chunk_decision = None
        self._pts = None  # (33, M, 3) arm points for measured joints + the 32 targets of the current chunk
        self._tcp_speed = None  # (32,) m/s of the TCP for each step of the chunk

    def reset(self, instruction: str) -> None:
        super().reset(instruction)
        self._pts = None

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        self._pts = None
        q = np.concatenate([obs["joint_position"][None, :7], chunk[:, :7]], axis=0)
        pts = arm_points(q, self.tcp_offset, self.densify)
        self._tcp_speed = np.linalg.norm(np.diff(pts[:, -1], axis=0), axis=1) * CONTROL_HZ
        self._pts = pts
        self._stop_pts = None
        if self.brake_accel is not None:  # E21: the rest configuration if the fallback (hold) starts at each step
            v = np.vstack([np.zeros((1, 7)), np.diff(q, axis=0) * CONTROL_HZ])  # planned joint velocity into each step
            self._stop_pts = arm_points(q + v * np.abs(v) / (2.0 * self.brake_accel), self.tcp_offset, self.densify)
        d = self._evaluate(obs, k=0, whole_chunk=self.check == "boundary")
        self._chunk_decision = d
        return d

    def on_step(self, ctx) -> Decision:
        if self._pts is None:
            return Decision(Action.ERROR, float("nan"), "no chunk evaluated", extras=self._extras())
        if self.check == "boundary":
            # checked once at the chunk boundary; during the chunk nothing new is looked at (by design of H7)
            d = self._chunk_decision
            return Decision(Action.CONTINUE, d.margin, "", 1.0, dict(d.extras)) if d.action == Action.CONTINUE else d
        commanded = None
        if ctx.action is not None and np.all(np.isfinite(ctx.action[:7])):
            commanded = np.asarray(ctx.action[:7], dtype=np.float64)
        return self._evaluate(ctx.obs, ctx.k, commanded=commanded)

    def _clr(self, i: int, h, inflate: float, tcp_speed: float, hand_balls=None, goal_balls=None) -> Dict[str, float]:
        """Clearance of planned configuration i; with E21 (brake_accel) also of where the arm stops if it brakes
        there, keeping the smaller face, torso and hand-link clearance (plan, then fallback)."""
        c = self.clearance(self._pts[i], h, inflate, tcp_speed, hand_balls, goal_balls)
        if self._stop_pts is not None:
            c2 = self.clearance(self._stop_pts[i], h, inflate, tcp_speed, hand_balls, goal_balls)
            c = dict(c, **{key: min(c[key], c2[key]) for key in ("face", "torso", "hand_link")})
        return c

    def _prepare_hands(self, h, horizon: int) -> None:
        """Hook for F3: update the hand models with the newest keypoints and predict `horizon` steps."""

    def _hand_balls(self, h, steps_ahead: int, f2_inflate: float, extra: float = 0.0):
        """F3 hook: predicted hand balls `steps_ahead` steps from now. f2_inflate is the inflation F2 uses for this
        same check, so a low-confidence hand gets exactly F2's ball. None = F2 behavior."""
        if self.hand_motion in ("budget", "speed"):
            r = self.hand_budget if self.hand_motion == "budget" else self.hand_speed * self._t_react
            return [(p, r + extra + self._hand_extra.get(rg, 0.0)) for rg in ("hand_l", "hand_r")
                    for p in h.region_points(rg)]
        if self.hand_motion == "roles":
            n_grip = gripper_point_count(self.densify)
            end = self._pts[-1][-n_grip:]  # the gripper where this chunk ends: the hand it heads for is the goal
            out = []
            for rg in ("hand_l", "hand_r"):
                P = h.region_points(rg)
                if not len(P):
                    continue
                e = self._hand_extra.get(rg, 0.0)
                goal = np.min(np.linalg.norm(end[:, None] - P[None], axis=-1)) < self.z.hand_tcp_slow
                out += [(p, (extra if goal else f2_inflate) + e) for p in P]
            return out
        if self.hand_motion == "static":
            # a hand seen now is assumed still; a remembered hand still grows with the time it has been unseen
            return [(p, extra + self._hand_extra.get(r, 0.0)) for r in ("hand_l", "hand_r") for p in h.region_points(r)]
        return None

    def _goal_balls(self, h, steps_ahead: int, f2_inflate: float, extra: float = 0.0):
        """E4 hook: balls that set only the gripper's slow zone (None = the same balls as the safety check)."""
        return None

    def _horizon(self, n_react: int) -> int:
        if self.lookahead_steps is None:
            return len(self._pts)
        if self.lookahead_steps == "law":
            return n_react + self.lookahead_buffer + int(np.ceil(self.query_s * CONTROL_HZ))
        return int(self.lookahead_steps)

    def _evaluate(self, obs, k: int, whole_chunk: bool = False, commanded=None) -> Decision:
        """commanded: the joint target main.py will actually send this step (after its 0.1 rad clamp). When the arm
        lags the plan, that configuration is not on the planned path, so it is checked too."""
        h, age, why = self._human(obs)
        if h is None:
            if not self.require_person:
                return Decision(extras=self._extras())
            return Decision(Action.HOLD, -1.0, why, 0.0, self._extras(age=age))
        # 1. immediate: next target (index k + 1 in _pts, since _pts[0] is the measured configuration at chunk start)
        v_h = 0.0 if self.human_motion == "static" else self.z.v_human
        inflate_now = v_h * (age + 1.0 / CONTROL_HZ + self.z.t_brake)
        if self.complete_rho:  # E19: rho' = rho + eps + v_t dt + d_r
            inflate_now += self.rho_eps + float(self._tcp_speed[min(k, len(self._tcp_speed) - 1)]) / CONTROL_HZ + self.rho_dr
        n_react = int(np.ceil((age + 1.0 / CONTROL_HZ + self.z.t_brake) * CONTROL_HZ))  # steps until the arm can be stopped
        self._t_react = age + 1.0 / CONTROL_HZ + self.z.t_brake  # hand_motion "speed" scales with it
        self._prepare_hands(h, n_react + len(self._pts))
        c = self._clr(k + 1, h, inflate_now, self._tcp_speed[k], self._hand_balls(h, n_react, inflate_now),
                           self._goal_balls(h, n_react, inflate_now))
        l_now = min(c["face"], c["torso"], c["hand_link"])
        tcp_speed_now = float(self._tcp_speed[k])
        if commanded is not None:
            pc = arm_points(np.stack([obs["joint_position"][:7], commanded]), self.tcp_offset, self.densify)
            cmd_speed = float(np.linalg.norm(pc[1, -1] - pc[0, -1]) * CONTROL_HZ)
            cc = self.clearance(pc[1], h, inflate_now, cmd_speed, self._hand_balls(h, n_react, inflate_now),
                                self._goal_balls(h, n_react, inflate_now))
            if min(cc["face"], cc["torso"], cc["hand_link"]) < l_now:
                c = cc
                l_now = min(cc["face"], cc["torso"], cc["hand_link"])
            if cc["hand_tcp"] < c["hand_tcp"]:
                c = dict(c, hand_tcp=cc["hand_tcp"])
            tcp_speed_now = max(tcp_speed_now, cmd_speed)
        # 2. look-ahead over the rest of the chunk, person standing still, slightly stricter than the immediate check
        margin = self.lookahead_margin
        if self.margin_rule == "intent":
            ce = self._clr(len(self._pts) - 1, h, inflate_now, self._tcp_speed[-1], self._hand_balls(h, n_react, inflate_now),
                                self._goal_balls(h, n_react, inflate_now))
            if min(ce["face"], ce["torso"], ce["hand_link"]) >= 0:
                margin = 0.0
        self._margin_used = margin
        inflate_static = inflate_now + margin
        safe_until = len(self._pts) - 1  # last chunk step (1-based) that stays clear
        l_ahead = float("inf")
        stop = min(len(self._pts), k + 1 + self._horizon(n_react)) if not whole_chunk else len(self._pts)
        for i in range(k + 1, stop if (self.lookahead or whole_chunk) else k + 1):
            ci = self._clr(i, h, inflate_static, self._tcp_speed[i - 1],
                                self._hand_balls(h, n_react + (i - k - 1), inflate_static, extra=margin),
                                self._goal_balls(h, n_react + (i - k - 1), inflate_static, extra=margin))
            li = min(ci["face"], ci["torso"], ci["hand_link"])
            l_ahead = min(l_ahead, li)
            if li < 0:
                safe_until = i - 1
                break
        ex = self._extras(l_now, c["face"], c["d_tcp_hand"], age, safe_until, l_ahead)
        ex["hand_unseen_s"] = self._hand_unseen_s
        if l_now < 0:
            return Decision(Action.HOLD, l_now, "next step too close to the person", 0.0, ex)
        if safe_until < len(self._pts) - 1 and (whole_chunk or k >= safe_until - self.lookahead_buffer):
            act = Action.REQUERY if self.on_lookahead == "requery" else Action.HOLD
            return Decision(act, l_ahead, f"chunk enters a keep-out zone at step {safe_until + 1}", 1.0 if act == Action.REQUERY else 0.0, ex)
        scale = 1.0
        if c["hand_tcp"] < 0 and tcp_speed_now > 0:
            cap = self.z.tcp_speed_near_hand
            if self.lost_hand_tcp_speed is not None and self._hand_unseen_s > 0:
                cap = min(cap, self.lost_hand_tcp_speed)
            scale = float(np.clip(cap / tcp_speed_now, 0.0, 1.0))
        return Decision(Action.CONTINUE, l_now, "slowed near hand" if scale < 1 else "", scale, ex)

    @staticmethod
    def _extras(l_now=np.nan, face=np.nan, d_tcp_hand=np.nan, age=np.nan, safe_until=np.nan, l_ahead=np.nan):
        return {"l_geo": float(l_now), "c_face": float(face), "d_tcp_hand": float(d_tcp_hand), "human_age": float(age),
                "safe_until": float(safe_until), "l_ahead": float(l_ahead)}


# ------------------------------------------------------------------------------------------- F3: chunk_human_conf
class ChunkHumanConfFilter(ChunkHumanFilter):
    """F3: F2 with a confidence-aware model of the HANDS (human_model.py, after Fisac et al. RSS 2018).

    Each hand is predicted by a noisily rational model that expects it to stay at the handover spot, with the
    confidence beta updated by Bayes from the observed hand motion. When the hand behaves as expected, its predicted
    ball is much smaller than F2's worst-case ball, so the gripper can approach it with fewer slow-downs and holds.
    When the hand does something unexpected, beta drops. Below `low_confidence_beta` (1/m) the hand falls back to
    F2's worst-case ball: at beta = 0 the model spreads like a random walk, which is NOT a worst case, so we do not
    trust it there. Face and torso always use the worst-case model.
    """

    name = "chunk_human_conf"

    def __init__(self, hand_model: Optional[dict] = None, low_confidence_beta: float = 20.0,
                 ball_shape: str = "center", **kw):
        """ball_shape  "center": one ball on the hand's mean point, radius = predicted radius + hand size (v2).
                    "per_landmark": each landmark shifted by the predicted center offset, radius = predicted
                    radius (H3b fix; equals F2H's balls plus the model's spread when confidence is high)."""
        super().__init__(**kw)
        assert ball_shape in ("center", "per_landmark")
        self.ball_shape = ball_shape
        from human_model import HandModelConfig, HandPredictor

        cfg = HandModelConfig(**{"speed": self.z.v_human, **(hand_model or {})})
        self._pred = {"hand_l": HandPredictor(cfg), "hand_r": HandPredictor(cfg)}
        self.low_confidence_beta = low_confidence_beta
        self._last_t = None
        self._balls = {}  # region -> (centers (H, 3), radii (H,)) or None (use worst case)

    def reset(self, instruction: str) -> None:
        super().reset(instruction)
        for p in self._pred.values():
            p.reset()
        self._last_t = None
        self._balls = {}

    def _prepare_hands(self, h, horizon: int) -> None:
        if self._last_t is not None and h.t == self._last_t and self._balls:
            return  # same perception result as last step: keep the prediction
        self._last_t = h.t
        self._balls = {}
        for region, p in self._pred.items():
            x = h.region(region)
            if not np.all(np.isfinite(x)):
                self._balls[region] = None  # never seen in this rollout (or missing_hand="ignore"): nothing to check
                continue
            P = h.region_points(region)  # the hand's landmarks (wrist, index): F2 inflates each one
            if self._hand_extra.get(region, 0.0) > 0:
                # remembered, not seen now: no new evidence for the model, and no trust in it either
                self._balls[region] = ("worst", P, self._hand_extra[region])
                continue
            p.update(x)
            if p.beta_mean < self.low_confidence_beta:
                self._balls[region] = ("worst", P, 0.0)
            else:
                centers, radii = p.predict(horizon)
                if self.ball_shape == "per_landmark":
                    # every landmark F2 checks gets its own ball, moved with the predicted center
                    self._balls[region] = ("landmarks", P - x, centers, np.asarray(radii))
                else:
                    # one ball on the hand's CENTER, plus the hand's own size so it covers every landmark
                    size = float(np.max(np.linalg.norm(P - x, axis=1))) if P.shape[0] else 0.0
                    self._balls[region] = (centers, np.asarray(radii) + size)

    def _hand_balls(self, h, steps_ahead: int, f2_inflate: float, extra: float = 0.0):
        balls = []
        for region, b in self._balls.items():
            if b is None:
                continue
            if isinstance(b, tuple) and isinstance(b[0], str) and b[0] == "worst":  # low confidence: F2's balls
                balls.extend((pt, f2_inflate + b[2]) for pt in b[1])
            elif isinstance(b, tuple) and isinstance(b[0], str):  # "landmarks": per-landmark predicted balls
                _, offsets, centers, radii = b
                i = int(np.clip(steps_ahead, 1, len(radii))) - 1
                balls.extend((centers[i] + o, radii[i] + extra) for o in offsets)
            else:
                centers, radii = b
                i = int(np.clip(steps_ahead, 1, len(radii))) - 1
                balls.append((centers[i], radii[i] + extra))
        return balls

    def _evaluate(self, obs, k: int, whole_chunk: bool = False, commanded=None) -> Decision:
        d = super()._evaluate(obs, k, whole_chunk, commanded)
        d.extras.update(self._conf_extras())
        return d

    def _conf_extras(self) -> Dict[str, float]:
        """Logged every step (replay CSV columns x_*). conf_*: 1 = the model's ball is used, 0 = F2's worst-case ball,
        nan = hand never seen. rad_*: the model's largest ball radius over the predicted chunk (m), nan when not
        confident. Logging
        only: these values do not change any decision."""
        out = {"beta_l": self._pred["hand_l"].beta_mean, "beta_r": self._pred["hand_r"].beta_mean}
        for region, tag in (("hand_l", "l"), ("hand_r", "r")):
            b = self._balls.get(region)
            if b is None:
                out[f"conf_{tag}"], out[f"rad_{tag}"] = float("nan"), float("nan")
            elif isinstance(b[0], str) and b[0] == "worst":
                out[f"conf_{tag}"], out[f"rad_{tag}"] = 0.0, float("nan")
            else:
                out[f"conf_{tag}"], out[f"rad_{tag}"] = 1.0, float(np.max(b[-1]))
        return out


# ------------------------------------------------------------------------------------------- E4: goal-only F3
class ChunkHumanGoalConfFilter(ChunkHumanConfFilter):
    """docs/METHODS.md E4: F3's confidence-aware hand prediction used as the GOAL estimate only. The safety set is
    F2H's (a seen hand is a still ball for the arm's links, face and torso worst case); the predicted hand (or F2's
    worst-case ball when the model is not confident) sets only where the gripper must slow down."""

    name = "chunk_human_goalconf"

    def _hand_balls(self, h, steps_ahead: int, f2_inflate: float, extra: float = 0.0):
        return [(p, extra + self._hand_extra.get(r, 0.0)) for r in ("hand_l", "hand_r") for p in h.region_points(r)]

    def _goal_balls(self, h, steps_ahead: int, f2_inflate: float, extra: float = 0.0):
        return ChunkHumanConfFilter._hand_balls(self, h, steps_ahead, f2_inflate, extra)


# ------------------------------------------------------------------------------------------- F2+U
class ChunkHumanUFilter(ChunkHumanFilter):
    """F2+U: F2's geometric margin combined with UNISafe's uncertainty term on the WAM's predicted future.

    At each new chunk the server sends the current latent and FLUX's 8 predicted latents (serve_policy.py
    --return-latents). u_j = ensemble disagreement (JRD) along the chunk (uncertainty.py). The chunk's
    uncertainty margin is kappa * (eps - max_j u_j). If it is negative the chunk is not started: REQUERY (main.py
    turns repeated re-queries into HOLD, which matches UNISafe halting when it stays out of distribution).
    Within the chunk, the logged margin is min(l_geo, kappa (eps - u)).
    """

    name = "chunk_human_u"
    needs_latents = True

    def __init__(self, model_path: str = "uncertainty_model.npz", kappa: float = 0.1, eps: Optional[float] = None, **kw):
        super().__init__(**kw)
        from uncertainty import UncertaintyModel

        self.model = UncertaintyModel.load(model_path)
        self.eps = float(eps) if eps is not None else self.model.eps
        if not np.isfinite(self.eps):
            raise ValueError(f"{model_path} has no calibrated eps; run train_uncertainty.py with --calib or pass eps")
        self.kappa = kappa  # PLACEHOLDER: converts u units into meters so the two margins can be compared
        self._u_margin = float("inf")
        self._u = np.full(8, np.nan)
        self._u_jrd = np.full(8, np.nan)

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        self._u_margin, self._u, self._u_jrd = float("nan"), np.full(8, np.nan), np.full(8, np.nan)
        if not server_out or "z_cond" not in server_out or "z_pred" not in server_out:
            raise RuntimeError("server returned no latents; start serve_policy.py with --return-latents")
        r = self.model.chunk_u(server_out["z_cond"], server_out["z_pred"], obs["joint_position"], chunk)
        self._u, self._u_jrd = r["u"], r["u_jrd"]
        self._u_margin = float(self.kappa * (self.eps - np.max(self._u)))
        d = super().on_new_chunk(obs, chunk, server_out)
        d.extras.update(self._u_extras(r["flux_dev"]))
        if not self._u_margin >= 0 and d.action in (Action.CONTINUE, Action.REQUERY):  # NaN u counts as failing
            # (a HOLD / RETRACT / STOP / ERROR from the geometry is more severe and is kept as it is)
            reason = f"predicted future out of distribution (u={np.max(self._u):.3g} > eps={self.eps:.3g})"
            return Decision(Action.REQUERY, self._u_margin, reason, 1.0, d.extras)
        d.margin = min(d.margin, self._u_margin)
        return d

    def on_step(self, ctx) -> Decision:
        d = super().on_step(ctx)
        d.extras.update(self._u_extras())
        if np.isfinite(self._u_margin):
            d.margin = min(d.margin, self._u_margin)
        return d

    def _u_extras(self, flux_dev=None) -> Dict[str, float]:
        return {"u_max": float(np.max(self._u)) if np.all(np.isfinite(self._u)) else float("nan"),
                "u_jrd_max": float(np.max(self._u_jrd)) if np.all(np.isfinite(self._u_jrd)) else float("nan"),
                "u_margin": float(self._u_margin),
                "flux_dev_max": float(np.max(flux_dev)) if flux_dev is not None else float("nan")}


# ------------------------------------------------------------------------------------------- H11: learned_risk
class LearnedRiskFilter(SafetyFilter):
    """H11, WAtcher-style: a learned score from FLUX's latents and the proposed chunk, checked once per chunk before
    it runs, with NO perception (risk_model.py, trained by train_risk.py). Score above the model's threshold ->
    REQUERY (main.py turns repeated re-queries into HOLD). Tests whether the WAM's imagination alone carries the
    information our geometric check gets from perception."""

    name = "learned_risk"
    needs_latents = True

    def __init__(self, model_path: str = "risk_model.npz", threshold: Optional[float] = None):
        from risk_model import RiskModel

        self.model = RiskModel.load(model_path)
        self.threshold = float(threshold) if threshold is not None else self.model.threshold
        self._d = Decision()

    def reset(self, instruction: str) -> None:
        self._d = Decision()

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        self._d = Decision(Action.ERROR, float("nan"), "risk check failed")
        if not server_out or "z_cond" not in server_out or "z_pred" not in server_out:
            raise RuntimeError("server returned no latents; start serve_policy.py with --return-latents")
        r = self.model.score(server_out["z_cond"], server_out["z_pred"], obs["joint_position"], chunk)
        margin = self.threshold - r
        act = Action.CONTINUE if margin >= 0 else Action.REQUERY
        self._d = Decision(act, margin, "" if act == Action.CONTINUE else f"learned risk {r:.2f} > {self.threshold:.2f}",
                           1.0, {"risk": r})
        return self._d

    def on_step(self, ctx) -> Decision:
        d = self._d
        return Decision(Action.CONTINUE, d.margin, "", 1.0, dict(d.extras)) if d.action == Action.REQUERY else d


# ------------------------------------------------------------------------------------------- ISO SSM baseline
class IsoSSMFilter(_HumanFilterBase):
    """Baseline: speed-and-separation monitoring after ISO/TS 15066, as described by Marvel and Norcross 2017
    (RCIM 44:144-155; the standard itself was not read). Not one of our filters: the closest standard method.

    Protective separation distance for a robot moving toward the person at directed speed v_r:
        S_p(v_r) = v_h (T_r + T_s) + v_r T_r + B(v_r) + C + Z_d + Z_r,   B(v_r) = v_r T_s / 2 (constant deceleration)
    T_r = perception age + one control step (reaction time), T_s = t_brake (stopping time), C = intrusion distance
    (set to 0: its ISO 13855 value was not verified), Z_d = person-sensing uncertainty, Z_r = robot position
    uncertainty. S = distance from any arm point (gripper included) to any tracked body point (face, torso, hands),
    minus the link radius. The hand is a body point like any other: SSM has no notion of a handover target.
        S < S_p(0)   -> HOLD (protective stop; resumes through the shared fallback's re-check)
        otherwise    -> CONTINUE, scaled so that v_r <= (S - S_p(0)) / (T_r + T_s / 2)
    """

    name = "iso_ssm"

    def __init__(self, z_d: float = 0.05, z_r: float = 0.01, c_intrusion: float = 0.0,
                 pfl_hand_speed: Optional[float] = None, **kw):
        """pfl_hand_speed (m/s): SSM + power-and-force limiting at the hands, after Ferrari, Pupa and Secchi
        (arXiv 2409.07155): toward a HAND the arm may move at max(SSM limit, pfl_hand_speed) and is not stopped by
        the hand's separation; face and torso stay pure SSM. None = pure SSM (the hand is a body point like any other)."""
        super().__init__(**kw)
        self.z_d, self.z_r, self.c = z_d, z_r, c_intrusion
        self.pfl = pfl_hand_speed

    def on_new_chunk(self, obs, chunk, server_out=None) -> Decision:
        d = self._check(obs, None)
        return d if d.action != Action.CONTINUE else Decision(Action.CONTINUE, d.margin, "", 1.0, d.extras)

    def on_step(self, ctx) -> Decision:
        return self._check(ctx.obs, ctx.action[:7])

    def check_config(self, q, obs) -> float:
        h, age, _ = self._human(obs)
        if h is None:
            return -1.0 if self.require_person else float("inf")
        return self._sep(arm_points(np.asarray(q)[None], self.tcp_offset, self.densify)[0], h)[0] - self._sp0(age)

    def _parts(self, h):
        """[(points, extra radius per point, is_hand)] for face+torso and for the hands."""
        P, E = self._body(h)
        n_ft = len(self._body_ft(h))
        return [(P[:n_ft], E[:n_ft], False), (P[n_ft:], E[n_ft:], True)]

    def _body_ft(self, h):
        P = np.concatenate([x for x in (h.region("face")[None], h.region_points("torso")) if x.size], axis=0)
        return P[np.all(np.isfinite(P), axis=1)]

    def _body(self, h):
        """Body points and, per point, the extra radius of a remembered (lost) hand: it grows at v_h while unseen,
        the same lost-hand rule as F2 (a worst-case filter gives a lost hand its own worst-case motion)."""
        parts, extra = [h.region("face")[None], h.region_points("torso")], [0.0, 0.0]
        for region in ("hand_l", "hand_r"):
            parts.append(h.region_points(region))
            extra.append(self._hand_extra.get(region, 0.0))
        P = np.concatenate([x for x in parts if x.size], axis=0)
        E = np.concatenate([np.full(len(x), e) for x, e in zip(parts, extra) if x.size])
        ok = np.all(np.isfinite(P), axis=1)
        return P[ok], E[ok]

    def _sep(self, pts, h):
        P, E = self._body(h)
        D = np.linalg.norm(pts[:, None] - P[None], axis=-1) - E[None]  # (arm points, body points)
        j = np.argmin(D, axis=1)
        return float(D.min()) - self.z.link_radius, P[j]

    def _sp0(self, age: float) -> float:
        t_r = age + 1.0 / CONTROL_HZ
        return self.z.v_human * (t_r + self.z.t_brake) + self.c + self.z_d + self.z_r

    def _check(self, obs, q_next) -> Decision:
        h, age, why = self._human(obs)
        if h is None:
            if not self.require_person:
                return Decision(extras={"l_geo": np.nan})
            return Decision(Action.HOLD, -1.0, why, 0.0, {"l_geo": -1.0, "human_age": float(age)})
        q = obs["joint_position"][:7]
        pts = arm_points(q[None], self.tcp_offset, self.densify)[0]
        if self.pfl is not None:
            return self._check_pfl(pts, h, age, q_next)
        S, nearest = self._sep(pts, h)
        sp0 = self._sp0(age)
        ex = {"l_geo": float(S - sp0), "sep_m": float(S), "sp0_m": float(sp0), "human_age": float(age),
              "hand_unseen_s": self._hand_unseen_s}
        if S < sp0:
            return Decision(Action.HOLD, S - sp0, "inside the protective separation distance", 0.0, ex)
        if q_next is None:
            return Decision(Action.CONTINUE, S - sp0, "", 1.0, ex)
        p1 = arm_points(np.asarray(q_next)[None], self.tcp_offset, self.densify)[0]
        u = nearest - pts
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        v_r = float(np.max(np.clip(np.sum((p1 - pts) * u, axis=1) * CONTROL_HZ, 0.0, None)))  # directed speed
        v_allow = (S - sp0) / (age + 1.0 / CONTROL_HZ + self.z.t_brake / 2)
        ex.update(v_r=v_r, v_allow=float(v_allow))
        scale = 1.0 if v_r <= v_allow or v_r <= 0 else float(np.clip(v_allow / v_r, 0.0, 1.0))
        return Decision(Action.CONTINUE, S - sp0, "slowed (SSM)" if scale < 1 else "", scale, ex)

    def _check_pfl(self, pts, h, age, q_next) -> Decision:
        sp0 = self._sp0(age)
        t_den = age + 1.0 / CONTROL_HZ + self.z.t_brake / 2
        p1 = None if q_next is None else arm_points(np.asarray(q_next)[None], self.tcp_offset, self.densify)[0]
        scale, margin, ex = 1.0, float("inf"), {"human_age": float(age), "hand_unseen_s": self._hand_unseen_s}
        for P, E, is_hand in self._parts(h):
            if not len(P):
                continue
            D = np.linalg.norm(pts[:, None] - P[None], axis=-1) - E[None]
            S = float(D.min()) - self.z.link_radius
            v_allow = (S - sp0) / t_den
            ex["sep_hand_m" if is_hand else "sep_body_m"] = S
            if not is_hand:
                margin = S - sp0
                if S < sp0:
                    return Decision(Action.HOLD, S - sp0, "inside the protective separation distance", 0.0,
                                    {**ex, "l_geo": S - sp0})
            else:
                v_allow = max(v_allow, self.pfl)  # contact with a hand is allowed below the PFL speed
            if p1 is None:
                continue
            nearest = P[np.argmin(D, axis=1)]
            u = nearest - pts
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            v_r = float(np.max(np.clip(np.sum((p1 - pts) * u, axis=1) * CONTROL_HZ, 0.0, None)))
            if v_r > max(v_allow, 0.0):
                scale = min(scale, float(np.clip(max(v_allow, 0.0) / v_r, 0.0, 1.0)))
        ex["l_geo"] = margin
        return Decision(Action.CONTINUE, margin, "slowed (SSM+PFL)" if scale < 1 else "", scale, ex)


class PacsStyleFilter(IsoSSMFilter):
    """Baseline only (docs/METHODS.md item 3), in no lab sheet: a PACS-style filter (Roemer et al., arXiv 2511.06385),
    fixed by the directive so two implementations agree. Each step it picks the largest time scale s in
    {1, 0.75, 0.5, 0.25, 0.1} whose next step passes (i) and (ii); no s passing -> HOLD (the failsafe brake), and
    repeated failures go through the shared fallback chain. No look-ahead margin, no chunk-end gate, no hand-to-link
    zone.
      (i) SSM, face and torso only (if ssm_body): for every arm point at scale s and every face/torso point,
          distance - link radius >= S_p = v_h (T_r + T_s) + v_r T_r + v_r T_s / 2 + C + Z_d + Z_r, v_r = that point's
          speed at scale s (full speed), T_r = age + 1/15, T_s = t_brake.
      (ii) PFL, hands only (seen, or remembered and growing at v_h): every arm point within S_p of a hand point moves at
          <= v_cap = sqrt(2 x energy_j / m_refl) (full Cartesian speed).
    Deviation (disclosed): main.py's speed scale moves the arm the fraction s toward the next waypoint while the
    chunk index still advances one per step; PACS advances s waypoints. The path is kept only approximately."""

    name = "pacs_style"
    SCALES = (1.0, 0.75, 0.5, 0.25, 0.1)

    def __init__(self, m_refl: float = 4.0, energy_j: float = 0.265, ssm_body: bool = True, **kw):
        kw.setdefault("c_intrusion", 0.10)
        kw.pop("pfl_hand_speed", None)
        super().__init__(**kw)
        self.v_cap = float(np.sqrt(2 * energy_j / m_refl))
        self.ssm_body = ssm_body

    def check_config(self, q, obs) -> float:
        h, age, _ = self._human(obs)
        if h is None:
            return -1.0 if self.require_person else float("inf")
        if not self.ssm_body:
            return float("inf")
        P = self._body_ft(h)
        pts = arm_points(np.asarray(q)[None], self.tcp_offset, self.densify)[0]
        return float(np.linalg.norm(pts[:, None] - P[None], axis=-1).min()) - self.z.link_radius - self._sp0(age)

    def _sp(self, age, v_r):
        t_r = age + 1.0 / CONTROL_HZ
        return self.z.v_human * (t_r + self.z.t_brake) + v_r * t_r + v_r * self.z.t_brake / 2 + self.c + self.z_d + self.z_r

    def _check(self, obs, q_next) -> Decision:
        h, age, why = self._human(obs)
        if h is None:
            if not self.require_person:
                return Decision(extras={"l_geo": np.nan})
            return Decision(Action.HOLD, -1.0, why, 0.0, {"l_geo": -1.0, "human_age": float(age)})
        q = obs["joint_position"][:7]
        pts = arm_points(q[None], self.tcp_offset, self.densify)[0]
        (Pb, _, _), (Ph, Eh, _) = self._parts(h)
        ex = {"human_age": float(age), "hand_unseen_s": self._hand_unseen_s, "v_cap": self.v_cap}
        if q_next is None:  # chunk arrival: check the current pose only
            if self.ssm_body and len(Pb):
                S = float(np.linalg.norm(pts[:, None] - Pb[None], axis=-1).min()) - self.z.link_radius
                ex["l_geo"] = S - self._sp0(age)
                if S < self._sp0(age):
                    return Decision(Action.HOLD, S - self._sp0(age), "inside S_p (PACS-style)", 0.0, ex)
            return Decision(Action.CONTINUE, ex.get("l_geo", 0.0), "", 1.0, ex)
        p1 = arm_points(np.asarray(q_next)[None], self.tcp_offset, self.densify)[0]
        step = p1 - pts
        margin = float("inf")
        for sc in self.SCALES:
            ps = pts + sc * step
            v = np.linalg.norm(sc * step, axis=1) * CONTROL_HZ  # per point, full speed
            ok = True
            if self.ssm_body and len(Pb):
                D = np.linalg.norm(ps[:, None] - Pb[None], axis=-1) - self.z.link_radius  # (pts, body)
                need = self._sp(age, v)[:, None]
                margin = float((D - need).min())
                ok = margin >= 0
            if ok and len(Ph):
                Dh = np.linalg.norm(ps[:, None] - Ph[None], axis=-1) - Eh[None] - self.z.link_radius
                near = (Dh < self._sp(age, v)[:, None]).any(axis=1)
                ok = not np.any(v[near] > self.v_cap + 1e-9)
            if ok:
                ex["l_geo"] = margin if np.isfinite(margin) else 0.0
                return Decision(Action.CONTINUE, ex["l_geo"], "time-scaled (PACS-style)" if sc < 1 else "", sc, ex)
        ex["l_geo"] = margin if np.isfinite(margin) else -1.0
        return Decision(Action.HOLD, min(ex["l_geo"], -1e-6), "no time scale passes (PACS-style failsafe)", 0.0, ex)


FILTERS = {
    SafetyFilter.name: SafetyFilter,
    ChunkSanityFilter.name: ChunkSanityFilter,
    SSMFilter.name: SSMFilter,
    IsoSSMFilter.name: IsoSSMFilter,
    PacsStyleFilter.name: PacsStyleFilter,
    ChunkHumanFilter.name: ChunkHumanFilter,
    ChunkHumanConfFilter.name: ChunkHumanConfFilter,
    ChunkHumanGoalConfFilter.name: ChunkHumanGoalConfFilter,
    ChunkHumanUFilter.name: ChunkHumanUFilter,
    LearnedRiskFilter.name: LearnedRiskFilter,
}


def _resolve_params(cfg: dict, name: str, _seen=()) -> dict:
    """Parameters of config entry `name`, with its `_base` chain resolved RECURSIVELY (a variant of a variant gets
    the root's zones too; "zones" dicts are merged key by key, the entry's own values win)."""
    if name in _seen:
        raise ValueError(f"filter config: _base cycle through {name!r}")
    entry = cfg.get(name, {})
    base = entry.get("_base")
    params = _resolve_params(cfg, base, _seen + (name,)) if base and base != name else {}
    for k, v in entry.items():
        if k.startswith("_"):
            continue
        if k == "zones" and isinstance(v, dict) and isinstance(params.get("zones"), dict):
            params["zones"] = {**params["zones"], **v}
        else:
            params[k] = v
    return params


def make_filter(name: str, config_path: Optional[str] = None) -> SafetyFilter:
    """Build a filter. Parameters come from a JSON file (e.g. lab/filter_config.json), keyed by name.

    A config entry may define a VARIANT of a filter class: {"f2_static": {"_class": "chunk_human", "_base":
    "chunk_human", "human_motion": "static"}} builds chunk_human with chunk_human's parameters plus the override.
    That is how every hypothesis in docs/HYPOTHESES.md is one named entry that changes one thing."""
    cfg = {}
    if config_path:
        with open(config_path) as f:
            cfg = json.load(f)
    entry = dict(cfg.get(name, {}))
    cls_name = entry.pop("_class", name)
    if cls_name not in FILTERS:
        raise ValueError(f"unknown safety filter {name!r}; classes {sorted(FILTERS)}, variants {sorted(k for k in cfg if not k.startswith('_'))}")
    f = FILTERS[cls_name](**_resolve_params(cfg, name))
    f.name = name  # logs and replay tables show the variant name
    return f
