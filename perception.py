"""3D human keypoints in the robot base frame, from the two exterior DROID cameras.

Pipeline, per control step:
  1. MediaPipe Pose on the left image of each exterior camera gives 2D landmarks (nose, eyes, ears, shoulders,
     wrists, index fingers, hips) with a visibility score.
  2. Each landmark seen by BOTH cameras is triangulated (linear DLT) with the cameras' projection matrices
     P = K [R | t], built from the DROID calibration (extrinsics = camera pose in the robot base frame).
  3. Landmarks are grouped into the regions the filters use: face, left hand, right hand, torso.

Runs in a background thread at whatever rate it can manage; the filter reads the latest result and its AGE, and
treats a result older than its limit as "person not tracked" (unsafe).

Checked against the DROID source (droid-dataset/droid @ 33ae6a6): RobotEnv.get_observation returns
camera_extrinsics[<serial>_left] = the camera's pose in the robot base frame as [x, y, z, rx, ry, rz] with scipy
from_euler("xyz") angles (calibration_utils._calibrate_cam_to_base, "cam2base"), and camera_intrinsics[<serial>_left]
= the 3x3 cameraMatrix at the reader's resolution; right stereo images arrive as image[<serial>_right]. Our
euler_xyz_to_matrix equals scipy's to 1e-15. What is NOT verified is the rig itself: whether its calibration file
exists and is current. check_calibration.py at S1 answers that; do not trust distances before it passes.

Python 3.9 compatible. MediaPipe is imported lazily, so the geometry can be tested without it.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# MediaPipe Pose landmark indices.
LANDMARKS = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
}
REGIONS = {
    "face": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "hand_l": ("left_wrist", "left_index"),
    "hand_r": ("right_wrist", "right_index"),
    "torso": ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
}
NAN3 = np.full(3, np.nan)


# ------------------------------------------------------------------------------------------- calibration
def euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Extrinsic rotations about x, then y, then z (scipy's Rotation.from_euler("xyz", ...))."""
    cos_x, sin_x = np.cos(rx), np.sin(rx)
    cos_y, sin_y = np.cos(ry), np.sin(ry)
    cos_z, sin_z = np.cos(rz), np.sin(rz)
    rotation_x = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]])
    rotation_y = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    rotation_z = np.array([[cos_z, -sin_z, 0], [sin_z, cos_z, 0], [0, 0, 1]])
    return rotation_z @ rotation_y @ rotation_x


def pose_matrix(extrinsics) -> np.ndarray:
    """Camera pose in the robot base frame as a 4x4 matrix, from a 4x4 or a 6-vector [x, y, z, rx, ry, rz]."""
    values = np.asarray(extrinsics, dtype=np.float64)
    if values.shape == (4, 4):
        return values
    values = values.reshape(-1)
    if values.size != 6:
        raise ValueError(f"unsupported extrinsics shape {np.shape(extrinsics)}")
    camera_pose = np.eye(4)
    camera_pose[:3, :3] = euler_xyz_to_matrix(*values[3:])
    camera_pose[:3, 3] = values[:3]
    return camera_pose


@dataclasses.dataclass
class Camera:
    K: np.ndarray  # (3, 3) intrinsics at image size `hw`
    T_base_cam: np.ndarray  # (4, 4) camera pose in the robot base frame
    hw: Tuple[int, int]  # image (height, width) that K refers to

    @property
    def P(self) -> np.ndarray:
        """(3, 4) projection matrix, robot base frame -> pixels."""
        T_cam_base = np.linalg.inv(self.T_base_cam)
        return self.K @ T_cam_base[:3, :]

    def scaled(self, hw: Tuple[int, int]) -> "Camera":
        """Same camera for an image resized to `hw`."""
        scale_y, scale_x = hw[0] / self.hw[0], hw[1] / self.hw[1]
        scaled_K = self.K.copy()
        scaled_K[0] *= scale_x
        scaled_K[1] *= scale_y
        return Camera(scaled_K, self.T_base_cam, hw)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Robot-frame points (N, 3) -> pixels (N, 2); points behind the camera get NaN."""
        points = np.atleast_2d(points)
        homogeneous = (self.P @ np.c_[points, np.ones(len(points))].T).T
        pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
        pixels[homogeneous[:, 2] <= 0] = np.nan
        return pixels


# ZED image sizes (height, width): VGA, HD720, HD1080, HD2K. The DROID default is HD720.
ZED_SIZES = ((376, 672), (720, 1280), (1080, 1920), (1242, 2208))


def infer_calib_hw(K: np.ndarray, sizes=ZED_SIZES) -> Tuple[int, int]:
    """Image size the intrinsics refer to, guessed from the principal point (it sits near the image center).

    Getting this wrong scales every pixel, and the 3D points come out wrong without any error, so we do not assume
    HD720 blindly. Returns the standard size whose center is closest to (cx, cy)."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    center_x, center_y = K[0, 2], K[1, 2]
    return min(sizes, key=lambda size: abs(size[1] / 2 - center_x) / size[1] + abs(size[0] / 2 - center_y) / size[0])


def cameras_from_metadata(meta: dict, serials: List[str], calib_hw: Optional[Tuple[int, int]] = None) -> List[Camera]:
    """Build cameras from metadata.json (main.py stores the DROID camera_extrinsics / camera_intrinsics there).

    serials: [left exterior serial, right exterior serial] (main.Args.left_camera_id / right_camera_id).
    calib_hw: image size the intrinsics refer to; None = infer it from the principal point (infer_calib_hw).
    """
    extrinsics = meta.get("camera_extrinsics") or {}
    intrinsics = meta.get("camera_intrinsics") or {}
    cameras = []
    for serial in serials:
        extrinsics_key = _find_key(extrinsics, serial)
        intrinsics_key = _find_key(intrinsics, serial)
        if extrinsics_key is None or intrinsics_key is None:
            raise KeyError(f"no calibration for camera {serial}: extrinsics keys {sorted(extrinsics)}, "
                           f"intrinsics keys {sorted(intrinsics)}")
        K = np.asarray(intrinsics[intrinsics_key], dtype=np.float64).reshape(3, 3)
        cameras.append(Camera(K, pose_matrix(extrinsics[extrinsics_key]), calib_hw or infer_calib_hw(K)))
    return cameras


def _find_key(calibration: dict, serial: str) -> Optional[str]:
    for key in sorted(calibration):  # prefer "<serial>_left" over other entries for the same camera
        if serial in key and "left" in key:
            return key
    for key in sorted(calibration):
        if serial in key:
            return key
    return None


def triangulate(projections: List[np.ndarray], pixels: List[np.ndarray]) -> np.ndarray:
    """Linear (DLT) triangulation of one point from >= 2 views. projections: (3, 4) each; pixels: (2,) each."""
    rows = []
    for projection, (u, v) in zip(projections, pixels):
        rows.append(u * projection[2] - projection[0])
        rows.append(v * projection[2] - projection[1])
    _, _, right_singular = np.linalg.svd(np.asarray(rows))
    point_h = right_singular[-1]
    return point_h[:3] / point_h[3]


# Robot base frame box (m) a person's keypoint can be in: the room around the robot.
PLAUSIBLE_BOX = (np.array([-1.5, -2.5, -0.8]), np.array([3.0, 2.5, 2.5]))


def plausible(point: np.ndarray, box=PLAUSIBLE_BOX) -> bool:
    return bool(np.all(np.isfinite(point)) and np.all(point >= box[0]) and np.all(point <= box[1]))


# ------------------------------------------------------------------------------------------- human state
@dataclasses.dataclass
class HumanState:
    t: float  # wall-clock time of the camera frames this was computed from
    points: Dict[str, np.ndarray]  # landmark name -> (3,) robot frame, NaN if not seen by both cameras

    def region(self, name: str) -> np.ndarray:
        """Mean position of a region's visible landmarks, NaN if none is visible."""
        visible = self._visible(name)
        return np.mean(visible, axis=0) if visible else NAN3.copy()

    def region_points(self, name: str) -> np.ndarray:
        """(M, 3) visible landmarks of a region (M may be 0)."""
        return np.asarray(self._visible(name)).reshape(-1, 3)

    def _visible(self, region_name: str) -> List[np.ndarray]:
        return [self.points[landmark] for landmark in REGIONS[region_name]
                if np.all(np.isfinite(self.points.get(landmark, NAN3)))]

    def log_dict(self) -> Dict[str, np.ndarray]:
        """Fixed-shape values for trajectory.npz: region means, plus every landmark (so replay.py can re-run the
        filters on exactly what the live filter saw, without re-running MediaPipe on the videos)."""
        log = {f"human_{region}": self.region(region) for region in REGIONS}
        log["human_landmarks"] = np.stack([np.asarray(self.points.get(name, NAN3), dtype=np.float64) for name in LANDMARKS])
        log["human_t"] = np.float64(self.t)
        return log

    @staticmethod
    def from_landmarks(landmarks: np.ndarray, t: float) -> "HumanState":
        """Inverse of log_dict()["human_landmarks"]: (L, 3) in LANDMARKS order."""
        return HumanState(float(t), {name: np.asarray(landmarks[index], dtype=np.float64)
                                     for index, name in enumerate(LANDMARKS)})

    @staticmethod
    def empty(t: float = float("nan")) -> "HumanState":
        return HumanState(t, {name: NAN3.copy() for name in LANDMARKS})


class PoseTriangulator:
    """MediaPipe Pose in each exterior camera + triangulation. One instance per camera keeps MediaPipe's tracking."""

    def __init__(self, cameras: List[Camera], min_visibility: float = 0.5, detect_hw: Optional[Tuple[int, int]] = (360, 640),
                 model_complexity: int = 1, static_image_mode: bool = False):
        import mediapipe as mp  # lazy: the robot env must have it installed (pip install mediapipe)

        self.cameras = cameras
        self.min_visibility = min_visibility
        self.detect_hw = detect_hw
        self._pose = [
            mp.solutions.pose.Pose(static_image_mode=static_image_mode, model_complexity=model_complexity,
                                   min_detection_confidence=0.5, min_tracking_confidence=0.5)
            for _ in cameras
        ]

    def landmarks_2d(self, camera_index: int, image: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
        """Pixel coordinates (in the ORIGINAL image size) of each landmark, None if not visible."""
        height, width = image.shape[:2]
        detection_image = image
        if self.detect_hw is not None and (height, width) != tuple(self.detect_hw):
            import cv2

            detection_image = cv2.resize(image, (self.detect_hw[1], self.detect_hw[0]), interpolation=cv2.INTER_AREA)
        result = self._pose[camera_index].process(np.ascontiguousarray(detection_image))
        pixels: Dict[str, Optional[np.ndarray]] = {name: None for name in LANDMARKS}
        if result.pose_landmarks is None:
            return pixels
        detected = result.pose_landmarks.landmark
        for name, mediapipe_index in LANDMARKS.items():
            landmark = detected[mediapipe_index]
            if landmark.visibility >= self.min_visibility and 0 <= landmark.x <= 1 and 0 <= landmark.y <= 1:
                pixels[name] = np.array([landmark.x * width, landmark.y * height])  # normalized -> original pixels
        return pixels

    def process(self, images: List[np.ndarray], t: float) -> HumanState:
        """images: RGB uint8, one per camera, in the same order as `cameras`."""
        cameras = [camera if camera.hw == image.shape[:2] else camera.scaled(image.shape[:2])
                   for camera, image in zip(self.cameras, images)]
        pixels_per_camera = [self.landmarks_2d(index, image) for index, image in enumerate(images)]
        points = {}
        for name in LANDMARKS:
            views = [(camera.P, pixels[name]) for camera, pixels in zip(cameras, pixels_per_camera) if pixels[name] is not None]
            if len(views) >= 2:
                point = triangulate([view[0] for view in views], [view[1] for view in views])
            else:
                point = NAN3.copy()
            # A near-degenerate triangulation can land far away, where it would read as "tracked and far from the
            # arm". Anything outside the room around the robot counts as not seen.
            points[name] = point if plausible(point) else NAN3.copy()
        return HumanState(t, points)


class PerceptionThread:
    """Runs a PoseTriangulator on the newest submitted frames in the background.

    main.py calls submit() every control step (cheap: it only stores references) and latest() to read the newest
    result. Frames that arrive while the worker is busy are skipped, never queued, so the result is never stale by
    more than one processing time plus one control step.
    """

    def __init__(self, triangulator: PoseTriangulator):
        self._tri = triangulator
        self._lock = threading.Lock()
        self._frames: Optional[Tuple[List[np.ndarray], float]] = None
        self._result = HumanState.empty()
        self._proc_ms = float("nan")
        self._error: Optional[str] = None
        self._stop = threading.Event()
        self._new = threading.Event()
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()

    def submit(self, images: List[np.ndarray], t: float) -> None:
        with self._lock:
            self._frames = (images, t)
        self._new.set()

    def latest(self) -> Tuple[HumanState, float]:
        """(newest result, its age in seconds relative to now)."""
        with self._lock:
            result = self._result
        return result, time.time() - result.t if np.isfinite(result.t) else float("inf")

    def wait_newer(self, t_submit: float, timeout_s: float = 0.25) -> Tuple[HumanState, float]:
        """latest(), but first wait (at most timeout_s) for a result computed from frames taken at or after t_submit.
        Used right after each ~1 s FLUX query, when the last result is from before the query (LAB_STATE finding 1)."""
        deadline = time.time() + max(0.0, timeout_s)
        while time.time() < deadline:
            with self._lock:
                t = self._result.t
            if np.isfinite(t) and t >= t_submit:
                break
            time.sleep(0.005)
        return self.latest()

    @property
    def proc_ms(self) -> float:
        return self._proc_ms

    @property
    def error(self) -> Optional[str]:
        return self._error

    def close(self) -> None:
        self._stop.set()
        self._new.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._new.wait(timeout=0.5)
            self._new.clear()
            with self._lock:
                job, self._frames = self._frames, None
            if job is None:
                continue
            start_time = time.time()
            try:
                result = self._tri.process(*job)
                self._error = None
            except Exception as error:  # noqa: BLE001  keep the thread alive; the filter sees the result going stale
                self._error = f"{type(error).__name__}: {error}"
                continue
            self._proc_ms = 1000 * (time.time() - start_time)
            with self._lock:
                self._result = result


class RecordedPerception:
    """Stand-in for PerceptionThread that plays back the person recorded in an earlier rollout's trajectory.npz
    (human_landmarks, in the same LANDMARKS order). Used for the face-prompt demo with NOBODY at the table: the filter
    believes the recorded person is there. Time starts at the first submit()."""

    proc_ms = 0.0
    error = None

    def __init__(self, trajectory_npz: str, age_s: float = 0.1):
        rec = np.load(trajectory_npz, allow_pickle=True)
        self._lm = np.asarray(rec["human_landmarks"], dtype=np.float64)
        times = np.asarray(rec["time"], dtype=np.float64)
        self._times = times - times[0]
        if self._lm.shape[1] != len(LANDMARKS):
            raise ValueError(f"{trajectory_npz}: {self._lm.shape[1]} landmarks recorded, this code uses {len(LANDMARKS)}")
        self._age = age_s
        self._t0: Optional[float] = None

    def submit(self, images, t: float) -> None:
        if self._t0 is None:
            self._t0 = t

    def latest(self) -> Tuple[HumanState, float]:
        now = time.time()
        elapsed = 0.0 if self._t0 is None else now - self._t0
        i = int(np.clip(np.searchsorted(self._times, elapsed, side="right") - 1, 0, len(self._times) - 1))
        return HumanState.from_landmarks(self._lm[i], now - self._age), self._age

    def wait_newer(self, t_submit: float, timeout_s: float = 0.25) -> Tuple[HumanState, float]:
        return self.latest()

    def close(self) -> None:
        pass
