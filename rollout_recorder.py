"""Save the three real DROID camera streams (plus robot state / actions) for one policy rollout.

Layout (one directory per rollout, grouped by prompt):

    rollouts/<prompt_slug>/<YYYY-mm-dd_HH-MM-SS>/
        wrist.mp4  left.mp4  right.mp4    # raw RGB camera frames (left stereo image), one per control step (15 fps)
        left_stereo_right.mp4             # optional: right image of each exterior stereo pair (for 3D human
        right_stereo_right.mp4            #   keypoints by triangulation); main.py --save-stereo-right
        trajectory.npz                    # per-step state, policy action, executed action, timing, filter log
        chunks.npz                        # every chunk the server returned: t_step, chunk (32, 8), infer_ms
        metadata.json                     # prompt, camera ids, args, camera calibration if present, how it ended

Frames are piped to ffmpeg as they arrive (no full-rollout buffering in RAM). The control loop blocks
while the policy server computes a chunk, so those pauses are not in the video: frame i is control step i.
"""

from __future__ import annotations  # robot env is Python 3.9

import datetime
import json
import re
from pathlib import Path

import imageio_ffmpeg
import numpy as np

CAMERAS = ("wrist", "left", "right")  # always recorded; extra streams are recorded if passed on every step


def prompt_slug(prompt: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
    return slug[:max_len].rstrip("_") or "no_prompt"


class RolloutRecorder:
    def __init__(self, base_dir: Path, prompt: str, *, fps: int = 15, max_height: int | None = None, metadata=None):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = Path(base_dir) / prompt_slug(prompt) / timestamp
        suffix = 1
        while self.dir.exists():  # two rollouts started in the same second: never overwrite, never crash
            self.dir = Path(base_dir) / prompt_slug(prompt) / f"{timestamp}_{suffix}"
            suffix += 1
        self.dir.mkdir(parents=True, exist_ok=False)
        self.fps = fps
        self.max_height = max_height
        self.metadata = {"prompt": prompt, "start_time": timestamp, "fps": fps, **(metadata or {})}
        self._writers = {}
        self._steps = []
        self._chunks = []
        self._closed = False

    def add_step(self, images: dict, **step_data) -> None:
        """images: {name: RGB uint8 (H, W, 3)} with at least CAMERAS; step_data: arrays/scalars logged per step.

        Pass the same image names and step_data keys on every step (trajectory.npz stacks them)."""
        missing = [camera for camera in CAMERAS if camera not in images]
        if missing:
            raise KeyError(f"missing camera images {missing}")
        for name, image in images.items():
            frame = self._fit(np.ascontiguousarray(image, dtype=np.uint8))
            if name not in self._writers:
                height, width = frame.shape[:2]
                writer = imageio_ffmpeg.write_frames(
                    str(self.dir / f"{name}.mp4"),
                    size=(width, height),
                    fps=self.fps,
                    codec="libx264",
                    quality=None,
                    macro_block_size=2,
                    output_params=["-crf", "18", "-preset", "veryfast"],
                )
                writer.send(None)  # start ffmpeg
                self._writers[name] = writer
            self._writers[name].send(frame)
        self._steps.append(step_data)

    def add_chunk(self, t_step: int, chunk: np.ndarray, infer_ms: float, latents: dict | None = None) -> None:
        """Log a full chunk from the server (all 32 steps, even ones that end up not executed), and optionally the
        server's latents for it (z_cond (340, 96), z_pred (8, 340, 96)), stored as float16."""
        latents_fp16 = {name: np.asarray(value, dtype=np.float16) for name, value in (latents or {}).items()}
        self._chunks.append((int(t_step), np.asarray(chunk, dtype=np.float32), float(infer_ms), latents_fp16))

    def update_metadata(self, **entries) -> None:
        self.metadata.update(entries)

    def close(self, **final_metadata) -> Path:
        """Finalize videos, write trajectory.npz + metadata.json. Safe to call twice."""
        if self._closed:
            return self.dir
        self._closed = True
        for writer in self._writers.values():
            writer.close()
        if self._steps:
            # Union of keys: a step that lacks a scalar key (e.g. a filter extra after a filter error) gets NaN.
            all_keys = list(dict.fromkeys(key for step in self._steps for key in step))
            np.savez(
                self.dir / "trajectory.npz",
                **{key: np.stack([np.asarray(step.get(key, np.nan)) for step in self._steps]) for key in all_keys},
            )
        if self._chunks:
            np.savez(
                self.dir / "chunks.npz",
                t_step=np.array([entry[0] for entry in self._chunks]),
                chunk=np.stack([entry[1] for entry in self._chunks]),
                infer_ms=np.array([entry[2] for entry in self._chunks]),
                # latents only if every chunk has them (the server runs with --return-latents)
                **{name: np.stack([entry[3][name] for entry in self._chunks]) for name in ("z_cond", "z_pred")
                   if all(name in entry[3] for entry in self._chunks)},
            )
        self.metadata.update(num_steps=len(self._steps), end_time=datetime.datetime.now().isoformat(), **final_metadata)
        (self.dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2, default=str) + "\n")
        return self.dir

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        if self.max_height is None or frame.shape[0] <= self.max_height:
            return frame
        import cv2

        height, width = frame.shape[:2]
        new_width = round(width * self.max_height / height) // 2 * 2
        return cv2.resize(frame, (new_width, self.max_height), interpolation=cv2.INTER_AREA)
