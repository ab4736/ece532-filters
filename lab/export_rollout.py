"""Copy robot rollouts for analysis off the lab machine WITHOUT images, videos or latents.

    python lab/export_rollout.py <rollout dir or a folder containing rollouts> ... --out ~/export

Keeps, per rollout: trajectory.npz (joints, actions, filter log, 3D keypoints), metadata.json, and chunks.npz with
only t_step, chunk and infer_ms (z_cond / z_pred dropped). Writes <out>/<parent>__<run>/ and prints the total size.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

KEEP_CHUNK_KEYS = ("t_step", "chunk", "infer_ms")


def export(run: Path, out: Path) -> Path:
    dst = out / f"{run.parent.name}__{run.name}"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "trajectory.npz", dst / "trajectory.npz")
    if (run / "metadata.json").exists():
        shutil.copy2(run / "metadata.json", dst / "metadata.json")
    if (run / "chunks.npz").exists():
        c = np.load(run / "chunks.npz", allow_pickle=True)
        np.savez(dst / "chunks.npz", **{k: c[k] for k in KEEP_CHUNK_KEYS if k in c.files})
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = sorted({t.parent for path in a.paths for t in ([path / "trajectory.npz"] if (path / "trajectory.npz").exists()
                                                           else path.glob("**/trajectory.npz"))})
    done = [export(r, a.out) for r in runs]
    size = sum(f.stat().st_size for d in done for f in d.iterdir())
    print(json.dumps({"exported": len(done), "out": str(a.out), "MB": round(size / 1e6, 2)}))


if __name__ == "__main__":
    main()
