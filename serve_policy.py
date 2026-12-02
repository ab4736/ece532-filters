"""Serve FLUX 3 Action (DROID) over the OpenPI WebSocket protocol -- analogue of openpi/scripts/serve_policy.py.

Thin wrapper around flux_action's `serve-robolab` with defaults for a 24 GB GPU (RTX 4090):
FP8r weights, text encoder offloaded to CPU between new prompts, eager (no torch.compile). Clients (e.g. ./main.py, or any
openpi_client.WebsocketClientPolicy) send `observation/{wrist_image_left,exterior_image_1_left,
exterior_image_2_left}` uint8 (360, 640, 3), `observation/joint_position` (7,), `observation/gripper_position`
(1,) and `prompt`; the response is `{"action": float32 (32, 8), "server_timing": ...}` -- 32 absolute joint
targets (rad) + gripper closed fraction, at 15 Hz.

Run with the flux-action venv:

    /home/tennyyin/flux3action/flux-action/.venv/bin/python /home/tennyyin/flux3action/serve_policy.py
    ... --variant sd-fp8r            # 1-step distilled, fastest
    ... --variant base --no-offload-text-encoder   # BF16 reference; needs ~32 GB
"""

import argparse
import json
import logging
import os
import socket
from pathlib import Path

FLUX3_ROOT = Path(__file__).resolve().parent
# Keep the pinned encoders (video VAE + Qwen3-VL text encoder) inside this folder; must precede HF imports.
os.environ.setdefault("HF_HOME", str(FLUX3_ROOT / ".hf_cache"))

from flux_action.serving.robolab import RoboLabPolicy, load_serving_policy, serve  # noqa: E402

DROID_REPO = "black-forest-labs/flux-3-action-droid"
DROID_REVISION = "e3b6c915cdcdfb1d5db08e133b8ca3d29be2d7d4"  # pinned for reproducibility
LOCAL_DROID = FLUX3_ROOT / "flux-action" / "outputs" / "droid"

# Released DROID packages: name -> subfolder (None = repo root, BF16 4-step with guidance).
VARIANTS = {
    "base": None,
    "fp8r": "variants/fp8r",
    "gd": "variants/gd",  # guidance-distilled, 4 steps
    "gd-fp8r": "variants/gd-fp8r",
    "sd": "variants/sd",  # step-distilled, 1 step
    "sd-fp8r": "variants/sd-fp8r",
}


def resolve_checkpoint(variant: str, checkpoint: str | None) -> tuple[str, str | None, str | None]:
    """(checkpoint, revision, subfolder): explicit path/repo, else the local download, else the pinned Hub repo."""
    subfolder = VARIANTS[variant]
    if checkpoint is not None:
        return checkpoint, None, subfolder
    package = LOCAL_DROID / subfolder if subfolder else LOCAL_DROID
    if (package / "model.safetensors").exists():
        return str(LOCAL_DROID), None, subfolder
    return DROID_REPO, DROID_REVISION, subfolder


class LatentReturningPolicy:
    """Wraps the served policy so each response also carries the latents FLUX computed for that query.

    The sampler jointly denoises the action chunk and 8 future video latent frames, then the library keeps only the
    actions. Wrapping the sampling functions (same hook as offline_error.py) and the observation encoder captures:
      z_cond (340, 96)     latent of the current camera canvas (what the model conditions on)
      z_pred (8, 340, 96)  FLUX's predicted latents for the next 32 frames (4 frames each)
    Checked by reading flux-action @ aea7863: both the eager and the prepared FP8 sampler end in
    sampling.cosmos_unipc_order2 (called through the module, so the wrapper sees it), and the served path encodes
    with _encode_canvas. Still not RUN on the GPU: if capture fails the response carries "latents_error", and the
    chunk_human_u filter reports an error (treated as HOLD in act mode).
    """

    def __init__(self, inner, policy):
        from flux_action.inference import sampling

        self._inner = inner
        self._capture = {}
        for name in ("cosmos_unipc_order2", "euler"):
            original = getattr(sampling, name)
            if getattr(original, "_latent_capture", False):
                continue

            def wrapped(*a, _orig=original, **kw):
                out = _orig(*a, **kw)
                self._capture["out"] = out
                return out

            wrapped._latent_capture = True
            setattr(sampling, name, wrapped)
        # The served path (RoboLabPolicy.infer -> predict_from_composite) encodes with _encode_canvas; the offline
        # three-camera path uses _encode_observation. Checked against flux-action @ aea7863 (2026-11-10). Wrap both.
        for name in ("_encode_canvas", "_encode_observation"):
            if not hasattr(policy, name):
                continue

            def encode_and_capture(*a, _encode=getattr(policy, name), **kw):
                out = _encode(*a, **kw)
                self._capture["cond"] = out
                return out

            setattr(policy, name, encode_and_capture)

    def infer(self, obs):
        self._capture.clear()
        out = self._inner.infer(obs)
        try:
            vid = self._capture["out"]["x_video"][0].float()  # (8 * 340, 96) tokens in (t, h, w) order
            cond = self._capture["cond"]["x_video_cond"][0].float()  # (340, 96)
            out["z_pred"] = vid.reshape(-1, cond.shape[0], cond.shape[1]).cpu().numpy().astype("float16")
            out["z_cond"] = cond.cpu().numpy().astype("float16")
        except (KeyError, TypeError, AttributeError, RuntimeError) as e:
            out["latents_error"] = f"{type(e).__name__}: {e}"
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="gd-fp8r")
    parser.add_argument("--checkpoint", default=None, help="policy dir or Hub repo ID (default: local DROID download)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload-text-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep Qwen on CPU between new prompts (frees ~9 GB; needed on 24 GB cards)",
    )
    # Off by default: on the RTX 4090 the compiled warm-up hung (>45 min, no progress) on 2026-10-08.
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=False, help="torch.compile DiT + VAE encoder"
    )
    parser.add_argument("--warmup", type=int, default=1, help="requests answered before listening")
    parser.add_argument("--record", action="store_true", help="log every query (npz + json) to --record-dir")
    parser.add_argument("--record-dir", type=Path, default=FLUX3_ROOT / "policy_records")
    parser.add_argument(
        "--return-latents",
        action="store_true",
        help="also send the current latent (z_cond, 340x96) and FLUX's 8 predicted latent frames (z_pred, 8x340x96), "
        "float16, about 0.5 MB per query; needed by the chunk_human_u safety filter",
    )
    args = parser.parse_args()

    checkpoint, revision, subfolder = resolve_checkpoint(args.variant, args.checkpoint)
    logging.info("Loading %s (revision=%s, subfolder=%s)", checkpoint, revision, subfolder)
    policy = load_serving_policy(
        checkpoint,
        revision=revision,
        subfolder=subfolder,
        device=args.device,
        dtype="bfloat16",
        compile_dit=args.compile,
        offload_text_encoder=args.offload_text_encoder,
        warmup=args.warmup,
    )
    adapter = RoboLabPolicy(policy, log_dir=args.record_dir if args.record else None)
    if args.return_latents:
        adapter = LatentReturningPolicy(adapter, policy)
    logging.info("Serving setup: %s", json.dumps(policy.serving_setup, default=str))

    hostname = socket.gethostname()
    logging.info("Creating server (host: %s, ip: %s, port: %d)", hostname, socket.gethostbyname(hostname), args.port)
    serve(
        adapter,
        host=args.host,
        port=args.port,
        metadata={"serving_setup": policy.serving_setup, "variant": args.variant, "checkpoint": checkpoint},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
