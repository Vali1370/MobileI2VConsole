#!/usr/bin/env python3
"""Audit the official MobileI2V checkpoint, CPU forward pass, and ONNX export.

This is a bounded CI compatibility audit, not an Android runtime test.
It does not change the Android app's model-download gate.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import resource
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from convert_mobilei2v_unet import create_model, export_to_onnx, load_checkpoint  # noqa: E402
from mobiledit import MobileditONNXWrapper  # noqa: E402

HF_REPO = "hustvl/MobileI2V"
# Commit that introduced hybrid_371.pth; pinning avoids silently auditing
# a different file if the model repository's main branch changes.
HF_REVISION = "290b2d0dfa93c65388b93e3f7591d7328b335e65"
HF_FILENAME = "hybrid_371.pth"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("checkpoint-audit.json"))
    parser.add_argument("--latent-height", type=int, default=23)
    parser.add_argument("--latent-width", type=int, default=40)
    args = parser.parse_args()
    if args.latent_height < 1 or args.latent_width < 1:
        parser.error("latent height and width must be positive")
    args.report.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "checkpoint": {
            "repo": HF_REPO,
            "revision": HF_REVISION,
            "filename": HF_FILENAME,
        },
        "device": "cpu",
        "inference_contract": {
            "output_frames": 17,
            "temporal_latent_frames": 3,
            "latent_height": args.latent_height,
            "latent_width": args.latent_width,
            "onnx_spatial_shape_is_static": True,
        },
        "strict_load_passed": False,
        "forward_smoke_passed": False,
        "onnx_export_attempted": False,
        "onnx_export_passed": False,
        "android_inference_attempted": False,
    }

    try:
        checkpoint_path = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILENAME,
            revision=HF_REVISION,
        )
        report["checkpoint"]["local_size_bytes"] = Path(checkpoint_path).stat().st_size
        logging.info("Checkpoint downloaded; constructing vendored Mobiledit model")
        model = create_model(torch.device("cpu"), torch.float32)
        report["model_parameter_count"] = sum(p.numel() for p in model.parameters())
        report["model_state_tensor_count"] = len(model.state_dict())

        # Exercise the exact strict loader used by the converter branch.
        load_checkpoint(model, checkpoint_path, torch.device("cpu"))
        report["strict_load_passed"] = True
        logging.info("STRICT CHECKPOINT LOAD PASSED")

        # Run the CPU forward pass with official weights at the requested fixed
        # latent grid, including first-frame conditioning, timestep and flow score.
        torch.set_num_threads(2)
        model.eval()
        wrapper = MobileditONNXWrapper(model).eval()
        latent = torch.randn(1, 128, 3, args.latent_height, args.latent_width, dtype=torch.float32)
        text_emb = torch.randn(1, 1, 300, 896, dtype=torch.float32)
        timestep = torch.tensor([500.0], dtype=torch.float32)
        flow_score = torch.tensor([2.0], dtype=torch.float32)

        logging.info("Running bounded CPU forward smoke test (1x128x3x%dx%d)", args.latent_height, args.latent_width)
        with torch.inference_mode():
            output = wrapper(latent, text_emb, timestep, flow_score)

        expected_shape = list(latent.shape)
        report["forward_output_shape"] = list(output.shape)
        report["forward_output_dtype"] = str(output.dtype)
        report["timestep_input_dtype"] = str(timestep.dtype)
        if list(output.shape) != expected_shape:
            raise RuntimeError(
                f"Forward output shape {list(output.shape)} != expected {expected_shape}"
            )
        if not torch.isfinite(output).all():
            raise RuntimeError("Forward output contains NaN or Inf values")
        report["forward_smoke_passed"] = True
        logging.info("CHECKPOINT LOAD AND FORWARD SMOKE TEST PASSED")

        # Verify whether this exact vendored checkpoint path responds to text.
        # The current SanaBlock_cross/vanila implementations accept y but do
        # not read it; the report must make this limitation explicit.
        alternate_text = torch.randn(
            1, 1, 300, 896, dtype=torch.float32, generator=torch.Generator().manual_seed(2028)
        )
        with torch.inference_mode():
            alternate_output = wrapper(latent, alternate_text, timestep, flow_score)
        text_invariance_error = float((output - alternate_output).abs().max().item())
        report["text_conditioning_invariant"] = text_invariance_error <= 1e-7
        report["text_invariance_max_abs_error"] = text_invariance_error
        if not report["text_conditioning_invariant"]:
            raise RuntimeError(
                "Unexpected text dependence detected; re-audit model architecture "
                f"(max_abs_error={text_invariance_error:.6g})"
            )
        logging.info(
            "TEXT CONDITIONING AUDIT: invariant to alternate text embeddings "
            "(max_abs_error=%.6g); prompt/CFG are not effective controls",
            text_invariance_error,
        )

        # Export the fixed latent grid and validate two
        # independent ONNX Runtime vs PyTorch parity samples. The graph is
        # resolution-specific because its rotary-position tensors are static.
        report["onnx_export_attempted"] = True
        onnx_path = Path("mobilei2v_unet.onnx")
        export_to_onnx(
            model,
            str(onnx_path),
            torch.device("cpu"),
            torch.float32,
            False,
            export_spatial_size=(args.latent_height, args.latent_width),
        )
        report["onnx_export_passed"] = True
        report["onnx_file_size_bytes"] = onnx_path.stat().st_size
        report["onnx_file"] = str(onnx_path)
        report["result"] = (
            "Official checkpoint loaded strictly, passed a CPU forward smoke test at "
            f"the 3x{args.latent_height}x{args.latent_width} latent grid, and exported a fixed-resolution ONNX graph with "
            "both ONNX Runtime parity samples passing. Android runtime remains untested."
        )
        logging.info("CHECKPOINT, FORWARD, ONNX EXPORT AND PARITY ALL PASSED")
    except Exception as exc:  # preserve a machine-readable failure report
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        report["result"] = "Checkpoint compatibility audit failed."
        logging.exception("CHECKPOINT COMPATIBILITY AUDIT FAILED")
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logging.info("Audit report written to %s", args.report)

    return 0 if report["strict_load_passed"] and report["forward_smoke_passed"] and report["onnx_export_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
