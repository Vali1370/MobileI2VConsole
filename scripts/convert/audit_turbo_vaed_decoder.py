#!/usr/bin/env python3
"""Audit the pinned Turbo-VAED-LTX decoder checkpoint and ONNX export."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import resource
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download

_decoder_path = Path(__file__).with_name("models") / "turbo_vaed_decoder.py"
_decoder_spec = importlib.util.spec_from_file_location("turbo_vaed_decoder", _decoder_path)
if _decoder_spec is None or _decoder_spec.loader is None:
    raise ImportError(f"Cannot load Turbo-VAED decoder module from {_decoder_path}")
_decoder_module = importlib.util.module_from_spec(_decoder_spec)
_decoder_spec.loader.exec_module(_decoder_module)
TurboVAEDecoder = _decoder_module.TurboVAEDecoder


REPO_ID = "hustvl/Turbo-VAED"
REVISION = "5c6007198f612fee2a8ae33973fd539ce4885208"
CHECKPOINT_NAME = "Turbo-VAED-LTX.pth"
WEIGHTS_SHA256 = "9d570c27e257bf38dd464839335a228893e0a337d518772abb39044c4092a64d"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_snapshot() -> dict[str, int | None]:
    status = Path("/proc/self/status")
    snapshot: dict[str, int | None] = {"rss_kib": None, "hwm_kib": None}
    if not status.exists():
        return snapshot
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            snapshot["rss_kib"] = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            snapshot["hwm_kib"] = int(line.split()[1])
    return snapshot


def load_decoder(config_path: Path, checkpoint_path: Path) -> TurboVAEDecoder:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = TurboVAEDecoder(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("Turbo-VAED-LTX", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    weights = {
        key: value for key, value in weights.items()
        if key not in {"latents_mean", "latents_std"}
        and not key.startswith("aligned_feature_projection_heads.")
    }
    incompatible = model.load_state_dict(weights, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict decoder load mismatch: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return model.eval()


def normalize_transpose_axes(model_path: Path) -> int:
    graph = onnx.load(str(model_path))
    normalized_count = 0
    for node in graph.graph.node:
        if node.op_type != "Transpose":
            continue
        for attribute in node.attribute:
            if attribute.name != "perm":
                continue
            permutation = list(attribute.ints)
            rank = len(permutation)
            if any(axis < 0 for axis in permutation):
                normalized = [axis + rank if axis < 0 else axis for axis in permutation]
                del attribute.ints[:]
                attribute.ints.extend(normalized)
                normalized_count += 1
    onnx.save(graph, str(model_path))
    onnx.checker.check_model(str(model_path))
    return normalized_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("turbo-vaed-decoder-audit.json"))
    parser.add_argument("--onnx", type=Path, default=Path("turbo_vaed_decoder.onnx"))
    parser.add_argument("--frames", type=int, default=1,
                        help="Decoded output frame count; must be 1 + 8k (small audit defaults to 1)")
    parser.add_argument("--latent-height", type=int, default=8)
    parser.add_argument("--latent-width", type=int, default=8)
    parser.add_argument("--visible-width", type=int, default=None,
                        help="Optional right-cropped output width, e.g. 854 for 480p")
    args = parser.parse_args()
    if args.frames < 1 or (args.frames - 1) % 8:
        parser.error("--frames must be 1 + 8k, e.g. 1, 9 or 17")
    if args.latent_height < 1 or args.latent_width < 1:
        parser.error("latent height and width must be positive")
    decoded_width = args.latent_width * 32
    if args.visible_width is not None and not 1 <= args.visible_width <= decoded_width:
        parser.error("--visible-width must be within the decoded width")

    latent_frames = (args.frames - 1) // 8 + 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = {
        "repository": REPO_ID,
        "revision": REVISION,
        "checkpoint": CHECKPOINT_NAME,
        "weights_sha256_expected": WEIGHTS_SHA256,
        "latent_input_shape": [1, 128, latent_frames, args.latent_height, args.latent_width],
        "expected_video_shape": [
            1, 3, args.frames, args.latent_height * 32, decoded_width
        ],
        "visible_video_shape_after_right_crop": (
            [1, 3, args.frames, args.latent_height * 32, args.visible_width]
            if args.visible_width is not None else None
        ),
        "strict_decoder_load_passed": False,
        "forward_passed": False,
        "onnx_export_passed": False,
        "onnx_parity_passed": False,
        "android_inference_attempted": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:
        checkpoint_path = Path(hf_hub_download(
            repo_id=REPO_ID, filename=CHECKPOINT_NAME, revision=REVISION
        ))
        actual_hash = sha256_file(checkpoint_path)
        report["weights_sha256_actual"] = actual_hash
        report["weights_size_bytes"] = checkpoint_path.stat().st_size
        if actual_hash.lower() != WEIGHTS_SHA256:
            raise RuntimeError(
                f"Turbo-VAED-LTX SHA-256 mismatch: expected {WEIGHTS_SHA256}, got {actual_hash}"
            )

        torch.set_num_threads(2)
        config_path = Path(__file__).with_name("models") / "turbo_vae.json"
        decoder = load_decoder(config_path, checkpoint_path)
        report["strict_decoder_load_passed"] = True
        report["rss_after_strict_load"] = memory_snapshot()

        generator = torch.Generator(device="cpu").manual_seed(52027)
        sample = torch.randn(
            1, 128, latent_frames, args.latent_height, args.latent_width,
            generator=generator, dtype=torch.float32
        )
        with torch.inference_mode():
            reference = decoder(sample)
        expected = report["expected_video_shape"]
        if list(reference.shape) != expected:
            raise RuntimeError(
                f"Unexpected decoded video shape: {list(reference.shape)}, expected {expected}"
            )
        if not torch.isfinite(reference).all():
            raise RuntimeError("Decoder output contains NaN or Inf")
        report["forward_passed"] = True
        report["rss_after_forward"] = memory_snapshot()
        report["video_shape"] = list(reference.shape)
        report["video_dtype"] = str(reference.dtype)
        report["video_range"] = [float(reference.min()), float(reference.max())]
        if args.visible_width is not None:
            visible = reference[..., :args.visible_width]
            if list(visible.shape) != report["visible_video_shape_after_right_crop"]:
                raise RuntimeError("Right-cropped visible video shape does not match the requested output")
            report["visible_crop_shape_check_passed"] = True
            del visible
        else:
            report["visible_crop_shape_check_passed"] = None

        # The full decoded video is large; release the reference output before
        # tracing and exporting to avoid retaining an unnecessary 600+ MB tensor.
        del reference
        gc.collect()
        report["rss_before_onnx_export"] = memory_snapshot()
        logging.info(
            "Exporting Turbo-VAED decoder: latent=%s -> video=%s",
            report["latent_input_shape"], expected,
        )
        torch.onnx.export(
            decoder,
            (sample,),
            str(args.onnx),
            input_names=["latents"],
            output_names=["video"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        report["normalized_negative_transpose_axes"] = normalize_transpose_axes(args.onnx)
        report["onnx_export_passed"] = True
        report["onnx_size_bytes"] = args.onnx.stat().st_size
        report["onnx_sha256"] = sha256_file(args.onnx)
        report["rss_after_onnx_export"] = memory_snapshot()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        report["ort_session_options"] = {
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 1,
            "execution_mode": "ORT_SEQUENTIAL",
            "enable_cpu_mem_arena": False,
            "enable_mem_pattern": False,
        }
        session = ort.InferenceSession(
            str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"]
        )
        report["rss_after_ort_session"] = memory_snapshot()
        parity = []
        for seed in (52028, 52029):
            g = torch.Generator(device="cpu").manual_seed(seed)
            latent = torch.randn(
                1, 128, latent_frames, args.latent_height, args.latent_width,
                generator=g, dtype=torch.float32
            )
            with torch.inference_mode():
                expected_video = decoder(latent).numpy()
            actual_video = session.run(["video"], {"latents": latent.numpy()})[0]
            if actual_video.shape != expected_video.shape or not np.isfinite(actual_video).all():
                raise RuntimeError("Invalid ONNX decoder output shape or values")
            # Compare in chunks to avoid allocating another full 600+ MB
            # temporary difference tensor for the 17-frame 720p output.
            actual_flat = actual_video.reshape(-1)
            expected_flat = expected_video.reshape(-1)
            max_abs = 0.0
            for offset in range(0, actual_flat.size, 1_000_000):
                end = min(offset + 1_000_000, actual_flat.size)
                difference = np.abs(actual_flat[offset:end] - expected_flat[offset:end])
                max_abs = max(max_abs, float(difference.max()))
                within_tolerance = np.allclose(
                    actual_flat[offset:end], expected_flat[offset:end],
                    rtol=2e-3, atol=2e-3
                )
                del difference
                if not within_tolerance:
                    raise RuntimeError(
                        f"ONNX/PyTorch decoder parity failed for seed {seed}; "
                        f"max_abs_error_so_far={max_abs:.6g}"
                    )
            parity.append({"seed": seed, "max_abs_error": max_abs})
            del actual_video, expected_video, actual_flat, expected_flat, latent
            gc.collect()
        report["onnx_parity_passed"] = True
        report["parity_samples"] = parity
        report["rss_after_ort_parity"] = memory_snapshot()
        is_production = (
            args.frames == 17 and args.latent_height == 23 and args.latent_width == 40
        )
        report["result"] = (
            "Pinned Turbo-VAED-LTX decoder passed strict loading, CPU forward, ONNX export "
            "and two ONNX Runtime CPU parity samples at production 17-frame 736x1280 shape."
            if is_production else
            "Pinned Turbo-VAED-LTX decoder passed strict loading, CPU forward, ONNX export "
            "and two ONNX Runtime CPU parity samples at a small fixed shape."
        )
        logging.info("TURBO-VAED DECODER LOAD, FORWARD, EXPORT AND PARITY ALL PASSED")
    except Exception as error:
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        report["result"] = "Turbo-VAED-LTX decoder audit failed."
        logging.exception("TURBO-VAED DECODER AUDIT FAILED")
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logging.info("Audit report written to %s", args.report)

    return 0 if all(report[key] for key in (
        "strict_decoder_load_passed", "forward_passed", "onnx_export_passed", "onnx_parity_passed"
    )) else 1


if __name__ == "__main__":
    raise SystemExit(main())
