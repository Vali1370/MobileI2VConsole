#!/usr/bin/env python3
"""Audit the pinned LTX Video-VAE encoder used by MobileI2V.

This script is run by the opt-in [run-ltx-vae-audit] CI job.

This is a bounded CPU compatibility/export test, not an Android runtime test.
It exports posterior mean/log-variance so the host can sample with an explicit
noise tensor and apply MobileI2V's external 0.41407 latent scale.
"""
from __future__ import annotations

import argparse
import hashlib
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
from diffusers.models.autoencoders.autoencoder_kl_ltx import LTXVideoEncoder3d
from huggingface_hub import hf_hub_download
from safetensors import safe_open


REPO_ID = "Lightricks/LTX-Video"
REVISION = "05be24f065a268e3b7881b63a114dbf52ce68fd1"
WEIGHTS_SHA256 = "265ca87cb5dff5e37f924286e957324e282fe7710a952a7dafc0df43883e2010"
MOBILEI2V_SCALE = 0.41407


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


class PosteriorEncoder(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, image: torch.Tensor):
        parameters = self.encoder(image)
        mean, logvar = torch.chunk(parameters, 2, dim=1)
        logvar = torch.clamp(logvar, min=-30.0, max=20.0)
        return mean, logvar


def build_encoder(config: dict) -> LTXVideoEncoder3d:
    return LTXVideoEncoder3d(
        in_channels=int(config.get("in_channels", 3)),
        out_channels=int(config.get("latent_channels", 128)),
        block_out_channels=tuple(config["block_out_channels"]),
        down_block_types=tuple(config.get("down_block_types", (
            "LTXVideoDownBlock3D", "LTXVideoDownBlock3D",
            "LTXVideoDownBlock3D", "LTXVideoDownBlock3D",
        ))),
        spatio_temporal_scaling=tuple(config["spatio_temporal_scaling"]),
        layers_per_block=tuple(config["layers_per_block"]),
        downsample_type=tuple(config.get("downsample_type", ("conv", "conv", "conv", "conv"))),
        patch_size=int(config["patch_size"]),
        patch_size_t=int(config.get("patch_size_t", 1)),
        resnet_norm_eps=float(config.get("resnet_norm_eps", 1e-6)),
        is_causal=bool(config.get("encoder_causal", True)),
    )


def load_encoder(config_path: Path, weights_path: Path) -> LTXVideoEncoder3d:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    encoder = build_encoder(config)
    encoder_state = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        keys = [key for key in checkpoint.keys() if key.startswith("encoder.")]
        if not keys:
            raise RuntimeError("Pinned safetensors checkpoint contains no encoder.* tensors")
        for key in keys:
            encoder_state[key[len("encoder."):]] = checkpoint.get_tensor(key)
    incompatible = encoder.load_state_dict(encoder_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict encoder load mismatch: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return encoder.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("ltx-vae-encoder-audit.json"))
    parser.add_argument("--onnx", type=Path, default=Path("ltx_vae_encoder_posterior.onnx"))
    parser.add_argument("--size", type=int, default=None,
                        help="Deprecated shorthand for a square image size")
    parser.add_argument("--height", type=int, default=None,
                        help="Input image height; must be divisible by 32")
    parser.add_argument("--width", type=int, default=None,
                        help="Input image width; must be divisible by 32")
    args = parser.parse_args()
    if args.size is not None:
        if args.height is not None or args.width is not None:
            parser.error("Use --size or --height/--width, not both")
        height = width = args.size
    else:
        height = args.height if args.height is not None else 256
        width = args.width if args.width is not None else 256
    if height < 64 or width < 64 or height % 32 or width % 32:
        parser.error("Both --height and --width must be at least 64 and divisible by 32")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = {
        "repository": REPO_ID,
        "revision": REVISION,
        "weights_sha256_expected": WEIGHTS_SHA256,
        "mobilei2v_external_scale": MOBILEI2V_SCALE,
        "input_shape": [1, 3, 1, height, width],
        "posterior_shape": [1, 128, 1, height // 32, width // 32],
        "strict_encoder_load_passed": False,
        "forward_passed": False,
        "onnx_export_passed": False,
        "onnx_parity_passed": False,
        "android_inference_attempted": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:
        config_path = Path(hf_hub_download(
            repo_id=REPO_ID, filename="vae/config.json", revision=REVISION
        ))
        weights_path = Path(hf_hub_download(
            repo_id=REPO_ID, filename="vae/diffusion_pytorch_model.safetensors",
            revision=REVISION
        ))
        actual_hash = sha256_file(weights_path)
        report["weights_sha256_actual"] = actual_hash
        report["weights_size_bytes"] = weights_path.stat().st_size
        if actual_hash.lower() != WEIGHTS_SHA256:
            raise RuntimeError(
                f"LTX VAE weight SHA-256 mismatch: expected {WEIGHTS_SHA256}, got {actual_hash}"
            )

        torch.set_num_threads(2)
        encoder = load_encoder(config_path, weights_path)
        report["strict_encoder_load_passed"] = True
        report["memory_after_strict_load"] = memory_snapshot()
        wrapper = PosteriorEncoder(encoder).eval()

        generator = torch.Generator(device="cpu").manual_seed(41027)
        sample = torch.randn(
            1, 3, 1, height, width, generator=generator, dtype=torch.float32
        ).clamp(-1, 1)
        with torch.inference_mode():
            mean, logvar = wrapper(sample)
        expected = [1, 128, 1, height // 32, width // 32]
        if list(mean.shape) != expected or list(logvar.shape) != expected:
            raise RuntimeError(
                f"Unexpected posterior shapes: mean={list(mean.shape)}, "
                f"logvar={list(logvar.shape)}, expected={expected}"
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(logvar).all():
            raise RuntimeError("Posterior contains NaN or Inf values")
        report["forward_passed"] = True
        report["memory_after_forward"] = memory_snapshot()
        report["mean_shape"] = list(mean.shape)
        report["logvar_shape"] = list(logvar.shape)
        report["mean_dtype"] = str(mean.dtype)
        report["logvar_range"] = [float(logvar.min()), float(logvar.max())]

        epsilon = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
        sampled_latent = (mean + torch.exp(0.5 * logvar) * epsilon) * MOBILEI2V_SCALE
        if not torch.isfinite(sampled_latent).all():
            raise RuntimeError("Scaled sampled latent contains NaN or Inf values")
        report["scaled_sample_shape"] = list(sampled_latent.shape)

        report["memory_before_onnx_export"] = memory_snapshot()
        logging.info("Exporting fixed %dx%d LTX encoder posterior graph", height, width)
        torch.onnx.export(
            wrapper,
            (sample,),
            str(args.onnx),
            input_names=["image"],
            output_names=["posterior_mean", "posterior_logvar"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        # PyTorch's movedim() can export a negative axis in Transpose.perm.
        # ONNX Runtime requires normalized non-negative permutation indices.
        # Replacing each negative axis with axis + rank preserves the exact
        # transpose semantics and makes the graph portable to ORT.
        graph = onnx.load(str(args.onnx))
        normalized_transposes = 0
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
                    normalized_transposes += 1
        onnx.save(graph, str(args.onnx))
        onnx.checker.check_model(str(args.onnx))
        report["normalized_negative_transpose_axes"] = normalized_transposes
        report["onnx_export_passed"] = True
        report["onnx_size_bytes"] = args.onnx.stat().st_size
        report["onnx_sha256"] = sha256_file(args.onnx)
        report["memory_after_onnx_export"] = memory_snapshot()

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
        report["memory_after_ort_session"] = memory_snapshot()
        errors = []
        for seed in (41028, 41029):
            g = torch.Generator(device="cpu").manual_seed(seed)
            image = torch.randn(
                1, 3, 1, height, width, generator=g, dtype=torch.float32
            ).clamp(-1, 1)
            with torch.inference_mode():
                ref_mean, ref_logvar = wrapper(image)
            actual_mean, actual_logvar = session.run(
                ["posterior_mean", "posterior_logvar"], {"image": image.numpy()}
            )
            for name, actual, reference in (
                ("mean", actual_mean, ref_mean.numpy()),
                ("logvar", actual_logvar, ref_logvar.numpy()),
            ):
                if actual.shape != reference.shape or not np.isfinite(actual).all():
                    raise RuntimeError(f"Invalid ONNX {name} output shape or values")
                max_abs = float(np.max(np.abs(actual - reference)))
                errors.append({"seed": seed, "output": name, "max_abs_error": max_abs})
                if not np.allclose(actual, reference, rtol=2e-3, atol=2e-3):
                    raise RuntimeError(
                        f"ONNX/PyTorch {name} parity failed for seed {seed}: "
                        f"max_abs_error={max_abs:.6g}"
                    )
        report["onnx_parity_passed"] = True
        report["parity_samples"] = errors
        report["memory_after_ort_parity"] = memory_snapshot()
        report["result"] = (
            "Pinned LTX VAE encoder loaded strictly, passed a CPU posterior forward, "
            "exported mean/logvar to ONNX, and passed two ONNX Runtime CPU parity samples. "
            "This is a fixed-shape export audit; Android runtime is not tested."
        )
        logging.info("LTX VAE ENCODER LOAD, FORWARD, EXPORT AND PARITY ALL PASSED")
    except Exception as error:
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        report["result"] = "LTX VAE encoder audit failed."
        logging.exception("LTX VAE ENCODER AUDIT FAILED")
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logging.info("Audit report written to %s", args.report)

    return 0 if all(report[key] for key in (
        "strict_encoder_load_passed", "forward_passed", "onnx_export_passed", "onnx_parity_passed"
    )) else 1


if __name__ == "__main__":
    raise SystemExit(main())
