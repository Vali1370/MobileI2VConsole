#!/usr/bin/env python3
"""
convert_mobilei2v_unet.py — MobileI2V DiT (Mobiledit) → ONNX converter.

Downloads the hybrid_371.pth checkpoint from HuggingFace, creates the
Mobiledit model (vendored at scripts/convert/models/mobiledit.py),
loads only the DiT weights, wraps for ONNX, and exports with
export_onnx() from common/model_utils.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import _pickle

import onnxruntime as ort
import numpy as np
import torch
from huggingface_hub import hf_hub_download

# Add models/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from mobiledit import MobileditONNXWrapper, mobiledit_300m_P1_D16
from common.model_utils import (
    MODEL_CACHE_DIR,
    enable_cuda_optimizations,
    export_onnx,
    get_device,
    get_torch_dtype,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint download
# ---------------------------------------------------------------------------

def download_checkpoint(cache_dir: str) -> str:
    """Download hybrid_371.pth from HuggingFace, return local path."""
    logger.info("Downloading hybrid_371.pth from hustvl/MobileI2V ...")
    path = hf_hub_download(
        repo_id="hustvl/MobileI2V",
        filename="hybrid_371.pth",
        local_dir=cache_dir,
        local_dir_use_symlinks=False,
    )
    logger.info("Downloaded checkpoint to: %s", path)
    return path


# ---------------------------------------------------------------------------
# Model creation
# ---------------------------------------------------------------------------

def create_model(device: torch.device, torch_dtype: torch.dtype) -> torch.nn.Module:
    """Create Mobiledit-300M with the published MobileI2V inference settings."""
    logger.info("Creating Mobiledit-300M model using the released inference config ...")
    model = mobiledit_300m_P1_D16(
        attn_type="linear",
        ffn_type="glumbconv",
        mlp_ratio=2.5,
        qk_norm=True,
        use_pe=False,
        y_norm=True,
        y_norm_scale_factor=0.01,
        linear_head_dim=32,
        mlp_acts=("silu", "silu", None),
        class_dropout_prob=0.1,
    )
    model = model.to(device=device, dtype=torch_dtype)
    logger.info(
        "Model created (%.2fM params)",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )
    return model


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    """Load a complete, shape-compatible set of trainable weights.

    Top-level metadata outside state_dict is ignored. Unknown keys inside
    state_dict, missing trainable parameters, and shape mismatches are fatal.
    Only deterministic positional-encoding buffers may be regenerated when
    their checkpoint shapes differ from this export configuration.
    """
    logger.info("Loading checkpoint from %s ...", checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except _pickle.UnpicklingError:
        logger.warning(
            "weights_only=True failed — checkpoint contains non-tensor metadata. "
            "Falling back to weights_only=False. "
            "Only proceed if the checkpoint source (hustvl/MobileI2V) is trusted."
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint root must be a mapping, got {type(checkpoint).__name__}")
    ckpt_state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(ckpt_state, dict):
        raise TypeError("Checkpoint state_dict must be a mapping")

    model_state = model.state_dict()
    parameter_names = set(dict(model.named_parameters()).keys())
    unexpected_keys = sorted(set(ckpt_state) - set(model_state))
    if unexpected_keys:
        preview = ", ".join(unexpected_keys[:20])
        raise RuntimeError(
            f"Checkpoint contains {len(unexpected_keys)} key(s) not represented "
            f"by this model: {preview}. This usually indicates an architecture/"
            "configuration mismatch; refusing to discard checkpoint entries."
        )

    missing_parameters = sorted(parameter_names - set(ckpt_state))
    if missing_parameters:
        preview = ", ".join(missing_parameters[:20])
        raise RuntimeError(
            f"Checkpoint is incomplete: {len(missing_parameters)} trainable parameter(s) "
            f"are missing: {preview}"
        )

    merged_state: dict[str, torch.Tensor] = {}
    skipped_position_buffers: list[str] = []
    shape_errors: list[str] = []
    non_finite: list[str] = []

    for key, target in model_state.items():
        value = ckpt_state.get(key)
        if value is None:
            if key in parameter_names:
                raise RuntimeError(f"Missing trainable parameter: {key}")
            merged_state[key] = target
            continue
        if not isinstance(value, torch.Tensor):
            shape_errors.append(f"{key}: expected tensor, got {type(value).__name__}")
            continue
        if tuple(value.shape) != tuple(target.shape):
            if key in {"pos_embed", "pos_embed_temporal"} and key not in parameter_names:
                logger.warning(
                    "Regenerating deterministic positional buffer %s: checkpoint %s, model %s",
                    key, tuple(value.shape), tuple(target.shape),
                )
                merged_state[key] = target
                skipped_position_buffers.append(key)
                continue
            shape_errors.append(
                f"{key}: checkpoint {tuple(value.shape)} != model {tuple(target.shape)}"
            )
            continue
        if value.is_floating_point() and not torch.isfinite(value).all():
            non_finite.append(key)
            continue
        merged_state[key] = value.to(device=device)

    if shape_errors:
        raise RuntimeError(
            "Checkpoint/model tensor mismatch; refusing partial load:\n  "
            + "\n  ".join(shape_errors[:30])
        )
    if non_finite:
        raise RuntimeError(
            "Checkpoint contains non-finite trainable/model tensors: "
            + ", ".join(non_finite[:30])
        )

    # Include deterministic model-initialized buffers only; every trainable
    # parameter must come from the checkpoint. strict=True is intentional.
    incompatible = model.load_state_dict(merged_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict checkpoint load failed: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    loaded_parameters = sum(1 for name in parameter_names if name in ckpt_state)
    logger.info(
        "Checkpoint loaded: %d/%d trainable parameters (100%%); "
        "%d extra checkpoint entries ignored; regenerated buffers=%s",
        loaded_parameters, len(parameter_names),
        len(set(ckpt_state) - set(model_state)),
        skipped_position_buffers or "none",
    )


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    verbose: bool,
    export_spatial_size: tuple[int, int] = (23, 40),
) -> str:
    """Wrap the model and export to ONNX."""
    wrapper = MobileditONNXWrapper(model).to(device=device, dtype=torch_dtype)
    wrapper.eval()

    # A 17-frame output video is compressed to 3 temporal latents by the VAE.
    # Spatial dimensions are static in each ONNX graph because rotary-position
    # tensors are materialized during export. Export one graph per resolution.
    # text_emb is retained for interface compatibility; the current blocks
    # do not consume y after the caption embedding path.
    export_height, export_width = export_spatial_size
    latent = torch.randn(1, 128, 3, export_height, export_width, device=device, dtype=torch_dtype)
    text_emb = torch.randn(1, 1, 300, 896, device=device, dtype=torch_dtype)
    timestep = torch.tensor([500.0], device=device, dtype=torch.float32)
    flow_score = torch.tensor([2.0], device=device, dtype=torch_dtype)

    dummy_inputs = {
        'latent': latent,
        'text_emb': text_emb,
        'timestep': timestep,
        'flow_score': flow_score,
    }
    input_names = ['latent', 'text_emb', 'timestep', 'flow_score']
    output_names = ['denoised_latent']

    # This model's rotary-position tensors are materialized for the export
    # shape. Do not declare dynamic axes: a separate graph must be exported
    # and validated for each supported spatial resolution.

    output_dir = str(Path(output_path).parent)
    model_name = Path(output_path).stem

    onnx_path = export_onnx(
        model=wrapper,
        model_name=model_name,
        output_dir=output_dir,
        dummy_inputs=dummy_inputs,
        dynamic_axes={},
        input_names=input_names,
        output_names=output_names,
        verbose=verbose,
    )

    logger.info("ONNX exported to: %s", onnx_path)

    # Numerical parity check on CPU at the exact static export shape.
    # Spatially different resolutions require a separate ONNX export.
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        onnx_path,
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    logger.info("ONNX Runtime verification provider: %s", session.get_providers()[0])
    graph_inputs = {item.name: item for item in session.get_inputs()}
    if "timestep" not in graph_inputs or graph_inputs["timestep"].type != "tensor(float)":
        actual_type = graph_inputs["timestep"].type if "timestep" in graph_inputs else "missing"
        raise RuntimeError(
            "FlowMatchEulerDiscreteScheduler supplies float32 timesteps; "
            f"ONNX timestep input must be tensor(float), got {actual_type}"
        )
    logger.info(
        "ONNX graph input metadata: %s",
        {name: {"type": item.type, "shape": item.shape} for name, item in graph_inputs.items()},
    )

    for sample_index, seed in enumerate((2026, 2027), start=1):
        generator = torch.Generator(device=device).manual_seed(seed)
        latent_verify = torch.randn(
            1, 128, 3, export_height, export_width,
            generator=generator, device=device, dtype=torch_dtype
        )
        text_emb_verify = torch.randn(
            1, 1, 300, 896, generator=generator, device=device, dtype=torch_dtype
        )
        timestep_verify = torch.tensor([500.0 + sample_index * 100.0], device=device, dtype=torch.float32)
        flow_score_verify = torch.tensor([2.0 + sample_index * 0.1], device=device, dtype=torch_dtype)

        with torch.no_grad():
            reference = wrapper(
                latent_verify, text_emb_verify, timestep_verify, flow_score_verify
            ).detach().float().cpu().numpy()

        feeds = {
            "latent": latent_verify.detach().float().cpu().numpy(),
            "timestep": timestep_verify.detach().cpu().numpy(),
            "flow_score": flow_score_verify.detach().float().cpu().numpy(),
        }
        graph_input_names = {item.name for item in session.get_inputs()}
        if "text_emb" in graph_input_names:
            feeds["text_emb"] = text_emb_verify.detach().float().cpu().numpy()

        actual_outputs = session.run([output_names[0]], feeds)
        actual = actual_outputs[0]
        if actual.shape != reference.shape:
            raise RuntimeError(
                f"ONNX parity sample {sample_index}: output shape {actual.shape} "
                f"does not match PyTorch {reference.shape}"
            )
        if not np.isfinite(actual).all():
            raise RuntimeError(f"ONNX parity sample {sample_index}: output contains NaN/Inf")
        max_abs = float(np.max(np.abs(actual - reference)))
        if not np.allclose(actual, reference, rtol=1e-3, atol=1e-3):
            raise RuntimeError(
                f"ONNX/PyTorch numerical parity failed on sample {sample_index}; "
                f"max_abs_error={max_abs:.6g}"
            )
        logger.info(
            "ONNX/PyTorch parity sample %d passed at fixed %dx%d (max_abs_error=%.6g)",
            sample_index, export_height, export_width, max_abs,
        )

    # The current vendored Mobiledit block implementations accept a text
    # embedding argument but do not read it in either SanaBlock_cross or
    # SanaBlock_vanila. Confirm that this checkpoint/export path is therefore
    # invariant to the supplied text features instead of implying prompt control.
    alternate_generator = torch.Generator(device=device).manual_seed(2028)
    alternate_text_emb = torch.randn(
        1, 1, 300, 896,
        generator=alternate_generator,
        device=device,
        dtype=torch_dtype,
    )
    with torch.no_grad():
        alternate_reference = wrapper(
            latent_verify, alternate_text_emb, timestep_verify, flow_score_verify
        ).detach().float().cpu().numpy()

    text_invariance_error = float(np.max(np.abs(reference - alternate_reference)))
    if not np.allclose(reference, alternate_reference, rtol=0.0, atol=1e-7):
        raise RuntimeError(
            "Unexpected text dependence detected in the vendored transformer; "
            f"max_abs_error={text_invariance_error:.6g}. Re-audit before export."
        )
    logger.info(
        "Text-conditioning audit: output is invariant to alternate text embeddings "
        "(max_abs_error=%.6g); do not expose prompt/CFG as effective controls.",
        text_invariance_error,
    )

    logger.info(
        "ONNX graph input names: %s",
        sorted(item.name for item in session.get_inputs()),
    )

    return str(onnx_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MobileI2V DiT (Mobiledit) to ONNX",
    )
    parser.add_argument(
        '--output', '-o', type=str, default='mobilei2v_unet.onnx',
        help='Output ONNX file path (default: mobilei2v_unet.onnx)',
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Override device (cuda / cpu)',
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Print export progress',
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(levelname)s %(message)s',
    )

    # Device selection
    if args.device:
        device = torch.device(args.device)
    else:
        device = get_device()

    torch_dtype = get_torch_dtype(device)

    if device.type == 'cuda':
        enable_cuda_optimizations(device)

    logger.info("Device: %s  |  dtype: %s", device, torch_dtype)

    # Pipeline
    checkpoint_path = download_checkpoint(str(MODEL_CACHE_DIR))
    model = create_model(device, torch_dtype)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    export_to_onnx(model, args.output, device, torch_dtype, args.verbose)

    logger.info("=== Conversion complete ===")


# ---------------------------------------------------------------------------
# Pipeline entry point (for convert_all.py)
# ---------------------------------------------------------------------------

def convert_mobilei2v_unet(
    output_dir: Path,
    *,
    device: torch.device,
    verbose: bool = False,
) -> Path:
    """Full pipeline: download checkpoint → create model → load weights → export ONNX.

    Args:
        output_dir: Directory to write ``mobilei2v_unet.onnx`` into.
        device:     Target device (cuda or cpu).
        verbose:    Print ONNX export progress.

    Returns:
        Path to the exported ``.onnx`` file.
    """
    logger.info("=== MobileI2V UNet (Mobiledit) Conversion ===")
    torch_dtype = get_torch_dtype(device)

    if device.type == 'cuda':
        enable_cuda_optimizations(device)

    logger.info("Device: %s  |  dtype: %s", device, torch_dtype)

    checkpoint_path = download_checkpoint(str(MODEL_CACHE_DIR))
    model = create_model(device, torch_dtype)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    output_path = str(output_dir / 'mobilei2v_unet.onnx')
    onnx_path = export_to_onnx(model, output_path, device, torch_dtype, verbose)
    return Path(onnx_path)


if __name__ == '__main__':
    main()
