#!/usr/bin/env python3
"""Assemble separately audited ONNX components into a checksummed audit-only bundle."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("artifacts")
BUNDLE = ROOT / "bundle"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing audit report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def copy_component(
    *,
    name: str,
    source_model: Path,
    source_report: Path,
    target_name: str,
    report_name: str,
    audit_run_url: str,
    source: dict,
    input_shape: list[int],
    output_shapes: dict[str, list[int]],
    report_checks: list[str],
) -> dict:
    report = read_json(source_report)
    for check in report_checks:
        require(bool(report.get(check)), f"{name}: audit report field {check} is not true")

    require(source_model.is_file(), f"{name}: ONNX model missing: {source_model}")
    model_hash = sha256_file(source_model)
    model_size = source_model.stat().st_size

    reported_hash = report.get("onnx_sha256")
    if reported_hash:
        require(
            model_hash.lower() == reported_hash.lower(),
            f"{name}: ONNX SHA-256 differs from audit report",
        )
    reported_size = report.get("onnx_size_bytes", report.get("onnx_file_size_bytes"))
    if reported_size is not None:
        require(model_size == int(reported_size), f"{name}: ONNX size differs from report")

    model_dest = BUNDLE / "models" / target_name
    report_dest = BUNDLE / "reports" / report_name
    model_dest.parent.mkdir(parents=True, exist_ok=True)
    report_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_model, model_dest)
    shutil.copy2(source_report, report_dest)

    return {
        "component": name,
        "file": f"models/{target_name}",
        "size_bytes": model_size,
        "sha256": model_hash,
        "source": source,
        "input_shape": input_shape,
        "output_shapes": output_shapes,
        "audit_run": audit_run_url,
        "audit_report": f"reports/{report_name}",
        "status": "cpu_onnx_parity_passed",
    }


def main() -> int:
    transformer_dir = ROOT / "transformer"
    ltx_dir = ROOT / "ltx_encoder"
    turbo_dir = ROOT / "turbo_decoder"

    transformer_report_path = transformer_dir / "checkpoint-audit.json"
    transformer_report = read_json(transformer_report_path)
    transformer_model = transformer_dir / "mobilei2v_unet.onnx"

    ltx_report_path = ltx_dir / "ltx-vae-encoder-audit.json"
    ltx_model = ltx_dir / "ltx_vae_encoder_posterior.onnx"

    turbo_report_path = turbo_dir / "turbo-vaed-decoder-audit.json"
    turbo_model = turbo_dir / "turbo_vaed_decoder.onnx"

    transformer = copy_component(
        name="MobileI2V transformer",
        source_model=transformer_model,
        source_report=transformer_report_path,
        target_name="mobilei2v_unet.onnx",
        report_name="transformer-audit.json",
        audit_run_url="https://github.com/Vali1370/MobileI2VConsole/actions/runs/52008725360",
        source={
            "repository": transformer_report["checkpoint"]["repo"],
            "revision": transformer_report["checkpoint"]["revision"],
            "checkpoint": transformer_report["checkpoint"]["filename"],
        },
        input_shape=[1, 128, 3, 23, 40],
        output_shapes={"denoised_latent": [1, 128, 3, 23, 40]},
        report_checks=["strict_load_passed", "forward_smoke_passed", "onnx_export_passed"],
    )
    ltx_report = read_json(ltx_report_path)
    ltx = copy_component(
        name="LTX VAE encoder posterior",
        source_model=ltx_model,
        source_report=ltx_report_path,
        target_name="ltx_vae_encoder_posterior.onnx",
        report_name="ltx-vae-encoder-audit.json",
        audit_run_url="https://github.com/Vali1370/MobileI2VConsole/actions/runs/52083931012",
        source={
            "repository": ltx_report["repository"],
            "revision": ltx_report["revision"],
            "checkpoint": "vae/diffusion_pytorch_model.safetensors",
            "checkpoint_sha256": ltx_report["weights_sha256_actual"],
        },
        input_shape=[1, 3, 1, 736, 1280],
        output_shapes={
            "posterior_mean": [1, 128, 1, 23, 40],
            "posterior_logvar": [1, 128, 1, 23, 40],
        },
        report_checks=[
            "strict_encoder_load_passed",
            "forward_passed",
            "onnx_export_passed",
            "onnx_parity_passed",
        ],
    )
    turbo_report = read_json(turbo_report_path)
    turbo = copy_component(
        name="Turbo-VAED-LTX decoder",
        source_model=turbo_model,
        source_report=turbo_report_path,
        target_name="turbo_vaed_decoder.onnx",
        report_name="turbo-vaed-decoder-audit.json",
        audit_run_url="https://github.com/Vali1370/MobileI2VConsole/actions/runs/52083943367",
        source={
            "repository": turbo_report["repository"],
            "revision": turbo_report["revision"],
            "checkpoint": turbo_report["checkpoint"],
            "checkpoint_sha256": turbo_report["weights_sha256_actual"],
        },
        input_shape=[1, 128, 3, 23, 40],
        output_shapes={"video": [1, 3, 17, 736, 1280]},
        report_checks=[
            "strict_decoder_load_passed",
            "forward_passed",
            "onnx_export_passed",
            "onnx_parity_passed",
        ],
    )

    components = [transformer, ltx, turbo]
    manifest = {
        "schema_version": 1,
        "bundle_status": "AUDIT_ONLY_NOT_FOR_AUTOMATIC_APP_DOWNLOAD",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_contract": {
            "output_frames": 17,
            "output_resolution": "736x1280",
            "transformer_latent": [1, 128, 3, 23, 40],
            "encoder_posterior": [1, 128, 1, 23, 40],
            "decoder_video": [1, 3, 17, 736, 1280],
            "spatial_graphs_are_fixed_shape": True,
        },
        "components": components,
        "total_onnx_bytes": sum(item["size_bytes"] for item in components),
        "runtime_validation": {
            "android_arm64_native_library_packaged": True,
            "android_inference_session_smoke_passed": False,
            "poco_f4_inference_passed": False,
            "complete_pipeline_integrated": False,
        },
        "warnings": [
            "The three components passed separate CPU ONNX parity audits; end-to-end video generation is not yet integrated.",
            "The app's automatic model downloads and generation-ready state remain disabled.",
            "Android runtime and Poco F4 peak memory/performance have not yet been validated.",
            "Load and dispose encoder, transformer, and decoder sessions sequentially; do not hold all three sessions simultaneously.",
        ],
    }
    manifest_path = BUNDLE / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
