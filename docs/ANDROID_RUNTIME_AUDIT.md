# Android Runtime Audit — MobileI2V

**Status: investigation only. No verified Android model bundle is available in this repository yet.**

This document records the upstream deployment contract checked before attempting an Android conversion. It is intentionally conservative: the app must not label arbitrary local files as ready or ask users to download guessed URLs.

## Findings from the upstream deployment

The upstream `hustvl/MobileI2V` repository documents a Core ML deployment path and an iOS pipeline. Its iOS pipeline loads three components:

1. `Transformer`
2. `VAEEncoder`
3. `VAEDecoder`

The Core ML exporter currently exposes only `transformer` and `vae` components; the latter is the Turbo-VAED decoder. The iOS pipeline still requires a separate `VAEEncoder` package. Core ML packages are not Android model files and cannot be loaded by ONNX Runtime.

The documented iOS inference path does not pass a text prompt into the transformer. Its transformer inputs are `hidden_states`, `timestep`, `cond_mask`, and `flow_score`. A prompt field in this Android app must not be presented as an effective generation control unless a compatible text-conditioned model path is implemented and validated.

## Upstream tensor contract to preserve

The current upstream iOS pipeline validates these float32 tensor shapes:

| Component | Input | Output |
|---|---|---|
| VAEEncoder | `latents`: [1, 3, 1, 736, 1280] | `sample0`: [1, 128, 1, 23, 40] |
| Transformer | `hidden_states`: [1, 128, 3, 23, 40]; `timestep`: [1]; `cond_mask`: [1, 2760]; `flow_score`: [1] | `sample`: [1, 128, 3, 23, 40] |
| VAEDecoder | `latents`: [1, 128, 3, 23, 40] | `sample`: [1, 3, 17, 736, 1280] |

The image is padded/prepared at 1280 × 736, then the decoded frames are cropped to 720 visible rows. The model uses 128 latent channels, not 4.

The upstream training/inference pipeline uses a 17-frame output clip with only 3 temporal VAE latents: `num_frames // 8 + 1`. The reference image is encoded to one latent frame and inserted into the first temporal slot. The original inference script uses FlowEuler; the separate iOS distilled pipeline uses its own reduced-step schedule. Do not conflate the 17 RGB output frames with 17 transformer latent frames.

## Mismatch with the current Android prototype

The prototype's old registry names four ONNX files:

- `vae_encoder.onnx`
- `qwen2_encoder.onnx`
- `mobilei2v_unet.onnx`
- `turbo_vaed.onnx`

Those names do not match the upstream iOS component contract. In particular, the on-device transformer path does not have a Qwen text-encoder input, and the model is a hybrid transformer rather than a generic UNet. The current registry and generation settings must therefore not be treated as a verified model interface.

## Checkpoint-format gap

The upstream inference README uses the trained `hybrid_371.pth` checkpoint for the original CUDA pipeline. The separate Core ML exporter does not load that file directly for the Transformer: it expects a Diffusers-format directory containing `config.json` and `diffusion_pytorch_model.safetensors`, and loads it with strict state-dict matching. The Turbo-VAED exporter accepts a Turbo-VAED checkpoint, but the iOS pipeline also needs a separate `VAEEncoder` model that is not emitted by the two-component Core ML exporter. Therefore, a working Android conversion still needs a verified mapping from the released training checkpoint to the deployment architecture, plus an independently implemented/validated VAE encoder. Do not assume the released `.pth` can simply be renamed or loaded as the Core ML exporter's expected weights.

## VAE component sources and conversion boundary

The upstream training configuration identifies the source video VAE as
`Lightricks/LTX-Video` (`vae_type: video-vae`, 128 latent channels,
32× spatial downsampling, temporal compression by 8, scale factor 0.41407).
Its published VAE subfolder contains `config.json` and
`diffusion_pytorch_model.safetensors` (approximately 1.68 GB). This is the
teacher VAE used for image encoding; it is not a ready-made Android ONNX model.

The decoder replacement used by MobileI2V is the matching
`Turbo-VAED-LTX.pth` checkpoint from `hustvl/Turbo-VAED` (approximately
169 MB). The official MobileI2V Core ML exporter loads this checkpoint through
its dedicated `TurboVAEDDecoder` implementation with strict state-dict
validation. It is not interchangeable with the other Turbo-VAED variants and
must not be renamed to `turbo_vaed.onnx`.

The upstream Core ML exporter produces a decoder package only. The iOS app
still requires a separate `VAEEncoder` package. For Android, the encoder and
decoder therefore need their own ONNX/ExecuTorch exports, runtime operator
checks, numerical reconstruction tests, and source/version/hash manifest.
Neither component is currently integrated into this Android app.

Sources:
- MobileI2V inference configuration:
  `configs/mobilei2v_config/MobileI2V_300M_img512.yaml`
- Official component exporter:
  `deployment/coreml/export.py`
- Official decoder implementation:
  `deployment/coreml/vae.py`
- LTX-Video VAE weights: https://huggingface.co/Lightricks/LTX-Video/tree/main/vae
- Turbo-VAED weights: https://huggingface.co/hustvl/Turbo-VAED/tree/main

## Android runtime options

- **ONNX Runtime:** a possible Android route only after producing actual ONNX exports and validating their operators, input/output names, shapes, dtypes, and numerical agreement. Start with CPU/XNNPACK; accelerator behavior is device- and model-specific.
- **ExecuTorch:** an alternative PyTorch export/runtime route with Android AAR integration and XNNPACK, Vulkan, and Qualcomm backends. It would require a separately validated `.pte` export and Android integration; changing the runtime dependency alone does not convert the model.
- **Qualcomm QNN:** do not assume support on every Snapdragon device. The current ExecuTorch Qualcomm chipset enum does not list SM8250, and the guide's verified Android examples are SM8450 and SM8550. Therefore QNN is not a supported target for the Poco F4's Snapdragon 870 in the current documented configuration; do not plan around QNN acceleration.

Neither route is implemented or validated by this audit.

## Poco F4 feasibility and export strategy

The official transformer has 16 hybrid attention blocks: 14 linear-attention blocks and 2 global-attention blocks. At the 720p padded input contract, the latent token sequence is 3 × 23 × 40 = 2,760 tokens, with 16 attention heads. A naïve full multi-head attention score tensor would contain 2,760 × 2,760 × 16 float32 values (about 466 MiB for that tensor alone). The upstream optimized implementation loops over heads for global attention; an Android export must preserve or replace this memory-conscious behavior and then prove numerical agreement. Do not export the naïve attention path for the phone.

For Android, the practical first runtime candidate is ExecuTorch with XNNPACK CPU fallback, followed by a separate Vulkan GPU experiment. ExecuTorch publishes Android AAR integration, and its documentation lists XNNPACK and Vulkan among Android backends. This does not prove that every operator in MobileI2V is supported or fast on the Poco F4. A native Android binding/bridge is also needed before the current .NET MAUI app can call the runtime.

The next proof-of-concept should therefore be a fixed-shape Transformer-only export at the exact 17-frame / 736×1280 padded contract, with the upstream optimized per-head attention path retained. First validate export on a Linux CI runner without downloading the large checkpoint; then run a small synthetic input through the exported runtime. Only after operator coverage and numerical tests pass should we consider packaging weights or integrating the decoder. A full video generation test still requires the actual trained checkpoints and a compatible VAE encoder.

## Release gate

Do not enable a “models ready” state or claim offline generation until all of the following are true:

1. The three required components (including a compatible VAE encoder) have real Android-compatible artifacts.
2. Each artifact has a published source, version, byte size, and SHA-256 digest.
3. Runtime metadata matches the tensor contract above, including float32 data types.
4. Exported outputs pass numerical comparison against the upstream PyTorch reference on representative inputs.
5. The Android runtime loads and executes all components without silently falling back to an unsupported provider.
6. An on-device test completes an image-to-video generation and records peak memory, runtime, output dimensions, and thermal behavior on the target device.

Until then, keep automatic downloads disabled and report that the Android model package is not yet available.

## Converter safety corrections (2026-12-26)

The legacy ONNX converter previously loaded a filtered subset of the checkpoint with
`strict=False`, allowed missing parameters and positional-embedding mismatches, and
continued after ONNX Runtime verification errors. It also used a conditioning mask
that marked every frame as conditioned and fixed `flow_score` to a constant.

The converter branch now:
- requires every trainable parameter to exist and have the exact expected shape;
- rejects non-finite weights and all non-positional shape mismatches;
- uses strict state-dict loading, regenerating only deterministic positional buffers;
- matches the official FlowEuler mask contract: first frame conditioned, generated
  frames unconditioned;
- exposes `flow_score` as an explicit input; and
- requires two numerical ONNX-vs-PyTorch parity checks on CPU to pass.

## Checkpoint and ONNX audit results (2026-12-26)

**Important correction:** the first successful audit exported and compared a 17-latent-frame graph. The official inference script constructs `z` with `num_frames // 8 + 1`, so a 17-frame output uses 3 temporal latents. The 17-latent export was therefore not the correct end-to-end temporal contract. The converter and audit have now been changed to use 3 temporal latents, and a fresh CI audit is required before treating ONNX parity as validated for the official pipeline.

The pinned official `hustvl/MobileI2V` checkpoint
`hybrid_371.pth` (revision
`290b2d0dfa93c65388b93e3f7591d7328b335e65`) has now been tested against the
vendored converter on a GitHub Actions CPU runner:

- Strict state-dict load passed: 196/196 trainable parameters loaded; only the
  deterministic `pos_embed` buffer was regenerated for its expected shape.
- The initial bounded PyTorch forward smoke test passed at `[1,128,17,8,8]`, but this was later identified as the wrong temporal length for a 17-frame output clip. The corrected audit now uses `[1,128,3,8,8]`.
- ONNX export passed, and ONNX structural validation passed.
- After switching to the correct 3-latent contract and static-shape export, two ONNX Runtime CPU parity samples passed at 8×8 (max absolute errors 5.24521e-06 and 4.76837e-06). This validates the 3-latent small-grid graph, not the 23×40 target.
- Exported ONNX file size was approximately 1.03 GB.

The completed run establishes that the checkpoint can be strictly loaded by this
vendored model and that an ONNX graph can be exported and compared numerically at
the earlier 17-latent shape. It does **not** yet establish parity for the correct
3-latent inference contract, production 23×40 behavior, full 736×1280 image/video
processing, Android operator coverage, memory fit, speed, thermal behavior, or
on-device inference.

The exporter emitted PyTorch tracer warnings where shape-derived Python values
are converted to booleans or integers. A 10×12 parity test exposed that rotary
position tensors are fixed to the export example, so dynamic spatial dimensions
are not claimed. A second issue appeared on the real 23×40 aspect ratio: the
vendored RoPE helper inferred a near-square grid from the token count (930
positions) instead of using the actual 23×40 grid (920 positions). The helper
now uses the exact H/W already supplied by the model forward path and rejects
inconsistent token counts. The corrected audit exports and tests a static
3×23×40 graph, matching the 720p padded latent grid. Other resolutions will
require separate exports and independent validation.

The earlier audit artifacts contain the JSON report and ONNX files for the
17-latent and 3-latent/8×8 test graphs; neither is the 3×23×40 target graph.
A new fixed 3×23×40 graph with the corrected RoPE aspect-ratio handling is
pending CI. Automatic model downloads and the app's
generation-ready state remain disabled:
the VAE encoder/decoder pipeline and Android runtime are not yet implemented or
validated.
