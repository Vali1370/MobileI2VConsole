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

### Pinned VAE source artifacts

The source artifacts and checksums have now been identified so conversion can be
reproducible rather than relying on moving `main` branches:

| Component | Pinned source revision | File | Size | SHA-256 |
|---|---|---|---:|---|
| LTX teacher VAE (encoder source) | `Lightricks/LTX-Video@05be24f065a268e3b7881b63a114dbf52ce68fd1` | `vae/diffusion_pytorch_model.safetensors` | 1.68 GB | `265ca87cb5dff5e37f924286e957324e282fe7710a952a7dafc0df43883e2010` |
| Turbo decoder | `hustvl/Turbo-VAED@5c6007198f612fee2a8ae33973fd539ce4885208` | `Turbo-VAED-LTX.pth` | 169 MB | `9d570c27e257bf38dd464839335a228893e0a337d518772abb39044c4092a64d` |

For the mobile 720p padded contract, the encoder input is
`[1,3,1,736,1280]`; the posterior mean and log-variance each have shape
`[1,128,1,23,40]`. The original Diffusers implementation splits the encoder
output into mean/log-variance, clamps log-variance to [-30, 20], samples
`mean + exp(0.5 * logvar) * epsilon`, and MobileI2V then multiplies the sampled
latent by its external `scale_factor=0.41407`. The LTX VAE's own
`config.scaling_factor` is a separate setting and must not be substituted for
the MobileI2V external scale.

The corrected LTX encoder audit passed at both small and production shapes:

- Small audit: [run 52081255198](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52081255198), input `[1,3,1,256,256]`, posterior `[1,128,1,8,8]`.
- Production audit: [run 52081880528](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52081880528), input `[1,3,1,736,1280]`, posterior mean and log-variance both `[1,128,1,23,40]`.
- Pinned 1,676,798,532-byte checkpoint downloaded and SHA-256 verified; encoder-only state dict loaded strictly.
- ONNX export and ONNX Runtime CPU parity passed on two samples at production shape.
- Production maximum absolute errors: mean `1.67e-06`; log-variance `1.43e-05`.
- Exported encoder posterior graph size: 721,847,909 bytes (~722 MB), unchanged between tested spatial shapes because the graph weights dominate.
- Instrumented memory snapshots: high-water mark after PyTorch forward was 1,842,412 KiB; ONNX export raised it to 5,703,428 KiB (~5.44 GiB). Current RSS after ORT session creation was 2,918,188 KiB and after parity was 2,948,468 KiB (~2.81 GiB). This process still held the PyTorch model while running ORT, so these are not isolated ORT or Android measurements. The high-water peak is during export; an isolated ORT-only process and actual device profiling are still required.
- ONNX graph SHA-256: `6c6eab5b1cc0e93dffbb28e5d2887ad27afdf8def94dde403b3b1596d804b1e4`.

The exporter also normalizes negative `Transpose.perm` axes produced by PyTorch `movedim()` into equivalent non-negative axes before ONNX validation. The production 736×1280 encoder graph is now numerically validated on CPU; Android runtime and device memory remain unverified.

The Android export should expose posterior mean and log-variance as separate
ONNX outputs. Sampling and the 0.41407 MobileI2V scale can then be applied in
the host pipeline with an explicit random seed, making parity tests
reproducible. The production LTX encoder audit has now passed at 736×1280 and
produces the exact 1×128×1×23×40 posterior shape.

### Turbo-VAED-LTX decoder audit

The pinned decoder checkpoint also passed its first small CPU/ONNX audit in
[run 52082420122](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52082420122):

- Strict decoder state-dict loading passed with the pinned checkpoint SHA-256.
- Input latent shape: `[1,128,1,8,8]`; decoded output: `[1,3,1,256,256]`.
- ONNX export and two ONNX Runtime CPU parity samples passed.
- Maximum absolute errors: `7.51e-06` and `5.36e-06`.
- Decoder ONNX graph size: 167,796,230 bytes (~168 MB).
- Peak process RSS: 1,205,668 KiB (~1.15 GiB).

The full production decoder audit passed in
[run 52082573369](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52082573369):

- Input latent: `[1,128,3,23,40]`.
- Decoded output: `[1,3,17,736,1280]`.
- ONNX export and two ONNX Runtime CPU parity samples passed.
- Maximum absolute errors: `5.25e-06` and `5.01e-06`.
- Production decoder graph size: 167,811,745 bytes (~168 MB).
- The instrumented production audit showed that the ~10.87 GiB process high-water mark occurred during ONNX export, not decoder inference. PyTorch forward high-water was 2,904,276 KiB (~2.77 GiB); after export the process high-water rose to 11,396,896 KiB. With ONNX Runtime configured for sequential execution, CPU arena disabled, and memory pattern disabled, current RSS after ORT session creation was 1,319,588 KiB and after both parity samples was 1,320,296 KiB (~1.26 GiB), while the PyTorch decoder remained loaded in the same process. These are Linux CI process readings, not Android peak-RAM measurements; an isolated ORT-only process and actual device profiling are still required.
- ONNX graph SHA-256: `19d7c7ca6f5a0884177f9b0c05d4fea29639773f475db08c593fcf90fe0449b5`. The memory-conscious ORT audit settings were `ORT_SEQUENTIAL`, 2 intra-op threads, 1 inter-op thread, CPU memory arena disabled, and memory pattern disabled. These settings have been validated in the Python audit but are not yet applied to a full Android model session.
- Random-latent decoder output ranged outside [-1, 1]; the final video conversion path must be checked with real transformer latents before selecting clipping/normalization behavior.

This validates the full fixed 17-frame 720p decoder graph on CI CPU, not Android execution or fit on the 6 GB Poco F4.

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

- **ONNX Runtime with .NET MAUI:** this is the preferred first route, and the app already references `Microsoft.ML.OnnxRuntime` 1.27.0. The official ONNX Runtime mobile guide explicitly lists `Microsoft.ML.OnnxRuntime` and `Microsoft.ML.OnnxRuntime.Managed` for Android/iOS C# MAUI/Xamarin apps. A separate Java/C++ bridge is therefore not inherently required. The exact ARM64 native-library packaging and a real Android `InferenceSession` load still need CI/device verification.
- **Execution provider:** begin with the default CPU provider. Android also offers XNNPACK and NNAPI, but they must be explicitly configured and performance is model/device specific. The transformer graph is not quantized, so XNNPACK is a sensible later experiment after CPU correctness. Do not silently treat an EP fallback as acceleration.
- **ExecuTorch:** retain as an alternative only if ONNX operator coverage or mobile memory/performance proves inadequate. It requires its own validated `.pte` export and Android integration; changing the runtime dependency does not convert the model.
- **Qualcomm QNN:** do not assume support on every Snapdragon device. The current documented ExecuTorch Qualcomm target set does not include the Poco F4's SM8250/Snapdragon 870; do not plan around QNN acceleration without a verified backend/device test.

Official references:
- ONNX Runtime mobile guide (MAUI/Xamarin C# package guidance and CPU/XNNPACK/NNAPI options): https://onnxruntime.ai/docs/tutorials/mobile/
- Android package and custom-build guidance: https://onnxruntime.ai/docs/install/
- Android NNAPI provider: https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html
- Android XNNPACK provider: https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html

The .NET package is already referenced by the app. ARM64 native packaging is now verified: GitHub Actions run
[52080790459](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52080790459)
built the MAUI APK and confirmed that `lib/arm64-v8a/libonnxruntime.so`
(20,001,880 bytes) and the shared-provider library are present. The APK
artifact is
[MobileI2V-Android-ARM64-APK](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52080790459/artifacts/17964088794).
This confirms native-library packaging, not `InferenceSession` creation or
model inference. ARM64 session creation and inference on the 1.06 GB
transformer graph remain unverified.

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

**The corrected 720p audit passed on 2026-12-26.** The official inference
contract uses `num_frames // 8 + 1` temporal latents, so a 17-frame output
uses 3 temporal latent frames. The converter and audit now use that contract.

The pinned official `hustvl/MobileI2V` checkpoint
`hybrid_371.pth` (revision
`290b2d0dfa93c65388b93e3f7591d7328b335e65`) was tested against the
vendored converter on a GitHub Actions CPU runner. Run
[52008725360](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52008725360)
completed successfully:

- Strict state-dict load passed: 196/196 trainable parameters loaded; only the
  deterministic `pos_embed` buffer was regenerated for its expected shape.
- CPU forward smoke test passed with latent shape `[1,128,3,23,40]`.
- Output shape matched the input and all output values were finite.
- ONNX export and ONNX structural validation passed.
- Two ONNX Runtime CPU parity samples passed at the fixed 23×40 spatial grid:
  maximum absolute errors were `1.06394e-05` and `6.19888e-06`.
- Exported ONNX file size was `1059.95 MB` (about 1.06 GB).

The workflow uploaded artifact
[mobilei2v-checkpoint-audit](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52008725360/artifacts/17935387517)
(artifact ID `17935387517`, SHA-256
`d9c9b57c4a16caa296bfcca5cec6823f68e9762a038545089d5cb3c8a3251a8e`).
It contains the machine-readable audit report and the 1.06 GB ONNX graph.

This establishes numerical parity between the vendored PyTorch model and
ONNX Runtime CPU for the tested fixed 3×23×40 transformer graph. It does **not**
establish Android operator coverage, mobile memory fit, speed, thermal behavior,
or on-device inference. The graph has static spatial dimensions; other
resolutions require separate exports and independent validation.

The three ONNX components are audited independently. Their ONNX graphs and
machine-readable reports are retained as separate GitHub Actions artifacts. An
audit-only bundle with a SHA-256 manifest is being assembled; it is for manual
inspection/testing and is not an app-ready release.

Automatic model downloads and the app's generation-ready state remain disabled:
the three components are not yet integrated into a complete sampling/encoding/
decoding pipeline, and Android runtime/device inference remains unverified.


## Audit-only model bundle

A reproducible bundle containing all three separately validated ONNX graphs,
their source audit reports, and a generated SHA-256 manifest is available as
[MobileI2V-ModelBundle-AuditOnly](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52084592657/artifacts/17966101258).

- Total ONNX payload: 2,001,096,046 bytes.
- Artifact archive: 1,811,773,573 bytes.
- Artifact SHA-256: `5d772897d7ca2b4a0e41d677b39192a36f01d3111598ecd894a5a2c15d85a9af`.
- Expires: 2027-01-10 (GitHub Actions artifact retention).

This is an audit-only model bundle, not an app-ready release. The manifest
explicitly records that Android session inference, Poco F4 execution, and the
complete end-to-end pipeline have not yet passed. Do not enable automatic
downloads or mark the app generation-ready based on this bundle alone.


## 480p compatibility profile (2026-12-27)

A separate fixed-shape 480p audit profile has been added; it does not replace
or rewrite the validated 720p results above. The proposed visible output is
854×480. To satisfy the VAE's 32× spatial factor, the current audit profile
uses a padded working canvas of 864×480, with a right-side crop to 854 pixels
after decoding.

The exact component shapes being tested are:

- LTX encoder input: `[1,3,1,480,864]`; posterior mean/logvar:
  `[1,128,1,15,27]`.
- MobileI2V transformer input/output: `[1,128,3,15,27]` for a 17-frame
  video. The transformer graph is exported statically for this spatial grid.
- Turbo decoder input: `[1,128,3,15,27]`; decoded tensor:
  `[1,3,17,480,864]`; visible crop:
  `[1,3,17,480,854]`.

The new workflow
[MobileI2V 480p Compatibility Audit](https://github.com/Vali1370/MobileI2VConsole/actions/workflows/mobilei2v-480p-audit.yml)
runs strict checkpoint loading, PyTorch forward checks, fixed-shape ONNX
exports, ONNX structural checks, and two CPU ONNX Runtime parity samples for
each component. The decoder audit also checks the requested 854-pixel
right-cropped tensor shape.

**These shapes are a test target, not a passed result.** The 480p audit must
complete successfully before calling this profile component-validated.
The 854×480 preprocessing/padding convention and the full host-side sampling
pipeline still require integration tests. Even if all three component audits
pass, their multi-gigabyte weights and runtime buffers may exceed the Poco
F4's 6 GB RAM; reduced spatial activations do not shrink model weights in
proportion. Android ARM64 session execution and a complete on-device
generation remain separate release gates.

## 480p CPU compatibility audit results (2026-12-27)

The 480p workflow completed successfully on GitHub Actions run
[52091566735](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52091566735).
All three independent jobs passed strict loading (where applicable), CPU
forward checks, fixed-shape ONNX export/validation, and two ONNX Runtime CPU
parity samples.

### Transformer

- Official checkpoint loaded with all 196/196 trainable parameters.
- The deterministic positional buffer was regenerated for the 15×27 patch grid:
  the checkpoint buffer was 920 positions while the target model's initialized
  buffer was 1024 positions. No trainable checkpoint parameters were skipped.
- PyTorch forward passed at [1,128,3,15,27]; output was finite and shape-matched.
- ONNX structural validation passed; graph size: 1,032.78 MB.
- Two ONNX Runtime CPU parity samples passed; max absolute errors:
  6.19888e-06 and 5.00679e-06.

### LTX VAE encoder

- The fixed 480×864 encoder audit completed successfully, including checkpoint
  loading, PyTorch forward, ONNX export, structural validation and two CPU
  ONNX Runtime parity samples.
- The output posterior grid is the target [1,128,1,15,27] (mean and log-variance).
- This validates the tested CPU graph only; it is not an Android memory or
  performance result.

### Turbo-VAED decoder

- Strict decoder checkpoint load and CPU forward passed for latent input
  [1,128,3,15,27].
- Decoded output matched [1,3,17,480,864]; the explicit right crop passed
  the shape check for visible [1,3,17,480,854].
- ONNX graph size: 167,811,745 bytes; SHA-256:
  14184879bb129884bb175b6cc25d653a667a619ebae5fc21b18a8303b968c693.
- Two ONNX Runtime CPU parity samples passed; max absolute errors:
  7.98702e-06 and 7.21216e-06.

These results establish separate CPU compatibility for the three component
graphs at the proposed 480p geometry. They do NOT establish that the graphs
can be composed into the complete MobileI2V sampling pipeline, that the model
weights and runtime buffers fit within 6 GB of Poco F4 RAM, or that Android
operators and execution providers support every graph. In particular, the
transformer ONNX graph alone is about 1.03 GB. Android ARM64 session and
on-device generation tests remain release gates; automatic downloads and
generation-ready status stay disabled.
