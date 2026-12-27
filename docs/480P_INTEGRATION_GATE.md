# 480p Integration Gate and Sampler Compatibility Findings

Date: 2026-12-27  
Repository: `Vali1370/MobileI2VConsole`  
Branch: `fix/strict-mobilei2v-checkpoint-validation`

## Status

The three 480p components have passed independent CPU checkpoint/forward/export/ONNX Runtime parity audits. This is **not** an end-to-end inference validation. The Android app must remain fail-closed: do not enable model downloads, mark models ready, or expose a successful generation state until the integration gates below pass.

## Reproducible 480p component results

Workflow: [run 52101668581](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52101668581)

| Component | Fixed input/output contract | ONNX bytes | CPU parity |
|---|---|---:|---|
| LTX encoder | input [1,3,1,480,864]; mean/logvar [1,128,1,15,27] | 721,847,909 | Passed, two samples |
| MobileI2V transformer | [1,128,3,15,27] -> [1,128,3,15,27] | 1,082,952,772 | Passed, two samples |
| Turbo decoder | [1,128,3,15,27] -> [1,3,17,480,864], then crop to [1,3,17,480,854] | 167,811,745 | Passed, two samples |

Pinned source checkpoints:
- Transformer: `hustvl/MobileI2V@290b2d0dfa93c65388b93e3f7591d7328b335e65/hybrid_371.pth`, 1,074,370,038 bytes.
- Encoder: `Lightricks/LTX-Video@05be24f065a268e3b7881b63a114dbf52ce68fd1/vae/diffusion_pytorch_model.safetensors`, SHA-256 `265ca87cb5dff5e37f924286e957324e282fe7710a952a7dafc0df43883e2010`.
- Decoder: `hustvl/Turbo-VAED@5c6007198f612fee2a8ae33973fd539ce488520/Turbo-VAED-LTX.pth`, SHA-256 `9d570c27e257bf38dd464839335a228893e0a337d518772abb39044c4092a64d`.

Compact report artifacts from run 52094538523:
- Transformer report: artifact 17973266911.
- Encoder report: artifact 17972762336.
- Decoder report: artifact 17972414343.

Observed process high-water marks during the CI export audits:
- Transformer: 5,061,424 KiB (~4.83 GiB).
- Encoder: 4,369,652 KiB (~4.17 GiB).
- Decoder: 5,471,952 KiB (~5.22 GiB).

These high-water marks include model loading/export and are **not** Android runtime measurements. They reinforce that 6 GB device feasibility cannot be inferred from CPU parity. ONNX graph file sizes are dominated by weights; 480p reduces activation dimensions but does not shrink the checkpoint weights.

## Critical sampler provenance mismatch

Do not copy the iOS two-step schedule into the current ONNX app without proving that the checkpoint/export path is the same.

Two distinct upstream inference paths are present:

1. **Base checkpoint path** — the upstream root README's original inference command uses `hybrid_371.pth`, `scripts/inference_i2v.py`, and `diffusion/flow_euler_sampler.py`. The sampler uses Diffusers `FlowMatchEulerDiscreteScheduler(shift=3.0)`, a configurable inference-step count (the script defaults `flow_euler` to 30 steps), an initial seeded Gaussian latent, the reference-image latent inserted into temporal slot zero, a token-wise first-frame conditioning mask, and `flow_score` (the inference dataclass default is 1.0; sample configurations can override it). The sampler source concatenates unconditional and conditional text embeddings and computes classifier-free guidance, but the vendored model's `SanaBlock_cross.forward` and `SanaBlock_vanila.forward` accept the text argument `y` and never use it. Thus the transformer prediction is invariant to text embeddings; unconditional and conditional predictions are identical for this architecture, so CFG does not provide effective prompt control. The ONNX exporter can prune the unused text input. A converter audit was added to verify text invariance numerically.

2. **Distilled iOS deployment path** — the upstream iOS `VideoPipeline.swift` uses exactly two steps with timesteps [1000,760] and sigmas [1,0.76,0]. Its update is `sample + prediction * (sigma_next - sigma_current)`, followed by restoring the reference first frame. The matching Core ML exporter loads a Diffusers-format transformer directory (`config.json` plus `diffusion_pytorch_model.safetensors`) with strict state-dict matching. That is not the same documented input artifact as the base `hybrid_371.pth` checkpoint.

Therefore the iOS two-step schedule is **not yet proven compatible** with the ONNX graph exported from `hybrid_371.pth`. Likewise, the current 480p transformer audit's single bounded forward/parity check proves graph consistency, not sampler equivalence or video-generation quality. Before implementing the sampler, pin the exact checkpoint lineage and reproduce a reference latent trajectory against the corresponding upstream PyTorch implementation.

Upstream references (revision `0063740743d06a60796242e650d7df8ba0a1b920`):
- `scripts/inference_i2v.py`
- `diffusion/flow_euler_sampler.py`
- `deployment/ios/MobileI2V/VideoPipeline.swift`
- `deployment/coreml/export.py`

## Current Android app integration blockers

The existing `InferenceOrchestrator.cs` is still a prototype and is not compatible with the audited graph contracts:
- It hardcodes a 512x512 encoder input and 64x64 latent dimensions.
- It assumes four model files including a Qwen ONNX encoder, while the audited three-graph bundle is encoder, transformer, and decoder.
- It repeats a single latent into 17 temporal latent frames; the verified contract is 3 temporal latents for 17 decoded RGB frames.
- It uses an unverified DDIM-like update rather than either proven upstream sampler path.
- It assumes tensor input/output names that have not been matched to the actual exported ONNX metadata.
- It currently builds the denoiser timestep as an int64 tensor; the corrected FlowEuler ONNX graph must receive float32 scheduler timesteps.
- Its decoder output assumptions are not the audited NCTHW [1,3,17,480,864] contract, and the 854-pixel right crop is not integrated.
- The VAE encoder graph exposes posterior mean and log-variance. The upstream `vae_encode` path samples the LTX posterior and multiplies the sampled latent by the VAE scaling factor (0.41407 for the pinned model). The upstream `vae_decode` path divides transformer latents by that same factor before decoder inference. Therefore the host must implement `z_ref = (mean + exp(0.5 * logvar) * epsilon) * 0.41407` and `decoder_input = denoised_latents / 0.41407`; omitting either scale changes the model's latent distribution. The raw Turbo-VAED ONNX graph does not itself apply this external scale.

`ModelManagerService.AndroidModelBundleVerified` must stay false. The current fail-closed behavior is intentional and must not be weakened.

## Next release gates

1. Establish which exact transformer checkpoint is the intended Android deployment target: base `hybrid_371.pth` or the separate distilled Diffusers-format checkpoint used by the iOS exporter.
2. For that exact checkpoint, reproduce the upstream sampler's full deterministic latent trajectory on CPU with fixed seed, image latent, timestep schedule, flow score, conditioning mask, and (where applicable) text/CFG inputs.
3. Export/validate all component input/output names, dtypes, shapes, and normalization/scaling conventions from machine-readable ONNX metadata.
4. Implement a host-side 480p pipeline with padded 864x480 image preparation; posterior sampling `mean + exp(0.5*logvar)*epsilon` and encoder scale `*0.41407`; [1,128,3,15,27] denoising; decoder input unscale `/0.41407`; decoder output [1,3,17,480,864]; clamp RGB to [-1,1], map to 8-bit, and crop right to 854x480. Add unit tests for each scale, layout conversion, clamp, and crop.
5. Add an Android emulator test for a tiny ONNX session, then a separate ARM64 test for each real graph. A tiny smoke graph is not evidence that the large model graphs fit or execute.
6. Profile each real graph on the Poco F4, including peak RAM, sequential session disposal, runtime, thermal behavior, and a complete 17-frame generation. If the peak exceeds safe available memory, stop and evaluate quantization/architecture changes rather than risking app crashes.

Until these gates pass, the APK is a UI/runtime smoke build, not a functional offline image-to-video generator.


## Android emulator CI attempt

The ARM64 APK build in run [52094427110](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52094427110) succeeded and the APK contains the ONNX Runtime ARM64 native library. The separate x86_64 emulator job failed before APK installation: `emulator-5554` never appeared in adb and the runner timed out waiting for boot. No ONNX Runtime session was created, so this is not an inference failure or a pass.

The workflow was revised at commit `1adf39f320940b221e17cd4037f7522f5dcff25a` to create the AVD and launch the emulator explicitly, capture boot diagnostics, and use software acceleration only if `/dev/kvm` is unavailable. This revised workflow has not yet run; its outcome is pending.


## Text-conditioning audit clarification

The sampler's generic CFG implementation must not be mistaken for an effective text-conditioned MobileI2V model. In the exact vendored model used by the `hybrid_371.pth` converter, `Mobiledit.forward` computes caption embeddings and passes them into each block, but `SanaBlock_cross.forward` and `SanaBlock_vanila.forward` never read their `y` argument. Their output depends on latent tokens, timestep embedding, and flow-score embedding. The unconditional and conditional CFG branches therefore produce the same prediction for this architecture, so changing the prompt does not control generation. The converter now runs an alternate-text invariance check and logs actual ONNX graph input names. Do not ship a prompt control as functional unless a separately verified text-conditioned checkpoint/model path is implemented.


## Latest 480p rerun: text-conditioning invariance confirmed

Run [52101668581](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52101668581) completed successfully after adding the alternate-text check. The transformer JSON report (artifact 17973266911) records:
- strict checkpoint load: passed;
- CPU forward: passed;
- ONNX export and two ONNX Runtime parity samples: passed;
- `text_conditioning_invariant: true`;
- maximum absolute output difference after replacing text embeddings: exactly `0.0`;
- transformer ONNX size: 1,082,952,772 bytes;
- process high-water mark: 5,061,424 KiB (~4.83 GiB).

The encoder and decoder report artifacts from the same run also passed. Encoder peak RSS was 4,369,652 KiB (~4.17 GiB); decoder peak RSS was 5,471,952 KiB (~5.22 GiB). These are separate Linux CI process peaks, not simultaneous app memory and not Android measurements.

The decoder's random-latent smoke output ranged from approximately -1.886 to 1.667. Upstream video serialization clamps decoded pixels to [-1,1] before converting to 8-bit output. The Android post-processing must preserve that behavior, then apply the verified visible-width crop; validate it again using actual denoised latents before calling the video path complete.


## Confirmed LTX latent scaling convention

The pinned upstream `diffusion/model/builder.py` `vae_encode` branch for the LTX/video VAE samples `latent_dist.sample()` and multiplies by `vae.config.scaling_factor`, falling back to `0.41407`. Its matching `vae_decode` branch divides the transformer latents by the same scaling factor before decoding. The audited encoder ONNX exports raw posterior `mean` and `logvar`; the audited Turbo-VAED decoder ONNX exports the decoder network without the host-side scaling wrapper. Therefore the Android host must explicitly sample and scale the encoder posterior, then unscale the transformer output before decoder inference. This convention is from the pinned upstream inference implementation, not inferred from tensor dimensions.


## Emulator host dependency fix

The next explicit emulator launch in [run 52101423208](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52101423208) got past AVD creation but QEMU exited immediately because `libpulse.so.0` was missing on the Ubuntu runner. The ARM64 APK build succeeded in that run; the emulator never reached APK installation. Commit `4def4f40e9fff3b87eda64de821dc3a9f4dae60b` adds `libpulse0` installation and an `ldd` check for unresolved QEMU libraries. A follow-up build/emulator run [52101853228](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52101853228) has successfully published both ARM64 and x64 APKs; the host-library installation/boot stage is in progress at the time of this update. No Android ONNX Runtime session result exists yet.


The first `libpulse0` retry installed `libpulse.so.0` successfully, but the explicit `ldd` check still reported Android Emulator's bundled libraries as missing because the check omitted the SDK's own `lib64`, Qt, and QEMU library directories from `LD_LIBRARY_PATH`. Commit `a077c1370fee10a5c673e1b7dbf8bfbb1c60bfce` adds those directories to the dependency check and lists key bundled libraries before launching QEMU. The next workflow run is [52102316980](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52102316980); its result is pending.


## FlowEuler timestep dtype and update contract

The pinned Diffusers `FlowMatchEulerDiscreteScheduler` creates its schedule as float32. For the base model path, `FlowEuler` constructs it with `shift=3.0`; the inference script defaults to 30 steps. The schedule shifts each sigma using `shift * sigma / (1 + (shift - 1) * sigma)`, and emits timesteps as `sigma * 1000`. These values are not guaranteed to be integers. Each step applies `sample_next = sample + (sigma_next - sigma_current) * model_prediction`, then restores the reference latent in temporal frame zero. The first-frame token mask sets its timestep to zero while generated tokens receive the current scheduler timestep.

The original ONNX export used an int64 dummy timestep even though the upstream scheduler supplies float32. This has been corrected: the converter now exports a float32 timestep input and asserts the ONNX metadata type is `tensor(float)`. The checkpoint audit also records the forward timestep dtype. This is an interface correction; the full 30-step PyTorch-vs-ONNX latent trajectory still needs to be audited before implementing the C# sampler.

The inference dataclass default for `flow_score` is 1.0; the export parity smoke samples use 2.0 and nearby values only to test the explicit graph input. Do not hardcode the audit value as the production default.


## Host-side FlowEuler implementation contract (source-verified)

The pinned upstream `scripts/inference_i2v.py` and `diffusion/flow_euler_sampler.py` confirm the exact default sampling path:

- Start with seeded standard-normal noise of shape `[1,128,3,15,27]` (the 17 output frames use 3 latent temporal slots).
- Encode the input reference frame to posterior latent `[1,128,1,15,27]`, sample the posterior, and multiply by the LTX scale `0.41407`.
- Replace temporal slot zero in the random latent with that encoded reference latent before denoising.
- The default FlowEuler step count is 30; the base scheduler uses `FlowMatchEulerDiscreteScheduler(shift=3.0)`, `num_train_timesteps=1000`, sigma range `[1.0,0.001]`, linear interpolation, and appends terminal sigma zero. Each timestep is `shifted_sigma * 1000` as float32.
- The denoising update is `sample += (sigma_next - sigma_current) * model_prediction`; after every update, restore the first latent frame exactly from the encoded reference latent.
- The default `flow_score` is 1.0 and is supplied as a float32 tensor of shape `[1]`.
- The upstream generic sampler duplicates the batch for classifier-free guidance. This audited ONNX graph is exported at fixed batch one and the checkpoint is exactly invariant to alternate text embeddings; do not duplicate the batch or compute a fake CFG branch. Run one prediction per step with the batch-one graph. Prompt controls are not functional on this checkpoint.
- The exported graph inputs are exactly `latent: float32 [1,128,3,15,27]`, `timestep: float32 [1]`, and `flow_score: float32 [1]`. The wrapper internally derives the guide frame and token-wise condition mask from the latent tensor; these are not external ONNX inputs.

A small C# primitive has been added at `src/MobileI2VConsole/Services/FlowEulerSchedule.cs`. It reproduces the pinned sigma/timestep schedule and deterministic Euler update with first-frame restoration. A standalone .NET 10 smoke project under `tests/FlowEulerContractSmoke` checks the 30-step schedule, monotonic sigmas, terminal zero, Euler arithmetic, and exact reference-frame restoration. This helper is not yet wired into `InferenceOrchestrator`; that integration remains blocked until encoder, transformer and decoder sessions can be loaded sequentially and all tensor names/shapes are validated at runtime.

## Reference-image preprocessing correction

The upstream inference resizes the reference image directly to the configured working canvas and normalizes RGB to [-1,1]; it does not preserve aspect ratio by center-cropping. For this 480p profile the matching canvas is 864x480. The old app's 512x512 center-crop path is not compatible. The Android host must resize/stretch to 864x480, encode, and after decode crop the rightmost 10 pixels to produce the visible 854x480 output. Post-processing clamps RGB to [-1,1] before mapping to 8-bit values.

## Latest emulator smoke diagnosis

The emulator retry [52102316980](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52102316980) successfully resolved QEMU shared libraries and started the emulator binary, but the workflow shell then failed with `adb: command not found`. The Android SDK's `platform-tools` directory had been installed but was not added to the step's PATH. Commit `99a4173897e5660274d70888c2e4d6feea22089e` now exports the SDK platform-tools and command-line-tools paths and checks `adb version` before AVD creation. The next emulator workflow is [52102926160](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52102926160); it is in progress. The ARM64 APK build and emulator runtime smoke are separate jobs; even a successful tiny-ONNX emulator test will not yet validate the 1GB MobileI2V transformer graph or full video generation.


## App request defaults

The request model and home-page request builder now default to visible output `854x480`, 17 decoded frames, 17 FPS, and 30 FlowEuler steps. This aligns new requests with the audited 480p profile. It does not activate inference: `AndroidModelBundleVerified` remains false and the legacy orchestrator still must be replaced before the Generate path can run.


## Sequential 480p inference engine implementation

The app now contains `MobileI2V480pInferenceEngine.cs`, and `InferenceOrchestrator.cs` routes generation through it. The obsolete 512x512 center-crop, Qwen2 byte-tokenizer, 17-latent-frame tiling and 2-step DDIM implementation has been removed from the orchestrator.

The new engine implements the audited stage order and exact graph interfaces:

1. Preprocess source RGB by resizing directly to `[1,3,1,480,864]`, normalize to [-1,1].
2. Load `ltx_vae_encoder_480p.onnx`; validate input `image float32 [1,3,1,480,864]` and outputs `posterior_mean` / `posterior_logvar float32 [1,128,1,15,27]`. Sample posterior with Gaussian noise and multiply by 0.41407; unload encoder.
3. Initialize Gaussian latent `[1,128,3,15,27]`, replacing temporal slot zero independently within each channel. Load `mobilei2v_unet.onnx`; validate inputs `latent`, `timestep`, `flow_score` and output `denoised_latent`; run 30 FlowEuler steps with default flow_score=1.0; unload transformer.
4. Load `turbo_vaed_decoder_480p.onnx`; validate `latents float32 [1,128,3,15,27]` and `video float32 [1,3,17,480,864]`; decode and unload decoder.
5. Crop the rightmost 10 columns and convert the 17 RGB frames to RGBA at 854x480.

Only one large ONNX session is requested at a time. Encoder image/posterior arrays are explicitly released before transformer load. This is a memory-aware implementation, not evidence that the full model fits on the target phone. The 480p encoder graph is 721,847,909 bytes, transformer graph 1,082,952,772 bytes, and decoder graph 167,811,745 bytes. The encoder's CPU audit process peaked at 4.18 GiB RSS on a hosted Linux runner while creating/running its session; this is not an Android measurement. The target Poco F4 has 6 GB RAM, so device memory pressure remains a major unverified risk.

The app model manager now lists the three correct fixed-480p artifact names instead of nonexistent Qwen2/old VAE filenames. `AndroidModelBundleVerified` remains false. The app will therefore refuse to load models until Android runtime and end-to-end gates pass. The engine is wired into the orchestrator but is intentionally not runnable yet.

### NCTHW first-frame restoration correction

The denoiser latent layout is `[C,T,H,W]` in contiguous storage. Frame zero is not one contiguous `[C,H,W]` prefix: each channel's temporal block is separated by `T*H*W`. `FlowEulerSchedule.Step` now restores reference pixels per channel at offsets `channel * T * H * W`, and the C# smoke test verifies both channels and generated-frame updates. The first run after this correction intentionally failed because its old test still expected a contiguous prefix; the test was updated to exercise the real NCTHW layout and passed in run [52104939689](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52104939689).

### Emulator AVD directory fix

The emulator retry [52103303313](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52103303313) successfully built the ARM64 APK but the emulator process exited with `Unknown AVD name [mobilei2v-ci]` because the AVD configuration file was not found in the default home directory. The workflow now explicitly sets `ANDROID_AVD_HOME=$HOME/.android/avd`, creates that directory, and checks for `mobilei2v-ci.ini` plus `avdmanager list avd` before boot. Fresh run: [52104807757](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52104807757).


## LTX latent scale inverse verified from upstream decode path

A final audit of the pinned upstream `diffusion/model/builder.py` confirmed both sides of the external VAE scaling: `vae_encode` multiplies sampled posterior latents by `0.41407`, while the `video-vae` branch in `vae_decode` divides the denoised latent by `vae.config.scaling_factor` before decoding. The Android engine now applies the inverse scale before passing `latents` to `turbo_vaed_decoder_480p.onnx`. Shared helper `MobileI2VLatentScaling.cs` implements both directions, and the .NET contract harness checks the round-trip on representative positive and negative values. This is separate from the decoder ONNX parity audit, which validates the decoder graph given its already-prepared input tensor.


## Emulator acceleration blocker and runner migration

The AVD path fix is now verified: the emulator job created `$HOME/.android/avd/mobilei2v-ci.ini` and `avdmanager list avd` recognized the device. The next failure was host capability, not AVD configuration: the Linux runner had no `/dev/kvm`, and the Android x86_64 emulator exited with `x86_64 emulation currently requires hardware acceleration`. The current smoke workflow therefore moved the emulator job to GitHub's Intel macOS 15 runner (`macos-15-intel`), uses its Android SDK at `/Users/runner/Library/Android/sdk`, and runs `emulator -accel-check` before boot. Fresh run: [52105883482](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52105883482). This is still only a tiny synthetic ONNX Runtime session test.

The preceding run [52105304513](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52105304513) built and verified the ARM64 APK successfully (artifact [17974452341](https://github.com/Vali1370/MobileI2VConsole/actions/runs/52105304513/artifacts/17974452341)); only its x86_64 emulator job failed due missing KVM.
