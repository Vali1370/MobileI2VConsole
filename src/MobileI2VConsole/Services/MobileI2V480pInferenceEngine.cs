using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MobileI2VConsole.Models;
using SkiaSharp;
using System.Runtime.InteropServices;

namespace MobileI2VConsole.Services;

/// <summary>
/// Fixed-shape 480p inference path. Loads only one large ONNX session at a time:
/// LTX encoder -> MobileI2V transformer -> Turbo-VAED decoder.
/// The model manager remains fail-closed until a complete Android bundle passes
/// device validation, so this engine cannot run against unverified artifacts.
/// </summary>
public sealed class MobileI2V480pInferenceEngine
{
    public const int VisibleWidth = 854;
    public const int WorkingWidth = 864;
    public const int Height = 480;
    public const int Channels = 128;
    public const int LatentFrames = 3;
    public const int LatentHeight = 15;
    public const int LatentWidth = 27;
    public const int OutputFrames = 17;
    public const float VaeScale = MobileI2VLatentScaling.DefaultScaleFactor;
    public const float DefaultFlowScore = 1.0f;

    public const string EncoderModel = "ltx_vae_encoder_480p.onnx";
    public const string TransformerModel = "mobilei2v_unet.onnx";
    public const string DecoderModel = "turbo_vaed_decoder_480p.onnx";

    private readonly IModelManager _modelManager;

    // The model manager owns one session per graph. Serialize generations
    // across engine instances as well, so two UI/service instances cannot
    // race to load or unload the same large ONNX session.
    private static readonly SemaphoreSlim GenerationGate = new(1, 1);

    public MobileI2V480pInferenceEngine(IModelManager modelManager)
    {
        _modelManager = modelManager;
    }

    /// <summary>
    /// Generates 17 RGBA frames at 854x480. The input image is stretched to
    /// the model's 864x480 working canvas; the decoder's rightmost 10 columns
    /// are cropped after decode.
    /// </summary>
    public async Task<byte[][]> GenerateFramesAsync(
        string imagePath,
        int diffusionSteps = 30,
        IProgress<GenerationProgress>? progress = null,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
            throw new FileNotFoundException("The selected source image does not exist.", imagePath);
        if (diffusionSteps != 30)
            throw new ArgumentOutOfRangeException(nameof(diffusionSteps),
                "The audited MobileI2V 480p profile uses exactly 30 FlowEuler steps.");

        await GenerationGate.WaitAsync(ct);
        try
        {
            ct.ThrowIfCancellationRequested();
            Report(progress, "Preprocessing reference image", 0.02);

            var image = await Task.Run(() => PreprocessImage(imagePath), ct);
            float[] referenceLatent;

            Report(progress, "Loading VAE encoder", 0.05);
            await LoadModelOrThrowAsync(EncoderModel, ct);
            try
            {
                if (!_modelManager.TryGetSession(EncoderModel, out var encoder))
                    throw new InvalidOperationException("VAE encoder session disappeared after loading.");
                ValidateEncoderSession(encoder);

                var posterior = await Task.Run(() => RunEncoder(encoder, image), ct);
                referenceLatent = SamplePosterior(posterior.Mean, posterior.LogVariance);
                // Drop full-resolution input and posterior tensors before the
                // much larger transformer session is created.
                image = Array.Empty<float>();
                posterior = (Array.Empty<float>(), Array.Empty<float>());
            }
            finally
            {
                await _modelManager.UnloadModelAsync(EncoderModel);
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            ct.ThrowIfCancellationRequested();
            Report(progress, "Loading MobileI2V transformer", 0.15);
            await LoadModelOrThrowAsync(TransformerModel, ct);
            float[] denoisedLatent;
            try
            {
                if (!_modelManager.TryGetSession(TransformerModel, out var transformer))
                    throw new InvalidOperationException("Transformer session disappeared after loading.");
                ValidateTransformerSession(transformer);

                var current = InitializeLatent(referenceLatent);
                var schedule = FlowEulerSchedule.Create(30);
                for (var step = 0; step < schedule.StepCount; step++)
                {
                    ct.ThrowIfCancellationRequested();
                    var prediction = await Task.Run(
                        () => RunTransformer(transformer, current, schedule.Timesteps[step]),
                        ct);
                    current = schedule.Step(
                        current, prediction, referenceLatent, step,
                        Channels, LatentFrames, LatentHeight, LatentWidth);

                    Report(progress, $"Denoising ({step + 1}/30)",
                        0.15 + 0.65 * (step + 1) / schedule.StepCount);
                }

                denoisedLatent = current;
            }
            finally
            {
                await _modelManager.UnloadModelAsync(TransformerModel);
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            ct.ThrowIfCancellationRequested();
            Report(progress, "Loading Turbo-VAED decoder", 0.83);
            await LoadModelOrThrowAsync(DecoderModel, ct);
            float[] decodedVideo;
            try
            {
                if (!_modelManager.TryGetSession(DecoderModel, out var decoder))
                    throw new InvalidOperationException("Decoder session disappeared after loading.");
                ValidateDecoderSession(decoder);
                decodedVideo = await Task.Run(() => RunDecoder(decoder, denoisedLatent), ct);
            }
            finally
            {
                await _modelManager.UnloadModelAsync(DecoderModel);
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            ct.ThrowIfCancellationRequested();
            Report(progress, "Cropping and converting frames", 0.94);
            var cropped = CropDecodedVideo(decodedVideo);
            var frames = ConvertVideoTensorToRgba(cropped);
            Report(progress, "Complete", 1.0);
            return frames;
        }
        finally
        {
            // Defensive cleanup in case a stage failed before its own finally.
            await _modelManager.UnloadModelAsync(DecoderModel);
            await _modelManager.UnloadModelAsync(TransformerModel);
            await _modelManager.UnloadModelAsync(EncoderModel);
            GenerationGate.Release();
        }
    }

    private async Task LoadModelOrThrowAsync(string modelName, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (!_modelManager.IsModelLoaded(modelName))
        {
            if (!await _modelManager.LoadModelAsync(modelName, ct))
                throw new InvalidOperationException(
                    $"Verified model '{modelName}' is not available. Generation remains disabled until the Android model bundle passes device validation.");
        }
    }

    private static float[] PreprocessImage(string imagePath)
    {
        using var stream = File.OpenRead(imagePath);
        using var source = SKBitmap.Decode(stream);
        if (source is null)
            throw new InvalidDataException("Could not decode the selected image.");

        // Upstream MobileI2V resizes to the fixed canvas; it does not center-crop.
        using var resized = source.Resize(
            new SKImageInfo(WorkingWidth, Height, SKColorType.Rgba8888, SKAlphaType.Unpremul),
            new SKSamplingOptions(SKFilterMode.Linear));
        if (resized is null)
            throw new InvalidOperationException("Could not resize the selected image.");

        var byteCount = checked(resized.RowBytes * resized.Height);
        var bytes = new byte[byteCount];
        Marshal.Copy(resized.GetPixels(), bytes, 0, byteCount);

        var planeSize = checked(WorkingWidth * Height);
        var tensor = new float[3 * planeSize]; // [C,T,H,W], with T=1
        for (var y = 0; y < Height; y++)
        {
            var row = y * resized.RowBytes;
            for (var x = 0; x < WorkingWidth; x++)
            {
                var pixel = row + x * resized.BytesPerPixel;
                var index = y * WorkingWidth + x;
                tensor[index] = bytes[pixel] / 127.5f - 1f;
                tensor[planeSize + index] = bytes[pixel + 1] / 127.5f - 1f;
                tensor[2 * planeSize + index] = bytes[pixel + 2] / 127.5f - 1f;
            }
        }
        return tensor;
    }

    private static (float[] Mean, float[] LogVariance) RunEncoder(
        InferenceSession session, float[] image)
    {
        var tensor = new DenseTensor<float>(image, new[] { 1, 3, 1, Height, WorkingWidth });
        var input = NamedOnnxValue.CreateFromTensor("image", tensor);
        using var results = session.Run(new[] { input });
        var mean = GetFloatOutput(results, "posterior_mean", 1 * Channels * 1 * LatentHeight * LatentWidth);
        var logVariance = GetFloatOutput(results, "posterior_logvar", mean.Length);
        return (mean, logVariance);
    }

    private static float[] SamplePosterior(float[] mean, float[] logVariance)
    {
        var expected = Channels * LatentHeight * LatentWidth;
        if (mean.Length != expected || logVariance.Length != expected)
            throw new InvalidDataException("VAE posterior output shape does not match the 480p contract.");

        var posteriorSample = new float[expected];
        for (var i = 0; i < expected; i++)
            posteriorSample[i] = mean[i] + MathF.Exp(0.5f * logVariance[i]) * NextGaussian();
        return MobileI2VLatentScaling.ScalePosteriorSample(posteriorSample, VaeScale);
    }

    private static float[] InitializeLatent(float[] referenceLatent)
    {
        var spatialFrameSize = LatentHeight * LatentWidth;
        var expectedReference = Channels * spatialFrameSize;
        if (referenceLatent.Length != expectedReference)
            throw new InvalidDataException("Reference latent has an unexpected size.");

        var latent = new float[Channels * LatentFrames * spatialFrameSize];
        for (var i = 0; i < latent.Length; i++)
            latent[i] = NextGaussian();

        // NCTHW layout: each channel has its own contiguous T*H*W block.
        for (var channel = 0; channel < Channels; channel++)
        {
            Array.Copy(
                referenceLatent, channel * spatialFrameSize,
                latent, channel * LatentFrames * spatialFrameSize,
                spatialFrameSize);
        }
        return latent;
    }

    private static float[] RunTransformer(
        InferenceSession session, float[] latent, float timestep)
    {
        var latentTensor = new DenseTensor<float>(
            latent, new[] { 1, Channels, LatentFrames, LatentHeight, LatentWidth });
        var timestepTensor = new DenseTensor<float>(new[] { timestep }, new[] { 1 });
        var flowScoreTensor = new DenseTensor<float>(new[] { DefaultFlowScore }, new[] { 1 });

        var inputs = new[]
        {
            NamedOnnxValue.CreateFromTensor("latent", latentTensor),
            NamedOnnxValue.CreateFromTensor("timestep", timestepTensor),
            NamedOnnxValue.CreateFromTensor("flow_score", flowScoreTensor)
        };
        using var results = session.Run(inputs);
        return GetFloatOutput(results, "denoised_latent", latent.Length);
    }

    private static float[] RunDecoder(InferenceSession session, float[] latent)
    {
        // MobileI2V scales posterior samples before denoising; the upstream
        // video-vae decode path divides by the same LTX scaling factor first.
        var decoderLatents = MobileI2VLatentScaling.UnscaleForDecoder(latent, VaeScale);
        var tensor = new DenseTensor<float>(
            decoderLatents, new[] { 1, Channels, LatentFrames, LatentHeight, LatentWidth });
        var input = NamedOnnxValue.CreateFromTensor("latents", tensor);
        using var results = session.Run(new[] { input });
        return GetFloatOutput(results, "video", 1 * 3 * OutputFrames * Height * WorkingWidth);
    }

    private static float[] GetFloatOutput(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string name,
        int expectedLength)
    {
        var result = results.FirstOrDefault(x => x.Name == name)
            ?? throw new InvalidDataException($"ONNX output '{name}' is missing.");
        var tensor = result.AsTensor<float>();
        if (tensor.Length != expectedLength)
            throw new InvalidDataException(
                $"ONNX output '{name}' has {tensor.Length} values; expected {expectedLength}.");
        var values = tensor.ToArray();
        if (values.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException($"ONNX output '{name}' contains NaN or Infinity.");
        return values;
    }

    private static float[] CropDecodedVideo(float[] decoded)
    {
        var expected = 3 * OutputFrames * Height * WorkingWidth;
        if (decoded.Length != expected)
            throw new InvalidDataException($"Decoder returned {decoded.Length} values; expected {expected}.");

        var visiblePlane = Height * VisibleWidth;
        var workingPlane = Height * WorkingWidth;
        var cropped = new float[3 * OutputFrames * visiblePlane];

        for (var channel = 0; channel < 3; channel++)
        for (var frame = 0; frame < OutputFrames; frame++)
        for (var y = 0; y < Height; y++)
        {
            var sourceOffset = (channel * OutputFrames + frame) * workingPlane + y * WorkingWidth;
            var targetOffset = (channel * OutputFrames + frame) * visiblePlane + y * VisibleWidth;
            Array.Copy(decoded, sourceOffset, cropped, targetOffset, VisibleWidth);
        }
        return cropped;
    }

    private static byte[][] ConvertVideoTensorToRgba(float[] video)
    {
        var plane = Height * VisibleWidth;
        var frames = new byte[OutputFrames][];
        for (var frame = 0; frame < OutputFrames; frame++)
        {
            var rgba = new byte[plane * 4];
            for (var pixel = 0; pixel < plane; pixel++)
            {
                var r = video[frame * plane + pixel];
                var g = video[(OutputFrames + frame) * plane + pixel];
                var b = video[(2 * OutputFrames + frame) * plane + pixel];
                var offset = pixel * 4;
                rgba[offset] = ToByte(r);
                rgba[offset + 1] = ToByte(g);
                rgba[offset + 2] = ToByte(b);
                rgba[offset + 3] = 255;
            }
            frames[frame] = rgba;
        }
        return frames;
    }

    private static byte ToByte(float value) =>
        (byte)Math.Clamp((value + 1f) * 127.5f, 0f, 255f);

    private static float NextGaussian()
    {
        var u1 = 1.0 - Random.Shared.NextDouble();
        var u2 = 1.0 - Random.Shared.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static void ValidateEncoderSession(InferenceSession session)
    {
        ValidateMetadata(session.InputMetadata, "encoder inputs",
            ("image", typeof(float), new[] { 1, 3, 1, Height, WorkingWidth }));
        ValidateMetadata(session.OutputMetadata, "encoder outputs",
            ("posterior_mean", typeof(float), new[] { 1, Channels, 1, LatentHeight, LatentWidth }),
            ("posterior_logvar", typeof(float), new[] { 1, Channels, 1, LatentHeight, LatentWidth }));
    }

    private static void ValidateTransformerSession(InferenceSession session)
    {
        ValidateMetadata(session.InputMetadata, "transformer inputs",
            ("latent", typeof(float), new[] { 1, Channels, LatentFrames, LatentHeight, LatentWidth }),
            ("timestep", typeof(float), new[] { 1 }),
            ("flow_score", typeof(float), new[] { 1 }));
        ValidateMetadata(session.OutputMetadata, "transformer outputs",
            ("denoised_latent", typeof(float), new[] { 1, Channels, LatentFrames, LatentHeight, LatentWidth }));
    }

    private static void ValidateDecoderSession(InferenceSession session)
    {
        ValidateMetadata(session.InputMetadata, "decoder inputs",
            ("latents", typeof(float), new[] { 1, Channels, LatentFrames, LatentHeight, LatentWidth }));
        ValidateMetadata(session.OutputMetadata, "decoder outputs",
            ("video", typeof(float), new[] { 1, 3, OutputFrames, Height, WorkingWidth }));
    }

    private static void ValidateMetadata(
        IReadOnlyDictionary<string, NodeMetadata> metadata,
        string label,
        params (string Name, Type ElementType, int[] Shape)[] expected)
    {
        if (metadata.Count != expected.Length)
            throw new InvalidDataException(
                $"Unexpected {label} count: got {metadata.Count}, expected {expected.Length}.");

        foreach (var item in expected)
        {
            if (!metadata.TryGetValue(item.Name, out var actual))
                throw new InvalidDataException($"Required {label} '{item.Name}' is missing.");
            if (actual.ElementType != item.ElementType)
                throw new InvalidDataException(
                    $"{label} '{item.Name}' has type {actual.ElementType}, expected {item.ElementType}.");
            if (!actual.Dimensions.SequenceEqual(item.Shape))
                throw new InvalidDataException(
                    $"{label} '{item.Name}' has shape [{string.Join(',', actual.Dimensions)}], expected [{string.Join(',', item.Shape)}].");
        }
    }

    private static void Report(IProgress<GenerationProgress>? progress, string stage, double value)
    {
        progress?.Report(new GenerationProgress
        {
            StepName = stage,
            Progress = 1.0,
            OverallProgress = value,
            CurrentFrame = 0,
            TotalFrames = OutputFrames
        });
    }
}
