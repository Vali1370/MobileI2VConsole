using MobileI2VConsole.Models;

namespace MobileI2VConsole.Services;

/// <summary>
/// Application-facing adapter for the fixed 480p MobileI2V inference engine.
/// All legacy 512x512, Qwen2, 17-latent-frame and 2-step DDIM assumptions
/// have been removed. The engine is still fail-closed while the Android model
/// bundle has not passed on-device validation.
/// </summary>
public sealed class InferenceOrchestrator : IInferenceOrchestrator
{
    private readonly MobileI2V480pInferenceEngine _engine;

    public InferenceOrchestrator(IModelManager modelManager, IFileService fileService)
    {
        _engine = new MobileI2V480pInferenceEngine(modelManager);
    }

    public Task<byte[][]> GenerateVideoAsync(
        GenerationRequest request,
        IProgress<GenerationProgress>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.Width != MobileI2V480pInferenceEngine.VisibleWidth ||
            request.Height != MobileI2V480pInferenceEngine.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(request),
                "This build supports the audited fixed output size 854x480 only.");
        }

        if (request.FrameCount != MobileI2V480pInferenceEngine.OutputFrames)
        {
            throw new ArgumentOutOfRangeException(nameof(request),
                "This build supports exactly 17 output frames.");
        }

        if (request.Fps != 17)
        {
            throw new ArgumentOutOfRangeException(nameof(request),
                "This build supports the model-native 17 FPS output profile only.");
        }

        if (request.DiffusionSteps != 30)
        {
            throw new ArgumentOutOfRangeException(nameof(request),
                "This build supports exactly 30 FlowEuler steps.");
        }

        return _engine.GenerateFramesAsync(request.ImagePath, request.DiffusionSteps, progress, ct);
    }
}
