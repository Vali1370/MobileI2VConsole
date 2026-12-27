using MobileI2VConsole.Models;

namespace MobileI2VConsole.Services;

/// <summary>
/// Orchestrates the full image-to-video inference pipeline.
/// </summary>
public interface IInferenceOrchestrator
{
    /// <summary>
    /// Runs the fixed 480p pipeline: LTX posterior encode → 30-step FlowEuler
    /// MobileI2V denoising → Turbo-VAED decode → return 17 raw RGBA frames.
    /// The runtime loads and unloads each ONNX session sequentially.
    /// </summary>
    /// <param name="request">Generation parameters.</param>
    /// <param name="progress">Progress reporter for UI updates.</param>
    /// <param name="ct">Cancellation token.</param>
    /// <returns>Array of raw RGBA byte arrays, one per frame.</returns>
    Task<byte[][]> GenerateVideoAsync(GenerationRequest request,
                                       IProgress<GenerationProgress>? progress = null,
                                       CancellationToken ct = default);
}
