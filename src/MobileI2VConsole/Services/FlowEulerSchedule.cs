namespace MobileI2VConsole.Services;

/// <summary>
/// Minimal deterministic FlowMatchEulerDiscreteScheduler contract used by
/// the MobileI2V host pipeline. This class does not execute the model.
/// </summary>
public sealed class FlowEulerSchedule
{
    public const int TrainTimesteps = 1000;
    public const float DefaultShift = 3.0f;

    public float[] Sigmas { get; }
    public float[] Timesteps { get; }
    public int StepCount => Timesteps.Length;

    private FlowEulerSchedule(float[] sigmas, float[] timesteps)
    {
        Sigmas = sigmas;
        Timesteps = timesteps;
    }

    /// <summary>
    /// Matches Diffusers FlowMatchEulerDiscreteScheduler.set_timesteps for
    /// the pinned MobileI2V configuration: sigma range [1.0, 0.001],
    /// linear schedule, static shift=3, no terminal stretch or alternate
    /// Karras/exponential/beta schedule.
    /// </summary>
    public static FlowEulerSchedule Create(int steps, float shift = DefaultShift)
    {
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps));
        if (!float.IsFinite(shift) || shift <= 0f)
            throw new ArgumentOutOfRangeException(nameof(shift));

        var sigmas = new float[steps + 1];
        var timesteps = new float[steps];
        for (var i = 0; i < steps; i++)
        {
            var fraction = steps == 1 ? 0f : (float)i / (steps - 1);
            var rawSigma = 1f + (0.001f - 1f) * fraction;
            var shiftedSigma = shift * rawSigma / (1f + (shift - 1f) * rawSigma);
            sigmas[i] = shiftedSigma;
            timesteps[i] = shiftedSigma * TrainTimesteps;
        }

        // Diffusers appends a terminal zero sigma for the final Euler update.
        sigmas[steps] = 0f;
        return new FlowEulerSchedule(sigmas, timesteps);
    }

    /// <summary>
    /// Applies one deterministic Euler update to a [C,T,H,W] flat tensor,
    /// then restores the encoded reference image into temporal frame zero.
    /// </summary>
    public float[] Step(
        ReadOnlySpan<float> sample,
        ReadOnlySpan<float> modelPrediction,
        ReadOnlySpan<float> referenceFrame,
        int stepIndex,
        int channels,
        int frames,
        int height,
        int width)
    {
        if ((uint)stepIndex >= (uint)StepCount)
            throw new ArgumentOutOfRangeException(nameof(stepIndex));
        if (channels <= 0 || frames <= 0 || height <= 0 || width <= 0)
            throw new ArgumentException("Tensor dimensions must be positive.");

        var spatialFrameSize = checked(height * width);
        var referenceSize = checked(channels * spatialFrameSize);
        var expectedSize = checked(referenceSize * frames);
        if (sample.Length != expectedSize || modelPrediction.Length != expectedSize)
            throw new ArgumentException($"Sample and prediction must each contain {expectedSize} values.");
        if (referenceFrame.Length != referenceSize)
            throw new ArgumentException($"Reference frame must contain {referenceSize} values.");

        var deltaSigma = Sigmas[stepIndex + 1] - Sigmas[stepIndex];
        var result = new float[expectedSize];
        for (var i = 0; i < expectedSize; i++)
            result[i] = sample[i] + deltaSigma * modelPrediction[i];

        // Tensor layout is [C,T,H,W], not [T,C,H,W]. Each channel owns
        // a contiguous temporal block, so t=0 is strided by frames across C.
        // Match FlowEuler.sample(): restore guide image exactly in every
        // channel's temporal slot zero after each Euler update.
        for (var channel = 0; channel < channels; channel++)
        {
            var tensorFrameZeroOffset = checked(channel * frames * spatialFrameSize);
            var referenceChannelOffset = checked(channel * spatialFrameSize);
            referenceFrame.Slice(referenceChannelOffset, spatialFrameSize)
                .CopyTo(result.AsSpan(tensorFrameZeroOffset, spatialFrameSize));
        }
        return result;
    }
}
