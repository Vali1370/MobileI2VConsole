namespace MobileI2VConsole.Services;

/// <summary>
/// Applies the LTX-VAE external scaling used by the pinned MobileI2V pipeline.
/// The encoder output is multiplied by 0.41407; the decoder input divides by it.
/// </summary>
public static class MobileI2VLatentScaling
{
    public const float DefaultScaleFactor = 0.41407f;

    public static float[] ScalePosteriorSample(
        ReadOnlySpan<float> posteriorSample,
        float scaleFactor = DefaultScaleFactor)
    {
        ValidateScale(scaleFactor);
        var scaled = new float[posteriorSample.Length];
        for (var i = 0; i < posteriorSample.Length; i++)
            scaled[i] = posteriorSample[i] * scaleFactor;
        return scaled;
    }

    public static float[] UnscaleForDecoder(
        ReadOnlySpan<float> scaledLatents,
        float scaleFactor = DefaultScaleFactor)
    {
        ValidateScale(scaleFactor);
        var unscaled = new float[scaledLatents.Length];
        for (var i = 0; i < scaledLatents.Length; i++)
            unscaled[i] = scaledLatents[i] / scaleFactor;
        return unscaled;
    }

    private static void ValidateScale(float scaleFactor)
    {
        if (!float.IsFinite(scaleFactor) || scaleFactor <= 0f)
            throw new ArgumentOutOfRangeException(nameof(scaleFactor),
                "VAE scale factor must be finite and positive.");
    }
}
