namespace MobileI2VConsole.Models;

/// <summary>
/// Input parameters for an image-to-video generation request.
/// </summary>
public record GenerationRequest
{
    /// <summary>Local path to the input image file.</summary>
    public required string ImagePath { get; init; }

    /// <summary>Optional text prompt to guide generation.</summary>
    public string? Prompt { get; init; }

    /// <summary>Output visible video width in pixels (default 854 for 480p).</summary>
    public int Width { get; init; } = 854;

    /// <summary>Output visible video height in pixels (default 480 for 480p).</summary>
    public int Height { get; init; } = 480;

    /// <summary>Number of frames to generate (default 17, model native).</summary>
    public int FrameCount { get; init; } = 17;

    /// <summary>Target frames per second (default 17).</summary>
    public int Fps { get; init; } = 17;

    /// <summary>Number of FlowEuler scheduler steps (default 30).</summary>
    public int DiffusionSteps { get; init; } = 30;
}
