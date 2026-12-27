using MobileI2VConsole.Services;

static void Require(bool condition, string message)
{
    if (!condition) throw new InvalidOperationException(message);
}

static void Near(float actual, float expected, float tolerance, string message)
{
    Require(MathF.Abs(actual - expected) <= tolerance,
        $"{message}: expected {expected:R}, got {actual:R}");
}

var schedule = FlowEulerSchedule.Create(30);
Require(schedule.StepCount == 30, "30-step schedule length");
Require(schedule.Sigmas.Length == 31, "terminal sigma slot");
Near(schedule.Sigmas[0], 1f, 1e-6f, "first shifted sigma");
Near(schedule.Timesteps[0], 1000f, 1e-4f, "first model timestep");
Near(schedule.Sigmas[1], 0.9882473354f, 1e-6f, "second shifted sigma");
Near(schedule.Sigmas[14], 0.7630615979f, 1e-6f, "middle shifted sigma");
Near(schedule.Timesteps[29], 2.994012f, 1e-4f, "last model timestep");
Near(schedule.Sigmas[^1], 0f, 0f, "terminal sigma");

for (var i = 1; i < schedule.Sigmas.Length; i++)
    Require(schedule.Sigmas[i] < schedule.Sigmas[i - 1], "sigmas must strictly decrease");

const int channels = 2;
const int frames = 3;
const int height = 2;
const int width = 2;
const int spatialFrameSize = height * width;
const int referenceSize = channels * spatialFrameSize;
var sample = Enumerable.Repeat(0.25f, channels * frames * spatialFrameSize).ToArray();
var prediction = Enumerable.Repeat(0.5f, sample.Length).ToArray();
var reference = Enumerable.Range(0, referenceSize).Select(i => (float)i / 10f).ToArray();

var next = schedule.Step(sample, prediction, reference, 0, channels, frames, height, width);
var expectedGenerated = 0.25f + (schedule.Sigmas[1] - schedule.Sigmas[0]) * 0.5f;

// NCTHW: channel 0 frames occupy [0..11], channel 1 frames [12..23].
// Verify t=0 is restored for every channel, not copied as one flat prefix.
for (var channel = 0; channel < channels; channel++)
{
    var tensorFrameZeroOffset = channel * frames * spatialFrameSize;
    var referenceOffset = channel * spatialFrameSize;
    for (var pixel = 0; pixel < spatialFrameSize; pixel++)
        Near(next[tensorFrameZeroOffset + pixel], reference[referenceOffset + pixel],
            0f, $"NCTHW reference frame restore c={channel}, pixel={pixel}");

    var generatedFrameOffset = tensorFrameZeroOffset + spatialFrameSize;
    Near(next[generatedFrameOffset], expectedGenerated, 1e-6f,
        $"Euler update c={channel}, t=1");
}

var final = schedule.Step(sample, prediction, reference, 29, channels, frames, height, width);
var expectedFinal = 0.25f - schedule.Sigmas[29] * 0.5f;
for (var channel = 0; channel < channels; channel++)
{
    var generatedFrameOffset = channel * frames * spatialFrameSize + spatialFrameSize;
    Near(final[generatedFrameOffset], expectedFinal, 1e-6f,
        $"terminal Euler update c={channel}, t=1");
}

var unscaledPosterior = new[] { -2f, -0.5f, 0f, 0.25f, 1f, 3f };
var scaledPosterior = MobileI2VLatentScaling.ScalePosteriorSample(unscaledPosterior);
var decoderInput = MobileI2VLatentScaling.UnscaleForDecoder(scaledPosterior);
for (var i = 0; i < unscaledPosterior.Length; i++)
    Near(decoderInput[i], unscaledPosterior[i], 1e-6f,
        $"LTX encoder/decoder scale round trip index={i}");

Console.WriteLine("FLOW_EULER_CONTRACT_PASS");
