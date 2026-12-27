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
var frameSize = channels * height * width;
var sample = Enumerable.Repeat(0.25f, frameSize * frames).ToArray();
var prediction = Enumerable.Repeat(0.5f, sample.Length).ToArray();
var reference = Enumerable.Range(0, frameSize).Select(i => (float)i / 10f).ToArray();

var next = schedule.Step(sample, prediction, reference, 0, channels, frames, height, width);
var expectedGenerated = 0.25f + (schedule.Sigmas[1] - schedule.Sigmas[0]) * 0.5f;
Near(next[frameSize], expectedGenerated, 1e-6f, "Euler update");
for (var i = 0; i < frameSize; i++)
    Near(next[i], reference[i], 0f, "reference frame restore");

var final = schedule.Step(sample, prediction, reference, 29, channels, frames, height, width);
var expectedFinal = 0.25f - schedule.Sigmas[29] * 0.5f;
Near(final[frameSize], expectedFinal, 1e-6f, "terminal Euler update");

Console.WriteLine("FLOW_EULER_CONTRACT_PASS");
