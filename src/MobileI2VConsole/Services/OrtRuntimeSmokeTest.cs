using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Microsoft.Maui.Storage;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MobileI2VConsole.Services;

/// <summary>
/// On-device probe proving that the packaged Android ONNX Runtime native
/// library can create a session and execute a tiny CPU graph.
/// It does not load or test any MobileI2V production model.
/// </summary>
internal static class OrtRuntimeSmokeTest
{
    private const string LogTag = "MobileI2VOrtSmoke";

    public static async Task<string> RunAsync()
    {
        try
        {
            await using var modelStream = await FileSystem.OpenAppPackageFileAsync("ort_smoke.onnx");
            using var memory = new MemoryStream();
            await modelStream.CopyToAsync(memory);

            using var session = new InferenceSession(memory.ToArray());
            if (!session.InputNames.Contains("input") || !session.OutputNames.Contains("output"))
                throw new InvalidOperationException("The smoke model input/output names are unexpected.");

            var input = new DenseTensor<float>(new[] { 1.25f, -2.5f }, new[] { 1, 2 });
            var inputs = new[] { NamedOnnxValue.CreateFromTensor("input", input) };
            using var results = session.Run(inputs);
            var output = results.First(value => value.Name == "output").AsTensor<float>().ToArray();

            if (output.Length != 2 ||
                Math.Abs(output[0] - 1.25f) > 1e-6f ||
                Math.Abs(output[1] + 2.5f) > 1e-6f)
                throw new InvalidOperationException($"Identity output mismatch: [{string.Join(", ", output)}]");

            var success = $"PASS — ONNX Runtime CPU session executed correctly. Output: [{output[0]}, {output[1]}].";
            Android.Util.Log.Info(LogTag, $"ANDROID_ORT_SMOKE_PASS provider=CPU output=[{output[0]}, {output[1]}]");
            return success;
        }
        catch (Exception exception)
        {
            // NativeMethods often wraps the actionable loader error (for example
            // DllNotFoundException or EntryPointNotFoundException) in a
            // TypeInitializationException. Preserve the full chain so a device
            // report identifies the missing native dependency or symbol.
            Android.Util.Log.Error(LogTag, $"ANDROID_ORT_SMOKE_FAIL {exception}");
            return $"FAIL — {FormatExceptionChain(exception)}";
        }
    }

    private static string FormatExceptionChain(Exception exception)
    {
        var message = new StringBuilder();
        var current = exception;
        var depth = 0;

        while (current != null && depth < 5)
        {
            if (depth > 0)
                message.Append(" → ");

            message.Append(current.GetType().Name);
            if (!string.IsNullOrWhiteSpace(current.Message))
                message.Append(": ").Append(current.Message);

            current = current.InnerException;
            depth++;
        }

        return message.ToString();
    }
}
