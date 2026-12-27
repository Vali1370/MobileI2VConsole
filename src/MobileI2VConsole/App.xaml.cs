using System.Threading.Tasks;

namespace MobileI2VConsole;

public partial class App : Application
{
    public App()
    {
        InitializeComponent();
    }

    protected override Window CreateWindow(IActivationState? activationState)
    {
#if ANDROID && DEBUG
        // This verifies the packaged ONNX Runtime native library on Android.
        // It runs in the background and does not load the MobileI2V model.
        _ = Task.Run(Services.OrtRuntimeSmokeTest.RunAsync);
#endif
        return new Window(new AppShell());
    }
}
