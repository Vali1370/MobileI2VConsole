using MobileI2VConsole.Services;
using MobileI2VConsole.ViewModels;

namespace MobileI2VConsole.Views;

public partial class HomePage : ContentPage
{
    public HomePage(HomeViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = viewModel;
    }

    private async void OnRunRuntimeTestClicked(object sender, EventArgs e)
    {
        RunRuntimeTestButton.IsEnabled = false;
        RuntimeTestActivity.IsVisible = true;
        RuntimeTestActivity.IsRunning = true;
        RuntimeTestResult.Text = "Running ONNX Runtime CPU test…";

        try
        {
            RuntimeTestResult.Text = await OrtRuntimeSmokeTest.RunAsync();
        }
        finally
        {
            RuntimeTestActivity.IsRunning = false;
            RuntimeTestActivity.IsVisible = false;
            RunRuntimeTestButton.IsEnabled = true;
        }
    }
}
