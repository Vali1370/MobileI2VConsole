using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;
using System.Collections.ObjectModel;
using System.Text.Json;
using Microsoft.Maui.Storage;

namespace MobileI2VConsole.ViewModels;

public partial class HomeViewModel : ObservableObject
{
    private readonly IMediaPickerService _mediaPicker;
    private readonly IFileService _fileService;
    private readonly IModelManager _modelManager;

    [ObservableProperty]
    private string? selectedImagePath;

    [ObservableProperty]
    private string? promptText;

    [ObservableProperty]
    private ImageSource? imagePreview;

    [ObservableProperty]
    private bool isModelDownloaded;

    [ObservableProperty]
    private bool isDownloading;

    [ObservableProperty]
    private double downloadProgress;

    [ObservableProperty]
    private string downloadStatusText = "Verified Android model package is not available yet.";

    public ObservableCollection<PromptTemplate> PromptTemplates { get; } = new();

    public bool IsDownloadNeeded => !IsModelDownloaded;
    public bool CanDownloadModels => IsDownloadNeeded && !IsDownloading;

    partial void OnIsModelDownloadedChanged(bool value)
    {
        OnPropertyChanged(nameof(IsDownloadNeeded));
        OnPropertyChanged(nameof(CanDownloadModels));
    }

    partial void OnIsDownloadingChanged(bool value)
    {
        OnPropertyChanged(nameof(CanDownloadModels));
    }

    public HomeViewModel(IMediaPickerService mediaPicker, IFileService fileService, IModelManager modelManager)
    {
        _mediaPicker = mediaPicker;
        _fileService = fileService;
        _modelManager = modelManager;
        LoadPromptTemplates();
        _ = CheckAndExtractModelsAsync();
    }

    partial void OnSelectedImagePathChanged(string? value)
    {
        if (value != null && File.Exists(value))
            ImagePreview = ImageSource.FromFile(value);
    }

    private void LoadPromptTemplates()
    {
        try
        {
            using var stream = FileSystem.OpenAppPackageFileAsync("PromptTemplates.json").Result;
            using var reader = new StreamReader(stream);
            var json = reader.ReadToEnd();
            var templates = JsonSerializer.Deserialize<List<PromptTemplate>>(json);
            if (templates != null)
            {
                PromptTemplates.Clear();
                foreach (var template in templates)
                    PromptTemplates.Add(template);
            }
        }
        catch
        {
            PromptTemplates.Add(new PromptTemplate { Name = "Gentle Motion", Prompt = "gentle motion, smooth and subtle movement", Icon = "🌊" });
            PromptTemplates.Add(new PromptTemplate { Name = "Cinematic Pan", Prompt = "cinematic panning shot, slow camera movement", Icon = "🎬" });
        }
    }

    [RelayCommand]
    private async Task PickImageAsync()
    {
        var result = await _mediaPicker.PickImageAsync();
        if (result != null)
            SelectedImagePath = result.FullPath;
    }

    [RelayCommand]
    private async Task CaptureImageAsync()
    {
        var result = await _mediaPicker.CaptureImageAsync();
        if (result != null)
            SelectedImagePath = result.FullPath;
    }

    [RelayCommand]
    private void ApplyTemplate(PromptTemplate template)
    {
        PromptText = template.Prompt;
    }

    [RelayCommand]
    private async Task DownloadModelsAsync()
    {
        IsDownloading = true;
        DownloadProgress = 0;
        DownloadStatusText = "Checking for a verified Android model package...";
        try
        {
            var success = await _modelManager.DownloadModelsAsync(null, CancellationToken.None);
            if (success)
            {
                IsModelDownloaded = true;
                DownloadStatusText = "Verified model package ready.";
            }
        }
        catch (Exception ex)
        {
            IsModelDownloaded = false;
            DownloadStatusText = $"Models unavailable: {ex.Message}";
        }
        finally
        {
            IsDownloading = false;
        }
    }

    [RelayCommand]
    private async Task GenerateAsync()
    {
        if (string.IsNullOrEmpty(SelectedImagePath))
        {
            await Shell.Current.DisplayAlert("No Image", "Please select an image first.", "OK");
            return;
        }

        if (!IsModelDownloaded)
        {
            await Shell.Current.DisplayAlert(
                "Models Not Ready",
                "A verified Android model package is not available in this build. Video generation is disabled until the Android models are exported and validated.",
                "OK");
            return;
        }

        var request = new GenerationRequest
        {
            ImagePath = SelectedImagePath,
            Prompt = PromptText,
            Width = 1280,
            Height = 720,
            FrameCount = 17,
            Fps = 17,
            DiffusionSteps = 2
        };

        var serialized = JsonSerializer.Serialize(request);
        await Shell.Current.GoToAsync("generation", new Dictionary<string, object>
        {
            ["Request"] = serialized
        });
    }

    [RelayCommand]
    private async Task CheckModelStatusAsync()
    {
        await CheckAndExtractModelsAsync();
    }

    private Task CheckAndExtractModelsAsync()
    {
        var statuses = _modelManager.GetAllStatus();
        IsModelDownloaded = statuses.Count > 0 && statuses.All(status => status.IsDownloaded);
        DownloadStatusText = IsModelDownloaded
            ? "Verified Android model package ready."
            : "Verified Android model package is not available yet. No model download will be attempted.";
        return Task.CompletedTask;
    }
}