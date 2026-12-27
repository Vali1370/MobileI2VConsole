using Microsoft.Maui.Storage;
using Microsoft.ML.OnnxRuntime;
using MobileI2VConsole.Models;
using System.Collections.Concurrent;

namespace MobileI2VConsole.Services;

/// <summary>
/// Manages model state for the Android inference runtime.
/// A verified Android model bundle has not been produced yet.
/// </summary>
public class ModelManagerService : IModelManager, IDisposable
{
    private const bool AndroidModelBundleVerified = false;

    private readonly IFileService _fileService;
    private readonly ConcurrentDictionary<string, InferenceSession> _sessions = new();
    private readonly ConcurrentDictionary<string, ModelStatus> _status = new();
    private OrtEnv? _ortEnv;

    // Exact fixed-480p ONNX artifact names produced by the audited converters.
    // These remain unavailable to the app until the complete Android bundle
    // passes device validation and AndroidModelBundleVerified is deliberately enabled.
    private static readonly string[] ModelNames =
    {
        MobileI2V480pInferenceEngine.EncoderModel,
        MobileI2V480pInferenceEngine.TransformerModel,
        MobileI2V480pInferenceEngine.DecoderModel
    };

    public ModelManagerService(IFileService fileService)
    {
        _fileService = fileService;

        foreach (var name in ModelNames)
        {
            _status[name] = new ModelStatus
            {
                ModelName = name,
                DownloadProgress = 0,
                IsDownloaded = false,
                IsLoaded = false,
                ErrorMessage = "Verified Android model package is not available."
            };
        }
    }

    public async Task<bool> DownloadModelsAsync(
        IProgress<ModelStatus>? progress,
        CancellationToken ct)
    {
        await _fileService.InitializeAsync();
        ct.ThrowIfCancellationRequested();

        // Never treat leftover files, guessed URLs, or unvalidated APK assets as
        // a working model bundle. Enable this only after real Android artifacts
        // pass the documented tensor and numerical validation gates.
        if (!AndroidModelBundleVerified)
        {
            foreach (var name in ModelNames)
            {
                var status = _status[name] with
                {
                    IsDownloaded = false,
                    IsLoaded = false,
                    DownloadProgress = 0,
                    ErrorMessage = "No verified Android ONNX model bundle is available yet."
                };
                _status[name] = status;
                progress?.Report(status);
            }

            throw new InvalidOperationException(
                "The Android model package is not available yet. " +
                "The upstream project provides a Core ML deployment path, not a ready-to-use Android ONNX bundle. " +
                "No download was started, so no mobile data was used.");
        }

        return false;
    }

    public async Task<bool> LoadModelAsync(string modelName, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();

        if (!AndroidModelBundleVerified || !ModelNames.Contains(modelName))
            return false;

        if (_sessions.ContainsKey(modelName))
            return true;

        var modelPath = await GetModelPathAsync(modelName);
        if (!File.Exists(modelPath))
            return false;

        if (_ortEnv == null || _ortEnv.IsInvalid)
            _ortEnv = OrtEnv.Instance();

        using var opts = new SessionOptions
        {
            // Large 480p graphs are loaded one at a time on memory-constrained
            // phones. Keep execution deterministic and avoid retaining ORT's
            // CPU arena/pattern caches between graph stages. This is a
            // conservative starting profile, not a guarantee that 6 GB devices
            // can hold the model's peak working set.
            IntraOpNumThreads = 2,
            InterOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableCpuMemArena = false,
            EnableMemoryPattern = false
        };
        var session = new InferenceSession(modelPath, opts);

        // A successful ONNX parse alone is not sufficient to mark a model ready.
        // Tensor contract validation will be added with the first verified export.
        _sessions[modelName] = session;
        _status[modelName] = _status[modelName] with { IsLoaded = true };
        return true;
    }

    public Task UnloadModelAsync(string modelName)
    {
        if (_sessions.TryRemove(modelName, out var session))
        {
            session.Dispose();
            if (_status.TryGetValue(modelName, out var status))
                _status[modelName] = status with { IsLoaded = false };
        }
        return Task.CompletedTask;
    }

    public bool IsModelDownloaded(string modelName)
    {
        if (_status.TryGetValue(modelName, out var status))
        {
            _status[modelName] = status with
            {
                IsDownloaded = false,
                DownloadProgress = 0
            };
        }
        return false;
    }

    public bool IsModelLoaded(string modelName) =>
        _status.TryGetValue(modelName, out var status) && status.IsLoaded;

    public bool TryGetSession(string modelName, out InferenceSession session) =>
        _sessions.TryGetValue(modelName, out session!);

    public async Task<string> GetModelPathAsync(string modelName)
    {
        await _fileService.InitializeAsync();
        return Path.Combine(_fileService.GetModelsDirectory(), modelName);
    }

    // Synchronous wrapper used by legacy callers.
    public string GetModelPath(string modelName) =>
        Path.Combine(FileSystem.CacheDirectory, modelName);

    public IReadOnlyList<ModelStatus> GetAllStatus()
    {
        return ModelNames.Select(name =>
        {
            var status = _status[name] with
            {
                IsDownloaded = false,
                DownloadProgress = 0
            };
            _status[name] = status;
            return status;
        }).ToList().AsReadOnly();
    }

    public async Task ClearCacheAsync()
    {
        foreach (var name in ModelNames)
            await UnloadModelAsync(name);

        var directory = _fileService.GetModelsDirectory();
        if (Directory.Exists(directory))
        {
            foreach (var file in Directory.GetFiles(directory))
            {
                try { File.Delete(file); } catch { }
            }
        }

        foreach (var name in ModelNames)
        {
            _status[name] = _status[name] with
            {
                IsDownloaded = false,
                DownloadProgress = 0,
                IsLoaded = false
            };
        }
    }

    public void Dispose()
    {
        foreach (var session in _sessions.Values)
            session.Dispose();
        _sessions.Clear();
    }
}