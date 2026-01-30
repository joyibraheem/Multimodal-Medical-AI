using System.Diagnostics;
using System.Net.Http;

namespace CheXNet.BlazorApp.Services;

/// <summary>
/// Starts the local CheXNet FastAPI server (uvicorn) automatically when the Blazor app starts.
/// This makes Visual Studio "F5" run work without manually launching Python.
/// </summary>
public sealed class CheXNetApiHostedService : IHostedService
{
    private readonly ILogger<CheXNetApiHostedService> _logger;
    private Process? _proc;

    public CheXNetApiHostedService(ILogger<CheXNetApiHostedService> logger)
    {
        _logger = logger;
    }

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        // Allow disabling autostart (e.g., if running API elsewhere)
        // via env var: CHEXNET_API_AUTOSTART=false
        var auto = Environment.GetEnvironmentVariable("CHEXNET_API_AUTOSTART");
        if (string.Equals(auto, "false", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(auto, "0", StringComparison.OrdinalIgnoreCase))
        {
            _logger.LogInformation("CheXNet API autostart disabled (CHEXNET_API_AUTOSTART={Value}).", auto);
            return;
        }

        var host = Environment.GetEnvironmentVariable("CHEXNET_API_HOST") ?? "127.0.0.1";
        var port = Environment.GetEnvironmentVariable("CHEXNET_API_PORT") ?? "8000";
        var baseUrl = $"http://{host}:{port}";

        // If it's already running, do nothing.
        if (await IsHealthyAsync(baseUrl, cancellationToken))
        {
            _logger.LogInformation("CheXNet API already running at {BaseUrl}.", baseUrl);
            return;
        }

        // Resolve paths relative to the Blazor app folder.
        // CheXNet.BlazorApp/ -> ../CheXNet-master/.venv/Scripts/uvicorn.exe
        var contentRoot = AppContext.BaseDirectory;
        var blazorDir = FindBlazorProjectRoot(contentRoot) ?? Directory.GetCurrentDirectory();
        var repoRoot = Directory.GetParent(blazorDir)?.FullName ?? blazorDir;

        var apiDir = Path.Combine(repoRoot, "CheXNet-master");
        var uvicornPath = Path.Combine(apiDir, ".venv", "Scripts", "uvicorn.exe");

        if (!Directory.Exists(apiDir))
        {
            _logger.LogWarning("CheXNet API folder not found at {ApiDir}. Analyze will fail until API is started.", apiDir);
            return;
        }

        if (!File.Exists(uvicornPath))
        {
            _logger.LogWarning("uvicorn.exe not found at {UvicornPath}. Analyze will fail until API is started.", uvicornPath);
            return;
        }

        var uvicornArgs = $"fastapi_app:app --host {host} --port {port}";

        _logger.LogInformation("Starting CheXNet API: {Exe} {Args}", uvicornPath, uvicornArgs);

        var psi = new ProcessStartInfo
        {
            FileName = uvicornPath,
            Arguments = uvicornArgs,
            WorkingDirectory = apiDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };

        _proc = Process.Start(psi);
        if (_proc is null)
        {
            _logger.LogWarning("Failed to start uvicorn process. Analyze will fail until API is started.");
            return;
        }

        _proc.OutputDataReceived += (_, e) =>
        {
            if (!string.IsNullOrWhiteSpace(e.Data))
            {
                _logger.LogInformation("[CheXNet API] {Line}", e.Data);
            }
        };
        _proc.ErrorDataReceived += (_, e) =>
        {
            if (!string.IsNullOrWhiteSpace(e.Data))
            {
                _logger.LogWarning("[CheXNet API] {Line}", e.Data);
            }
        };

        _proc.BeginOutputReadLine();
        _proc.BeginErrorReadLine();

        // Wait for health endpoint (best effort).
        for (var i = 0; i < 30 && !cancellationToken.IsCancellationRequested; i++)
        {
            await Task.Delay(250, cancellationToken);
            if (await IsHealthyAsync(baseUrl, cancellationToken))
            {
                _logger.LogInformation("CheXNet API is up at {BaseUrl}.", baseUrl);
                return;
            }
        }

        _logger.LogWarning("CheXNet API did not become healthy at {BaseUrl} within startup window.", baseUrl);
    }

    public Task StopAsync(CancellationToken cancellationToken)
    {
        try
        {
            if (_proc is { HasExited: false })
            {
                _proc.Kill(entireProcessTree: true);
            }
        }
        catch
        {
            // ignore
        }
        finally
        {
            _proc?.Dispose();
            _proc = null;
        }

        return Task.CompletedTask;
    }

    private static async Task<bool> IsHealthyAsync(string baseUrl, CancellationToken ct)
    {
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(1) };
            var resp = await http.GetAsync($"{baseUrl}/health", ct);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private static string? FindBlazorProjectRoot(string start)
    {
        var dir = new DirectoryInfo(start);
        for (var i = 0; i < 10 && dir is not null; i++)
        {
            if (File.Exists(Path.Combine(dir.FullName, "CheXNet.BlazorApp.csproj")))
            {
                return dir.FullName;
            }
            dir = dir.Parent;
        }
        return null;
    }
}

