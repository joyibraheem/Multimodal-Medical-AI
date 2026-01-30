using CheXNet.BlazorApp.Models;

namespace CheXNet.BlazorApp.Services;

/// <summary>
/// Simple state service to share CheXNet results between pages (Analyze -> Chat).
/// </summary>
public sealed class CheXNetStateService
{
    public Dictionary<string, CheXNetPredictionResponse>? CurrentResults { get; set; }
    
    public event Action? ResultsChanged;
    
    public void SetResults(Dictionary<string, CheXNetPredictionResponse>? results)
    {
        CurrentResults = results;
        ResultsChanged?.Invoke();
    }
    
    public void ClearResults()
    {
        CurrentResults = null;
        ResultsChanged?.Invoke();
    }
}
