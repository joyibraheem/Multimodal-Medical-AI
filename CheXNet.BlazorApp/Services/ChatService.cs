using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using CheXNet.BlazorApp.Models;

namespace CheXNet.BlazorApp.Services;

public sealed class ChatService
{
    private readonly HttpClient _http;
    private readonly string _ollamaModel;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public ChatService(HttpClient http, IConfiguration config)
    {
        _http = http;
        _ollamaModel = config["Chat:OllamaModel"] ?? "llama3.2";
    }

    public async Task<string> SendAsync(
        IList<ChatMessage> history,
        Dictionary<string, CheXNetPredictionResponse>? chexnetContext = null,
        CancellationToken cancellationToken = default)
    {
        if (history is null || history.Count == 0)
        {
            throw new ArgumentException("Chat history cannot be empty.", nameof(history));
        }

        // Enhance system message with CheXNet context if provided
        var messages = history.ToList();
        if (chexnetContext is not null && messages.Count > 0 && messages[0].Role == "system")
        {
            messages[0] = new ChatMessage
            {
                Role = "system",
                Content = BuildEnhancedSystemPrompt(messages[0].Content, chexnetContext)
            };
        }

        var payload = new
        {
            model = _ollamaModel,
            messages = messages.Select(m => new { role = m.Role, content = m.Content }).ToArray(),
            stream = false
        };

        try 
        {
            using var content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");
            using var response = await _http.PostAsync("/api/chat", content, cancellationToken);
            var body = await response.Content.ReadAsStringAsync(cancellationToken);

            if (!response.IsSuccessStatusCode)
            {
                throw new HttpRequestException($"Chat API error ({(int)response.StatusCode}): {body}");
            }

            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            if (root.TryGetProperty("message", out var msgEl) &&
                msgEl.TryGetProperty("content", out var contentEl) &&
                contentEl.ValueKind == JsonValueKind.String)
            {
                return contentEl.GetString() ?? string.Empty;
            }

            // Fallback for alternative response shapes.
            if (root.TryGetProperty("response", out var respEl) && respEl.ValueKind == JsonValueKind.String)
            {
                return respEl.GetString() ?? string.Empty;
            }
        }
        catch (HttpRequestException ex)
        {
            // Fallback when Ollama is not running or unreachable
            return "I am currently running in offline mode because the local AI service is unavailable.\n\n" +
                   "While I cannot perform deep analysis right now, I can provide general information about the system. " +
                   "How can I help you understand CheXNet?";
        }

        throw new InvalidOperationException("Unexpected response format from chat API.");
    }

    private static string BuildEnhancedSystemPrompt(string basePrompt, Dictionary<string, CheXNetPredictionResponse> results)
    {
        var sb = new StringBuilder(basePrompt);
        sb.AppendLine("\n\nCURRENT MEDICAL ANALYSIS RESULTS:");
        
        foreach (var model in results)
        {
            sb.AppendLine($"\nModel: {model.Key}");
            var top3 = model.Value.TopK.Take(3).ToList();
            var top3Text = string.Join(", ", top3.Select(t => $"{t.ClassName} ({t.Probability:P1})"));
            sb.AppendLine($"Top findings: {top3Text}");
            sb.AppendLine("Key detections:");
            foreach (var kv in model.Value.Probabilities.OrderByDescending(kv => kv.Value).Take(5))
            {
                sb.AppendLine($"- {kv.Key}: {kv.Value:P2}");
            }
        }
        
        sb.AppendLine("\nIMPORTANT INSTRUCTIONS:");
        sb.AppendLine("- You are an AI assistant helping a medical professional.");
        sb.AppendLine("- Always emphasize clinical correlation.");
        sb.AppendLine("- Do not give definitive diagnoses.");
        
        return sb.ToString();
    }
}

