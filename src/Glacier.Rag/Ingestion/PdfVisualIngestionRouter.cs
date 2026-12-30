namespace Glacier.Rag.Ingestion;

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Lightweight description of a single extracted PDF page passed to <see cref="PdfVisualIngestionRouter"/>.
/// Avoids coupling <c>Glacier.Rag</c> to a concrete PDF library.
/// </summary>
public sealed record PdfPageIngestionInput(
    int PageNumber,
    string ExtractedText,
    bool RequiresImageInput,
    byte[]? RenderedImageBytes = null,
    string ImageMimeType = "image/png");

public sealed record PdfPageIngestionResult(
    int PageNumber,
    string Content,
    bool UsedVisualAnalyzer,
    string RouteReason);

/// <summary>
/// Optional vision/VLM analyzer invoked for scanned, chart-heavy, or sparse PDF pages.
/// </summary>
public interface IVisualPageAnalyzer
{
    ValueTask<string> AnalyzePageAsync(
        int pageNumber,
        ReadOnlyMemory<byte> imageBytes,
        string mimeType,
        CancellationToken cancellationToken = default);
}

public sealed class PdfVisualIngestionOptions
{
    /// <summary>Minimum trimmed character count required before a page without <c>RequiresImageInput</c> is considered text-rich.</summary>
    public int MinTextCharacters { get; init; } = 40;

    /// <summary>If true, preserves extracted text alongside VLM output when both are present.</summary>
    public bool CombineTextAndVisualOutput { get; init; } = true;
}

/// <summary>
/// Routes PDF pages to fast native text extraction or an <see cref="IVisualPageAnalyzer"/>
/// when <see cref="PdfPageIngestionInput.RequiresImageInput"/> is set or extracted text is sparse.
/// </summary>
public sealed class PdfVisualIngestionRouter
{
    private readonly IVisualPageAnalyzer? _visualAnalyzer;
    private readonly PdfVisualIngestionOptions _options;

    public PdfVisualIngestionRouter(
        IVisualPageAnalyzer? visualAnalyzer = null,
        PdfVisualIngestionOptions? options = null)
    {
        _visualAnalyzer = visualAnalyzer;
        _options = options ?? new PdfVisualIngestionOptions();
    }

    public async Task<PdfPageIngestionResult> RoutePageAsync(
        PdfPageIngestionInput page,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(page);

        string text = page.ExtractedText?.Trim() ?? string.Empty;
        bool sparseText = text.Length < _options.MinTextCharacters;
        bool needsVisual = page.RequiresImageInput || sparseText;

        if (!needsVisual)
            return new PdfPageIngestionResult(page.PageNumber, text, UsedVisualAnalyzer: false, "text-sufficient");

        if (_visualAnalyzer is null)
            return new PdfPageIngestionResult(page.PageNumber, text, UsedVisualAnalyzer: false, "visual-analyzer-unavailable");

        if (page.RenderedImageBytes is null || page.RenderedImageBytes.Length == 0)
            return new PdfPageIngestionResult(page.PageNumber, text, UsedVisualAnalyzer: false, "visual-image-missing");

        string visualText = (await _visualAnalyzer.AnalyzePageAsync(
            page.PageNumber,
            page.RenderedImageBytes,
            page.ImageMimeType,
            cancellationToken).ConfigureAwait(false))?.Trim() ?? string.Empty;

        string combined = _options.CombineTextAndVisualOutput && text.Length > 0 && visualText.Length > 0
            ? $"{text}\n\n{visualText}"
            : (visualText.Length > 0 ? visualText : text);

        string reason = page.RequiresImageInput ? "requires-image-input" : "sparse-text";
        return new PdfPageIngestionResult(page.PageNumber, combined, UsedVisualAnalyzer: true, reason);
    }

    public async Task<IReadOnlyList<PdfPageIngestionResult>> RouteDocumentAsync(
        IEnumerable<PdfPageIngestionInput> pages,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(pages);
        var results = new List<PdfPageIngestionResult>();
        foreach (PdfPageIngestionInput page in pages)
            results.Add(await RoutePageAsync(page, cancellationToken).ConfigureAwait(false));
        return results;
    }
}
