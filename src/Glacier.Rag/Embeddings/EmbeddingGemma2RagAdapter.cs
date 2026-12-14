namespace Glacier.Rag.Embeddings;

using System;
using System.Collections.Generic;
using Glacier.Inference.Embedding;

/// <summary>
/// Zero-new-dependency <see cref="IMultimodalEmbeddingModel"/> adapter wrapping
/// <see cref="EmbeddingGemma2Model"/> (from <c>Glacier.Inference</c>) with Matryoshka truncation
/// (<c>768 | 512 | 256 | 128</c>) and L2 re-normalization for unified Text, Image, Audio, and Video GraphRAG.
/// </summary>
public sealed class EmbeddingGemma2RagAdapter : IMultimodalEmbeddingModel
{
    private static readonly int[] s_supportedDimensions = [768, 512, 256, 128];

    private readonly EmbeddingGemma2Model _model;
    private readonly int _dimensions;
    private readonly bool _ownsModel;
    private readonly string? _textTaskPrefix;
    private bool _disposed;

    public int Dimensions => _dimensions;
    public bool SupportsImages => _model.SupportsImages;
    public bool SupportsAudio => _model.SupportsAudio;
    public bool SupportsVideo => _model.SupportsImages;
    public IReadOnlyList<int> SupportedDimensions => s_supportedDimensions;
    public EmbeddingGemma2Model InnerModel => _model;

    public EmbeddingGemma2RagAdapter(
        EmbeddingGemma2Model model,
        int dimensions = 768,
        bool ownsModel = true,
        string? textTaskPrefix = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (dimensions <= 0 || dimensions > model.EmbeddingDimension)
        {
            throw new ArgumentOutOfRangeException(
                nameof(dimensions),
                $"Matryoshka dimensions ({dimensions}) must be in [1, {model.EmbeddingDimension}].");
        }

        _model = model;
        _dimensions = dimensions;
        _ownsModel = ownsModel;
        _textTaskPrefix = textTaskPrefix;
    }

    /// <summary>
    /// Loads an <see cref="EmbeddingGemma2Model"/> GGUF file and optionally attaches its multimodal
    /// vision/audio projector (<c>mmproj-embeddinggemma-2-*.gguf</c>).
    /// </summary>
    public static EmbeddingGemma2RagAdapter Load(
        string modelPath,
        string? mmprojPath = null,
        int dimensions = 768,
        EmbeddingGemma2Options? options = null,
        string? textTaskPrefix = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        EmbeddingGemma2Model model = EmbeddingGemma2Model.Load(modelPath, options);
        try
        {
            if (!string.IsNullOrWhiteSpace(mmprojPath))
            {
                model.AttachMultimodalProjector(mmprojPath);
            }
            return new EmbeddingGemma2RagAdapter(model, dimensions, ownsModel: true, textTaskPrefix: textTaskPrefix);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    public void GenerateEmbedding(ReadOnlySpan<char> text, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDestination(destination);

        string input = string.IsNullOrEmpty(_textTaskPrefix)
            ? text.ToString()
            : string.Concat(_textTaskPrefix, text);

        _model.Embed(input, destination.Slice(0, _dimensions));
    }

    public void GenerateImageEmbedding(ReadOnlySpan<byte> rgbPixels, int width, int height, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDestination(destination);

        float[] embedding = _model.EmbedImage(rgbPixels, width, height, _dimensions);
        embedding.AsSpan(0, _dimensions).CopyTo(destination);
    }

    public void GenerateAudioEmbedding(ReadOnlySpan<float> pcm16kMono, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDestination(destination);

        float[] embedding = _model.EmbedAudio(pcm16kMono, _dimensions);
        embedding.AsSpan(0, _dimensions).CopyTo(destination);
    }

    public void GenerateVideoEmbedding(IReadOnlyList<byte[]> framesRgb, int width, int height, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDestination(destination);

        float[] embedding = _model.EmbedVideo(framesRgb, width, height, _dimensions);
        embedding.AsSpan(0, _dimensions).CopyTo(destination);
    }

    /// <summary>
    /// Truncates a full-dimensional Matryoshka vector to <paramref name="destination"/> length
    /// and L2-renormalizes it in place.
    /// </summary>
    public static void TruncateAndRenormalize(ReadOnlySpan<float> fullVector, Span<float> destination)
    {
        if (destination.IsEmpty || destination.Length > fullVector.Length)
            throw new ArgumentOutOfRangeException(nameof(destination), $"Target Matryoshka dimension must be in [1, {fullVector.Length}].");

        double normSq = 0.0;
        for (int i = 0; i < destination.Length; i++)
        {
            float v = fullVector[i];
            destination[i] = v;
            normSq += (double)v * v;
        }

        if (normSq > 1e-12)
        {
            float inv = (float)(1.0 / Math.Sqrt(normSq));
            for (int i = 0; i < destination.Length; i++)
                destination[i] *= inv;
        }
    }

    private void ValidateDestination(Span<float> destination)
    {
        if (destination.Length < _dimensions)
            throw new ArgumentException($"Destination length ({destination.Length}) < configured Matryoshka dimensions ({_dimensions}).", nameof(destination));
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsModel)
        {
            _model.Dispose();
        }
    }
}
