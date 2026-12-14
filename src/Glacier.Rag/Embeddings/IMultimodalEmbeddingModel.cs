namespace Glacier.Rag.Embeddings;

using System;
using System.Collections.Generic;

/// <summary>
/// Multimodal embedding generator contract extending <see cref="IEmbeddingModel"/> with
/// unified-space image, 16 kHz mono audio, and multi-frame video embeddings alongside
/// Matryoshka dimension support for cross-modal Text &lt;-&gt; Image &lt;-&gt; Audio &lt;-&gt; Video GraphRAG.
/// </summary>
public interface IMultimodalEmbeddingModel : IEmbeddingModel
{
    /// <summary>True when image encoding is available on this model instance.</summary>
    bool SupportsImages { get; }

    /// <summary>True when 16 kHz mono audio encoding is available on this model instance.</summary>
    bool SupportsAudio { get; }

    /// <summary>True when multi-frame RGB video encoding is available on this model instance.</summary>
    bool SupportsVideo { get; }

    /// <summary>Supported output Matryoshka embedding dimensions (e.g. <c>[768, 512, 256, 128]</c>).</summary>
    IReadOnlyList<int> SupportedDimensions { get; }

    /// <summary>
    /// Computes an L2-normalized embedding vector for a 24-bit row-major RGB image into <paramref name="destination"/>.
    /// </summary>
    void GenerateImageEmbedding(ReadOnlySpan<byte> rgbPixels, int width, int height, Span<float> destination);

    /// <summary>
    /// Computes an L2-normalized embedding vector for 16 kHz mono FP32 PCM audio samples into <paramref name="destination"/>.
    /// </summary>
    void GenerateAudioEmbedding(ReadOnlySpan<float> pcm16kMono, Span<float> destination);

    /// <summary>
    /// Computes an L2-normalized embedding vector for a sequence of 24-bit RGB video frames into <paramref name="destination"/>.
    /// </summary>
    void GenerateVideoEmbedding(IReadOnlyList<byte[]> framesRgb, int width, int height, Span<float> destination);
}
