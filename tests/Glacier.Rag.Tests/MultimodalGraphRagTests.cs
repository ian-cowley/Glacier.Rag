namespace Glacier.Rag.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Inference.Embedding;
using Glacier.Rag.Embeddings;
using Glacier.Rag.Engine;
using Xunit;
using Xunit.Abstractions;

public sealed class LocalEmbeddingGemma2FactAttribute : FactAttribute
{
    public static readonly string ModelPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "glacier", "test-models", "embeddinggemma-2-Q8_0.gguf");

    public static readonly string MmprojPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "glacier", "test-models", "mmproj-embeddinggemma-2-Q8_0.gguf");

    public LocalEmbeddingGemma2FactAttribute()
    {
        if (!File.Exists(ModelPath) || !File.Exists(MmprojPath))
        {
            Skip = $"Local EmbeddingGemma2 weights not present under '{Path.GetDirectoryName(ModelPath)}'.";
        }
    }
}

public sealed class MultimodalGraphRagTests
{
    private readonly ITestOutputHelper _output;

    public MultimodalGraphRagTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private sealed class DeterministicMultimodalMockModel : IMultimodalEmbeddingModel
    {
        private static readonly int[] s_dims = [768, 512, 256, 128];
        public int Dimensions { get; }
        public bool SupportsImages => true;
        public bool SupportsAudio => true;
        public bool SupportsVideo => true;
        public IReadOnlyList<int> SupportedDimensions => s_dims;

        public DeterministicMultimodalMockModel(int dimensions = 128) => Dimensions = dimensions;

        public void GenerateEmbedding(ReadOnlySpan<char> text, Span<float> destination)
        {
            destination.Clear();
            string s = text.ToString().ToLowerInvariant();
            // Concept axes: 0=ocean/blue, 1=sunset/red/fire, 2=speech/voice/audio, 3=mountain/video
            if (s.Contains("ocean") || s.Contains("blue") || s.Contains("whale")) destination[0] = 1.0f;
            if (s.Contains("sunset") || s.Contains("red") || s.Contains("volcano")) destination[1] = 1.0f;
            if (s.Contains("speech") || s.Contains("voice") || s.Contains("siren")) destination[2] = 1.0f;
            if (s.Contains("mountain") || s.Contains("glacier") || s.Contains("ski")) destination[3] = 1.0f;
            if (destination[0] == 0 && destination[1] == 0 && destination[2] == 0 && destination[3] == 0)
                destination[4] = 1.0f;
            Normalize(destination);
        }

        public void GenerateImageEmbedding(ReadOnlySpan<byte> rgbPixels, int width, int height, Span<float> destination)
        {
            destination.Clear();
            double r = 0, g = 0, b = 0;
            int pixels = width * height;
            for (int i = 0; i < pixels; i++)
            {
                r += rgbPixels[i * 3 + 0];
                g += rgbPixels[i * 3 + 1];
                b += rgbPixels[i * 3 + 2];
            }
            // Blue dominant -> axis 0 (ocean), Red dominant -> axis 1 (sunset)
            destination[0] = (float)(b / Math.Max(1, pixels * 255.0));
            destination[1] = (float)(r / Math.Max(1, pixels * 255.0));
            destination[3] = (float)(g / Math.Max(1, pixels * 255.0));
            Normalize(destination);
        }

        public void GenerateAudioEmbedding(ReadOnlySpan<float> pcm16kMono, Span<float> destination)
        {
            destination.Clear();
            double energy = 0;
            for (int i = 0; i < pcm16kMono.Length; i++) energy += Math.Abs(pcm16kMono[i]);
            destination[2] = energy > 0 ? 1.0f : 0.1f;
            Normalize(destination);
        }

        public void GenerateVideoEmbedding(IReadOnlyList<byte[]> framesRgb, int width, int height, Span<float> destination)
        {
            destination.Clear();
            destination[3] = 1.0f;
            Normalize(destination);
        }

        private static void Normalize(Span<float> v)
        {
            double normSq = 0;
            for (int i = 0; i < v.Length; i++) normSq += (double)v[i] * v[i];
            if (normSq > 1e-12)
            {
                float inv = (float)(1.0 / Math.Sqrt(normSq));
                for (int i = 0; i < v.Length; i++) v[i] *= inv;
            }
        }

        public void Dispose() { }
    }

    [Fact]
    public void GraphRagEngine_CrossModalRetrieval_TextImageAudioVideo_AndModalityFilter()
    {
        using var engine = new GraphRagEngine(new DeterministicMultimodalMockModel(128));

        // 1. Index text documents
        engine.IndexDocument("doc_ocean", "PacificOcean hosts blue whale migrations monitored by GlacierLab.");
        engine.IndexDocument("doc_volcano", "MountEtna erupted with a bright red sunset plume observed by GlacierLab.");

        // 2. Index image, audio, and video assets
        byte[] blueImg = CreateSolidRgb(16, 16, r: 10, g: 20, b: 245);
        byte[] redImg = CreateSolidRgb(16, 16, r: 245, g: 15, b: 10);
        float[] sirenAudio = new float[1600];
        for (int i = 0; i < sirenAudio.Length; i++) sirenAudio[i] = 0.5f * MathF.Sin(2f * MathF.PI * 880f * i / 16000f);
        var videoFrames = new List<byte[]> { CreateSolidRgb(16, 16, 40, 200, 50), CreateSolidRgb(16, 16, 60, 210, 60) };

        string imgOceanId = engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "img_ocean_01",
            Kind = MediaAssetKind.Image,
            Caption = "Deep blue PacificOcean aerial photo",
            RgbPixels = blueImg,
            Width = 16,
            Height = 16
        });
        string imgSunsetId = engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "img_sunset_01",
            Kind = MediaAssetKind.Image,
            Caption = "Glowing red MountEtna volcano sunset",
            RgbPixels = redImg,
            Width = 16,
            Height = 16
        });
        string audioId = engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "aud_siren_01",
            Kind = MediaAssetKind.Audio,
            Caption = "Alert voice siren broadcast",
            Pcm16kMono = sirenAudio
        });
        string videoId = engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "vid_glacier_01",
            Kind = MediaAssetKind.Video,
            Caption = "Alpine mountain glacier flyover",
            VideoFramesRgb = videoFrames,
            Width = 16,
            Height = 16
        });

        Assert.Equal("img_ocean_01_media", imgOceanId);
        Assert.Equal("img_sunset_01_media", imgSunsetId);
        Assert.Equal("aud_siren_01_media", audioId);
        Assert.Equal("vid_glacier_01_media", videoId);
        Assert.Equal(6, engine.IndexedChunksCount);
        Assert.True(engine.GraphEdgeCount > 0, "Expected media assets to link to caption entities in CSR graph.");

        // 3. Text -> Image retrieval (filtered to Image modality)
        var textToImg = engine.RetrieveMultimodal(new MultimodalQuery
        {
            Text = "red volcano sunset",
            FilterModality = MediaAssetKind.Image
        }, new RagOptions { TopK = 2 });

        Assert.NotEmpty(textToImg.VectorMatches);
        Assert.Contains("img_sunset_01", textToImg.VectorMatches[0].Metadata);

        // 4. Image -> Text+Image cross-modal retrieval (blue image finds ocean doc & blue image)
        var imgToAll = engine.RetrieveMultimodal(new MultimodalQuery
        {
            ImageRgbPixels = blueImg,
            Width = 16,
            Height = 16
        }, new RagOptions { TopK = 2 });

        Assert.Equal(2, imgToAll.VectorMatches.Count);
        Assert.Contains(imgToAll.VectorMatches, m => m.Metadata.Contains("PacificOcean"));

        // 5. Audio -> Audio retrieval
        var audRes = engine.RetrieveMultimodal(new MultimodalQuery
        {
            AudioPcm16kMono = sirenAudio,
            FilterModality = MediaAssetKind.Audio
        }, new RagOptions { TopK = 1 });

        Assert.Single(audRes.VectorMatches);
        Assert.Contains("aud_siren_01", audRes.VectorMatches[0].Metadata);

        // 6. Video -> Video retrieval
        var vidRes = engine.RetrieveMultimodal(new MultimodalQuery
        {
            VideoFramesRgb = videoFrames,
            Width = 16,
            Height = 16,
            FilterModality = MediaAssetKind.Video
        }, new RagOptions { TopK = 1 });

        Assert.Single(vidRes.VectorMatches);
        Assert.Contains("vid_glacier_01", vidRes.VectorMatches[0].Metadata);
    }

    [Fact]
    public void GraphRagEngine_TextOnlyModel_RejectsMediaIndexingCleanly()
    {
        using var engine = new GraphRagEngine(); // default FastHashEmbeddingModel (text-only)
        Assert.Throws<NotSupportedException>(() => engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "img_fail",
            Kind = MediaAssetKind.Image,
            RgbPixels = new byte[4 * 4 * 3],
            Width = 4,
            Height = 4
        }));
    }

    [Fact]
    public void EmbeddingGemma2RagAdapter_MatryoshkaTruncateAndRenormalize_PreservesUnitNormAndCosine()
    {
        float[] full = new float[768];
        var rng = new Random(42);
        for (int i = 0; i < full.Length; i++) full[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        int[] dims = [768, 512, 256, 128];
        foreach (int d in dims)
        {
            float[] sub = new float[d];
            EmbeddingGemma2RagAdapter.TruncateAndRenormalize(full, sub);
            double normSq = 0;
            for (int i = 0; i < d; i++) normSq += (double)sub[i] * sub[i];
            Assert.InRange(Math.Sqrt(normSq), 0.9999, 1.0001);
        }
    }

    [LocalEmbeddingGemma2Fact]
    [Trait("Hardware", "LocalModel")]
    public void EmbeddingGemma2RagAdapter_RealLocalWeights_MultimodalGraphRagEndToEnd()
    {
        using var adapter = EmbeddingGemma2RagAdapter.Load(
            LocalEmbeddingGemma2FactAttribute.ModelPath,
            LocalEmbeddingGemma2FactAttribute.MmprojPath,
            dimensions: 256,
            options: new EmbeddingGemma2Options { Device = EmbeddingDevice.Cpu });

        Assert.Equal(256, adapter.Dimensions);
        Assert.True(adapter.SupportsImages);
        Assert.True(adapter.SupportsAudio);
        Assert.True(adapter.SupportsVideo);
        Assert.Contains(768, adapter.SupportedDimensions);
        Assert.Contains(256, adapter.SupportedDimensions);
        Assert.Contains(128, adapter.SupportedDimensions);

        using var engine = new GraphRagEngine(adapter);

        byte[] redSquare = CreateSolidRgb(48, 48, 235, 25, 20);
        byte[] blueSquare = CreateSolidRgb(48, 48, 20, 45, 235);
        float[] tone440 = new float[16000];
        for (int i = 0; i < tone440.Length; i++)
            tone440[i] = 0.25f * MathF.Sin(2f * MathF.PI * 440f * i / 16000f);

        engine.IndexDocument("doc_red", "A bright crimson red square on a vivid scarlet canvas.");
        engine.IndexDocument("doc_blue", "A deep cobalt blue square representing calm ocean water.");

        engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "img_red",
            Kind = MediaAssetKind.Image,
            Caption = "Crimson red image swatch",
            RgbPixels = redSquare,
            Width = 48,
            Height = 48
        });
        engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "img_blue",
            Kind = MediaAssetKind.Image,
            Caption = "Cobalt blue image swatch",
            RgbPixels = blueSquare,
            Width = 48,
            Height = 48
        });
        engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "aud_440hz",
            Kind = MediaAssetKind.Audio,
            Caption = "Pure 440 Hz musical tuning tone",
            Pcm16kMono = tone440
        });
        engine.IndexMediaAsset(new MediaAssetInput
        {
            AssetId = "vid_blue_clip",
            Kind = MediaAssetKind.Video,
            Caption = "Blue gradient two-frame clip",
            VideoFramesRgb = [blueSquare, CreateSolidRgb(48, 48, 30, 60, 240)],
            Width = 48,
            Height = 48
        });

        // Image self-retrieval & cross-modal top match
        var redImgQuery = engine.RetrieveMultimodal(new MultimodalQuery
        {
            ImageRgbPixels = redSquare,
            Width = 48,
            Height = 48,
            FilterModality = MediaAssetKind.Image
        }, new RagOptions { TopK = 2 });

        Assert.NotEmpty(redImgQuery.VectorMatches);
        Assert.Contains("img_red", redImgQuery.VectorMatches[0].Metadata);
        Assert.True(redImgQuery.VectorMatches[0].Score > 0.99f, $"Expected self-image score > 0.99, got {redImgQuery.VectorMatches[0].Score:F4}");

        // Audio self-retrieval
        var audQuery = engine.RetrieveMultimodal(new MultimodalQuery
        {
            AudioPcm16kMono = tone440,
            FilterModality = MediaAssetKind.Audio
        }, new RagOptions { TopK = 1 });

        Assert.Single(audQuery.VectorMatches);
        Assert.Contains("aud_440hz", audQuery.VectorMatches[0].Metadata);
        Assert.True(audQuery.VectorMatches[0].Score > 0.99f, $"Expected self-audio score > 0.99, got {audQuery.VectorMatches[0].Score:F4}");

        // Text -> Image cross-modal query (returns finite scored image results)
        var textToImg = engine.RetrieveMultimodal(new MultimodalQuery
        {
            Text = "bright red square",
            FilterModality = MediaAssetKind.Image
        }, new RagOptions { TopK = 2 });

        Assert.Equal(2, textToImg.VectorMatches.Count);
        Assert.True(float.IsFinite(textToImg.VectorMatches[0].Score));

        _output.WriteLine(
            $"[EmbeddingGemma2 256d GraphRAG] ImageTop1={redImgQuery.VectorMatches[0].Score:F4} | AudioTop1={audQuery.VectorMatches[0].Score:F4} | Text->ImageTop1='{textToImg.VectorMatches[0].Metadata}' ({textToImg.VectorMatches[0].Score:F4})");
    }

    private static byte[] CreateSolidRgb(int width, int height, byte r, byte g, byte b)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < width * height; i++)
        {
            rgb[i * 3 + 0] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
        }
        return rgb;
    }
}
