namespace Glacier.Rag.Tests;

using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Bundle.Budgeting;
using Glacier.Rag.Engine;
using Xunit;

public sealed class MdlInformationGainRerankerTests
{
    [Fact]
    public void GraphRagEngine_EnableMdlReranking_RetainsStrictlyMoreUniqueFactsThanNaiveTopK()
    {
        using var engine = new GraphRagEngine();

        // 5 near-duplicate overlapping docs repeating the exact same fact #1 about HelsinkiCluster
        for (int i = 0; i < 5; i++)
        {
            engine.IndexDocument(
                $"dup-{i}",
                $"HelsinkiCluster architecture overview (mirror #{i}): HelsinkiCluster uses TLS_CIPHER_CHACHA20 for ingress transport security on port 8443.");
        }

        // 2 distinct complementary docs about HelsinkiCluster with unique facts #2 and #3
        engine.IndexDocument(
            "fact-wal",
            "HelsinkiCluster storage durability policy: WAL_RETENTION_14D enforces 14-day write-ahead log archival with BLAKE3 checksums.");
        engine.IndexDocument(
            "fact-pqc",
            "HelsinkiCluster cryptographic vault spec: PQC_ML_KEM_768 seals cold snapshots inside GlacierEnvelope containers.");

        const string query = "HelsinkiCluster architecture security transport TLS_CIPHER_CHACHA20";
        string[] uniqueFactMarkers = ["TLS_CIPHER_CHACHA20", "WAL_RETENTION_14D", "PQC_ML_KEM_768"];

        // Naive TopK = 3 packs 3 near-duplicates of TLS_CIPHER_CHACHA20
        HybridRetrievalResult naive = engine.Retrieve(query, new RagOptions
        {
            TopK = 3,
            EnableMdlReranking = false
        });

        // MDL Reranking TopK = 3 deduplicates the near-duplicate cluster and pulls in all 3 unique facts!
        HybridRetrievalResult mdl = engine.Retrieve(query, new RagOptions
        {
            TopK = 3,
            EnableMdlReranking = true,
            MinMdlCompressionGainRatio = 0.40
        });

        int naiveUniqueFacts = CountUniqueMarkers(naive.ScoredChunks!, uniqueFactMarkers);
        int mdlUniqueFacts = CountUniqueMarkers(mdl.ScoredChunks!, uniqueFactMarkers);

        Assert.Equal(3, mdl.ScoredChunks!.Count);
        Assert.Equal(3, mdlUniqueFacts);
        Assert.True(mdlUniqueFacts > naiveUniqueFacts,
            $"Expected MDL reranking ({mdlUniqueFacts} unique facts) > naive TopK ({naiveUniqueFacts} unique facts)");
        Assert.Contains("TLS_CIPHER_CHACHA20", mdl.SynthesizedContext);
        Assert.Contains("WAL_RETENTION_14D", mdl.SynthesizedContext);
        Assert.Contains("PQC_ML_KEM_768", mdl.SynthesizedContext);
    }

    [Fact]
    public void RerankByInformationGain_SubThresholdDuplicateDoesNotBlockLowerRelevanceNovelChunk()
    {
        var candidates = new List<HybridGraphScorer.ScoredChunk>
        {
            new("c1", "Core invariant: PostOnly Maker orders pay 0% fee on Polymarket CLOB.", 0.99f, 0.90f, 0.95f, []),
            new("c2-dup", "Core invariant: PostOnly Maker orders pay 0% fee on Polymarket CLOB.", 0.98f, 0.89f, 0.94f, []),
            new("c3-novel", "Alerting daemon polls :8080/api/metrics and dispatches Windows 11 hero toasts.", 0.65f, 0.40f, 0.55f, [])
        };

        IReadOnlyList<MdlRankedChunk> ranked = MdlInformationGainReranker.RerankByInformationGain(
            candidates,
            topK: 2,
            minCompressionGainRatio: 0.45);

        Assert.Equal(2, ranked.Count);
        Assert.Equal("c1", ranked[0].Chunk.ChunkId);
        Assert.Equal("c3-novel", ranked[1].Chunk.ChunkId);
        Assert.True(ranked[1].CompressionGainRatio >= 0.45);
    }

    [Fact]
    public void RerankByInformationGain_HandlesCustomScorerNonFiniteAndEdgeInputsSafely()
    {
        Assert.Empty(MdlInformationGainReranker.RerankByInformationGain([], topK: 3));

        var chunk = new HybridGraphScorer.ScoredChunk("c1", "Some text payload", 0.9f, 0.5f, 0.8f, []);
        Assert.Empty(MdlInformationGainReranker.RerankByInformationGain([chunk], topK: 0));

        // Non-finite custom scorer should not throw or produce NaN scores
        var nanScorer = new NonFiniteScorer();
        IReadOnlyList<MdlRankedChunk> ranked = MdlInformationGainReranker.RerankByInformationGain(
            [chunk],
            topK: 1,
            scorer: nanScorer);

        Assert.Single(ranked);
        Assert.True(double.IsFinite(ranked[0].MdlScore));
        Assert.True(double.IsFinite(ranked[0].CompressionGainRatio));
    }

    private static int CountUniqueMarkers(IReadOnlyList<HybridGraphScorer.ScoredChunk> chunks, string[] markers)
    {
        int count = 0;
        foreach (string marker in markers)
        {
            if (chunks.Any(c => c.Content.Contains(marker, StringComparison.Ordinal)))
            {
                count++;
            }
        }
        return count;
    }

    private sealed class NonFiniteScorer : ITokenSurprisalScorer
    {
        public double ScoreSurprisalBits(ReadOnlySpan<char> text, ReadOnlySpan<char> context = default) =>
            context.IsEmpty ? double.PositiveInfinity : double.NaN;

        public IReadOnlyList<ScoredTextSpan> ScoreSpans(string text, ReadOnlySpan<char> context = default) =>
            [new ScoredTextSpan(0, text.Length, double.NaN, double.PositiveInfinity)];
    }
}
