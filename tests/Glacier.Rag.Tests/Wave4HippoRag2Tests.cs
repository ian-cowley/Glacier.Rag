namespace Glacier.Rag.Tests;

using System;
using System.Collections.Generic;
using Glacier.Rag.Engine;
using Glacier.Vector.Index;
using Xunit;

public sealed class Wave4HippoRag2Tests
{
    [Fact]
    public void FilterRelevantTriples_PrunesIrrelevantAndAppliesVerifier()
    {
        var queryEntities = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "AlphaService" };
        var triples = new List<GraphRelation>
        {
            new() { Source = "AlphaService", Relation = "depends_on", Target = "BetaCache" },
            new() { Source = "UnrelatedNode", Relation = "uses", Target = "RandomDb" },
            new() { Source = "AlphaService", Relation = "blocked_rel", Target = "GammaQueue" }
        };

        var filtered = HippoRag2PassageScorer.FilterRelevantTriples(
            "AlphaService latency cache",
            queryEntities,
            triples,
            maxTriples: 10,
            minRelevanceScore: 0.2f,
            tripleVerifier: (_, rel, _) => rel != "blocked_rel");

        Assert.Single(filtered);
        Assert.Equal("BetaCache", filtered[0].Target);
    }

    [Fact]
    public void ScoreWithPassageNodePpr_FindsMultiHopPassageNode()
    {
        var queryEntities = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "AlphaService" };
        var filteredTriples = new List<GraphRelation>
        {
            new() { Source = "AlphaService", Relation = "depends_on", Target = "BetaCache" }
        };
        var chunkEntities = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase)
        {
            ["c1"] = ["AlphaService"],
            ["c2"] = ["BetaCache"],
            ["c3"] = ["IsolatedTopic"]
        };
        var chunkContent = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["c1"] = "AlphaService handles incoming requests.",
            ["c2"] = "BetaCache provides sub-millisecond reads.",
            ["c3"] = "Unrelated archive document."
        };
        var vectorMatches = new[]
        {
            new SearchResult(1, 0.9f, "c1"),
            new SearchResult(2, 0.05f, "c3")
        };

        var ranked = HippoRag2PassageScorer.ScoreWithPassageNodePpr(
            vectorMatches,
            queryEntities,
            filteredTriples,
            chunkEntities,
            chunkContent,
            maxResults: 3);

        Assert.Equal(3, ranked.Count);
        Assert.Equal("c1", ranked[0].ChunkId);
        Assert.True(ranked[1].ChunkId == "c2" && ranked[1].GraphScore > ranked[2].GraphScore);
    }

    [Fact]
    public void GraphRagEngine_RetrieveHippoRag2_ReturnsGroundedContext()
    {
        using var engine = new GraphRagEngine();
        engine.IndexDocument("doc1", "AlphaService connects to BetaCache for fast session lookup.");
        engine.IndexDocument("doc2", "BetaCache replicates snapshots to GammaStore every minute.");
        engine.IndexDocument("doc3", "Quantum gardening tips for indoor tomatoes.");

        var result = engine.RetrieveHippoRag2("How does AlphaService connect to BetaCache?", new RagOptions { TopK = 2 });

        Assert.NotNull(result.ScoredChunks);
        Assert.NotEmpty(result.ScoredChunks!);
        Assert.Contains("HippoRAG2 PPR", result.SynthesizedContext);
    }
}
