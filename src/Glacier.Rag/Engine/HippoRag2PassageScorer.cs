namespace Glacier.Rag.Engine;

using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Graph.Kernels;
using Glacier.Vector.Index;

/// <summary>
/// HippoRAG 2 retrieval components:
/// (1) recognition-memory triple filtering that prunes irrelevant graph triples before seeding PPR, and
/// (2) joint entity-and-passage-node Personalized PageRank over a bipartite CSR graph.
/// </summary>
public static class HippoRag2PassageScorer
{
    /// <summary>
    /// Filters extracted graph triples using a recognition-memory relevance score
    /// (query entity overlap + lexical token overlap) and optional verifier predicate.
    /// Returns up to <paramref name="maxTriples"/> triples ordered by descending relevance.
    /// </summary>
    public static List<GraphRelation> FilterRelevantTriples(
        string query,
        IReadOnlySet<string> queryEntities,
        IReadOnlyList<GraphRelation> candidateTriples,
        int maxTriples = 32,
        float minRelevanceScore = 0.05f,
        Func<string, string, string, bool>? tripleVerifier = null)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(queryEntities);
        ArgumentNullException.ThrowIfNull(candidateTriples);
        if (maxTriples <= 0 || candidateTriples.Count == 0)
            return [];

        var queryTokens = TokenizeQuery(query);
        var scored = new List<(GraphRelation Rel, float Score)>(candidateTriples.Count);

        for (int i = 0; i < candidateTriples.Count; i++)
        {
            GraphRelation rel = candidateTriples[i];
            if (tripleVerifier is not null && !tripleVerifier(rel.Source, rel.Relation, rel.Target))
                continue;

            float score = 0f;
            if (queryEntities.Contains(rel.Source)) score += 1.0f;
            if (queryEntities.Contains(rel.Target)) score += 1.0f;

            if (queryTokens.Count > 0)
            {
                int hits = CountTokenHits(rel.Source, queryTokens)
                         + CountTokenHits(rel.Relation, queryTokens)
                         + CountTokenHits(rel.Target, queryTokens);
                score += hits * (1.0f / queryTokens.Count);
            }

            if (score >= minRelevanceScore)
            {
                scored.Add((rel, score));
            }
        }

        scored.Sort(static (a, b) => b.Score.CompareTo(a.Score));
        int take = Math.Min(maxTriples, scored.Count);
        var result = new List<GraphRelation>(take);
        for (int i = 0; i < take; i++)
            result.Add(scored[i].Rel);
        return result;
    }

    /// <summary>
    /// Runs joint entity + passage-node Personalized PageRank over an undirected bipartite graph
    /// linking recognition-filtered entity triples and dense-scored passage nodes.
    /// Returns top-<paramref name="maxResults"/> scored chunks ordered by descending PPR probability mass.
    /// </summary>
    public static List<HybridGraphScorer.ScoredChunk> ScoreWithPassageNodePpr(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyList<GraphRelation> filteredTriples,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        int maxResults = 5,
        float alpha = 0.85f,
        int pprIterations = 20,
        float passageSeedWeight = 0.5f,
        float entitySeedWeight = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(vectorMatches);
        ArgumentNullException.ThrowIfNull(queryEntities);
        ArgumentNullException.ThrowIfNull(filteredTriples);
        ArgumentNullException.ThrowIfNull(chunkEntities);
        ArgumentNullException.ThrowIfNull(chunkContentById);
        if (maxResults <= 0 || (vectorMatches.Length == 0 && filteredTriples.Count == 0))
            return [];

        // Node IDs are 1-based for CsrKernels.PersonalizedPageRank.
        var nodeIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var passageIds = new List<string>();
        var passageNodeIds = new List<int>();
        var denseScoresByChunk = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase);

        int GetOrAddNode(string key)
        {
            if (nodeIndex.TryGetValue(key, out int existing))
                return existing;
            int id = nodeIndex.Count + 1;
            nodeIndex[key] = id;
            return id;
        }

        // Collect all adjacency pairs symmetrically.
        var edges = new List<(int U, int V, float W)>();
        void AddUndirected(int u, int v, float w)
        {
            if (u == v || !float.IsFinite(w) || w <= 0f) return;
            edges.Add((u, v, w));
            edges.Add((v, u, w));
        }

        // 1. Add filtered entity-entity triple edges.
        for (int i = 0; i < filteredTriples.Count; i++)
        {
            GraphRelation rel = filteredTriples[i];
            int u = GetOrAddNode("e:" + rel.Source);
            int v = GetOrAddNode("e:" + rel.Target);
            AddUndirected(u, v, 1.0f);
        }

        // 2. Register passage nodes from dense matches & any chunk referencing a filtered entity.
        var activeEntityNames = new HashSet<string>(queryEntities, StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < filteredTriples.Count; i++)
        {
            activeEntityNames.Add(filteredTriples[i].Source);
            activeEntityNames.Add(filteredTriples[i].Target);
        }

        var candidateChunkSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < vectorMatches.Length; i++)
        {
            string cid = vectorMatches[i].Metadata;
            if (string.IsNullOrEmpty(cid)) continue;
            float sim = float.IsFinite(vectorMatches[i].Score) ? Math.Max(0f, vectorMatches[i].Score) : 0f;
            denseScoresByChunk[cid] = Math.Max(denseScoresByChunk.GetValueOrDefault(cid), sim);
            candidateChunkSet.Add(cid);
        }

        foreach (var kv in chunkEntities)
        {
            if (candidateChunkSet.Contains(kv.Key)) continue;
            for (int i = 0; i < kv.Value.Count; i++)
            {
                if (activeEntityNames.Contains(kv.Value[i]))
                {
                    candidateChunkSet.Add(kv.Key);
                    break;
                }
            }
        }

        foreach (string cid in candidateChunkSet)
        {
            int pNode = GetOrAddNode("p:" + cid);
            passageIds.Add(cid);
            passageNodeIds.Add(pNode);

            if (chunkEntities.TryGetValue(cid, out var ents))
            {
                for (int i = 0; i < ents.Count; i++)
                {
                    int eNode = GetOrAddNode("e:" + ents[i]);
                    AddUndirected(pNode, eNode, 1.0f);
                }
            }
        }

        int nodeCount = nodeIndex.Count;
        if (nodeCount == 0 || passageIds.Count == 0)
            return [];

        // 3. Build 1-based CSR arrays.
        int[] counts = new int[nodeCount + 2];
        for (int i = 0; i < edges.Count; i++)
            counts[edges[i].U + 1]++;

        int[] rowOffsets = new int[nodeCount + 2];
        for (int u = 1; u <= nodeCount; u++)
            rowOffsets[u + 1] = rowOffsets[u] + counts[u + 1];

        int[] colIndices = new int[edges.Count];
        float[] edgeWeights = new float[edges.Count];
        int[] writePos = (int[])rowOffsets.Clone();
        for (int i = 0; i < edges.Count; i++)
        {
            var (u, v, w) = edges[i];
            int idx = writePos[u]++;
            colIndices[idx] = v;
            edgeWeights[idx] = w;
        }

        // 4. Construct joint entity + passage personalization seed vector.
        var seedIds = new List<int>();
        var seedWeights = new List<float>();

        if (entitySeedWeight > 0f && float.IsFinite(entitySeedWeight))
        {
            foreach (string ent in queryEntities)
            {
                if (nodeIndex.TryGetValue("e:" + ent, out int eNode))
                {
                    seedIds.Add(eNode);
                    seedWeights.Add(entitySeedWeight);
                }
            }
        }

        if (passageSeedWeight > 0f && float.IsFinite(passageSeedWeight))
        {
            for (int i = 0; i < passageIds.Count; i++)
            {
                if (denseScoresByChunk.TryGetValue(passageIds[i], out float sim) && sim > 0f)
                {
                    seedIds.Add(passageNodeIds[i]);
                    seedWeights.Add(passageSeedWeight * sim);
                }
            }
        }

        float[] pprScores = new float[nodeCount + 1];
        CsrKernels.PersonalizedPageRank(
            rowOffsets,
            colIndices,
            edgeWeights,
            nodeCount,
            seedIds.ToArray(),
            seedWeights.ToArray(),
            pprScores,
            alpha: Math.Clamp(float.IsFinite(alpha) ? alpha : 0.85f, 0f, 1f),
            maxIterations: Math.Max(0, pprIterations));

        // 5. Rank passage nodes jointly by PPR probability mass.
        var scored = new List<HybridGraphScorer.ScoredChunk>(passageIds.Count);
        for (int i = 0; i < passageIds.Count; i++)
        {
            string cid = passageIds[i];
            float ppr = pprScores[passageNodeIds[i]];
            float vecScore = denseScoresByChunk.GetValueOrDefault(cid);
            string content = chunkContentById.GetValueOrDefault(cid, string.Empty);
            scored.Add(new HybridGraphScorer.ScoredChunk(
                ChunkId: cid,
                Content: content,
                DenseScore: vecScore,
                GraphScore: ppr,
                HybridScore: ppr,
                RelevantRelations: filteredTriples));
        }

        scored.Sort(static (a, b) =>
        {
            int cmp = b.HybridScore.CompareTo(a.HybridScore);
            return cmp != 0 ? cmp : b.DenseScore.CompareTo(a.DenseScore);
        });

        if (scored.Count > maxResults)
            scored.RemoveRange(maxResults, scored.Count - maxResults);
        return scored;
    }

    private static HashSet<string> TokenizeQuery(string query)
    {
        var tokens = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        int start = -1;
        for (int i = 0; i <= query.Length; i++)
        {
            bool isWord = i < query.Length && (char.IsLetterOrDigit(query[i]) || query[i] == '_');
            if (isWord && start < 0) start = i;
            else if (!isWord && start >= 0)
            {
                if (i - start >= 3)
                    tokens.Add(query[start..i]);
                start = -1;
            }
        }
        return tokens;
    }

    private static int CountTokenHits(string text, HashSet<string> queryTokens)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        int hits = 0;
        foreach (string tok in queryTokens)
        {
            if (text.Contains(tok, StringComparison.OrdinalIgnoreCase))
                hits++;
        }
        return hits;
    }
}
