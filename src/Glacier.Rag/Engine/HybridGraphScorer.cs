namespace Glacier.Rag.Engine;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Graph.Kernels;
using Glacier.Graph.Storage;
using Glacier.Graph.Traversal;
using Glacier.Vector.Index;

/// <summary>
/// Authentic hybrid retrieval reranker evaluating dense vector similarity,
/// knowledge graph shortest-path hop proximity, and Reciprocal Rank Fusion (RRF)
/// across the union of dense vector matches and graph-expanded candidate chunks.
/// </summary>
public static class HybridGraphScorer
{
    public readonly record struct ScoredChunk(
        string ChunkId,
        string Content,
        float DenseScore,
        float GraphScore,
        float HybridScore,
        IReadOnlyList<GraphRelation> RelevantRelations);

    private struct CandidateSlot
    {
        public string ChunkId;
        public int DenseRank;
        public float DenseScore;
        public float GraphScore;
        public int GraphRank;
        public float HybridScore;
    }

    public static List<ScoredChunk> ScoreAndRerank(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        GraphStore graphStore,
        GraphSearch graphSearch,
        float denseWeight = 0.5f,
        int kSmoothing = 60,
        IReadOnlyCollection<string>? graphCandidateIds = null,
        int maxResults = 0)
    {
        int extraCount = graphCandidateIds?.Count ?? 0;
        if (vectorMatches.Length == 0 && extraCount == 0)
            return [];

        var candidateIds = new List<string>(vectorMatches.Length + extraCount);
        var seenCandidates = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        // 1. Compute Dense Ranks & Scores
        var denseRanks = new Dictionary<string, int>(vectorMatches.Length, StringComparer.OrdinalIgnoreCase);
        var denseScores = new Dictionary<string, float>(vectorMatches.Length, StringComparer.OrdinalIgnoreCase);

        for (int r = 0; r < vectorMatches.Length; r++)
        {
            string id = vectorMatches[r].Metadata ?? string.Empty;
            if (string.IsNullOrEmpty(id)) continue;

            if (seenCandidates.Add(id))
            {
                candidateIds.Add(id);
                denseRanks[id] = r + 1;
                denseScores[id] = vectorMatches[r].Score;
            }
        }

        if (graphCandidateIds != null)
        {
            foreach (var gId in graphCandidateIds)
            {
                if (!string.IsNullOrEmpty(gId) && seenCandidates.Add(gId))
                {
                    candidateIds.Add(gId);
                }
            }
        }

        if (candidateIds.Count == 0)
            return [];

        // 2. Resolve Query Entities to exact GraphStore node IDs (Ordinal first, OrdinalIgnoreCase fallback)
        var resolvedQueryEntities = new HashSet<string>(StringComparer.Ordinal);
        if (queryEntities.Count > 0)
        {
            List<string>? unresolvedQueryEntities = null;
            foreach (var qEnt in queryEntities)
            {
                if (graphStore.TryGetInternalId(qEnt, out _))
                {
                    resolvedQueryEntities.Add(qEnt);
                }
                else
                {
                    unresolvedQueryEntities ??= new List<string>();
                    unresolvedQueryEntities.Add(qEnt);
                }
            }

            if (unresolvedQueryEntities != null && graphStore.NodeCount > 0)
            {
                bool[] matched = new bool[unresolvedQueryEntities.Count];
                using (graphStore.AcquireReadLock())
                {
                    int nodeCount = graphStore.NodeCount;
                    for (int i = 1; i <= nodeCount; i++)
                    {
                        string extId = graphStore.GetExternalId(i);
                        if (string.IsNullOrEmpty(extId)) continue;
                        for (int u = 0; u < unresolvedQueryEntities.Count; u++)
                        {
                            if (extId.Equals(unresolvedQueryEntities[u], StringComparison.OrdinalIgnoreCase))
                            {
                                resolvedQueryEntities.Add(extId);
                                matched[u] = true;
                            }
                        }
                    }
                }

                for (int u = 0; u < unresolvedQueryEntities.Count; u++)
                {
                    if (!matched[u])
                    {
                        resolvedQueryEntities.Add(unresolvedQueryEntities[u]);
                    }
                }
            }
            else if (unresolvedQueryEntities != null)
            {
                for (int u = 0; u < unresolvedQueryEntities.Count; u++)
                {
                    resolvedQueryEntities.Add(unresolvedQueryEntities[u]);
                }
            }
        }

        // 2b. Compute Graph Relevance Scores for every candidate chunk (dense union graph-expanded)
        var graphScores = new Dictionary<string, (float Score, List<GraphRelation> Relations)>(candidateIds.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var candidateId in candidateIds)
        {
            if (!chunkEntities.TryGetValue(candidateId, out var ents) || resolvedQueryEntities.Count == 0)
            {
                graphScores[candidateId] = (0f, []);
                continue;
            }

            float gScore = 0f;
            var rels = new List<GraphRelation>();

            foreach (var qEnt in resolvedQueryEntities)
            {
                foreach (var dEnt in ents)
                {
                    if (qEnt.Equals(dEnt, StringComparison.OrdinalIgnoreCase))
                    {
                        gScore += 1.0f;
                        continue;
                    }

                    var path = graphSearch.FindShortestPath(qEnt, dEnt);
                    if (path.Count <= 1)
                    {
                        path = graphSearch.FindShortestPath(dEnt, qEnt);
                    }

                    if (path.Count > 1 && path.Count <= 4)
                    {
                        int hops = path.Count - 1;
                        gScore += 1.0f / (1.0f + hops);
                        rels.Add(new GraphRelation
                        {
                            Source = qEnt,
                            Target = dEnt,
                            Relation = $"PATH_{hops}_HOPS"
                        });
                    }
                }
            }

            graphScores[candidateId] = (gScore, rels);
        }

        // 3. Compute Graph Ranks (chunks with 0 graph score share worst rank = candidateIds.Count + 1)
        var sortedByGraph = new List<KeyValuePair<string, (float Score, List<GraphRelation> Relations)>>(graphScores);
        sortedByGraph.Sort(static (a, b) => b.Value.Score.CompareTo(a.Value.Score));

        int missingRank = candidateIds.Count + 1;
        var graphRanks = new Dictionary<string, int>(sortedByGraph.Count, StringComparer.OrdinalIgnoreCase);
        for (int r = 0; r < sortedByGraph.Count; r++)
        {
            if (sortedByGraph[r].Value.Score > 0f)
            {
                graphRanks[sortedByGraph[r].Key] = r + 1;
            }
        }

        // 4. Reciprocal Rank Fusion (RRF)
        float graphWeight = 1.0f - denseWeight;
        var scoredList = new List<ScoredChunk>(candidateIds.Count);

        foreach (var candidateId in candidateIds)
        {
            int rDense = denseRanks.GetValueOrDefault(candidateId, missingRank);
            int rGraph = graphRanks.GetValueOrDefault(candidateId, missingRank);

            float rrfScore = (denseWeight / (kSmoothing + rDense)) + (graphWeight / (kSmoothing + rGraph));
            float dScore = denseScores.GetValueOrDefault(candidateId, 0f);
            var (gScore, rels) = graphScores[candidateId];

            string content = chunkContentById.TryGetValue(candidateId, out var c) ? c : candidateId;
            scoredList.Add(new ScoredChunk(candidateId, content, dScore, gScore, rrfScore, rels));
        }

        scoredList.Sort(static (a, b) =>
        {
            int cmp = b.HybridScore.CompareTo(a.HybridScore);
            if (cmp != 0) return cmp;
            cmp = b.GraphScore.CompareTo(a.GraphScore);
            return cmp != 0 ? cmp : b.DenseScore.CompareTo(a.DenseScore);
        });

        if (maxResults > 0 && scoredList.Count > maxResults)
        {
            scoredList.RemoveRange(maxResults, scoredList.Count - maxResults);
        }

        return scoredList;
    }

    /// <summary>
    /// High-performance HippoRAG hybrid retrieval reranker.
    /// Executes a single Personalized PageRank pass over query seed entities,
    /// scoring all candidate document chunks directly via constituent entity PPR scores,
    /// followed by Reciprocal Rank Fusion (RRF) with dense vector scores.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static List<ScoredChunk> ScoreAndRerankHippoRag(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        CsrGraphStore csrStore,
        float denseWeight = 0.5f,
        int kSmoothing = 60,
        IReadOnlyCollection<string>? graphCandidateIds = null,
        int maxResults = 0,
        float alpha = 0.85f,
        int pprIterations = 20)
    {
        ArgumentNullException.ThrowIfNull(vectorMatches);
        ArgumentNullException.ThrowIfNull(queryEntities);
        ArgumentNullException.ThrowIfNull(chunkEntities);
        ArgumentNullException.ThrowIfNull(chunkContentById);
        ArgumentNullException.ThrowIfNull(csrStore);

        int extraCount = graphCandidateIds?.Count ?? 0;
        if (vectorMatches.Length == 0 && extraCount == 0)
            return [];

        int maxCap = vectorMatches.Length + extraCount;
        CandidateSlot[]? rentedSlots = null;
        CandidateSlot[] slots = rentedSlots = ArrayPool<CandidateSlot>.Shared.Rent(maxCap);

        try
        {
            int candidateCount = CollectCandidates(vectorMatches, graphCandidateIds, maxCap, slots);
            if (candidateCount == 0)
                return [];

            int missingRank = candidateCount + 1;
            for (int i = 0; i < candidateCount; i++)
            {
                if (slots[i].DenseRank == 0)
                    slots[i].DenseRank = missingRank;
            }

            // 2. Personalized PageRank across Query Seed Entities
            Span<int> stackSeeds = stackalloc int[32];
            int seedCount = 0;
            List<int>? overflowSeeds = null;
            HashSet<int>? seenSeedSet = queryEntities.Count > 1 ? new HashSet<int>(queryEntities.Count) : null;
            List<string>? unresolvedQueryEntities = null;

            foreach (var qEnt in queryEntities)
            {
                if (csrStore.TryGetInternalId(qEnt, out int internalId))
                {
                    if (seenSeedSet == null || seenSeedSet.Add(internalId))
                    {
                        AddSeed(internalId, ref stackSeeds, ref seedCount, ref overflowSeeds);
                    }
                }
                else
                {
                    unresolvedQueryEntities ??= new List<string>();
                    unresolvedQueryEntities.Add(qEnt);
                }
            }

            if (unresolvedQueryEntities != null && csrStore.NodeCount > 0)
            {
                int csrNodeCount = csrStore.NodeCount;
                for (int i = 1; i <= csrNodeCount; i++)
                {
                    string extId = csrStore.GetExternalId(i);
                    if (string.IsNullOrEmpty(extId)) continue;
                    for (int u = 0; u < unresolvedQueryEntities.Count; u++)
                    {
                        if (extId.Equals(unresolvedQueryEntities[u], StringComparison.OrdinalIgnoreCase) &&
                            (seenSeedSet == null || seenSeedSet.Add(i)))
                        {
                            AddSeed(i, ref stackSeeds, ref seedCount, ref overflowSeeds);
                        }
                    }
                }
            }

            int totalSeeds = overflowSeeds?.Count ?? seedCount;
            ReadOnlySpan<int> seedSpan = overflowSeeds != null
                ? CollectionsMarshal.AsSpan(overflowSeeds)
                : stackSeeds.Slice(0, seedCount);

            float[]? rentedPpr = null;
            int bufSize = csrStore.NodeCount + 1;
            Span<float> pprScores = bufSize <= 1024
                ? stackalloc float[bufSize]
                : (rentedPpr = ArrayPool<float>.Shared.Rent(bufSize)).AsSpan(0, bufSize);

            try
            {
                if (totalSeeds > 0 && csrStore.NodeCount > 0)
                {
                    CsrKernels.PersonalizedPageRank(
                        csrStore,
                        seedSpan,
                        ReadOnlySpan<float>.Empty,
                        pprScores,
                        alpha: alpha,
                        maxIterations: pprIterations);
                }
                else
                {
                    pprScores.Clear();
                }

                // 3. Score GraphRelevance scalars without allocating GraphRelation lists for dropped chunks
                if (totalSeeds > 0)
                {
                    for (int i = 0; i < candidateCount; i++)
                    {
                        float gScore = 0f;
                        if (chunkEntities.TryGetValue(slots[i].ChunkId, out var ents) && ents.Count > 0)
                        {
                            for (int j = 0; j < ents.Count; j++)
                            {
                                if (csrStore.TryGetInternalId(ents[j], out int dInternalId) && (uint)dInternalId < (uint)pprScores.Length)
                                {
                                    float p = pprScores[dInternalId];
                                    if (p > 0f)
                                        gScore += p;
                                }
                            }
                        }
                        slots[i].GraphScore = gScore;
                    }
                }
                else
                {
                    for (int i = 0; i < candidateCount; i++)
                        slots[i].GraphScore = 0f;
                }

                return FinalizeAndMaterializeHippoRag(
                    slots,
                    candidateCount,
                    chunkEntities,
                    chunkContentById,
                    pprScores,
                    totalSeeds > 0,
                    csrStore,
                    externalToInternalId: null,
                    inMemGraph: null,
                    denseWeight,
                    kSmoothing,
                    maxResults);
            }
            finally
            {
                if (rentedPpr != null)
                    ArrayPool<float>.Shared.Return(rentedPpr);
            }
        }
        finally
        {
            if (rentedSlots != null)
            {
                slots.AsSpan(0, maxCap).Clear();
                ArrayPool<CandidateSlot>.Shared.Return(rentedSlots);
            }
        }
    }

    internal static List<ScoredChunk> ScoreAndRerankHippoRag(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        InMemoryCsrGraph csrGraph,
        float denseWeight = 0.5f,
        int kSmoothing = 60,
        IReadOnlyCollection<string>? graphCandidateIds = null,
        int maxResults = 0,
        float alpha = 0.85f,
        int pprIterations = 20)
    {
        ArgumentNullException.ThrowIfNull(csrGraph);

        return ScoreAndRerankHippoRagCore(
            vectorMatches,
            queryEntities,
            chunkEntities,
            chunkContentById,
            csrGraph.RowOffsets,
            csrGraph.ColumnIndices,
            csrGraph.EdgeWeights,
            csrGraph.NodeCount,
            csrGraph.ExternalToInternalId,
            csrGraph,
            denseWeight,
            kSmoothing,
            graphCandidateIds,
            maxResults,
            alpha,
            pprIterations);
    }

    /// <summary>
    /// High-performance HippoRAG hybrid retrieval reranker operating directly over contiguous
    /// in-memory CSR spans without disk temp files or paged cache overhead.
    /// </summary>
    public static List<ScoredChunk> ScoreAndRerankHippoRag(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        ReadOnlySpan<int> rowOffsets,
        ReadOnlySpan<int> columnIndices,
        ReadOnlySpan<float> edgeWeights,
        int nodeCount,
        IReadOnlyDictionary<string, int> externalToInternalId,
        float denseWeight = 0.5f,
        int kSmoothing = 60,
        IReadOnlyCollection<string>? graphCandidateIds = null,
        int maxResults = 0,
        float alpha = 0.85f,
        int pprIterations = 20)
    {
        return ScoreAndRerankHippoRagCore(
            vectorMatches,
            queryEntities,
            chunkEntities,
            chunkContentById,
            rowOffsets,
            columnIndices,
            edgeWeights,
            nodeCount,
            externalToInternalId,
            inMemGraph: null,
            denseWeight,
            kSmoothing,
            graphCandidateIds,
            maxResults,
            alpha,
            pprIterations);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static List<ScoredChunk> ScoreAndRerankHippoRagCore(
        SearchResult[] vectorMatches,
        IReadOnlySet<string> queryEntities,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        ReadOnlySpan<int> rowOffsets,
        ReadOnlySpan<int> columnIndices,
        ReadOnlySpan<float> edgeWeights,
        int nodeCount,
        IReadOnlyDictionary<string, int> externalToInternalId,
        InMemoryCsrGraph? inMemGraph,
        float denseWeight,
        int kSmoothing,
        IReadOnlyCollection<string>? graphCandidateIds,
        int maxResults,
        float alpha,
        int pprIterations)
    {
        ArgumentNullException.ThrowIfNull(vectorMatches);
        ArgumentNullException.ThrowIfNull(queryEntities);
        ArgumentNullException.ThrowIfNull(chunkEntities);
        ArgumentNullException.ThrowIfNull(chunkContentById);
        ArgumentNullException.ThrowIfNull(externalToInternalId);
        ArgumentOutOfRangeException.ThrowIfNegative(nodeCount);
        if (nodeCount > 0 && rowOffsets.Length < nodeCount + 2)
            throw new ArgumentException("rowOffsets length must be >= nodeCount + 2.", nameof(rowOffsets));

        int extraCount = graphCandidateIds?.Count ?? 0;
        if (vectorMatches.Length == 0 && extraCount == 0)
            return [];

        int maxCap = vectorMatches.Length + extraCount;
        CandidateSlot[]? rentedSlots = ArrayPool<CandidateSlot>.Shared.Rent(maxCap);
        CandidateSlot[] slots = rentedSlots;

        try
        {
            int candidateCount = CollectCandidates(vectorMatches, graphCandidateIds, maxCap, slots);
            if (candidateCount == 0)
                return [];

            int missingRank = candidateCount + 1;
            for (int i = 0; i < candidateCount; i++)
            {
                if (slots[i].DenseRank == 0)
                    slots[i].DenseRank = missingRank;
            }

            // 2. Personalized PageRank across Query Seed Entities
            Span<int> stackSeeds = stackalloc int[32];
            int seedCount = 0;
            List<int>? overflowSeeds = null;
            HashSet<int>? seenSeedSet = queryEntities.Count > 1 ? new HashSet<int>(queryEntities.Count) : null;
            List<string>? unresolvedQueryEntities = null;

            foreach (var qEnt in queryEntities)
            {
                if (externalToInternalId.TryGetValue(qEnt, out int internalId))
                {
                    if (seenSeedSet == null || seenSeedSet.Add(internalId))
                    {
                        AddSeed(internalId, ref stackSeeds, ref seedCount, ref overflowSeeds);
                    }
                }
                else if (inMemGraph != null)
                {
                    if (inMemGraph.TryGetInternalIdsIgnoreCase(qEnt, out int firstId, out var allIds))
                    {
                        if (allIds != null)
                        {
                            for (int i = 0; i < allIds.Count; i++)
                            {
                                if (seenSeedSet == null || seenSeedSet.Add(allIds[i]))
                                    AddSeed(allIds[i], ref stackSeeds, ref seedCount, ref overflowSeeds);
                            }
                        }
                        else if (seenSeedSet == null || seenSeedSet.Add(firstId))
                        {
                            AddSeed(firstId, ref stackSeeds, ref seedCount, ref overflowSeeds);
                        }
                    }
                }
                else
                {
                    unresolvedQueryEntities ??= new List<string>();
                    unresolvedQueryEntities.Add(qEnt);
                }
            }

            if (unresolvedQueryEntities != null && externalToInternalId.Count > 0)
            {
                foreach (var kv in externalToInternalId)
                {
                    for (int i = 0; i < unresolvedQueryEntities.Count; i++)
                    {
                        if (kv.Key.Equals(unresolvedQueryEntities[i], StringComparison.OrdinalIgnoreCase) &&
                            (seenSeedSet == null || seenSeedSet.Add(kv.Value)))
                        {
                            AddSeed(kv.Value, ref stackSeeds, ref seedCount, ref overflowSeeds);
                        }
                    }
                }
            }

            int totalSeeds = overflowSeeds?.Count ?? seedCount;
            ReadOnlySpan<int> seedSpan = overflowSeeds != null
                ? CollectionsMarshal.AsSpan(overflowSeeds)
                : stackSeeds.Slice(0, seedCount);

            float[]? rentedPpr = null;
            int bufSize = nodeCount + 1;
            Span<float> pprScores = bufSize <= 1024
                ? stackalloc float[bufSize]
                : (rentedPpr = ArrayPool<float>.Shared.Rent(bufSize)).AsSpan(0, bufSize);

            try
            {
                if (totalSeeds > 0 && nodeCount > 0)
                {
                    CsrKernels.PersonalizedPageRank(
                        rowOffsets,
                        columnIndices,
                        edgeWeights,
                        nodeCount,
                        seedSpan,
                        ReadOnlySpan<float>.Empty,
                        pprScores,
                        alpha: alpha,
                        maxIterations: pprIterations);
                }
                else
                {
                    pprScores.Clear();
                }

                // 3. Score GraphRelevance scalars without allocating GraphRelation lists for dropped chunks
                if (totalSeeds > 0)
                {
                    for (int i = 0; i < candidateCount; i++)
                    {
                        float gScore = 0f;
                        if (chunkEntities.TryGetValue(slots[i].ChunkId, out var ents) && ents.Count > 0)
                        {
                            for (int j = 0; j < ents.Count; j++)
                            {
                                if (TryResolveEntityId(ents[j], externalToInternalId, inMemGraph, out int dInternalId) &&
                                    (uint)dInternalId < (uint)pprScores.Length)
                                {
                                    float p = pprScores[dInternalId];
                                    if (p > 0f)
                                        gScore += p;
                                }
                            }
                        }
                        slots[i].GraphScore = gScore;
                    }
                }
                else
                {
                    for (int i = 0; i < candidateCount; i++)
                        slots[i].GraphScore = 0f;
                }

                return FinalizeAndMaterializeHippoRag(
                    slots,
                    candidateCount,
                    chunkEntities,
                    chunkContentById,
                    pprScores,
                    totalSeeds > 0,
                    csrStore: null,
                    externalToInternalId,
                    inMemGraph,
                    denseWeight,
                    kSmoothing,
                    maxResults);
            }
            finally
            {
                if (rentedPpr != null)
                    ArrayPool<float>.Shared.Return(rentedPpr);
            }
        }
        finally
        {
            if (rentedSlots != null)
            {
                slots.AsSpan(0, maxCap).Clear();
                ArrayPool<CandidateSlot>.Shared.Return(rentedSlots);
            }
        }
    }

    private static int CollectCandidates(
        SearchResult[] vectorMatches,
        IReadOnlyCollection<string>? graphCandidateIds,
        int maxCap,
        CandidateSlot[] slots)
    {
        var seen = new HashSet<string>(maxCap, StringComparer.OrdinalIgnoreCase);
        int count = 0;

        for (int r = 0; r < vectorMatches.Length; r++)
        {
            string id = vectorMatches[r].Metadata ?? string.Empty;
            if (string.IsNullOrEmpty(id)) continue;

            if (seen.Add(id))
            {
                slots[count++] = new CandidateSlot
                {
                    ChunkId = id,
                    DenseRank = r + 1,
                    DenseScore = vectorMatches[r].Score
                };
            }
        }

        if (graphCandidateIds != null)
        {
            foreach (var gId in graphCandidateIds)
            {
                if (!string.IsNullOrEmpty(gId) && seen.Add(gId))
                {
                    slots[count++] = new CandidateSlot
                    {
                        ChunkId = gId,
                        DenseRank = 0,
                        DenseScore = 0f
                    };
                }
            }
        }

        return count;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddSeed(int internalId, ref Span<int> stackSeeds, ref int seedCount, ref List<int>? overflowSeeds)
    {
        if (overflowSeeds != null)
        {
            overflowSeeds.Add(internalId);
        }
        else if (seedCount < stackSeeds.Length)
        {
            stackSeeds[seedCount++] = internalId;
        }
        else
        {
            overflowSeeds = new List<int>(64);
            for (int k = 0; k < seedCount; k++)
                overflowSeeds.Add(stackSeeds[k]);
            overflowSeeds.Add(internalId);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryResolveEntityId(
        string entity,
        IReadOnlyDictionary<string, int> externalToInternalId,
        InMemoryCsrGraph? inMemGraph,
        out int internalId)
    {
        if (externalToInternalId.TryGetValue(entity, out internalId))
            return true;

        if (inMemGraph != null && inMemGraph.TryGetInternalIdsIgnoreCase(entity, out internalId, out _))
            return true;

        return false;
    }

    private static List<ScoredChunk> FinalizeAndMaterializeHippoRag(
        CandidateSlot[] slots,
        int candidateCount,
        IReadOnlyDictionary<string, List<string>> chunkEntities,
        IReadOnlyDictionary<string, string> chunkContentById,
        ReadOnlySpan<float> pprScores,
        bool hasSeeds,
        CsrGraphStore? csrStore,
        IReadOnlyDictionary<string, int>? externalToInternalId,
        InMemoryCsrGraph? inMemGraph,
        float denseWeight,
        int kSmoothing,
        int maxResults)
    {
        int[]? rentedOrder = null;
        Span<int> order = candidateCount <= 256
            ? stackalloc int[candidateCount]
            : (rentedOrder = ArrayPool<int>.Shared.Rent(candidateCount)).AsSpan(0, candidateCount);

        try
        {
            for (int i = 0; i < candidateCount; i++)
                order[i] = i;

            // Sort indices by GraphScore descending to assign graph ranks
            order.Sort((idxA, idxB) => slots[idxB].GraphScore.CompareTo(slots[idxA].GraphScore));

            int missingRank = candidateCount + 1;
            for (int i = 0; i < candidateCount; i++)
            {
                int slotIdx = order[i];
                slots[slotIdx].GraphRank = slots[slotIdx].GraphScore > 0f ? (i + 1) : missingRank;
            }

            // Compute RRF scores in-place
            float graphWeight = 1.0f - denseWeight;
            for (int i = 0; i < candidateCount; i++)
            {
                slots[i].HybridScore =
                    (denseWeight / (kSmoothing + slots[i].DenseRank)) +
                    (graphWeight / (kSmoothing + slots[i].GraphRank));
                order[i] = i;
            }

            // Sort indices by HybridScore descending, GraphScore descending, DenseScore descending
            order.Sort((idxA, idxB) =>
            {
                ref readonly CandidateSlot a = ref slots[idxA];
                ref readonly CandidateSlot b = ref slots[idxB];
                int cmp = b.HybridScore.CompareTo(a.HybridScore);
                if (cmp != 0) return cmp;
                cmp = b.GraphScore.CompareTo(a.GraphScore);
                return cmp != 0 ? cmp : b.DenseScore.CompareTo(a.DenseScore);
            });

            int outCount = (maxResults > 0 && maxResults < candidateCount) ? maxResults : candidateCount;
            var scoredList = new List<ScoredChunk>(outCount);

            for (int i = 0; i < outCount; i++)
            {
                ref readonly CandidateSlot slot = ref slots[order[i]];
                List<GraphRelation> rels;
                if (hasSeeds && slot.GraphScore > 0f && chunkEntities.TryGetValue(slot.ChunkId, out var ents) && ents.Count > 0)
                {
                    rels = new List<GraphRelation>(ents.Count);
                    for (int j = 0; j < ents.Count; j++)
                    {
                        string dEnt = ents[j];
                        int dInternalId;
                        bool found = csrStore != null
                            ? csrStore.TryGetInternalId(dEnt, out dInternalId)
                            : TryResolveEntityId(dEnt, externalToInternalId!, inMemGraph, out dInternalId);

                        if (found && (uint)dInternalId < (uint)pprScores.Length)
                        {
                            float p = pprScores[dInternalId];
                            if (p > 0f)
                            {
                                rels.Add(new GraphRelation
                                {
                                    Source = "QUERY",
                                    Target = dEnt,
                                    Relation = $"PPR_{p:F5}"
                                });
                            }
                        }
                    }
                }
                else
                {
                    rels = [];
                }

                string content = chunkContentById.TryGetValue(slot.ChunkId, out var c) ? c : slot.ChunkId;
                scoredList.Add(new ScoredChunk(
                    slot.ChunkId,
                    content,
                    slot.DenseScore,
                    slot.GraphScore,
                    slot.HybridScore,
                    rels));
            }

            return scoredList;
        }
        finally
        {
            if (rentedOrder != null)
                ArrayPool<int>.Shared.Return(rentedOrder);
        }
    }
}
