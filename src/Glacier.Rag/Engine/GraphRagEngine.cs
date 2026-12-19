namespace Glacier.Rag.Engine;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Bundle.Budgeting;
using Glacier.Graph.Storage;
using Glacier.Graph.Traversal;
using Glacier.Inference.Engine;
using Glacier.Inference.Sampling;
using Glacier.Rag.Chunking;
using Glacier.Rag.Embeddings;
using Glacier.Rag.Extraction;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

public sealed class RagOptions
{
    public int TopK { get; set; } = 3;
    public int MaxGraphHops { get; set; } = 2;
    public int MaxDegreePerNode { get; set; } = 25;
    public int MaxTriplets { get; set; } = 100;
    public float MinSimilarity { get; set; } = 0.0f;
    public bool SynthesizeWithLlm { get; set; } = false;
    public int MaxTokensToGenerate { get; set; } = 256;

    /// <summary>
    /// When true, oversamples hybrid candidates and applies greedy submodular MDL marginal-information-gain
    /// reranking (<see cref="MdlInformationGainReranker"/>) so retrieved TopK chunks maximize unique
    /// information per token instead of packing near-duplicate overlapping chunks.
    /// </summary>
    public bool EnableMdlReranking { get; set; } = false;

    /// <summary>
    /// Minimum conditional-to-unconditional compression-gain ratio required when <see cref="EnableMdlReranking"/> is true.
    /// </summary>
    public double MinMdlCompressionGainRatio { get; set; } = 0.35;

    /// <summary>
    /// Optional pluggable <see cref="ITokenSurprisalScorer"/> for MDL reranking (defaults to <see cref="AdaptiveMarkovSurprisalScorer.Default"/>).
    /// </summary>
    public ITokenSurprisalScorer? SurprisalScorer { get; set; }
}

/// <summary>
/// Supported non-text media modalities indexed inside <see cref="GraphRagEngine"/>.
/// </summary>
public enum MediaAssetKind
{
    Image = 0,
    Audio = 1,
    Video = 2
}

/// <summary>
/// Describes a multimodal asset (RGB24 image, 16 kHz mono audio, or RGB24 video frames)
/// to be embedded and linked into the unified HNSW vector index and CSR knowledge graph.
/// </summary>
public sealed class MediaAssetInput
{
    public required string AssetId { get; init; }
    public required MediaAssetKind Kind { get; init; }
    public string? Caption { get; init; }
    public byte[]? RgbPixels { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public float[]? Pcm16kMono { get; init; }
    public IReadOnlyList<byte[]>? VideoFramesRgb { get; init; }
    public IDictionary<string, string>? Metadata { get; init; }
}

/// <summary>
/// Cross-modal query payload supporting text, image, audio, video, or fused text + media retrieval.
/// </summary>
public sealed class MultimodalQuery
{
    public string? Text { get; init; }
    public byte[]? ImageRgbPixels { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public float[]? AudioPcm16kMono { get; init; }
    public IReadOnlyList<byte[]>? VideoFramesRgb { get; init; }
    public MediaAssetKind? FilterModality { get; init; }
}

/// <summary>
/// High-throughput in-process GraphRAG engine integrating in-memory contiguous CSR Graph (Glacier.Graph),
/// HNSW Vector Search (Glacier.Vector), and streaming native inference (Glacier.Inference) in the same memory space.
/// Synchronized with reader-writer locking to allow unbounded concurrent retrieval queries.
/// </summary>
public sealed class GraphRagEngine : IDisposable
{
    private readonly IEmbeddingModel _embeddingModel;
    private readonly IVectorStorage _vectorStorage;
    private readonly HnswVectorIndex _vectorIndex;
    private readonly GraphStore _graphStore;
    private readonly GraphSearch _graphSearch;
    private readonly Dictionary<string, DocumentChunk> _chunksById = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, string> _chunkContentById = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, List<string>> _docEntities = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, List<string>> _entityToChunkIds = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, HashSet<string>> _canonicalEntitiesByLower = new(StringComparer.OrdinalIgnoreCase);
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);
    private readonly object _csrSync = new();
    private InMemoryCsrGraph? _csrSnapshot;
    private bool _disposed;
    private int _disposeFlag;
    private int _activeOps;

    public int IndexedChunksCount
    {
        get
        {
            EnterReadLockSafe();
            try
            {
                return _vectorIndex.Count;
            }
            finally
            {
                ExitReadLockSafe();
            }
        }
    }

    public int GraphNodeCount
    {
        get
        {
            EnterReadLockSafe();
            try
            {
                return _graphStore.NodeCount;
            }
            finally
            {
                ExitReadLockSafe();
            }
        }
    }

    public int GraphEdgeCount
    {
        get
        {
            EnterReadLockSafe();
            try
            {
                return _graphStore.EdgeCount;
            }
            finally
            {
                ExitReadLockSafe();
            }
        }
    }

    public IEmbeddingModel EmbeddingModel => _embeddingModel;

    public GraphRagEngine(IEmbeddingModel? embeddingModel = null)
    {
        _embeddingModel = embeddingModel ?? new FastHashEmbeddingModel(384);
        _vectorStorage = new InMemoryVectorStorage(_embeddingModel.Dimensions);
        _vectorIndex = new HnswVectorIndex(_vectorStorage, m: 16, efConstruction: 100, initialCapacity: 4096);
        _graphStore = new GraphStore(initialNodeCapacity: 50_000, initialEdgeCapacity: 200_000);
        _graphSearch = new GraphSearch(_graphStore);
    }

    private void BeginOperation()
    {
        while (true)
        {
            int cur = Volatile.Read(ref _activeOps);
            if (cur < 0)
                throw new ObjectDisposedException(nameof(GraphRagEngine));

            if (Interlocked.CompareExchange(ref _activeOps, cur + 1, cur) == cur)
                return;
        }
    }

    private void EndOperation()
    {
        Interlocked.Decrement(ref _activeOps);
    }

    private void EnterReadLockSafe()
    {
        BeginOperation();
        try
        {
            _rwLock.EnterReadLock();
        }
        catch
        {
            EndOperation();
            throw;
        }
    }

    private void ExitReadLockSafe()
    {
        try
        {
            _rwLock.ExitReadLock();
        }
        finally
        {
            EndOperation();
        }
    }

    private void EnterWriteLockSafe()
    {
        BeginOperation();
        try
        {
            _rwLock.EnterWriteLock();
        }
        catch
        {
            EndOperation();
            throw;
        }
    }

    private void ExitWriteLockSafe()
    {
        try
        {
            _rwLock.ExitWriteLock();
        }
        finally
        {
            EndOperation();
        }
    }

    /// <summary>
    /// Ingests and indexes an entire document into both HnswVectorIndex and GraphStore simultaneously.
    /// Zero external processes.
    /// </summary>
    public int IndexDocument(string docId, string text, IDictionary<string, string>? metadata = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);

        var chunks = DocumentChunker.ChunkText(docId, text);
        if (chunks.Count == 0)
            return 0;

        int dims = _embeddingModel.Dimensions;
        float[] embBuffer = ArrayPool<float>.Shared.Rent(dims);
        try
        {
            Span<float> embSpan = embBuffer.AsSpan(0, dims);

            EnterWriteLockSafe();
            try
            {
                foreach (var chunk in chunks)
                {
                    if (metadata != null)
                    {
                        foreach (var kv in metadata) chunk.Metadata[kv.Key] = kv.Value;
                    }

                    // 1. Vector Indexing keyed by unique ChunkId (prevents duplicate-boilerplate overwrites)
                    _embeddingModel.GenerateEmbedding(chunk.Content, embSpan);
                    _vectorIndex.Add(embSpan, chunk.ChunkId);
                    IndexChunkGraphAndMetadata(docId, chunk);
                }

                Volatile.Write(ref _csrSnapshot, null);
            }
            finally
            {
                ExitWriteLockSafe();
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(embBuffer);
        }

        return chunks.Count;
    }

    /// <summary>
    /// Asynchronously ingests and indexes an entire document, batching OpenAI embedding requests
    /// via <see cref="OpenAiEmbeddingModel.GenerateEmbeddingsAsync"/> and forwarding
    /// <paramref name="cancellationToken"/> without holding the write lock across I/O.
    /// </summary>
    public async Task<int> IndexDocumentAsync(
        string docId,
        string text,
        IDictionary<string, string>? metadata = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        cancellationToken.ThrowIfCancellationRequested();

        var chunks = DocumentChunker.ChunkText(docId, text);
        if (chunks.Count == 0)
            return 0;

        float[][] vectors;
        if (_embeddingModel is OpenAiEmbeddingModel openAi)
        {
            string[] contents = new string[chunks.Count];
            for (int i = 0; i < chunks.Count; i++)
            {
                contents[i] = chunks[i].Content;
            }

            vectors = await openAi.GenerateEmbeddingsAsync(contents, cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        else
        {
            vectors = new float[chunks.Count][];
            for (int i = 0; i < chunks.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var buf = new float[_embeddingModel.Dimensions];
                _embeddingModel.GenerateEmbedding(chunks[i].Content, buf);
                vectors[i] = buf;
            }
        }

        EnterWriteLockSafe();
        try
        {
            for (int i = 0; i < chunks.Count; i++)
            {
                var chunk = chunks[i];
                if (metadata != null)
                {
                    foreach (var kv in metadata) chunk.Metadata[kv.Key] = kv.Value;
                }

                _vectorIndex.Add(vectors[i], chunk.ChunkId);
                IndexChunkGraphAndMetadata(docId, chunk);
            }

            Volatile.Write(ref _csrSnapshot, null);
        }
        finally
        {
            ExitWriteLockSafe();
        }

        return chunks.Count;
    }

    /// <summary>
    /// Embeds and indexes an image, 16 kHz mono audio clip, or RGB24 video frame sequence into both
    /// the unified HNSW vector index and the CSR knowledge graph using <see cref="IMultimodalEmbeddingModel"/>.
    /// </summary>
    public string IndexMediaAsset(MediaAssetInput asset)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(asset);
        ArgumentException.ThrowIfNullOrWhiteSpace(asset.AssetId);

        if (_embeddingModel is not IMultimodalEmbeddingModel mm)
        {
            throw new NotSupportedException(
                $"Indexing multimodal asset '{asset.AssetId}' requires an {nameof(IMultimodalEmbeddingModel)}, " +
                $"but engine is configured with '{_embeddingModel.GetType().Name}'.");
        }

        int dims = _embeddingModel.Dimensions;
        float[] rented = ArrayPool<float>.Shared.Rent(dims);
        try
        {
            Span<float> emb = rented.AsSpan(0, dims);
            switch (asset.Kind)
            {
                case MediaAssetKind.Image:
                    if (asset.RgbPixels == null || asset.Width <= 0 || asset.Height <= 0)
                        throw new ArgumentException("Image asset requires non-null RgbPixels and positive Width/Height.", nameof(asset));
                    mm.GenerateImageEmbedding(asset.RgbPixels, asset.Width, asset.Height, emb);
                    break;

                case MediaAssetKind.Audio:
                    if (asset.Pcm16kMono == null || asset.Pcm16kMono.Length == 0)
                        throw new ArgumentException("Audio asset requires non-empty 16 kHz mono Pcm16kMono samples.", nameof(asset));
                    mm.GenerateAudioEmbedding(asset.Pcm16kMono, emb);
                    break;

                case MediaAssetKind.Video:
                    if (asset.VideoFramesRgb == null || asset.VideoFramesRgb.Count == 0 || asset.Width <= 0 || asset.Height <= 0)
                        throw new ArgumentException("Video asset requires non-empty VideoFramesRgb and positive Width/Height.", nameof(asset));
                    mm.GenerateVideoEmbedding(asset.VideoFramesRgb, asset.Width, asset.Height, emb);
                    break;

                default:
                    throw new ArgumentOutOfRangeException(nameof(asset), $"Unsupported media kind: {asset.Kind}.");
            }

            return IndexPrecomputedMediaAsset(asset.AssetId, asset.Kind, emb, asset.Caption, asset.Metadata);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Indexes a multimodal asset whose embedding vector has already been computed (e.g. via PlatoKey or external encoder)
    /// into the unified HNSW vector index and CSR knowledge graph.
    /// </summary>
    public string IndexPrecomputedMediaAsset(
        string assetId,
        MediaAssetKind kind,
        ReadOnlySpan<float> embedding,
        string? caption = null,
        IDictionary<string, string>? metadata = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentException.ThrowIfNullOrWhiteSpace(assetId);
        if (embedding.Length != _embeddingModel.Dimensions)
        {
            throw new ArgumentException(
                $"Embedding dimension ({embedding.Length}) must match engine dimension ({_embeddingModel.Dimensions}).",
                nameof(embedding));
        }

        string modality = kind.ToString().ToLowerInvariant();
        string chunkId = $"{assetId}_media";
        string content = string.IsNullOrWhiteSpace(caption)
            ? $"[MEDIA:{modality}:{assetId}]"
            : $"[MEDIA:{modality}:{assetId}] {caption.Trim()}";

        var chunk = new DocumentChunk
        {
            ChunkId = chunkId,
            DocumentId = assetId,
            ChunkIndex = 0,
            Content = content,
            StartChar = 0,
            EndChar = content.Length
        };
        chunk.Metadata["modality"] = modality;
        chunk.Metadata["asset_id"] = assetId;
        if (metadata != null)
        {
            foreach (var kv in metadata)
                chunk.Metadata[kv.Key] = kv.Value;
        }

        EnterWriteLockSafe();
        try
        {
            _vectorIndex.Add(embedding, chunkId);
            IndexChunkGraphAndMetadata(assetId, chunk);

            _graphStore.AddNode(assetId, assetId);
            AddCanonicalEntity(assetId);
            if (!_entityToChunkIds.TryGetValue(assetId, out var assetChunks))
            {
                assetChunks = new List<string>(2);
                _entityToChunkIds[assetId] = assetChunks;
            }
            if (!assetChunks.Contains(chunkId))
                assetChunks.Add(chunkId);

            if (_docEntities.TryGetValue(chunkId, out var extracted))
            {
                for (int i = 0; i < extracted.Count; i++)
                {
                    if (!StringComparer.OrdinalIgnoreCase.Equals(extracted[i], assetId))
                    {
                        _graphStore.AddEdge(assetId, extracted[i], $"depicts_{modality}");
                    }
                }
            }

            Volatile.Write(ref _csrSnapshot, null);
        }
        finally
        {
            ExitWriteLockSafe();
        }

        return chunkId;
    }

    /// <summary>
    /// Executes cross-modal Text &lt;-&gt; Image &lt;-&gt; Audio &lt;-&gt; Video hybrid retrieval over the unified
    /// HNSW vector index and CSR knowledge graph. Supports single-modality queries and fused Text + Media queries.
    /// </summary>
    public HybridRetrievalResult RetrieveMultimodal(MultimodalQuery query, RagOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(query);

        bool hasImage = query.ImageRgbPixels != null;
        bool hasAudio = query.AudioPcm16kMono != null && query.AudioPcm16kMono.Length > 0;
        bool hasVideo = query.VideoFramesRgb != null && query.VideoFramesRgb.Count > 0;
        bool hasText = !string.IsNullOrWhiteSpace(query.Text);

        if (!hasImage && !hasAudio && !hasVideo && !hasText)
            throw new ArgumentException("MultimodalQuery must specify at least one of Text, ImageRgbPixels, AudioPcm16kMono, or VideoFramesRgb.", nameof(query));

        int dims = _embeddingModel.Dimensions;
        float[] rentedAccum = ArrayPool<float>.Shared.Rent(dims);
        float[] rentedTmp = ArrayPool<float>.Shared.Rent(dims);
        try
        {
            Span<float> accum = rentedAccum.AsSpan(0, dims);
            Span<float> tmp = rentedTmp.AsSpan(0, dims);
            accum.Clear();
            int components = 0;

            if (hasImage || hasAudio || hasVideo)
            {
                if (_embeddingModel is not IMultimodalEmbeddingModel mm)
                {
                    throw new NotSupportedException(
                        $"Non-text multimodal query requires an {nameof(IMultimodalEmbeddingModel)}, " +
                        $"but engine is configured with '{_embeddingModel.GetType().Name}'.");
                }

                if (hasImage)
                {
                    if (query.Width <= 0 || query.Height <= 0)
                        throw new ArgumentException("Image query requires positive Width and Height.", nameof(query));
                    mm.GenerateImageEmbedding(query.ImageRgbPixels!, query.Width, query.Height, tmp);
                    AddNormalizedComponent(accum, tmp);
                    components++;
                }

                if (hasAudio)
                {
                    mm.GenerateAudioEmbedding(query.AudioPcm16kMono!, tmp);
                    AddNormalizedComponent(accum, tmp);
                    components++;
                }

                if (hasVideo)
                {
                    if (query.Width <= 0 || query.Height <= 0)
                        throw new ArgumentException("Video query requires positive Width and Height.", nameof(query));
                    mm.GenerateVideoEmbedding(query.VideoFramesRgb!, query.Width, query.Height, tmp);
                    AddNormalizedComponent(accum, tmp);
                    components++;
                }
            }

            if (hasText)
            {
                _embeddingModel.GenerateEmbedding(query.Text!, tmp);
                AddNormalizedComponent(accum, tmp);
                components++;
            }

            if (components > 1)
            {
                double normSq = 0.0;
                for (int i = 0; i < dims; i++) normSq += (double)accum[i] * accum[i];
                if (normSq > 1e-12)
                {
                    float inv = (float)(1.0 / Math.Sqrt(normSq));
                    for (int i = 0; i < dims; i++) accum[i] *= inv;
                }
            }

            string queryLabel = hasText
                ? query.Text!
                : (hasImage ? "[image-query]" : hasVideo ? "[video-query]" : "[audio-query]");

            return RetrieveWithQueryEmbedding(queryLabel, accum, options, query.FilterModality);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedAccum);
            ArrayPool<float>.Shared.Return(rentedTmp);
        }
    }

    private static void AddNormalizedComponent(Span<float> accum, ReadOnlySpan<float> component)
    {
        for (int i = 0; i < accum.Length; i++)
            accum[i] += component[i];
    }

    private void IndexChunkGraphAndMetadata(string docId, DocumentChunk chunk)
    {
        _chunksById[chunk.ChunkId] = chunk;
        _chunkContentById[chunk.ChunkId] = chunk.Content;

        // 2. Entity & Relation Graph Indexing + Inverted Entity -> ChunkId map
        var (entities, triplets) = EntityExtractor.Extract(chunk.Content);
        _docEntities[chunk.ChunkId] = entities;

        foreach (var entity in entities)
        {
            _graphStore.AddNode(entity, docId);
            AddCanonicalEntity(entity);
            if (!_entityToChunkIds.TryGetValue(entity, out var chunkList))
            {
                chunkList = new List<string>(4);
                _entityToChunkIds[entity] = chunkList;
            }
            if (!chunkList.Contains(chunk.ChunkId))
            {
                chunkList.Add(chunk.ChunkId);
            }
        }

        foreach (var t in triplets)
        {
            _graphStore.AddEdge(t.Subject, t.Object, t.Predicate);
            AddCanonicalEntity(t.Subject);
            AddCanonicalEntity(t.Object);
        }
    }

    private void AddCanonicalEntity(string entity)
    {
        if (string.IsNullOrEmpty(entity))
        {
            return;
        }

        if (!_canonicalEntitiesByLower.TryGetValue(entity, out var canonicals))
        {
            canonicals = new HashSet<string>(StringComparer.Ordinal);
            _canonicalEntitiesByLower[entity] = canonicals;
        }
        canonicals.Add(entity);
    }

    private sealed class TripletIgnoreCaseComparer : IEqualityComparer<(string Source, string Predicate, string Target)>
    {
        public static readonly TripletIgnoreCaseComparer Instance = new();

        public bool Equals((string Source, string Predicate, string Target) x, (string Source, string Predicate, string Target) y) =>
            StringComparer.OrdinalIgnoreCase.Equals(x.Source, y.Source) &&
            StringComparer.OrdinalIgnoreCase.Equals(x.Predicate, y.Predicate) &&
            StringComparer.OrdinalIgnoreCase.Equals(x.Target, y.Target);

        public int GetHashCode((string Source, string Predicate, string Target) obj)
        {
            var hc = new HashCode();
            hc.Add(obj.Source, StringComparer.OrdinalIgnoreCase);
            hc.Add(obj.Predicate, StringComparer.OrdinalIgnoreCase);
            hc.Add(obj.Target, StringComparer.OrdinalIgnoreCase);
            return hc.ToHashCode();
        }
    }

    /// <summary>
    /// Executes hybrid retrieval combining dense vector search and multi-hop graph hops with authentic RRF scoring.
    /// </summary>
    public HybridRetrievalResult Retrieve(string query, RagOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(query);

        int topK = options?.TopK ?? 3;
        if (topK > 0)
        {
            // Track the embedding call in _activeOps so concurrent Dispose() cannot free _embeddingModel mid-call.
            BeginOperation();
            int dims;
            float[] rentedEmb;
            try
            {
                dims = _embeddingModel.Dimensions;
                rentedEmb = ArrayPool<float>.Shared.Rent(dims);
            }
            catch
            {
                EndOperation();
                throw;
            }

            try
            {
                Span<float> queryEmb = rentedEmb.AsSpan(0, dims);
                try
                {
                    _embeddingModel.GenerateEmbedding(query, queryEmb);
                }
                finally
                {
                    EndOperation();
                }
                return RetrieveWithQueryEmbedding(query, queryEmb, options);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rentedEmb);
            }
        }

        return RetrieveWithQueryEmbedding(query, ReadOnlySpan<float>.Empty, options);
    }

    /// <summary>
    /// Asynchronously executes hybrid retrieval, forwarding <paramref name="cancellationToken"/>
    /// to asynchronous <see cref="OpenAiEmbeddingModel"/> calls without holding the read lock across I/O.
    /// </summary>
    public async Task<HybridRetrievalResult> RetrieveAsync(
        string query,
        RagOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(query);
        cancellationToken.ThrowIfCancellationRequested();

        int topK = options?.TopK ?? 3;
        float[]? queryEmb = null;
        if (topK > 0)
        {
            BeginOperation();
            try
            {
                if (_embeddingModel is OpenAiEmbeddingModel openAi)
                {
                    queryEmb = await openAi.GenerateEmbeddingAsync(query, cancellationToken).ConfigureAwait(false);
                }
                else
                {
                    queryEmb = new float[_embeddingModel.Dimensions];
                    _embeddingModel.GenerateEmbedding(query, queryEmb);
                }
            }
            finally
            {
                EndOperation();
            }
        }

        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        return RetrieveWithQueryEmbedding(query, queryEmb is null ? ReadOnlySpan<float>.Empty : queryEmb, options);
    }

    private HybridRetrievalResult RetrieveWithQueryEmbedding(
        string query,
        ReadOnlySpan<float> queryEmb,
        RagOptions? options,
        MediaAssetKind? filterModality = null)
    {
        int topK = options?.TopK ?? 3;
        int maxHops = options?.MaxGraphHops ?? 2;
        float minSimilarity = options?.MinSimilarity ?? 0.0f;
        string? modalityFilterName = filterModality?.ToString().ToLowerInvariant();

        EnterReadLockSafe();
        try
        {
            // 1. Dense HNSW Vector Search (oversampled 4x before RRF, or full scan cap when modality filtering) + MinSimilarity filtering
            var swVec = Stopwatch.StartNew();
            SearchResult[] rawVectorResults;
            int indexedCount = _vectorIndex.Count;
            if (topK <= 0 || queryEmb.IsEmpty || indexedCount == 0)
            {
                rawVectorResults = [];
            }
            else
            {
                long multiplier = modalityFilterName != null ? 16L : 4L;
                int denseFetchK = (int)Math.Min((long)topK * multiplier, indexedCount);
                int efSearch = (int)Math.Min(Math.Max(64L, (long)denseFetchK * 2L), int.MaxValue);
                var candidates = _vectorIndex.Search(queryEmb, denseFetchK, efSearch);
                if (minSimilarity > 0.0f || modalityFilterName != null)
                {
                    var filtered = new List<SearchResult>(candidates.Length);
                    for (int i = 0; i < candidates.Length; i++)
                    {
                        if (candidates[i].Score < minSimilarity) continue;
                        if (modalityFilterName != null)
                        {
                            string? cid = candidates[i].Metadata;
                            if (cid == null ||
                                !_chunksById.TryGetValue(cid, out var chunk) ||
                                !chunk.Metadata.TryGetValue("modality", out var m) ||
                                !StringComparer.OrdinalIgnoreCase.Equals(m, modalityFilterName))
                            {
                                continue;
                            }
                        }
                        filtered.Add(candidates[i]);
                    }
                    rawVectorResults = filtered.ToArray();
                }
                else
                {
                    rawVectorResults = candidates;
                }
            }
            swVec.Stop();

            // 2. Extract query entities (chunk-seeded entities and relation extraction are deferred until after RRF TopK selection)
            var swGraph = Stopwatch.StartNew();
            var queryEntities = EntityExtractor.ExtractEntitiesOnly(query);
            var queryEntitySet = new HashSet<string>(queryEntities, StringComparer.OrdinalIgnoreCase);

            // Resolve case-variant query entities to canonical Ordinal graph node IDs for GraphStore / CSR lookups.
            var resolvedQueryEntitySet = new HashSet<string>(queryEntitySet.Count, StringComparer.Ordinal);
            foreach (var q in queryEntitySet)
            {
                if (_canonicalEntitiesByLower.TryGetValue(q, out var canonicals) && canonicals.Count > 0)
                {
                    foreach (var canonical in canonicals)
                    {
                        resolvedQueryEntitySet.Add(canonical);
                    }
                }
                else
                {
                    resolvedQueryEntitySet.Add(q);
                }
            }

            // 3. Pre-RRF multi-hop expansion (strictly when topK > 0) for HybridGraphScorer graphCandidateIds;
            //    do NOT populate output GraphRelations here so dropped chunks/query-only edges cannot starve selected TopK chunks.
            var relations = new List<GraphRelation>();
            List<string>? graphCandidateIds = null;

            int maxDegree = options?.MaxDegreePerNode ?? 25;
            int maxTriplets = options?.MaxTriplets ?? 100;

            if (topK > 0 && resolvedQueryEntitySet.Count > 0)
            {
                var graphExpandedEntities = new HashSet<string>(resolvedQueryEntitySet, StringComparer.OrdinalIgnoreCase);
                if (maxTriplets > 0)
                {
                    foreach (var entity in resolvedQueryEntitySet)
                    {
                        var triplets = _graphSearch.FindNeighborhoodTriplets(entity, maxHops, maxDegree, maxTriplets);
                        for (int i = 0; i < triplets.Count; i++)
                        {
                            graphExpandedEntities.Add(triplets[i].Source);
                            graphExpandedEntities.Add(triplets[i].Target);
                        }
                    }
                }

                // Expand candidate chunk IDs linked to query entities and their graph neighborhood
                if (graphExpandedEntities.Count > 0)
                {
                    int maxGraphCandidates = (int)Math.Min(Math.Max((long)topK * 4L, 16L), Math.Max(_chunksById.Count, 16));
                    graphCandidateIds = new List<string>(maxGraphCandidates);
                    var seenChunkIds = new HashSet<string>(maxGraphCandidates, StringComparer.OrdinalIgnoreCase);
                    foreach (var ent in graphExpandedEntities)
                    {
                        if (_entityToChunkIds.TryGetValue(ent, out var linkedChunks))
                        {
                            for (int i = 0; i < linkedChunks.Count; i++)
                            {
                                string cid = linkedChunks[i];
                                if (modalityFilterName != null &&
                                    (!_chunksById.TryGetValue(cid, out var cInfo) ||
                                     !cInfo.Metadata.TryGetValue("modality", out var m) ||
                                     !StringComparer.OrdinalIgnoreCase.Equals(m, modalityFilterName)))
                                {
                                    continue;
                                }
                                if (seenChunkIds.Add(cid))
                                {
                                    graphCandidateIds.Add(cid);
                                    if (graphCandidateIds.Count >= maxGraphCandidates) break;
                                }
                            }
                        }
                        if (graphCandidateIds.Count >= maxGraphCandidates) break;
                    }
                }
            }
            swGraph.Stop();

            // 4. Hybrid Graph-Dense Joint Scoring via HippoRAG Personalized PageRank over in-memory contiguous CSR spans
            bool useMdlReranking = options?.EnableMdlReranking ?? false;
            int rrfFetchK = useMdlReranking ? Math.Max(topK * 4, 16) : topK;
            List<HybridGraphScorer.ScoredChunk> scoredChunks;
            if (topK > 0)
            {
                var csr = GetOrCompileInMemoryCsr();
                scoredChunks = csr != null && csr.NodeCount > 0 && _graphStore.EdgeCount > 0 && resolvedQueryEntitySet.Count > 0
                    ? HybridGraphScorer.ScoreAndRerankHippoRag(
                        rawVectorResults,
                        resolvedQueryEntitySet,
                        _docEntities,
                        _chunkContentById,
                        csr,
                        denseWeight: 0.5f,
                        kSmoothing: 60,
                        graphCandidateIds: graphCandidateIds,
                        maxResults: rrfFetchK)
                    : HybridGraphScorer.ScoreAndRerank(
                        rawVectorResults,
                        resolvedQueryEntitySet,
                        _docEntities,
                        _chunkContentById,
                        _graphStore,
                        _graphSearch,
                        denseWeight: 0.5f,
                        kSmoothing: 60,
                        graphCandidateIds: graphCandidateIds,
                        maxResults: rrfFetchK);

                if (useMdlReranking && scoredChunks.Count > 1)
                {
                    scoredChunks = MdlInformationGainReranker.DeduplicateAndRerank(
                        scoredChunks,
                        topK,
                        options!.SurprisalScorer,
                        options.MinMdlCompressionGainRatio);
                }
            }
            else
            {
                scoredChunks = [];
            }

            // Map VectorMatches metadata to human-readable chunk content, capped at TopK
            int matchCount = topK > 0 ? Math.Min(topK, rawVectorResults.Length) : 0;
            var externalVectorMatches = new SearchResult[matchCount];
            for (int i = 0; i < matchCount; i++)
            {
                string chunkId = rawVectorResults[i].Metadata ?? string.Empty;
                string content = _chunkContentById.TryGetValue(chunkId, out var c) ? c : chunkId;
                externalVectorMatches[i] = new SearchResult(rawVectorResults[i].Id, rawVectorResults[i].Score, content);
            }

            // 4b. Seed DiscoveredEntities and GraphRelations from final post-RRF TopK chunks first, then remaining query entities
            swGraph.Start();
            var allEntities = new HashSet<string>(queryEntities, StringComparer.OrdinalIgnoreCase);
            if (topK > 0)
            {
                // Track exact Ordinal casing from indexed chunks so case-insensitive query entities
                // (e.g. "alphaservice") do not suppress GraphStore lookups for "AlphaService".
                var chunkExactEntities = new List<string>();
                var seenChunkExactEntities = new HashSet<string>(StringComparer.Ordinal);
                if (scoredChunks.Count > 0)
                {
                    for (int i = 0; i < scoredChunks.Count; i++)
                    {
                        string chunkId = scoredChunks[i].ChunkId;
                        if (_docEntities.TryGetValue(chunkId, out var ents))
                        {
                            for (int j = 0; j < ents.Count; j++)
                            {
                                allEntities.Add(ents[j]);
                                if (seenChunkExactEntities.Add(ents[j]))
                                {
                                    chunkExactEntities.Add(ents[j]);
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (int r = 0; r < matchCount; r++)
                    {
                        string? chunkId = rawVectorResults[r].Metadata;
                        if (chunkId != null && _docEntities.TryGetValue(chunkId, out var ents))
                        {
                            for (int j = 0; j < ents.Count; j++)
                            {
                                allEntities.Add(ents[j]);
                                if (seenChunkExactEntities.Add(ents[j]))
                                {
                                    chunkExactEntities.Add(ents[j]);
                                }
                            }
                        }
                    }
                }

                if (maxTriplets > 0)
                {
                    var seenTriplets = new HashSet<(string Source, string Predicate, string Target)>(TripletIgnoreCaseComparer.Instance);

                    for (int i = 0; i < chunkExactEntities.Count; i++)
                    {
                        if (relations.Count >= maxTriplets) break;
                        var triplets = _graphSearch.FindNeighborhoodTriplets(
                            chunkExactEntities[i], maxHops, maxDegree, maxTriplets - relations.Count);

                        foreach (var t in triplets)
                        {
                            if (seenTriplets.Add((t.Source, t.Predicate, t.Target)))
                            {
                                relations.Add(new GraphRelation
                                {
                                    Source = t.Source,
                                    Target = t.Target,
                                    Relation = t.Predicate
                                });
                                if (relations.Count >= maxTriplets) break;
                            }
                        }
                    }

                    if (relations.Count < maxTriplets && maxHops > 0)
                    {
                        int queryFallbackHops = Math.Min(maxHops, 1);
                        foreach (var entity in resolvedQueryEntitySet)
                        {
                            if (relations.Count >= maxTriplets) break;
                            if (seenChunkExactEntities.Contains(entity)) continue;

                            var triplets = _graphSearch.FindNeighborhoodTriplets(
                                entity, queryFallbackHops, maxDegree, maxTriplets - relations.Count);

                            foreach (var t in triplets)
                            {
                                if (seenTriplets.Add((t.Source, t.Predicate, t.Target)))
                                {
                                    relations.Add(new GraphRelation
                                    {
                                        Source = t.Source,
                                        Target = t.Target,
                                        Relation = t.Predicate
                                    });
                                    if (relations.Count >= maxTriplets) break;
                                }
                            }
                        }
                    }
                }
            }
            swGraph.Stop();

            // 5. Synthesize Context Prompt
            var sb = new StringBuilder(512 + scoredChunks.Count * 256);
            sb.AppendLine("=== KNOWLEDGE GRAPH STRUCTURAL RELATIONSHIPS ===");
            if (relations.Count > 0)
            {
                foreach (var r in relations)
                {
                    sb.Append("* ").Append(r.Source).Append(" -> ").Append(r.Relation).Append(" -> ").AppendLine(r.Target);
                }
            }
            else
            {
                sb.AppendLine("(Direct entities active in context)");
            }

            sb.AppendLine("\n=== RETRIEVED SEMANTIC DOCUMENT EXCERPTS ===");
            if (scoredChunks.Count > 0)
            {
                for (int i = 0; i < scoredChunks.Count; i++)
                {
                    var sc = scoredChunks[i];
                    sb.AppendLine($"[Source {i + 1}] (Relevance: {sc.HybridScore:F4})");
                    sb.AppendLine(sc.Content);
                    sb.AppendLine();
                }
            }
            else
            {
                for (int i = 0; i < externalVectorMatches.Length; i++)
                {
                    sb.AppendLine($"[Source {i + 1}] (Relevance: {externalVectorMatches[i].Score:F4})");
                    sb.AppendLine(externalVectorMatches[i].Metadata);
                    sb.AppendLine();
                }
            }

            return new HybridRetrievalResult
            {
                Query = query,
                VectorMatches = externalVectorMatches,
                DiscoveredEntities = new List<string>(allEntities),
                GraphRelations = relations,
                SynthesizedContext = sb.ToString(),
                ScoredChunks = scoredChunks,
                VectorSearchLatencyMs = swVec.Elapsed.TotalMilliseconds,
                GraphTraversalLatencyMs = swGraph.Elapsed.TotalMilliseconds
            };
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// HippoRAG 2 retrieval: applies recognition-memory triple filtering followed by joint
    /// entity-and-passage-node Personalized PageRank over a bipartite graph.
    /// </summary>
    public HybridRetrievalResult RetrieveHippoRag2(
        string query,
        RagOptions? options = null,
        Func<string, string, string, bool>? tripleVerifier = null,
        int maxFilteredTriples = 32,
        float minTripleRelevance = 0.05f,
        float passageSeedWeight = 0.5f,
        float entitySeedWeight = 1.0f,
        float pprAlpha = 0.85f,
        int pprIterations = 20)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(query);

        int topK = options?.TopK ?? 3;
        int maxHops = options?.MaxGraphHops ?? 2;
        int maxDegree = options?.MaxDegreePerNode ?? 25;
        int maxTriplets = options?.MaxTriplets ?? 100;
        float minSim = options?.MinSimilarity ?? 0.0f;

        float[] queryVector = new float[_embeddingModel.Dimensions];
        BeginOperation();
        try
        {
            _embeddingModel.GenerateEmbedding(query, queryVector);
        }
        finally
        {
            EndOperation();
        }

        EnterReadLockSafe();
        try
        {
            var swVec = Stopwatch.StartNew();
            SearchResult[] rawVectorResults = topK > 0 && _vectorIndex.Count > 0
                ? _vectorIndex.Search(queryVector, topK: Math.Max(topK * 3, 12), efSearch: Math.Max(topK * 6, 48))
                : [];
            if (minSim > 0f && rawVectorResults.Length > 0)
            {
                var kept = new List<SearchResult>(rawVectorResults.Length);
                for (int i = 0; i < rawVectorResults.Length; i++)
                {
                    if (rawVectorResults[i].Score >= minSim)
                        kept.Add(rawVectorResults[i]);
                }
                rawVectorResults = kept.ToArray();
            }
            swVec.Stop();

            var swGraph = Stopwatch.StartNew();
            var queryEntities = EntityExtractor.ExtractEntitiesOnly(query);
            var queryEntitySet = new HashSet<string>(queryEntities, StringComparer.OrdinalIgnoreCase);

            var resolvedQueryEntities = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string q in queryEntitySet)
            {
                if (_canonicalEntitiesByLower.TryGetValue(q, out var canonicals) && canonicals.Count > 0)
                {
                    foreach (string c in canonicals)
                        resolvedQueryEntities.Add(c);
                }
                else
                {
                    resolvedQueryEntities.Add(q);
                }
            }

            // Collect candidate graph triples from query entities and dense-hit chunk entities.
            var candidateTriples = new List<GraphRelation>();
            var seenTriplets = new HashSet<(string Source, string Predicate, string Target)>(TripletIgnoreCaseComparer.Instance);
            var seedLookupEntities = new HashSet<string>(resolvedQueryEntities, StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < rawVectorResults.Length; i++)
            {
                string? cid = rawVectorResults[i].Metadata;
                if (cid is not null && _docEntities.TryGetValue(cid, out var ents))
                {
                    for (int j = 0; j < ents.Count; j++)
                        seedLookupEntities.Add(ents[j]);
                }
            }

            if (topK > 0 && maxTriplets > 0)
            {
                foreach (string ent in seedLookupEntities)
                {
                    if (candidateTriples.Count >= maxTriplets) break;
                    var triplets = _graphSearch.FindNeighborhoodTriplets(ent, maxHops, maxDegree, maxTriplets - candidateTriples.Count);
                    foreach (var t in triplets)
                    {
                        if (seenTriplets.Add((t.Source, t.Predicate, t.Target)))
                        {
                            candidateTriples.Add(new GraphRelation
                            {
                                Source = t.Source,
                                Relation = t.Predicate,
                                Target = t.Target
                            });
                            if (candidateTriples.Count >= maxTriplets) break;
                        }
                    }
                }
            }

            List<GraphRelation> filteredTriples = HippoRag2PassageScorer.FilterRelevantTriples(
                query,
                resolvedQueryEntities,
                candidateTriples,
                maxTriples: maxFilteredTriples,
                minRelevanceScore: minTripleRelevance,
                tripleVerifier: tripleVerifier);

            List<HybridGraphScorer.ScoredChunk> scoredChunks = topK > 0
                ? HippoRag2PassageScorer.ScoreWithPassageNodePpr(
                    rawVectorResults,
                    resolvedQueryEntities,
                    filteredTriples,
                    _docEntities,
                    _chunkContentById,
                    maxResults: topK,
                    alpha: pprAlpha,
                    pprIterations: pprIterations,
                    passageSeedWeight: passageSeedWeight,
                    entitySeedWeight: entitySeedWeight)
                : [];
            swGraph.Stop();

            int matchCount = topK > 0 ? Math.Min(topK, rawVectorResults.Length) : 0;
            var externalVectorMatches = new SearchResult[matchCount];
            for (int i = 0; i < matchCount; i++)
            {
                string chunkId = rawVectorResults[i].Metadata ?? string.Empty;
                string content = _chunkContentById.TryGetValue(chunkId, out var c) ? c : chunkId;
                externalVectorMatches[i] = new SearchResult(rawVectorResults[i].Id, rawVectorResults[i].Score, content);
            }

            var allEntities = new HashSet<string>(resolvedQueryEntities, StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < filteredTriples.Count; i++)
            {
                allEntities.Add(filteredTriples[i].Source);
                allEntities.Add(filteredTriples[i].Target);
            }

            var sb = new StringBuilder(512 + scoredChunks.Count * 256);
            sb.AppendLine("=== KNOWLEDGE GRAPH STRUCTURAL RELATIONSHIPS ===");
            if (filteredTriples.Count > 0)
            {
                for (int i = 0; i < filteredTriples.Count; i++)
                {
                    var r = filteredTriples[i];
                    sb.Append("* ").Append(r.Source).Append(" -> ").Append(r.Relation).Append(" -> ").AppendLine(r.Target);
                }
            }
            else
            {
                sb.AppendLine("(Direct entities active in context)");
            }

            sb.AppendLine("\n=== RETRIEVED SEMANTIC DOCUMENT EXCERPTS ===");
            for (int i = 0; i < scoredChunks.Count; i++)
            {
                var sc = scoredChunks[i];
                sb.AppendLine($"[Source {i + 1}] (HippoRAG2 PPR: {sc.HybridScore:F4})");
                sb.AppendLine(sc.Content);
                sb.AppendLine();
            }

            return new HybridRetrievalResult
            {
                Query = query,
                VectorMatches = externalVectorMatches,
                DiscoveredEntities = new List<string>(allEntities),
                GraphRelations = filteredTriples,
                SynthesizedContext = sb.ToString(),
                ScoredChunks = scoredChunks,
                VectorSearchLatencyMs = swVec.Elapsed.TotalMilliseconds,
                GraphTraversalLatencyMs = swGraph.Elapsed.TotalMilliseconds
            };
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// Executes end-to-end GraphRAG: retrieves hybrid context, synthesizes augmented prompt
    /// using the session's native chat template with prompt-injection escaping,
    /// and streams answer tokens directly from Glacier.Inference in the exact same memory space.
    /// </summary>
    public async Task<string> AskAsync(
        string query,
        InferenceSession session,
        RagOptions? options = null,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(session);

        var retrieval = await RetrieveAsync(query, options, ct).ConfigureAwait(false);
        string prompt = BuildAugmentedPrompt(query, retrieval, session);

        var samplingOptions = new SamplingOptions
        {
            MaxTokens = options?.MaxTokensToGenerate ?? 256,
            Temperature = 0.7f,
            TopP = 0.9f
        };

        var result = await session.GenerateAsync(
            prompt,
            samplingOptions,
            formatChat: false,
            onToken: onToken,
            ct: ct).ConfigureAwait(false);

        return result.Text;
    }

    /// <summary>
    /// Synthesizes the full augmented prompt with sanitized ChatML formatting ready for LLM generation.
    /// Escapes control tokens in both retrieved context and user query to prevent prompt injection.
    /// </summary>
    public string BuildAugmentedPrompt(string query, HybridRetrievalResult retrieval)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(retrieval);

        string safeContext = PromptSanitizer.Sanitize(retrieval.SynthesizedContext);
        string safeQuery = PromptSanitizer.Sanitize(query);

        return $"<|im_start|>system\n" +
               $"You are an expert enterprise AI assistant. Answer the user prompt accurately using ONLY the provided verified Knowledge Graph relationships and semantic document excerpts.\n\n" +
               $"{safeContext}<|im_end|>\n" +
               $"<|im_start|>user\n" +
               $"{safeQuery}<|im_end|>\n" +
               $"<|im_start|>assistant\n";
    }

    /// <summary>
    /// Synthesizes the full augmented prompt using the target <see cref="InferenceSession"/>'s
    /// native chat template (<see cref="Glacier.Inference.Tokenizer.BpeTokenizer.FormatChat"/>)
    /// after escaping control tokens in both retrieved context and user query.
    /// </summary>
    public string BuildAugmentedPrompt(string query, HybridRetrievalResult retrieval, InferenceSession session)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(retrieval);
        ArgumentNullException.ThrowIfNull(session);

        string safeContext = PromptSanitizer.Sanitize(retrieval.SynthesizedContext);
        string safeQuery = PromptSanitizer.Sanitize(query);

        string systemPrompt =
            "You are an expert enterprise AI assistant. Answer the user prompt accurately using ONLY the provided verified Knowledge Graph relationships and semantic document excerpts.\n\n" +
            safeContext;

        return session.Tokenizer.FormatChat([
            ("system", systemPrompt),
            ("user", safeQuery)
        ]);
    }

    private InMemoryCsrGraph? GetOrCompileInMemoryCsr()
    {
        if (_graphStore.NodeCount == 0)
            return null;

        var cached = Volatile.Read(ref _csrSnapshot);
        if (cached != null)
            return cached;

        lock (_csrSync)
        {
            cached = Volatile.Read(ref _csrSnapshot);
            if (cached != null)
                return cached;

            if (_graphStore.NodeCount == 0)
                return null;

            var compiled = InMemoryCsrGraph.CompileFromForwardStar(_graphStore);
            Volatile.Write(ref _csrSnapshot, compiled);
            return compiled;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposeFlag, 1) != 0)
            return;

        // Flip sign bit so all future BeginOperation() calls fail immediately before touching _rwLock
        while (true)
        {
            int cur = Volatile.Read(ref _activeOps);
            if (cur < 0)
                break;

            if (Interlocked.CompareExchange(ref _activeOps, cur | int.MinValue, cur) == cur)
                break;
        }

        // Wait until all in-flight operations have exited _rwLock and called EndOperation()
        var spin = new SpinWait();
        while ((Volatile.Read(ref _activeOps) & int.MaxValue) != 0)
        {
            spin.SpinOnce();
        }

        if (_disposed)
            return;

        Volatile.Write(ref _disposed, true);
        Volatile.Write(ref _csrSnapshot, null);

        _embeddingModel.Dispose();
        _vectorIndex.Dispose();
        _vectorStorage.Dispose();
        _graphStore.Dispose();
        _chunksById.Clear();
        _chunkContentById.Clear();
        _docEntities.Clear();
        _entityToChunkIds.Clear();
        _canonicalEntitiesByLower.Clear();
        _rwLock.Dispose();
    }
}
