# Glacier.Rag Architecture

`Glacier.Rag` runs vector similarity, knowledge-graph traversal, and LLM inference inside one .NET process so retrieval never serializes vectors or prompts over local sockets unless an external HTTP embedding endpoint (`OpenAiEmbeddingModel`) is explicitly chosen.

---

## Hybrid Retrieval Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Doc["Document Text"] --> Chunk["DocumentChunker (512 chars / 64 overlap)"]
    Media["Image / Audio / Video Asset"] --> MM["IMultimodalEmbeddingModel (EmbeddingGemma2RagAdapter)"]
    Chunk --> Emb["IEmbeddingModel (Hash / GGUF / Linear / HTTP)"]
    Chunk --> Ext["EntityExtractor (Entities + Triplets)"]
    Media -.->|Optional Caption| Ext
    Emb --> Vec["HnswVectorIndex (InMemoryVectorStorage)"]
    MM --> Vec
    Ext --> Graph["GraphStore (Forward-Star)"]
    Graph -->|Lazy Compile & Cache| CSR["InMemoryCsrGraph Snapshot"]
    Query["Text or MultimodalQuery"] --> QEmb["Query Embedding (Fused + L2 Norm)"]
    Query --> QEnt["Query Entity Extraction"]
    QEmb --> Vec
    QEnt --> CSR
    Vec --> Scorer["HybridGraphScorer (RRF + HippoRAG PPR)"]
    CSR --> Scorer
    Scorer --> San["PromptSanitizer"]
    San --> LLM["Glacier.Inference InferenceSession"]
```

---

## Subsystems & Invariants

### 1. Dual Vector + Graph Storage

- **Vector store (`HnswVectorIndex` + `InMemoryVectorStorage`):** Indexed by unique `ChunkId` (`{docId}_{chunkIdx}`) so identical boilerplate blocks across separate documents never overwrite each other.
- **Knowledge graph (`GraphStore`):** Stores entity nodes, chunk-to-entity links, and typed predicates extracted by `EntityExtractor`.
- **Cached CSR snapshot (`InMemoryCsrGraph`):** On the first query (or after a new write invalidates `_csrSnapshot`), `InMemoryCsrGraph.CompileFromForwardStar(_graphStore)` compiles a contiguous read-only CSR graph under `_csrSync` double-checked locking. Subsequent concurrent queries reuse the cached snapshot without recompiling.

### 2. HippoRAG Personalized PageRank & RRF (`HybridGraphScorer`)

- `ScoreAndRerank` fuses vector similarity ranks and graph hop proximity across the union of HNSW candidates and graph-expanded chunk IDs.
- `ScoreAndRerankHippoRag` runs personalized PageRank over the `InMemoryCsrGraph` seeded by query entities so multi-hop connected chunks (even when lexical overlap with the query is weak) surface alongside top dense vector hits.

### 3. Multimodal Indexing & Cross-Modal Retrieval (`IMultimodalEmbeddingModel`)

- **Shared vector space (`EmbeddingGemma2RagAdapter`):** Wraps `EmbeddingGemma2Model` from `Glacier.Inference` with zero extra package dependencies, truncating embeddings to `768`, `512`, `256`, or `128` Matryoshka dimensions and L2-renormalizing in place.
- **Asset ingestion (`GraphRagEngine.IndexMediaAsset`):** Embeds RGB24 images, 16 kHz mono FP32 PCM audio, or RGB24 video frame sequences into the same `HnswVectorIndex` under chunk ID `{assetId}_media` with `metadata["modality"]` set to `"image"`, `"audio"`, or `"video"`. When a `Caption` is supplied, `EntityExtractor` links the asset chunk to graph entities so multi-hop traversal bridges text documents and media assets. Text-only embedding models reject `IndexMediaAsset` with `NotSupportedException`.
- **Cross-modal query fusion (`GraphRagEngine.RetrieveMultimodal`):** Encodes each supplied modality component (`Text`, `ImageRgbPixels`, `AudioPcm16kMono`, `VideoFramesRgb`), sums and L2-renormalizes the composite query vector on pooled buffers, and oversamples HNSW search by `16x` (instead of `4x`) whenever `MultimodalQuery.FilterModality` is set so modality filtering preserves recall.

### 4. Concurrency, Proxy Isolation & Safe Disposal

- `_rwLock` (`ReaderWriterLockSlim` with recursion support) lets unbounded concurrent `Retrieve` / `RetrieveAsync` readers execute while serializing `IndexDocument` and `IndexMediaAsset` mutations.
- Asynchronous HTTP calls in `IndexDocumentAsync` and `RetrieveAsync` (`OpenAiEmbeddingModel.GenerateEmbeddingsAsync` / `GenerateEmbeddingAsync`) execute **outside** the write/read lock so network I/O never starves local queries or writers. When callers omit a custom `HttpClient`, `OpenAiEmbeddingModel` disables `SocketsHttpHandler.UseProxy` for loopback targets (`localhost`, `127.0.0.1`, `::1`) so shell `HTTP_PROXY` variables do not intercept local NPU or `Glacier.Serve` endpoints.
- Lock-free sign-bit gating on `_activeOps` makes `Dispose()` wait for in-flight operations to drain before freeing native/pooled vector and graph storage.

### 5. Defense-in-Depth Prompt Escaping (`PromptSanitizer`)

Before assembling chat prompts in `BuildAugmentedPrompt`, both retrieved document text and user queries pass through `PromptSanitizer.Sanitize`. A fast `SearchValues<char>` pre-scan avoids allocations on clean strings, while strings containing `<`, `[`, or fullwidth vertical bar `\uFF5C` invoke `BpeTokenizer.SanitizePrompt` plus targeted escaping for ChatML, LLaMA 3, DeepSeek, Gemma, Mistral, Inkling-2, and reasoning tags.
