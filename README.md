![Glacier.Rag Banner](assets/banner.jpg)

# Glacier.Rag

[![CI](https://github.com/ian-cowley/Glacier.Rag/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Rag/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)
![NativeAOT](https://img.shields.io/badge/NativeAOT-Compatible-brightgreen.svg)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Rag` is an in-process GraphRAG library for .NET 10+. It stores dense semantic embeddings (`Glacier.Vector`), extracted entity graphs (`Glacier.Graph`), and local language model sessions (`Glacier.Inference`) inside one memory space—with no external vector database or graph service required.

---

## Install

```bash
dotnet add package Glacier.Rag
```

Or build from source:

```bash
git clone https://github.com/ian-cowley/Glacier.Rag.git
cd Glacier.Rag
dotnet test Glacier.Rag.slnx -c Release
```

---

## Quick Start

Index documents and retrieve hybrid vector + knowledge-graph context:

```csharp
using Glacier.Rag.Embeddings;
using Glacier.Rag.Engine;

using var rag = new GraphRagEngine(new FastHashEmbeddingModel(384));

rag.IndexDocument("SPEC-LEDGER", """
    The LedgerService manages all double-entry ledger transactions.
    LedgerService depends on SqlServerDatabase for durable storage.
    CustomerRecord streams from SqlServerDatabase with zero buffering.
    """);

HybridRetrievalResult result = rag.Retrieve(
    "How does CustomerRecord stream data?",
    new RagOptions { TopK = 3, MaxGraphHops = 2 });

foreach (var rel in result.GraphRelations)
{
    Console.WriteLine($"{rel.Source} --[{rel.Relation}]--> {rel.Target}");
}

string prompt = rag.BuildAugmentedPrompt("How does CustomerRecord stream data?", result);
```

To index and query asynchronously against a local or remote OpenAI-compatible `/v1/embeddings` endpoint (such as AMD XDNA 2 NPU sidecars):

```csharp
using var embedder = await OpenAiEmbeddingModel.CreateAutoAsync(
    baseUrl: "http://127.0.0.1:52625",
    modelId: "embeddinggemma");

using var rag = new GraphRagEngine(embedder);
await rag.IndexDocumentAsync("SPEC-AUTH", authSpecText);
var res = await rag.RetrieveAsync("How are tenant claims extracted?");
```

---

## What You Can Do

- **Unified Vector + Graph Indexing:** `GraphRagEngine.IndexDocument` / `IndexDocumentAsync` split text with sentence/paragraph awareness (`DocumentChunker`), store embeddings in an in-memory `HnswVectorIndex`, and record extracted entities and relationships (`EntityExtractor`) into a `GraphStore`.
- **Four Pluggable Embedding Backends:** Choose between sub-microsecond lexical hashing (`FastHashEmbeddingModel`), SIMD linear projection (`LinearProjectionEmbeddingModel`), local GGUF embeddings via `Glacier.Inference` (`GlacierInferenceEmbeddingModel`), or HTTP batch embeddings via `OpenAiEmbeddingModel`.
- **HippoRAG PPR Hybrid Reranking:** Combine dense HNSW cosine similarity, cached CSR knowledge-graph Personalized PageRank (`HybridGraphScorer.ScoreAndRerankHippoRag`), and Reciprocal Rank Fusion (RRF).
- **Prompt Sanitization & Streaming Synthesis:** Escape LLM control tokens automatically (`BuildAugmentedPrompt`) and stream grounded answers in-process with `GraphRagEngine.AskAsync(query, inferenceSession, ...)`.

---

## Platform & Compatibility

- **Runtime:** .NET 10 (`net10.0`), Native AOT compatible (`IsAotCompatible=true`).
- **SIMD Acceleration:** AVX-512F, AVX2/FMA, and `Vector128` intrinsics for L2 normalization and GEMV projections (`SimdEmbeddingMath`, `LinearProjectionEmbeddingModel`).
- **Cross-Platform:** Tested on Windows and Linux x64 in GitHub Actions CI.

---

## Benchmarks

Measured on a Ryzen AI 9 HX 370 (Zen 5 AVX-512, Windows 11, .NET 10 `Release`). See [docs/benchmarks.md](docs/benchmarks.md) for methodology and full results.

| Component | Workload | Latency | Allocation |
| :--- | :--- | ---: | ---: |
| `FastHashEmbeddingModel` (384D) | Fused FNV-1a token/trigram hash + L2 norm | 627.8 ns (2.08x vs baseline) | 0 B |
| `LinearProjectionEmbeddingModel` (1536->384) | 4-row register-tiled AVX-512 GEMV | 22.64 us (1.14x) | 0 B |
| `DocumentChunker.ChunkText` | ~100 KB spec (275 chunks, overlap 64) | 40.76 us (2.08x) | 315.8 KB |
| `EntityExtractor.Extract` | 50 paragraphs (246 entities, 213 triplets) | 47.67 us (1.67x) | 61.4 KB (2.94x less) |
| `HybridGraphScorer.ScoreAndRerankHippoRag` | 2,000-node CSR PPR + RRF, Top 5 | 86.47 us (2.14x) | 5.6 KB (4.64x less) |
| `GraphRagEngine.IndexDocument` | 500 multi-entity documents (384D) | 9,618 docs/s (51.99 ms) | 1,201.0 KB |
| `GraphRagEngine.Retrieve` | 2,000-doc corpus, Top 5, 2 hops | 59.27 us (1.35x) | 17.9 KB |

---

## Documentation

- [Benchmarks](docs/benchmarks.md) — Hardware methodology, before/after table, and kernel trade-offs
- [User Manual](docs/manual.md) — Sync/async `GraphRagEngine`, `RagOptions`, chunking, entity extraction, all 4 embedding models, and `AskAsync`
- [Architecture](docs/architecture.md) — Dual HNSW + CSR graph layout, cached `InMemoryCsrGraph` snapshots, HippoRAG PPR scoring, and concurrency model
- [Changelog](CHANGELOG.md) — Release history from `v1.0.2` through `v1.4.6`

---

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
