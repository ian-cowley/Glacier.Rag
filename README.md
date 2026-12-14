![Glacier.Rag Banner](assets/banner.jpg)

# Glacier.Rag

[![CI](https://github.com/ian-cowley/Glacier.Rag/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Rag/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Rag` brings hybrid vector and knowledge-graph retrieval into a single `.NET 10+` process—combining dense semantic search (`Glacier.Vector`), entity graph traversal (`Glacier.Graph`), and local GGUF answer synthesis (`Glacier.Inference`) with no external vector database or graph service to host.

When a document is ingested, `DocumentChunker` splits along paragraph and sentence boundaries, `EntityExtractor` captures entities and typed triplets via SIMD scans, and `HybridGraphScorer` fuses HNSW cosine similarity with cached `InMemoryCsrGraph` Personalized PageRank (HippoRAG) and Reciprocal Rank Fusion. HTTP embedding calls execute outside `_rwLock` so remote I/O never stalls concurrent readers, and `PromptSanitizer` escapes model control tokens before prompt assembly.

![Glacier.Rag Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Rag
```

Index specifications and retrieve hybrid vector + graph context offline (`FastHashEmbeddingModel`) or via an OpenAI-compatible `/v1/embeddings` endpoint:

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

## Capabilities & Highlights

- **Unified Vector + Graph Indexing:** `GraphRagEngine` splits text cleanly (`DocumentChunker`), stores vectors in `HnswVectorIndex`, and populates `GraphStore` entities and relations (`IMPLEMENTS`, `DEPENDS_ON`, `STREAMS_FROM`, `VALIDATES`, `ROUTES_TO`).
- **Multimodal GraphRAG (`IMultimodalEmbeddingModel`):** Index RGB24 images, 16 kHz mono audio, and multi-frame RGB24 video alongside text via `GraphRagEngine.IndexMediaAsset` and query across modalities with `GraphRagEngine.RetrieveMultimodal` (optional `FilterModality` and caption-entity graph links).
- **Five Embedding Backends (`IEmbeddingModel`):** Switch between `0 B`-alloc `FastHashEmbeddingModel` (`627.8 ns`), AVX-512 `LinearProjectionEmbeddingModel`, local GGUF `GlacierInferenceEmbeddingModel`, Matryoshka multimodal `EmbeddingGemma2RagAdapter` (`768 | 512 | 256 | 128`), and `OpenAiEmbeddingModel` (auto-probing NPU sidecars with loopback proxy bypass).
- **HippoRAG PPR + RRF Reranking:** Surface multi-hop connected chunks alongside dense semantic matches via cached `InMemoryCsrGraph` snapshots (`86.47 us` on 2,000 nodes), plus opt-in MDL marginal-information-gain reranking (`MdlInformationGainReranker`).
- **Prompt Escaping & Synthesis:** Strip injected control tokens (`PromptSanitizer`) and stream grounded answers in-process with `GraphRagEngine.AskAsync`.

## Benchmarks

Measured on AMD Ryzen AI 9 HX 370 (Windows 11, `.NET 10` Release):

| Component | Workload | Latency | Allocation |
| :--- | :--- | ---: | ---: |
| `FastHashEmbeddingModel` (384D) | Fused FNV-1a token/trigram hash + L2 norm | `627.8 ns` (`2.08x`) | `0 B` |
| `LinearProjectionEmbeddingModel` (1536->384) | 4-row register-tiled AVX-512 GEMV | `22.64 us` (`1.14x`) | `0 B` |
| `HybridGraphScorer.ScoreAndRerankHippoRag` | 2,000-node CSR PPR + RRF, Top 5 | `86.47 us` (`2.14x`) | `5.6 KB` |
| `GraphRagEngine.IndexDocument` | 500 multi-entity docs (384D) | `51.99 ms` (`9,618 docs/s`) | `1,201.0 KB` |
| `GraphRagEngine.Retrieve` | 2,000-doc corpus, Top 5, 2 hops | `59.27 us` (`1.35x`) | `17.9 KB` |
| `EmbeddingGemma2RagAdapter` (`256d`) | Live `embeddinggemma-2-Q8_0` + `mmproj` cross-modal recall | `ImageTop1=1.0000`, `AudioTop1=1.0000`, `Text->ImageTop1=0.7395` | Unified HNSW + CSR |

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — Index and query your first hybrid GraphRAG store
- [User Manual](docs/manual.md) — Sync/async `GraphRagEngine`, Multimodal GraphRAG, `RagOptions`, all 5 embedding backends, and `AskAsync`
- [Architecture](docs/architecture.md) — Dual HNSW + CSR layout, `InMemoryCsrGraph` caching, HippoRAG PPR, and locking
- [Benchmarks](docs/benchmarks.md) — Baseline vs. optimized latencies and implementation notes
- [Sample Demo](samples/Glacier.Rag.Demo/Program.cs) · [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Rag` composes four core packages from the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** inside one address space:

- [Glacier.Vector](https://github.com/ian-cowley/Glacier.Vector) — SIMD HNSW and exact vector storage backing chunk retrieval
- [Glacier.Graph](https://github.com/ian-cowley/Glacier.Graph) — Forward-Star and CSR Personalized PageRank engine
- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — Local GGUF embedding and streaming synthesis engine
- [Glacier.Pdf](https://github.com/ian-cowley/Glacier.Pdf) — Extracts, visually recovers, and sanitizes PDF/HTML documents before GraphRAG indexing
- [Glacier.Bundle](https://github.com/ian-cowley/Glacier.Bundle) — Token-budgeted prompt compiler across tables, graphs, vectors, and Markdown trees

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
