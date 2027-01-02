# Changelog

All notable changes to `Glacier.Rag` are documented here.

## v1.7.0 (2026-12-30)

- Added `IVisualPageAnalyzer` / `PdfVisualIngestionRouter` for routing sparse or image-required PDF pages to vision models and zero-spawn `GitHeadDeltaTracker` (`.git/HEAD` + `packed-refs` reader) (`PR #23`).

## v1.6.1 (2026-12-15)

- Aligned `Glacier.Vector` (`2.0.0`) package dependency.

## v1.6.0 (2026-12-14)

- **Multimodal GraphRAG (`IMultimodalEmbeddingModel`, `EmbeddingGemma2RagAdapter`, `GraphRagEngine`):**
  - Added `IMultimodalEmbeddingModel` extending `IEmbeddingModel` with unified-space RGB24 image, 16 kHz mono PCM audio, and multi-frame RGB24 video embeddings (`GenerateImageEmbedding`, `GenerateAudioEmbedding`, `GenerateVideoEmbedding`) plus `SupportedDimensions`.
  - Added zero-new-dependency `EmbeddingGemma2RagAdapter` wrapping `Glacier.Inference.Embedding.EmbeddingGemma2Model` (and optional `mmproj` projector) with Matryoshka truncation (`768 | 512 | 256 | 128`) and in-place L2 re-normalization (`TruncateAndRenormalize`).
  - Added `GraphRagEngine.IndexMediaAsset(MediaAssetInput)` and `GraphRagEngine.RetrieveMultimodal(MultimodalQuery, RagOptions?)` supporting `MediaAssetKind` (`Image`, `Audio`, `Video`), optional `FilterModality` oversampled HNSW filtering (`16x`), fused text + media query vectors, and caption entity/triplet linking in `GraphStore`.
  - Verified live on `embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf` at `256d` (`ImageTop1 = 1.0000`, `AudioTop1 = 1.0000`, `Text->ImageTop1 = 0.7395`; `91/91` tests passing).
- **Loopback Proxy Isolation (`OpenAiEmbeddingModel`):**
  - Bypassed `HTTP_PROXY` automatically for loopback targets (`localhost`, `127.0.0.1`, `::1`) when callers do not pass a custom `HttpClient`.
- **Dependencies:**
  - Aligned `Glacier.Inference` package dependency to `1.15.0`.

## v1.5.1 (2026-12-09)

- Aligned `Glacier.Inference` package dependency to `1.13.1`.

## v1.5.0 (2026-12-09)

- **MDL Marginal-Information-Gain Reranking (`MdlInformationGainReranker`, `GraphRagEngine`):** Added Native AOT-safe greedy submodular conditional-surprisal deduplication and reranking backed by `Glacier.Bundle 1.2.0` (`ITokenSurprisalScorer` / `AdaptiveMarkovSurprisalScorer`), opt-in via `RagOptions.EnableMdlReranking` and `MinMdlCompressionGainRatio`.

## v1.4.6 (2026-12-07)

- Aligned `Glacier.Inference` package dependency to `1.12.0`.

## v1.4.5 (2026-12-06)

- Aligned `Glacier.Graph` (`1.3.0`), `Glacier.Inference` (`1.11.0`), and `Glacier.Vector` (`1.4.0`) package dependencies.

## v1.4.4 (2026-11-30)

- Optimized `FastHashEmbeddingModel`, `LinearProjectionEmbeddingModel`, `DocumentChunker`, `EntityExtractor`, and HippoRAG Personalized PageRank CPU paths (`1fb1e06`).
- Standardized repository documentation (`README.md`, `docs/manual.md`, `docs/architecture.md`, `docs/benchmarks.md`) and aligned `Glacier.Inference` (`1.10.3`) and `Glacier.Vector` (`1.3.2`).

## v1.4.3

- Cached CSR graph compilation (`InMemoryCsrGraph`) for HippoRAG Personalized PageRank reranking (`HybridGraphScorer.ScoreAndRerankHippoRag`).
- Tightened numeric acronym regex in `EntityExtractor` to prevent false-positive entity nodes.
- Added chunk overlap floor handling in `DocumentChunker` when natural breaks shorten trailing slices.
- Aligned `Glacier.Graph`, `Glacier.Inference`, and `Glacier.Vector` dependencies.

## v1.2.0

- Added native `OpenAiEmbeddingModel` with `ProbeDimensionsAsync`, `CreateAutoAsync`, and batched `GenerateEmbeddingsAsync` for OpenAI-compatible and NPU sidecar `/v1/embeddings` servers.
- Upgraded `HybridGraphScorer` with full reciprocal rank fusion (RRF) and multi-hop graph candidate expansion.
- Hardened `GraphRagEngine` disposal using lock-free `_activeOps` draining and non-blocking async I/O.

## v1.0.2

- Initial public release unifying `Glacier.Vector` HNSW search, `Glacier.Graph` CSR traversal, `EntityExtractor`, and `Glacier.Inference` streaming generation.
