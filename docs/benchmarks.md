# Glacier.Rag Benchmarks

Measured on physical hardware running .NET 10 (`Release`), before and after fusing embedding hash/projection passes, replacing regex scans in `EntityExtractor`, adding SIMD newline/period scanning to `DocumentChunker`, and pooling candidate scoring buffers in `HybridGraphScorer` and `GraphRagEngine`.

## Test Machine

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512F + FMA)
- **OS & Runtime:** Windows 11, .NET 10.0 (`Release`)
- **Methodology:** 3 warmup iterations followed by the median of 5 timed batches; allocations recorded with `GC.GetAllocatedBytesForCurrentThread()`.

## Results

| Benchmark | Workload | Baseline | Optimized | Speedup | Managed Allocations |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `FastHashEmbeddingModel` (384D) | Single-pass fused FNV-1a token + trigram hash + L2 norm | 1,306.3 ns | 627.8 ns | 2.08x | 0 B (unchanged) |
| `FastHashEmbeddingModel` (1536D) | Single-pass fused FNV-1a token + trigram hash + L2 norm | 1,366.9 ns | 656.2 ns | 2.08x | 0 B (unchanged) |
| `LinearProjectionEmbeddingModel` (384->128) | 4-row register-tiled AVX-512 GEMV + unrolled norm | 3.37 us | 2.20 us | 1.53x | 0 B (unchanged) |
| `LinearProjectionEmbeddingModel` (1536->384) | 4-row register-tiled AVX-512 GEMV + unrolled norm | 25.78 us | 22.64 us | 1.14x | 0 B (unchanged) |
| `LinearProjectionEmbeddingModel` (4096->768) | 4-row register-tiled AVX-512 GEMV + unrolled norm | 141.84 us | 130.02 us | 1.09x | 0 B (unchanged) |
| `DocumentChunker.ChunkText` | ~100 KB spec (`maxChunkLength=512`, `overlap=64`, 275 chunks) | 84.59 us | 40.76 us | 2.08x | 321.7 KB -> 315.8 KB |
| `EntityExtractor.Extract` | 50 mixed technical paragraphs (246 entities, 213 triplets) | 79.54 us | 47.67 us | 1.67x | 180.3 KB -> 61.4 KB (2.94x less) |
| `HybridGraphScorer.ScoreAndRerankHippoRag` | 2,000-node / 4,000-edge `CsrGraphStore`, 36 candidates, Top 5 | 184.62 us | 86.47 us | 2.14x | 26.1 KB -> 5.6 KB (4.64x less) |
| `GraphRagEngine.IndexDocument` | 500 multi-entity documents (`FastHashEmbeddingModel(384)`) | 81.43 ms (6,140 docs/s) | 51.99 ms (9,618 docs/s) | 1.57x | 1,500.3 KB -> 1,201.0 KB |
| `GraphRagEngine.Retrieve` | 2,000-doc corpus, `TopK=5`, `MaxGraphHops=2` | 80.21 us | 59.27 us | 1.35x | 19.9 KB -> 17.9 KB |

## Multimodal GraphRAG Retrieval Verification (`v1.6.0`)

Measured end-to-end in `MultimodalGraphRagTests.EmbeddingGemma2RagAdapter_RealLocalWeights_MultimodalGraphRagEndToEnd` on the same machine using real local `embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf` weights configured at `256d` Matryoshka output (indexing text documents, 48x48 RGB images, 16 kHz mono audio, and 2-frame RGB video clips into a single `GraphRagEngine`):

| Query Modality -> Target | FilterModality | Top-1 Cosine Score | Outcome |
| :--- | :--- | ---: | :--- |
| Image (`48x48` crimson swatch) -> Image | `MediaAssetKind.Image` | `1.0000` | Exact Top-1 hit (`img_red_media`) |
| Audio (`16 kHz` 440 Hz tone) -> Audio | `MediaAssetKind.Audio` | `1.0000` | Exact Top-1 hit (`aud_440hz_media`) |
| Text (`"bright red square"`) -> Image | `MediaAssetKind.Image` | `0.7395` | Cross-modal Top-1 hit (`img_red_media`) |

## Implementation Notes

- **Multimodal HNSW + CSR fusion (`EmbeddingGemma2RagAdapter`, `GraphRagEngine`):** `RetrieveMultimodal` rents temporary query-accumulation spans from `ArrayPool<float>.Shared`, normalizes fused multi-modal query vectors in place, and increases HNSW oversampling from `4x` to `16x` when `FilterModality` is set so post-search modality filtering does not starve `TopK`. Matryoshka truncation (`768 -> 512 / 256 / 128`) re-normalizes vectors in FP64 accumulation to unit norm (`0.9999..1.0001`).

- **Lexical hashing (`FastHashEmbeddingModel`, `SimdEmbeddingMath`):** Word tokenization, dual FNV-1a token hashing, and rolling character trigram accumulation now run in one span pass over a 128-byte ASCII separator table with Barrett `FastMod` for non-power-of-two dimensions (`384`, `768`, `1536`) and bitmasking for powers of two. Output vectors match the baseline SHA-256 checksums across dimensions `8` through `1536`. `NormalizeL2InPlace` uses 4-accumulator AVX-512/AVX2 loops to saturate dual FMA units.
- **Entity & triplet extraction (`EntityExtractor`):** `SearchValues<string>.IndexOfAny` over 35 case-insensitive trigger phrases actually slowed 50-paragraph extraction to `174.47 us` because short phrases triggered heavy multi-pattern runtime scanning. Switching to SIMD `IndexOfAnyInRange('A', 'Z')` jumps for PascalCase/acronym bounds and a first-letter switch for relation verbs dropped latency to `47.67 us` (`2.94x` fewer allocations) while preserving exact entity and triplet output. Queries skip triplet scanning altogether via `ExtractEntitiesOnly`.
- **Reranking & retrieval (`HybridGraphScorer`, `InMemoryCsrGraph`, `GraphRagEngine`):** Candidate scoring packs ranks and scores into a pooled `CandidateSlot[]` buffer, stacks up to 32 PPR seed IDs, and defers `GraphRelation` and formatted `PPR_{p:F5}` string creation until after Top-K truncation. `InMemoryCsrGraph` stores unique case-folded IDs inline without allocating per-node lists unless a case collision occurs, and `GraphRagEngine.Retrieve` pools query embedding vectors via `ArrayPool<float>.Shared`.
- **Linear projection precision (`LinearProjectionEmbeddingModel`):** 2x-unrolled 4-row ZMM accumulation stays strictly at `0 B` steady-state heap allocations; floating-point reassociation stays within `2.98E-08` max absolute difference versus scalar FP64 reference weights.
