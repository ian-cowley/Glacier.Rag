# Tutorial 01: Getting Started with Glacier.Rag

Build an in-process GraphRAG pipeline in `.NET 10` that chunks technical text, indexes embeddings, extracts entity relationships into a graph, and builds a sanitized augmented prompt.

## What You Build

You load two architecture paragraphs into `GraphRagEngine` using the offline `FastHashEmbeddingModel`, run a multi-hop hybrid retrieval query, and inspect both vector scores and graph triplets.

## Step 1: Create the Project

```powershell
dotnet new console -n RagQuickstart
cd RagQuickstart
dotnet add package Glacier.Rag
```

## Step 2: Index Documents and Query Hybrid Vector + Graph Context

Replace `Program.cs` with the following self-contained pipeline:

```csharp
using Glacier.Rag.Embeddings;
using Glacier.Rag.Engine;

using var rag = new GraphRagEngine(new FastHashEmbeddingModel(384));

rag.IndexDocument("SPEC-LEDGER", """
    The LedgerService manages all double-entry ledger transactions.
    LedgerService depends on SqlServerDatabase for durable ACID storage.
    CustomerRecord streams from SqlServerDatabase with zero buffering.
    """);

rag.IndexDocument("SPEC-AUTH", """
    AuthenticationHandler validates JWT claims and extracts TenantId.
    AuditLogger records privileged actions in SecurityAuditStore.
    """);

string query = "How does CustomerRecord stream data?";
HybridRetrievalResult result = rag.Retrieve(query, new RagOptions
{
    TopK = 3,
    MaxGraphHops = 2
});

Console.WriteLine($"Indexed {rag.IndexedChunksCount} chunks, {rag.GraphNodeCount} nodes, {rag.GraphEdgeCount} edges.");

foreach (var rel in result.GraphRelations)
{
    Console.WriteLine($"Graph hop: {rel.Source} --[{rel.Relation}]--> {rel.Target}");
}

string prompt = rag.BuildAugmentedPrompt(query, result);
Console.WriteLine("\nSanitized prompt preview:\n" + prompt);
```

## Step 3: Run the Program and Sample Demo

```powershell
dotnet run -c Release
```

To see warm retrieval latency benchmarks and optional live GGUF answer synthesis via `Glacier.Inference`, run the repository demo:

```powershell
dotnet run --project samples/Glacier.Rag.Demo/Glacier.Rag.Demo.csproj -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) to configure `OpenAiEmbeddingModel`, `GlacierInferenceEmbeddingModel`, `LinearProjectionEmbeddingModel`, and `AskAsync`.
- Review [Architecture](../architecture.md) for cached `InMemoryCsrGraph` snapshots, HippoRAG Personalized PageRank scoring, and `PromptSanitizer` injection defenses.
- Check [Benchmarks](../benchmarks.md) for measured latencies and memory allocations across 2,000-document corpora.
