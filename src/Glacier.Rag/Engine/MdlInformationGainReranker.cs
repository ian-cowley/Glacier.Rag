namespace Glacier.Rag.Engine;

using System;
using System.Collections.Generic;
using System.Text;
using Glacier.Bundle.Budgeting;

/// <summary>
/// A retrieved chunk annotated with its Minimum Description Length (MDL) marginal information gain
/// conditioned on all previously selected chunks.
/// </summary>
public readonly record struct MdlRankedChunk(
    HybridGraphScorer.ScoredChunk Chunk,
    double MarginalSurprisalBits,
    double BitsPerByte,
    double CompressionGainRatio,
    double MdlScore);

/// <summary>
/// Greedy submodular Minimum Description Length (MDL) marginal-information-gain reranker and
/// deduplicator for GraphRAG retrieval. Uses <see cref="ITokenSurprisalScorer"/> (defaulting to
/// <see cref="AdaptiveMarkovSurprisalScorer.Default"/>) so retrieved top-k chunks maximize unique
/// information per token instead of packing near-duplicate overlapping chunks.
/// </summary>
public static class MdlInformationGainReranker
{
    public const int DefaultMaxContextChars = 65_536;

    /// <summary>
    /// Reranks <paramref name="candidates"/> via greedy submodular MDL selection, maximizing
    /// relevance weighted by conditional compression gain (<c>-log2 P(chunk | selected_chunks)</c>).
    /// </summary>
    public static IReadOnlyList<MdlRankedChunk> RerankByInformationGain(
        IReadOnlyList<HybridGraphScorer.ScoredChunk> candidates,
        int topK,
        ITokenSurprisalScorer? scorer = null,
        double minCompressionGainRatio = 0.0,
        double relevanceWeight = 0.55,
        int maxContextChars = DefaultMaxContextChars)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        if (candidates.Count == 0 || topK <= 0)
        {
            return [];
        }

        ITokenSurprisalScorer effectiveScorer = scorer ?? AdaptiveMarkovSurprisalScorer.Default;
        double clampedRelWeight = double.IsFinite(relevanceWeight) ? Math.Clamp(relevanceWeight, 0.0, 1.0) : 0.55;
        double minGain = double.IsFinite(minCompressionGainRatio) ? Math.Clamp(minCompressionGainRatio, 0.0, 1.5) : 0.0;
        int ctxLimit = Math.Max(256, maxContextChars);

        double maxHybrid = 0.0;
        var pool = new List<(HybridGraphScorer.ScoredChunk Chunk, string Trimmed, int ByteCount, double UnconditionalBits)>(candidates.Count);

        for (int i = 0; i < candidates.Count; i++)
        {
            var c = candidates[i];
            if (string.IsNullOrWhiteSpace(c.Content))
            {
                continue;
            }

            string trimmed = c.Content.Trim();
            int byteCount = Encoding.UTF8.GetByteCount(trimmed);
            if (byteCount <= 0)
            {
                continue;
            }

            if (double.IsFinite(c.HybridScore) && c.HybridScore > maxHybrid)
            {
                maxHybrid = c.HybridScore;
            }

            double uncondBits = Math.Max(1e-9, SanitizeBits(effectiveScorer.ScoreSurprisalBits(trimmed.AsSpan())));
            pool.Add((c, trimmed, byteCount, uncondBits));
        }

        if (pool.Count == 0)
        {
            return [];
        }

        int limit = Math.Min(topK, pool.Count);
        bool[] used = new bool[pool.Count];
        var selected = new List<MdlRankedChunk>(limit);
        var contextSb = new StringBuilder(Math.Min(ctxLimit, 4096));

        for (int step = 0; step < limit; step++)
        {
            string currentContext = contextSb.Length > 0 ? contextSb.ToString() : string.Empty;
            ReadOnlySpan<char> ctxSpan = currentContext.AsSpan();

            int bestIdx = -1;
            double bestMdlScore = double.NegativeInfinity;
            double bestCondBits = 0.0;
            double bestBpb = 0.0;
            double bestGain = 0.0;

            for (int i = 0; i < pool.Count; i++)
            {
                if (used[i]) continue;

                var item = pool[i];
                double condBits = ctxSpan.IsEmpty
                    ? item.UnconditionalBits
                    : SanitizeBits(effectiveScorer.ScoreSurprisalBits(item.Trimmed.AsSpan(), ctxSpan));

                double bpb = condBits / item.ByteCount;
                double gainRatio = ctxSpan.IsEmpty
                    ? 1.0
                    : Math.Clamp(condBits / item.UnconditionalBits, 0.0, 1.5);

                if (!ctxSpan.IsEmpty && minGain > 0.0 && gainRatio < minGain)
                {
                    continue;
                }

                double normRel = maxHybrid > 1e-9 && double.IsFinite(item.Chunk.HybridScore)
                    ? Math.Clamp(item.Chunk.HybridScore / maxHybrid, 0.05, 1.0)
                    : 1.0;

                double normDensity = Math.Clamp(bpb / 6.0, 0.05, 1.0);
                double baseUtility = (clampedRelWeight * normRel) + ((1.0 - clampedRelWeight) * normDensity);
                double mdlScore = baseUtility * Math.Pow(Math.Max(0.0, gainRatio), 1.5);

                if (mdlScore > bestMdlScore)
                {
                    bestMdlScore = mdlScore;
                    bestIdx = i;
                    bestCondBits = condBits;
                    bestBpb = bpb;
                    bestGain = gainRatio;
                }
            }

            if (bestIdx < 0)
            {
                break;
            }

            used[bestIdx] = true;
            var winner = pool[bestIdx];
            selected.Add(new MdlRankedChunk(
                winner.Chunk,
                bestCondBits,
                bestBpb,
                bestGain,
                bestMdlScore));

            AppendBounded(contextSb, winner.Trimmed, ctxLimit);
        }

        return selected;
    }

    /// <summary>
    /// Convenience wrapper returning the deduplicated, information-gain-reranked
    /// <see cref="HybridGraphScorer.ScoredChunk"/> list for direct use in <see cref="GraphRagEngine"/>.
    /// </summary>
    public static List<HybridGraphScorer.ScoredChunk> DeduplicateAndRerank(
        IReadOnlyList<HybridGraphScorer.ScoredChunk> candidates,
        int topK,
        ITokenSurprisalScorer? scorer = null,
        double minCompressionGainRatio = 0.35,
        double relevanceWeight = 0.55)
    {
        IReadOnlyList<MdlRankedChunk> ranked = RerankByInformationGain(
            candidates,
            topK,
            scorer,
            minCompressionGainRatio,
            relevanceWeight);

        var result = new List<HybridGraphScorer.ScoredChunk>(ranked.Count);
        for (int i = 0; i < ranked.Count; i++)
        {
            result.Add(ranked[i].Chunk);
        }
        return result;
    }

    private static double SanitizeBits(double bits) =>
        double.IsFinite(bits) && bits > 0.0 ? bits : 0.0;

    private static void AppendBounded(StringBuilder sb, string text, int maxChars)
    {
        if (sb.Length >= maxChars || string.IsNullOrEmpty(text))
        {
            return;
        }

        int remaining = maxChars - sb.Length;
        if (sb.Length > 0)
        {
            if (remaining <= 1) return;
            sb.Append('\n');
            remaining--;
        }

        if (text.Length <= remaining)
        {
            sb.Append(text);
        }
        else
        {
            sb.Append(text, 0, remaining);
        }
    }
}
