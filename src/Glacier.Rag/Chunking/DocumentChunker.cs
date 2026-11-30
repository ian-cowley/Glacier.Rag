namespace Glacier.Rag.Chunking;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

/// <summary>
/// A chunk of text extracted from a parent document with line and character boundaries.
/// </summary>
public sealed class DocumentChunk
{
    public required string ChunkId { get; init; }
    public required string DocumentId { get; init; }
    public required int ChunkIndex { get; init; }
    public required string Content { get; init; }
    public required int StartChar { get; init; }
    public required int EndChar { get; init; }
    public Dictionary<string, string> Metadata { get; init; } = new(StringComparer.OrdinalIgnoreCase);

    public override string ToString() => $"[{DocumentId}#{ChunkIndex}] {Content}";
}

/// <summary>
/// Document chunker supporting paragraph- and sentence-aware sliding character windows.
/// </summary>
public static class DocumentChunker
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static List<DocumentChunk> ChunkText(
        string documentId,
        string text,
        int maxChunkLength = 512,
        int overlap = 64)
    {
        if (maxChunkLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxChunkLength), "Maximum chunk length must be positive.");
        if (overlap < 0 || overlap >= maxChunkLength)
            throw new ArgumentOutOfRangeException(nameof(overlap), "Overlap must be non-negative and strictly less than maxChunkLength.");

        if (string.IsNullOrEmpty(text)) return [];

        int estChunks = Math.Max(1, (text.Length / Math.Max(1, maxChunkLength - overlap)) + 1);
        var chunks = new List<DocumentChunk>(Math.Min(estChunks, 65536));
        int chunkIdx = 0;
        int currentPos = 0;
        ReadOnlySpan<char> textSpan = text.AsSpan();

        while (currentPos < text.Length)
        {
            int remaining = text.Length - currentPos;
            int take = Math.Min(maxChunkLength, remaining);

            // If we are not at the end of the text, try to break at paragraph or sentence boundary
            if (currentPos + take < text.Length)
            {
                int naturalBreak = FindNaturalBreak(textSpan, currentPos, take);
                if (naturalBreak > currentPos + (take / 2))
                {
                    take = naturalBreak - currentPos;
                }
            }

            int sliceStart = currentPos;
            int sliceEnd = currentPos + take;
            while (sliceStart < sliceEnd && IsWhitespaceFast(textSpan[sliceStart]))
                sliceStart++;
            while (sliceEnd > sliceStart && IsWhitespaceFast(textSpan[sliceEnd - 1]))
                sliceEnd--;

            if (sliceStart < sliceEnd)
            {
                string chunkContent = text.Substring(sliceStart, sliceEnd - sliceStart);
                chunks.Add(new DocumentChunk
                {
                    ChunkId = $"{documentId}_{chunkIdx}",
                    DocumentId = documentId,
                    ChunkIndex = chunkIdx++,
                    Content = chunkContent,
                    StartChar = sliceStart,
                    EndChar = sliceEnd
                });
            }

            if (currentPos + take >= text.Length) break;

            // Advance by (take - effectiveOverlap), capping overlap at half of take when naturalBreak shrinks a chunk.
            int effectiveOverlap = Math.Min(overlap, take / 2);
            int step = Math.Max(1, take - effectiveOverlap);
            currentPos += step;
        }

        return chunks;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsWhitespaceFast(char c)
    {
        if (c > ' ')
        {
            return c >= 128 && char.IsWhiteSpace(c);
        }
        // In ASCII <= 0x20, whitespace is space (0x20), tab/LF/VT/FF/CR (0x09..0x0D), FS/GS/RS/US (0x1C..0x1F)
        return c == ' ' || (uint)(c - '\t') <= ('\r' - '\t') || (uint)(c - '\x1C') <= ('\x1F' - '\x1C');
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int FindNaturalBreak(ReadOnlySpan<char> text, int start, int maxLen)
    {
        int limit = start + maxLen;
        int minBreak = start + (maxLen / 2);
        int windowLen = limit - minBreak;
        if (windowLen <= 0)
            return limit;

        ReadOnlySpan<char> window = text.Slice(minBreak, windowLen);

        // 1 & 2. SIMD scan for newlines from right to left to match double-newline priority,
        // remembering the rightmost single '\n' for fallback.
        int lastSingleNewline = -1;
        int searchLen = windowLen;
        while (searchLen > 0)
        {
            int rel = window.Slice(0, searchLen).LastIndexOf('\n');
            if (rel < 0)
                break;

            int i = minBreak + rel;
            if (lastSingleNewline < 0)
                lastSingleNewline = i + 1;

            // Match original priority: at index i, check \r\n\r\n (when text[i]=='\r' isn't this \n, wait: original checked i at '\r' OR '\n'!)
            // Specifically: original decremented i from limit-1 down to minBreak:
            //   - if i+3 < len && [i..i+3] == "\r\n\r\n" -> return min(limit, i + 4)
            //   - if i+1 < len && [i..i+1] == "\n\n" -> return min(limit, i + 2)
            // Notice '\r' can only start "\r\n\r\n" at idx = i - 1 when text[i] == '\n'.
            // Check "\n\n" starting at i first? Careful: if text is "\r\n\r\n" and both i=k (at '\r') and i=k+2? No, i+2 is '\r', i+3 is '\n'. Wait:
            // If text is "A\r\n\r\nB" at indices [0]='A', [1]='\r', [2]='\n', [3]='\r', [4]='\n', [5]='B':
            // '\n' occurs at i=4 and i=2! At idx=1 ([1]='\r'), i+3=4 < len -> returns min(limit, 5)!
            if (i >= minBreak + 1 && i + 2 < text.Length &&
                text[i - 1] == '\r' && text[i + 1] == '\r' && text[i + 2] == '\n')
            {
                return Math.Min(limit, i + 3);
            }
            if (i + 1 < text.Length && text[i + 1] == '\n')
            {
                return Math.Min(limit, i + 2);
            }

            // Also check if i is the second '\n' of a '\r\n\r\n' where text[i-3..i] == "\r\n\r\n" and i-3 >= minBreak!
            if (i - 3 >= minBreak &&
                text[i - 3] == '\r' && text[i - 2] == '\n' && text[i - 1] == '\r')
            {
                return Math.Min(limit, i + 1);
            }

            searchLen = rel;
        }

        if (lastSingleNewline >= 0)
            return lastSingleNewline;

        // 3. SIMD scan for period + space (sentence boundary)
        searchLen = windowLen;
        while (searchLen > 0)
        {
            int rel = window.Slice(0, searchLen).LastIndexOf('.');
            if (rel < 0)
                break;

            int i = minBreak + rel;
            if (i + 1 == text.Length || IsWhitespaceFast(text[i + 1]))
                return i + 1;

            searchLen = rel;
        }

        // 4. Backward whitespace scan
        for (int i = limit - 1; i >= minBreak; i--)
        {
            if (IsWhitespaceFast(text[i]))
                return i + 1;
        }

        return limit;
    }
}
