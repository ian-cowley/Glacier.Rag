namespace Glacier.Rag.Extraction;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

public readonly record struct EntityTriplet(string Subject, string Predicate, string Object);

/// <summary>
/// High-speed entity and relational triplet extractor for enterprise domain text.
/// Extracts key concepts, types, APIs, acronyms, quoted terms, and multi-hop relationships for insertion into Glacier.Graph.
/// </summary>
public static partial class EntityExtractor
{
    [GeneratedRegex(@"""([^""\r\n]{2,50})""|'([^'\r\n]{2,50})'")]
    private static partial Regex QuotedRegex();

    private const byte FlagWord = 1;
    private const byte FlagUpper = 2;
    private const byte FlagLower = 4;
    private const byte FlagDigit = 8;
    private const byte FlagUnderscore = 16;

    private static readonly byte[] AsciiCharMask = BuildAsciiCharMask();

    private static readonly (string Phrase, string Relation)[] RelationTriggers =
    [
        ("implements", "IMPLEMENTS"),
        ("inherits from", "INHERITS_FROM"),
        ("depends on", "DEPENDS_ON"),
        ("streams from", "STREAMS_FROM"),
        ("queries", "QUERIES"),
        ("validates", "VALIDATES"),
        ("records", "RECORDS"),
        ("routes to", "ROUTES_TO"),
        ("contains", "CONTAINS"),
        ("uses", "USES"),
        ("produces", "PRODUCES"),
        ("stores", "STORES"),
        ("manages", "MANAGES"),
        ("connects to", "CONNECTS_TO"),
        ("communicates with", "COMMUNICATES_WITH"),
        ("invokes", "INVOKES"),
        ("calls", "CALLS"),
        ("publishes to", "PUBLISHES_TO"),
        ("subscribes to", "SUBSCRIBES_TO"),
        ("writes to", "WRITES_TO"),
        ("reads from", "READS_FROM"),
        ("processes", "PROCESSES"),
        ("transforms", "TRANSFORMS"),
        ("authenticates with", "AUTHENTICATES_WITH"),
        ("authorizes", "AUTHORIZES"),
        ("loads", "LOADS"),
        ("persists to", "PERSISTS_TO"),
        ("serializes", "SERIALIZES"),
        ("deserializes", "DESERIALIZES"),
        ("dispatches to", "DISPATCHES_TO"),
        ("indexes", "INDEXES"),
        ("integrates with", "INTEGRATES_WITH"),
        ("exposes", "EXPOSES"),
        ("consumes", "CONSUMES"),
        ("notifies", "NOTIFIES")
    ];

    // Bitmask of ASCII 'a'..'z' (bit c - 'a') indicating whether any trigger starts with that letter.
    private static readonly uint TriggerStartLetterMask = BuildTriggerStartLetterMask();

    private readonly record struct EntityOccurrence(int Start, int End, string Value, int Priority);

    private readonly record struct MatchedTrigger(int TriggerIndex, int PhraseIndex, int PhraseLength);

    private static byte[] BuildAsciiCharMask()
    {
        var table = new byte[128];
        for (int i = 0; i < 128; i++)
        {
            char c = (char)i;
            if (c >= 'A' && c <= 'Z')
                table[i] = FlagWord | FlagUpper;
            else if (c >= 'a' && c <= 'z')
                table[i] = FlagWord | FlagLower;
            else if (c >= '0' && c <= '9')
                table[i] = FlagWord | FlagDigit;
            else if (c == '_')
                table[i] = FlagWord | FlagUnderscore;
        }
        return table;
    }

    private static uint BuildTriggerStartLetterMask()
    {
        uint mask = 0;
        for (int i = 0; i < RelationTriggers.Length; i++)
        {
            mask |= 1u << (RelationTriggers[i].Phrase[0] - 'a');
        }
        return mask;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsWordChar(char c, ref byte maskTableRef)
    {
        if (c < 128)
            return Unsafe.Add(ref maskTableRef, c) != 0;

        if (char.IsLetterOrDigit(c))
            return true;

        UnicodeCategory cat = CharUnicodeInfo.GetUnicodeCategory(c);
        return cat == UnicodeCategory.ConnectorPunctuation || cat == UnicodeCategory.NonSpacingMark;
    }

    /// <summary>
    /// Extracts entities (nodes) and relational triplets (edges) from document text.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (List<string> Entities, List<EntityTriplet> Triplets) Extract(string text)
    {
        var triplets = new List<EntityTriplet>();

        if (string.IsNullOrWhiteSpace(text))
            return ([], triplets);

        var rawOccurrences = new List<EntityOccurrence>(16);
        ReadOnlySpan<char> textSpan = text.AsSpan();
        CollectOccurrences(textSpan, rawOccurrences);

        if (rawOccurrences.Count == 0)
            return ([], triplets);

        if (rawOccurrences.Count > 1)
        {
            rawOccurrences.Sort(static (a, b) =>
            {
                int cmp = a.Start.CompareTo(b.Start);
                return cmp != 0 ? cmp : a.Priority.CompareTo(b.Priority);
            });
        }

        var entities = new HashSet<string>(rawOccurrences.Count, StringComparer.OrdinalIgnoreCase);
        var foundEntitiesInOrder = new List<string>(rawOccurrences.Count);
        for (int i = 0; i < rawOccurrences.Count; i++)
        {
            string val = rawOccurrences[i].Value;
            if (entities.Add(val))
            {
                foundEntitiesInOrder.Add(val);
            }
        }

        // 4. Extract relation triplets using cached occurrences & zero-regex sentence-span scans
        if (rawOccurrences.Count >= 2)
        {
            int segStart = 0;
            for (int pos = 0; pos <= text.Length; pos++)
            {
                if (pos == text.Length || text[pos] == '.' || text[pos] == ';' || text[pos] == '\n')
                {
                    int sentStart = segStart;
                    int sentEnd = pos;
                    while (sentStart < sentEnd && IsWhitespaceFast(textSpan[sentStart]))
                        sentStart++;
                    while (sentEnd > sentStart && IsWhitespaceFast(textSpan[sentEnd - 1]))
                        sentEnd--;

                    if (sentStart < sentEnd)
                    {
                        ScanSentenceTriplets(textSpan, sentStart, sentEnd, rawOccurrences, triplets);
                    }

                    segStart = pos + 1;
                }
            }
        }

        // 5. Fallback: If entities co-occur in the same chunk, link adjacent document occurrences with RELATED_TO
        int linkLimit = Math.Min(foundEntitiesInOrder.Count - 1, 6);
        for (int i = 0; i < linkLimit; i++)
        {
            string a = foundEntitiesInOrder[i];
            string b = foundEntitiesInOrder[i + 1];
            if (!a.Equals(b, StringComparison.OrdinalIgnoreCase))
            {
                triplets.Add(new EntityTriplet(a, "RELATED_TO", b));
            }
        }

        return (foundEntitiesInOrder, triplets);
    }

    /// <summary>
    /// Fast path used by query retrieval when only extracted entities (not sentence triplets) are needed.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static List<string> ExtractEntitiesOnly(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [];

        var rawOccurrences = new List<EntityOccurrence>(8);
        CollectOccurrences(text.AsSpan(), rawOccurrences);

        if (rawOccurrences.Count == 0)
            return [];

        if (rawOccurrences.Count == 1)
            return [rawOccurrences[0].Value];

        rawOccurrences.Sort(static (a, b) =>
        {
            int cmp = a.Start.CompareTo(b.Start);
            return cmp != 0 ? cmp : a.Priority.CompareTo(b.Priority);
        });

        var entities = new HashSet<string>(rawOccurrences.Count, StringComparer.OrdinalIgnoreCase);
        var foundEntitiesInOrder = new List<string>(rawOccurrences.Count);
        for (int i = 0; i < rawOccurrences.Count; i++)
        {
            string val = rawOccurrences[i].Value;
            if (entities.Add(val))
            {
                foundEntitiesInOrder.Add(val);
            }
        }

        return foundEntitiesInOrder;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsWhitespaceFast(char c)
    {
        if (c > ' ')
            return c >= 128 && char.IsWhiteSpace(c);
        return c == ' ' || (uint)(c - '\t') <= ('\r' - '\t') || (uint)(c - '\x1C') <= ('\x1F' - '\x1C');
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CollectOccurrences(ReadOnlySpan<char> span, List<EntityOccurrence> rawOccurrences)
    {
        // 1. Quoted terms (only touch Regex when '"' or '\'' actually appears)
        if (span.IndexOfAny('"', '\'') >= 0)
        {
            foreach (ValueMatch match in QuotedRegex().EnumerateMatches(span))
            {
                ReadOnlySpan<char> inner = span.Slice(match.Index + 1, match.Length - 2).Trim();
                if (inner.Length >= 2 && !IsCommonKeyword(inner))
                {
                    rawOccurrences.Add(new EntityOccurrence(match.Index, match.Index + match.Length, inner.ToString(), Priority: 0));
                }
            }
        }

        // 2 & 3. SIMD jump over prose directly to next [A-Z]; both PascalCase and Acronym MUST contain [A-Z].
        int len = span.Length;
        ref char textRef = ref MemoryMarshal.GetReference(span);
        ref byte maskTableRef = ref MemoryMarshal.GetArrayDataReference(AsciiCharMask);

        int searchIdx = 0;
        while (searchIdx < len)
        {
            int hitRel = span.Slice(searchIdx).IndexOfAnyInRange('A', 'Z');
            if (hitRel < 0)
                break;

            int upperPos = searchIdx + hitRel;

            // Expand backward to find the start of this maximal \w+ token
            int tokStart = upperPos;
            byte combinedMask = FlagWord | FlagUpper;
            bool allAscii = true;

            while (tokStart > 0)
            {
                char pc = Unsafe.Add(ref textRef, tokStart - 1);
                if (pc < 128)
                {
                    byte m = Unsafe.Add(ref maskTableRef, pc);
                    if (m == 0)
                        break;
                    combinedMask |= m;
                    tokStart--;
                }
                else
                {
                    if (!IsWordChar(pc, ref maskTableRef))
                        break;
                    allAscii = false;
                    tokStart--;
                }
            }

            // Expand forward to find the end of this maximal \w+ token
            int tokEnd = upperPos + 1;
            while (tokEnd < len)
            {
                char nc = Unsafe.Add(ref textRef, tokEnd);
                if (nc < 128)
                {
                    byte m = Unsafe.Add(ref maskTableRef, nc);
                    if (m == 0)
                        break;
                    combinedMask |= m;
                    tokEnd++;
                }
                else
                {
                    if (!IsWordChar(nc, ref maskTableRef))
                        break;
                    allAscii = false;
                    tokEnd++;
                }
            }

            searchIdx = tokEnd + 1;

            int tokLen = tokEnd - tokStart;
            if (!allAscii || tokLen < 2)
                continue;

            byte firstMask = Unsafe.Add(ref maskTableRef, Unsafe.Add(ref textRef, tokStart));

            // PascalCase: \b[I]?[A-Z][a-zA-Z0-9]{2,}\b  <==> tokLen >= 3 && starts with [A-Z] && all in [a-zA-Z0-9]
            bool isPascal = tokLen >= 3
                && (firstMask & FlagUpper) != 0
                && (combinedMask & FlagUnderscore) == 0;

            // Acronym: \b(?=[A-Z0-9_]*[A-Z])[A-Z0-9_]{2,8}\b <==> tokLen in 2..8 && all in [A-Z0-9_] && has [A-Z]
            bool isAcronym = tokLen <= 8
                && (combinedMask & FlagLower) == 0;

            if (isPascal || isAcronym)
            {
                ReadOnlySpan<char> tokSpan = span.Slice(tokStart, tokLen);
                if (!IsCommonKeyword(tokSpan))
                {
                    int priority = isPascal ? 1 : 2;
                    rawOccurrences.Add(new EntityOccurrence(tokStart, tokEnd, tokSpan.ToString(), priority));
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScanSentenceTriplets(
        ReadOnlySpan<char> textSpan,
        int sentStart,
        int sentEnd,
        List<EntityOccurrence> occurrences,
        List<EntityTriplet> triplets)
    {
        int occCount = occurrences.Count;
        int firstInSentence = LowerBound(occurrences, sentStart);
        // Need at least 2 occurrences in this sentence to form a (Subject, Predicate, Object) triplet
        if (firstInSentence + 1 >= occCount || occurrences[firstInSentence + 1].Start >= sentEnd)
            return;

        Span<MatchedTrigger> matches = stackalloc MatchedTrigger[16];
        List<MatchedTrigger>? overflowMatches = null;
        int matchCount = 0;

        ref char textRef = ref MemoryMarshal.GetReference(textSpan);
        uint startMask = TriggerStartLetterMask;

        // Single pass over words in [sentStart, sentEnd), matching relation phrases by first-word dispatch
        int pos = sentStart + 1; // phraseIdx > sentStart is required
        while (pos < sentEnd)
        {
            char c = Unsafe.Add(ref textRef, pos);
            uint lowerC = (uint)c | 0x20u;
            uint alphaIdx = lowerC - 'a';

            // Fast check: must start a word boundary (!IsLetterOrDigit on left) and start with an active trigger letter
            if (alphaIdx < 26u && (startMask & (1u << (int)alphaIdx)) != 0)
            {
                char prev = Unsafe.Add(ref textRef, pos - 1);
                if (!char.IsLetterOrDigit(prev))
                {
                    int triggerIdx = MatchTriggerAt(textSpan, pos, sentEnd, out int phraseLen);
                    if (triggerIdx >= 0)
                    {
                        int end = pos + phraseLen;
                        if (end >= sentEnd || !char.IsLetterOrDigit(Unsafe.Add(ref textRef, end)))
                        {
                            var mt = new MatchedTrigger(triggerIdx, pos, phraseLen);
                            if (overflowMatches != null)
                            {
                                overflowMatches.Add(mt);
                            }
                            else if (matchCount < matches.Length)
                            {
                                matches[matchCount++] = mt;
                            }
                            else
                            {
                                overflowMatches = new List<MatchedTrigger>(32);
                                for (int k = 0; k < matchCount; k++)
                                    overflowMatches.Add(matches[k]);
                                overflowMatches.Add(mt);
                            }
                            pos = end + 1;
                            continue;
                        }
                    }
                }
            }

            // Advance past rest of current alphanumeric run if inside a word to avoid checking middle letters
            if (char.IsLetterOrDigit(c))
            {
                pos++;
                while (pos < sentEnd && char.IsLetterOrDigit(Unsafe.Add(ref textRef, pos)))
                    pos++;
            }
            pos++;
        }

        if (overflowMatches != null)
        {
            overflowMatches.Sort(static (a, b) =>
            {
                int cmp = a.TriggerIndex.CompareTo(b.TriggerIndex);
                return cmp != 0 ? cmp : a.PhraseIndex.CompareTo(b.PhraseIndex);
            });
            for (int m = 0; m < overflowMatches.Count; m++)
            {
                EmitTriggerTriplet(occurrences, firstInSentence, sentEnd, overflowMatches[m], triplets);
            }
        }
        else if (matchCount > 0)
        {
            if (matchCount > 1)
            {
                matches.Slice(0, matchCount).Sort(static (a, b) =>
                {
                    int cmp = a.TriggerIndex.CompareTo(b.TriggerIndex);
                    return cmp != 0 ? cmp : a.PhraseIndex.CompareTo(b.PhraseIndex);
                });
            }
            for (int m = 0; m < matchCount; m++)
            {
                EmitTriggerTriplet(occurrences, firstInSentence, sentEnd, matches[m], triplets);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int MatchTriggerAt(ReadOnlySpan<char> text, int pos, int sentEnd, out int phraseLen)
    {
        int rem = sentEnd - pos;
        ReadOnlySpan<char> tail = text.Slice(pos, rem);
        char c0 = (char)(tail[0] | 0x20);
        switch (c0)
        {
            case 'a':
                if (rem >= 18 && tail.StartsWith("authenticates with", StringComparison.OrdinalIgnoreCase)) { phraseLen = 18; return 23; }
                if (rem >= 10 && tail.StartsWith("authorizes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 24; }
                break;
            case 'c':
                if (rem >= 17 && tail.StartsWith("communicates with", StringComparison.OrdinalIgnoreCase)) { phraseLen = 17; return 14; }
                if (rem >= 11 && tail.StartsWith("connects to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 11; return 13; }
                if (rem >= 8 && tail.StartsWith("contains", StringComparison.OrdinalIgnoreCase)) { phraseLen = 8; return 8; }
                if (rem >= 8 && tail.StartsWith("consumes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 8; return 33; }
                if (rem >= 5 && tail.StartsWith("calls", StringComparison.OrdinalIgnoreCase)) { phraseLen = 5; return 16; }
                break;
            case 'd':
                if (rem >= 13 && tail.StartsWith("dispatches to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 13; return 29; }
                if (rem >= 12 && tail.StartsWith("deserializes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 12; return 28; }
                if (rem >= 10 && tail.StartsWith("depends on", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 2; }
                break;
            case 'e':
                if (rem >= 7 && tail.StartsWith("exposes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 32; }
                break;
            case 'i':
                if (rem >= 15 && tail.StartsWith("integrates with", StringComparison.OrdinalIgnoreCase)) { phraseLen = 15; return 31; }
                if (rem >= 13 && tail.StartsWith("inherits from", StringComparison.OrdinalIgnoreCase)) { phraseLen = 13; return 1; }
                if (rem >= 10 && tail.StartsWith("implements", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 0; }
                if (rem >= 7 && tail.StartsWith("invokes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 15; }
                if (rem >= 7 && tail.StartsWith("indexes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 30; }
                break;
            case 'l':
                if (rem >= 5 && tail.StartsWith("loads", StringComparison.OrdinalIgnoreCase)) { phraseLen = 5; return 25; }
                break;
            case 'm':
                if (rem >= 7 && tail.StartsWith("manages", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 12; }
                break;
            case 'n':
                if (rem >= 8 && tail.StartsWith("notifies", StringComparison.OrdinalIgnoreCase)) { phraseLen = 8; return 34; }
                break;
            case 'p':
                if (rem >= 12 && tail.StartsWith("publishes to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 12; return 17; }
                if (rem >= 11 && tail.StartsWith("persists to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 11; return 26; }
                if (rem >= 9 && tail.StartsWith("processes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 9; return 21; }
                if (rem >= 8 && tail.StartsWith("produces", StringComparison.OrdinalIgnoreCase)) { phraseLen = 8; return 10; }
                break;
            case 'q':
                if (rem >= 7 && tail.StartsWith("queries", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 4; }
                break;
            case 'r':
                if (rem >= 10 && tail.StartsWith("reads from", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 20; }
                if (rem >= 9 && tail.StartsWith("routes to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 9; return 7; }
                if (rem >= 7 && tail.StartsWith("records", StringComparison.OrdinalIgnoreCase)) { phraseLen = 7; return 6; }
                break;
            case 's':
                if (rem >= 13 && tail.StartsWith("subscribes to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 13; return 18; }
                if (rem >= 12 && tail.StartsWith("streams from", StringComparison.OrdinalIgnoreCase)) { phraseLen = 12; return 3; }
                if (rem >= 10 && tail.StartsWith("serializes", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 27; }
                if (rem >= 6 && tail.StartsWith("stores", StringComparison.OrdinalIgnoreCase)) { phraseLen = 6; return 11; }
                break;
            case 't':
                if (rem >= 10 && tail.StartsWith("transforms", StringComparison.OrdinalIgnoreCase)) { phraseLen = 10; return 22; }
                break;
            case 'u':
                if (rem >= 4 && tail.StartsWith("uses", StringComparison.OrdinalIgnoreCase)) { phraseLen = 4; return 9; }
                break;
            case 'v':
                if (rem >= 9 && tail.StartsWith("validates", StringComparison.OrdinalIgnoreCase)) { phraseLen = 9; return 5; }
                break;
            case 'w':
                if (rem >= 9 && tail.StartsWith("writes to", StringComparison.OrdinalIgnoreCase)) { phraseLen = 9; return 19; }
                break;
        }
        phraseLen = 0;
        return -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EmitTriggerTriplet(
        List<EntityOccurrence> occurrences,
        int firstInSentence,
        int sentEnd,
        MatchedTrigger mt,
        List<EntityTriplet> triplets)
    {
        string? subj = FindClosestLeft(occurrences, firstInSentence, mt.PhraseIndex);
        string? obj = FindClosestRight(occurrences, mt.PhraseIndex + mt.PhraseLength, sentEnd);

        if (subj != null && obj != null && !subj.Equals(obj, StringComparison.OrdinalIgnoreCase))
        {
            triplets.Add(new EntityTriplet(subj, RelationTriggers[mt.TriggerIndex].Relation, obj));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int LowerBound(List<EntityOccurrence> occurrences, int minStart)
    {
        int lo = 0;
        int hi = occurrences.Count;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (occurrences[mid].Start < minStart)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    private static string? FindClosestLeft(List<EntityOccurrence> occurrences, int firstInSentence, int phraseIdx)
    {
        string? bestVal = null;
        int bestEnd = -1;
        int bestPriority = int.MaxValue;

        for (int i = firstInSentence; i < occurrences.Count; i++)
        {
            var occ = occurrences[i];
            if (occ.Start >= phraseIdx)
                break;

            if (occ.End <= phraseIdx)
            {
                if (occ.End > bestEnd || (occ.End == bestEnd && occ.Priority < bestPriority))
                {
                    bestEnd = occ.End;
                    bestPriority = occ.Priority;
                    bestVal = occ.Value;
                }
            }
        }

        return bestVal;
    }

    private static string? FindClosestRight(List<EntityOccurrence> occurrences, int phraseEnd, int sentEnd)
    {
        int idx = LowerBound(occurrences, phraseEnd);
        for (int i = idx; i < occurrences.Count; i++)
        {
            var occ = occurrences[i];
            if (occ.Start >= sentEnd)
                break;

            if (occ.End <= sentEnd)
                return occ.Value;
        }

        return null;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsCommonKeyword(ReadOnlySpan<char> word) => word.Length switch
    {
        3 => word.SequenceEqual("The") || word.SequenceEqual("AND") || word.SequenceEqual("NOT")
             || word.SequenceEqual("FOR") || word.SequenceEqual("THE") || word.SequenceEqual("ALL")
             || word.SequenceEqual("ANY") || word.SequenceEqual("GET") || word.SequenceEqual("SET")
             || word.SequenceEqual("USE") || word.SequenceEqual("NEW") || word.SequenceEqual("HOW")
             || word.SequenceEqual("WHY") || word.SequenceEqual("CAN") || word.SequenceEqual("OUT"),
        2 => word.SequenceEqual("OR"),
        4 => word.SequenceEqual("This") || word.SequenceEqual("That") || word.SequenceEqual("When")
             || word.SequenceEqual("What") || word.SequenceEqual("With") || word.SequenceEqual("From")
             || word.SequenceEqual("Then") || word.SequenceEqual("Step") || word.SequenceEqual("TRUE")
             || word.SequenceEqual("NULL"),
        5 => word.SequenceEqual("There") || word.SequenceEqual("These") || word.SequenceEqual("Those")
             || word.SequenceEqual("Where") || word.SequenceEqual("Below") || word.SequenceEqual("FALSE"),
        6 => word.SequenceEqual("Method"),
        7 => word.SequenceEqual("Example"),
        _ => false
    };
}
