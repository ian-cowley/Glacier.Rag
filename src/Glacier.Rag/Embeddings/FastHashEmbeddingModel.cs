namespace Glacier.Rag.Embeddings;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

/// <summary>
/// Deterministic lexical SIMD feature hashing embedding model.
/// Projects character n-grams and word tokens into normalized Euclidean space in sub-microseconds using SIMD vector normalization.
/// Provides extreme throughput for lexical retrieval, embedded environments, and zero-weight baseline testing.
/// Note: This is a lexical/n-gram hashing model; for deep semantic language understanding, use GlacierInferenceEmbeddingModel.
/// </summary>
public sealed class FastHashEmbeddingModel : IEmbeddingModel
{
    private const uint FnvPrime = 0x01000193u;
    private const uint TokenSeed1 = 0x9747b28cu;
    private const uint TokenSeed2 = 0x1b873593u;
    private const uint TrigramSeed = 0x5bd1e995u;

    private static readonly byte[] AsciiSeparator = BuildAsciiSeparatorTable();

    private readonly int _dimensions;
    private readonly bool _isPow2;
    private readonly int _dimMask;
    private readonly ulong _fastModMultiplier;

    public int Dimensions => _dimensions;

    public FastHashEmbeddingModel(int dimensions = 384)
    {
        if (dimensions <= 0 || dimensions % 8 != 0)
            throw new ArgumentException("Dimensions must be a positive multiple of 8", nameof(dimensions));
        _dimensions = dimensions;
        _isPow2 = BitOperations.IsPow2((uint)dimensions);
        _dimMask = dimensions - 1;
        _fastModMultiplier = (ulong.MaxValue / (uint)dimensions) + 1;
    }

    private static byte[] BuildAsciiSeparatorTable()
    {
        var table = new byte[128];
        for (int i = 0; i < 128; i++)
        {
            char c = (char)i;
            table[i] = (char.IsWhiteSpace(c) || char.IsPunctuation(c)) ? (byte)1 : (byte)0;
        }
        return table;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int FastMod(uint h)
    {
        if (_isPow2)
            return (int)(h & (uint)_dimMask);

        // Daniel Lemire's exact Barrett/FastMod for 32-bit unsigned division by constant
        uint highbits = (uint)(((((_fastModMultiplier * h) >> 32) + 1) * (uint)_dimensions) >> 32);
        return (int)highbits;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void GenerateEmbedding(ReadOnlySpan<char> text, Span<float> destination)
    {
        if (destination.Length < _dimensions)
            throw new ArgumentException($"Destination span too small. Expected {_dimensions}, got {destination.Length}");

        Span<float> dstSlice = destination.Slice(0, _dimensions);
        dstSlice.Clear();

        if (text.IsEmpty)
            return;

        int textLen = text.Length;
        ref char textRef = ref MemoryMarshal.GetReference(text);
        ref float dstRef = ref MemoryMarshal.GetReference(dstSlice);
        ref byte sepTableRef = ref MemoryMarshal.GetArrayDataReference(AsciiSeparator);

        int wordLen = 0;
        uint h1 = TokenSeed1;
        uint h2 = TokenSeed2;
        uint cPrev2 = 0;
        uint cPrev1 = 0;

        for (int i = 0; i < textLen; i++)
        {
            char c = Unsafe.Add(ref textRef, i);
            bool isSep = c < 128
                ? Unsafe.Add(ref sepTableRef, c) != 0
                : (char.IsWhiteSpace(c) || char.IsPunctuation(c));

            if (isSep)
            {
                if (wordLen > 0)
                {
                    AccumulateHashedToken(ref dstRef, h1, h2);
                    wordLen = 0;
                    h1 = TokenSeed1;
                    h2 = TokenSeed2;
                }
                continue;
            }

            uint lc = (uint)(c - 'A') <= ('Z' - 'A')
                ? (uint)(c | 0x20)
                : (c < 128 ? (uint)c : (uint)char.ToLowerInvariant(c));

            h1 = (h1 ^ lc) * FnvPrime;
            h2 = (h2 ^ lc) * FnvPrime;
            wordLen++;

            if (wordLen >= 3)
            {
                uint th = (TrigramSeed ^ cPrev2) * FnvPrime;
                th = (th ^ cPrev1) * FnvPrime;
                th = (th ^ lc) * FnvPrime;
                float triSign = (th & 0x80000000u) != 0 ? 0.5f : -0.5f;
                Unsafe.Add(ref dstRef, FastMod(th)) += triSign;
            }

            cPrev2 = cPrev1;
            cPrev1 = lc;
        }

        if (wordLen > 0)
        {
            AccumulateHashedToken(ref dstRef, h1, h2);
        }

        // Normalize vector to unit length (SIMD L2 norm)
        SimdEmbeddingMath.NormalizeL2InPlace(dstSlice);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void AccumulateHashedToken(ref float dstRef, uint h1, uint h2)
    {
        float sign1 = (h1 & 0x80000000u) != 0 ? 1.5f : -1.5f;
        float sign2 = (h2 & 0x80000000u) != 0 ? 1.0f : -1.0f;

        Unsafe.Add(ref dstRef, FastMod(h1)) += sign1;
        Unsafe.Add(ref dstRef, FastMod(h2)) += sign2;
    }

    public void Dispose() { }
}
