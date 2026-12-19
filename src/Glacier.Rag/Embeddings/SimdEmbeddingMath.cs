namespace Glacier.Rag.Embeddings;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static class SimdEmbeddingMath
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void NormalizeL2InPlace(Span<float> vec, float minSumSqThreshold = 0f)
    {
        int len = vec.Length;
        if (len == 0)
            return;

        float sumSq = 0f;
        int i = 0;
        ref float pVec = ref MemoryMarshal.GetReference(vec);

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            if (len >= 64)
            {
                var acc0 = Vector512<float>.Zero;
                var acc1 = Vector512<float>.Zero;
                var acc2 = Vector512<float>.Zero;
                var acc3 = Vector512<float>.Zero;

                for (; i <= len - 64; i += 64)
                {
                    var v0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    var v1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    var v2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 32));
                    var v3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 48));

                    if (Avx512F.IsSupported)
                    {
                        acc0 = Avx512F.FusedMultiplyAdd(v0, v0, acc0);
                        acc1 = Avx512F.FusedMultiplyAdd(v1, v1, acc1);
                        acc2 = Avx512F.FusedMultiplyAdd(v2, v2, acc2);
                        acc3 = Avx512F.FusedMultiplyAdd(v3, v3, acc3);
                    }
                    else
                    {
                        acc0 += v0 * v0;
                        acc1 += v1 * v1;
                        acc2 += v2 * v2;
                        acc3 += v3 * v3;
                    }
                }

                sumSq += Vector512.Sum((acc0 + acc1) + (acc2 + acc3));
            }

            if (i <= len - 16)
            {
                var acc = Vector512<float>.Zero;
                for (; i <= len - 16; i += 16)
                {
                    var v = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    acc = Avx512F.IsSupported
                        ? Avx512F.FusedMultiplyAdd(v, v, acc)
                        : acc + (v * v);
                }
                sumSq += Vector512.Sum(acc);
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= 8)
        {
            if (len >= 32)
            {
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;

                for (; i <= len - 32; i += 32)
                {
                    var v0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    var v1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 8));
                    var v2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    var v3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 24));

                    if (Fma.IsSupported)
                    {
                        acc0 = Fma.MultiplyAdd(v0, v0, acc0);
                        acc1 = Fma.MultiplyAdd(v1, v1, acc1);
                        acc2 = Fma.MultiplyAdd(v2, v2, acc2);
                        acc3 = Fma.MultiplyAdd(v3, v3, acc3);
                    }
                    else
                    {
                        acc0 += v0 * v0;
                        acc1 += v1 * v1;
                        acc2 += v2 * v2;
                        acc3 += v3 * v3;
                    }
                }

                sumSq += Vector256.Sum((acc0 + acc1) + (acc2 + acc3));
            }

            if (i <= len - 8)
            {
                var acc = Vector256<float>.Zero;
                for (; i <= len - 8; i += 8)
                {
                    var v = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(v, v, acc)
                        : acc + (v * v);
                }
                sumSq += Vector256.Sum(acc);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= 4)
        {
            var acc = Vector128<float>.Zero;
            for (; i <= len - 4; i += 4)
            {
                var v = Vector128.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(v, v, acc)
                    : AdvSimd.IsSupported
                        ? AdvSimd.FusedMultiplyAdd(acc, v, v)
                        : acc + (v * v);
            }
            sumSq += Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            float val = Unsafe.Add(ref pVec, i);
            sumSq += val * val;
        }

        if (!float.IsFinite(sumSq))
        {
            NormalizeL2ScaledDouble(vec);
            return;
        }

        if (sumSq > minSumSqThreshold)
        {
            float invNorm = 1.0f / MathF.Sqrt(sumSq);
            i = 0;

            if (Vector512.IsHardwareAccelerated && len >= 16)
            {
                var invVec = Vector512.Create(invNorm);
                for (; i <= len - 64; i += 64)
                {
                    var v0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    var v1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    var v2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 32));
                    var v3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 48));

                    (v0 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i));
                    (v1 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    (v2 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 32));
                    (v3 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 48));
                }
                for (; i <= len - 16; i += 16)
                {
                    var v = Vector512.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    (v * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i));
                }
            }
            else if (Vector256.IsHardwareAccelerated && len >= 8)
            {
                var invVec = Vector256.Create(invNorm);
                for (; i <= len - 32; i += 32)
                {
                    var v0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    var v1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 8));
                    var v2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    var v3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i + 24));

                    (v0 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i));
                    (v1 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 8));
                    (v2 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 16));
                    (v3 * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i + 24));
                }
                for (; i <= len - 8; i += 8)
                {
                    var v = Vector256.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    (v * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i));
                }
            }
            else if (Vector128.IsHardwareAccelerated && len >= 4)
            {
                var invVec = Vector128.Create(invNorm);
                for (; i <= len - 4; i += 4)
                {
                    var v = Vector128.LoadUnsafe(ref Unsafe.Add(ref pVec, i));
                    (v * invVec).StoreUnsafe(ref Unsafe.Add(ref pVec, i));
                }
            }

            for (; i < len; i++)
            {
                Unsafe.Add(ref pVec, i) *= invNorm;
            }
        }
    }

    /// <summary>
    /// Overflow-safe L2 normalization using max-abs scaling and double accumulation.
    /// Used when the FP32 sum of squares overflows (for example, finite inputs near 1e20f).
    /// Vectors containing NaN or Infinity are left unchanged.
    /// </summary>
    private static void NormalizeL2ScaledDouble(Span<float> vec)
    {
        double maxAbs = 0.0;
        for (int k = 0; k < vec.Length; k++)
        {
            float v = vec[k];
            if (!float.IsFinite(v))
                return;
            double a = Math.Abs((double)v);
            if (a > maxAbs)
                maxAbs = a;
        }

        if (maxAbs == 0.0)
            return;

        double scaledSumSq = 0.0;
        for (int k = 0; k < vec.Length; k++)
        {
            double s = vec[k] / maxAbs;
            scaledSumSq += s * s;
        }

        double norm = maxAbs * Math.Sqrt(scaledSumSq);
        if (!double.IsFinite(norm) || norm <= 0.0)
            return;

        for (int k = 0; k < vec.Length; k++)
        {
            vec[k] = (float)(vec[k] / norm);
        }
    }
}
