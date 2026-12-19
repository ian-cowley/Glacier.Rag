namespace Glacier.Rag.Tests;

using System;
using Glacier.Rag.Embeddings;
using Xunit;

public sealed class Wave2NormalizeOverflowTests
{
    [Theory]
    [InlineData(4)]
    [InlineData(17)]
    [InlineData(384)]
    public void NormalizeL2InPlace_LargeFiniteInputs_DoNotProduceNaN(int length)
    {
        var vec = new float[length];
        for (int i = 0; i < length; i++)
            vec[i] = (i % 2 == 0 ? 1e20f : -1e20f);

        SimdEmbeddingMath.NormalizeL2InPlace(vec);

        double sumSq = 0;
        foreach (float v in vec)
        {
            Assert.True(float.IsFinite(v));
            sumSq += (double)v * v;
        }
        Assert.InRange(Math.Sqrt(sumSq), 0.999, 1.001);
    }

    [Fact]
    public void NormalizeL2InPlace_ModerateInputs_StillUnitLength()
    {
        float[] vec = [3f, 4f, 0f, 0f, 0f, 0f, 0f, 0f];
        SimdEmbeddingMath.NormalizeL2InPlace(vec);
        Assert.Equal(0.6f, vec[0], 4);
        Assert.Equal(0.8f, vec[1], 4);
    }

    [Fact]
    public void NormalizeL2InPlace_NonFiniteInput_LeavesVectorUnchangedWithoutThrowing()
    {
        float[] vec = [float.PositiveInfinity, 1f, 2f, 3f];
        SimdEmbeddingMath.NormalizeL2InPlace(vec);
        Assert.True(float.IsPositiveInfinity(vec[0]));
        Assert.Equal(1f, vec[1]);
    }
}
