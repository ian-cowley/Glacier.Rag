namespace Glacier.Rag.Tests;

using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Rag.Ingestion;
using Xunit;

public sealed class PdfVisualAndGitHeadDeltaTests
{
    [Fact]
    public async Task PdfVisualIngestionRouter_RoutesVisualAndTextPagesCorrectly()
    {
        var router = new PdfVisualIngestionRouter(new StubVisualAnalyzer(), new PdfVisualIngestionOptions { MinTextCharacters = 20 });

        var textPage = await router.RoutePageAsync(new PdfPageIngestionInput(
            1,
            "This page already contains plenty of clean extracted text content.",
            RequiresImageInput: false));
        Assert.False(textPage.UsedVisualAnalyzer);
        Assert.Equal("text-sufficient", textPage.RouteReason);

        var imagePage = await router.RoutePageAsync(new PdfPageIngestionInput(
            2,
            "Caption",
            RequiresImageInput: true,
            RenderedImageBytes: [1, 2, 3, 4]));
        Assert.True(imagePage.UsedVisualAnalyzer);
        Assert.Equal("requires-image-input", imagePage.RouteReason);
        Assert.Contains("Caption", imagePage.Content);
        Assert.Contains("VISUAL_P2", imagePage.Content);

        var sparsePage = await router.RoutePageAsync(new PdfPageIngestionInput(
            3,
            "Hi",
            RequiresImageInput: false,
            RenderedImageBytes: [9, 8]));
        Assert.True(sparsePage.UsedVisualAnalyzer);
        Assert.Equal("sparse-text", sparsePage.RouteReason);
    }

    [Fact]
    public void GitHeadDeltaTracker_ReadsLooseAndPackedRefsAndDetectsChanges()
    {
        string dir = Path.Combine(Path.GetTempPath(), "glacier_rag_git_" + Guid.NewGuid().ToString("N"));
        string refsDir = Path.Combine(dir, ".git", "refs", "heads");
        Directory.CreateDirectory(refsDir);
        try
        {
            File.WriteAllText(Path.Combine(dir, ".git", "HEAD"), "ref: refs/heads/main\n");
            File.WriteAllText(Path.Combine(refsDir, "main"), "1111111111111111111111111111111111111111\n");

            var tracker = new GitHeadDeltaTracker();
            var s1 = tracker.CheckRepo(dir);
            Assert.True(s1.IsDirtyRefOrChanged);
            Assert.Equal("1111111111111111111111111111111111111111", s1.HeadCommitSha);

            var s2 = tracker.CheckRepo(dir);
            Assert.False(s2.IsDirtyRefOrChanged);

            File.WriteAllText(Path.Combine(refsDir, "main"), "2222222222222222222222222222222222222222\n");
            var s3 = tracker.CheckRepo(dir);
            Assert.True(s3.IsDirtyRefOrChanged);
            Assert.Equal("1111111111111111111111111111111111111111", s3.PreviousCommitSha);
            Assert.Equal("2222222222222222222222222222222222222222", s3.HeadCommitSha);

            File.Delete(Path.Combine(refsDir, "main"));
            File.WriteAllText(Path.Combine(dir, ".git", "packed-refs"), "# pack-refs\n3333333333333333333333333333333333333333 refs/heads/main\n");
            var s4 = tracker.CheckRepo(dir);
            Assert.True(s4.IsDirtyRefOrChanged);
            Assert.Equal("3333333333333333333333333333333333333333", s4.HeadCommitSha);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    private sealed class StubVisualAnalyzer : IVisualPageAnalyzer
    {
        public ValueTask<string> AnalyzePageAsync(int pageNumber, ReadOnlyMemory<byte> imageBytes, string mimeType, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult($"VISUAL_P{pageNumber}({imageBytes.Length}B)");
    }
}
