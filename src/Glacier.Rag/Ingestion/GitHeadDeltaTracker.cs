namespace Glacier.Rag.Ingestion;

using System;
using System.Collections.Concurrent;
using System.IO;

public sealed record GitHeadDeltaSnapshot(
    string RepoRoot,
    string? HeadCommitSha,
    bool IsDirtyRefOrChanged,
    string? PreviousCommitSha);

/// <summary>
/// Zero-spawn <c>.git/HEAD</c> and <c>packed-refs</c> reader that tracks repository commit deltas
/// without spawning <c>git.exe</c> subprocesses. Supports linked worktrees via <c>.git</c> pointer files.
/// </summary>
public sealed class GitHeadDeltaTracker
{
    private readonly ConcurrentDictionary<string, string?> _lastSeenHead = new(StringComparer.OrdinalIgnoreCase);

    public GitHeadDeltaSnapshot CheckRepo(string repoRoot)
    {
        if (string.IsNullOrWhiteSpace(repoRoot))
            throw new ArgumentException("Repository root path must not be empty.", nameof(repoRoot));

        string fullRoot = Path.GetFullPath(repoRoot);
        string? current = ReadHeadCommitSha(fullRoot);

        bool hadPrevious = _lastSeenHead.TryGetValue(fullRoot, out string? previous);
        _lastSeenHead[fullRoot] = current;

        bool changed = !hadPrevious || !string.Equals(previous, current, StringComparison.OrdinalIgnoreCase);
        return new GitHeadDeltaSnapshot(fullRoot, current, changed, previous);
    }

    public void Reset(string? repoRoot = null)
    {
        if (repoRoot is null)
            _lastSeenHead.Clear();
        else
            _lastSeenHead.TryRemove(Path.GetFullPath(repoRoot), out _);
    }

    public static string? ReadHeadCommitSha(string repoRoot)
    {
        string? gitDir = ResolveGitDirectory(repoRoot);
        if (gitDir is null)
            return null;

        string headPath = Path.Combine(gitDir, "HEAD");
        if (!File.Exists(headPath))
            return null;

        string headLine = File.ReadAllText(headPath).Trim();
        if (headLine.StartsWith("ref:", StringComparison.OrdinalIgnoreCase))
        {
            string refName = headLine[4..].Trim();
            string looseRefPath = Path.Combine(gitDir, refName.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(looseRefPath))
            {
                string sha = File.ReadAllText(looseRefPath).Trim();
                return sha.Length > 0 ? sha : null;
            }

            string packedRefsPath = Path.Combine(gitDir, "packed-refs");
            if (File.Exists(packedRefsPath))
            {
                foreach (string line in File.ReadLines(packedRefsPath))
                {
                    if (line.Length == 0 || line[0] is '#' or '^')
                        continue;
                    int space = line.IndexOf(' ');
                    if (space <= 0)
                        continue;
                    if (string.Equals(line[(space + 1)..].Trim(), refName, StringComparison.Ordinal))
                        return line[..space].Trim();
                }
            }

            return null;
        }

        return headLine.Length >= 7 ? headLine : null;
    }

    private static string? ResolveGitDirectory(string repoRoot)
    {
        string dotGit = Path.Combine(repoRoot, ".git");
        if (Directory.Exists(dotGit))
            return dotGit;

        if (!File.Exists(dotGit))
            return null;

        string content = File.ReadAllText(dotGit).Trim();
        if (!content.StartsWith("gitdir:", StringComparison.OrdinalIgnoreCase))
            return null;

        string target = content[7..].Trim();
        return Path.IsPathRooted(target) ? target : Path.GetFullPath(Path.Combine(repoRoot, target));
    }
}
