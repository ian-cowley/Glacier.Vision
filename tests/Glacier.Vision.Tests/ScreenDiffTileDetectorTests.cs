namespace Glacier.Vision.Tests;

using System;
using Glacier.Vision.Motion;
using Xunit;

public sealed class ScreenDiffTileDetectorTests
{
    [Fact]
    public void IdenticalFrames_SkipAllTiles()
    {
        byte[] frame = new byte[256 * 128 * 4];
        new Random(42).NextBytes(frame);
        byte[] copy = (byte[])frame.Clone();

        Assert.True(ScreenDiffTileDetector.AreFramesIdentical(frame, copy));
        ScreenDiffResult diff = ScreenDiffTileDetector.CompareBgra32(frame, copy, 256, 128, tileSize: 64);
        Assert.False(diff.HasChanged);
        Assert.Equal(8, diff.TotalTiles);
        Assert.Equal(0, diff.DirtyTiles);
        Assert.Equal(1.0, diff.SkipRatio, precision: 6);
        Assert.Null(diff.UnionBounds);
        Assert.Empty(diff.DirtyRects);
    }

    [Fact]
    public void LocalizedChange_ReportsExactMergedDirtyTileBoundsAndSkipRatio()
    {
        const int w = 256, h = 128, tile = 64;
        byte[] prev = new byte[w * h * 4];
        byte[] curr = (byte[])prev.Clone();

        // Touch two adjacent tiles in top row: (tx=1, ty=0) and (tx=2, ty=0)
        curr[(10 * w + 70) * 4] = 255;
        curr[(12 * w + 140) * 4 + 2] = 128;

        Assert.False(ScreenDiffTileDetector.AreFramesIdentical(prev, curr));
        ScreenDiffResult merged = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, tile, mergeHorizontalRuns: true);
        Assert.True(merged.HasChanged);
        Assert.Equal(8, merged.TotalTiles);
        Assert.Equal(2, merged.DirtyTiles);
        Assert.Equal(0.75, merged.SkipRatio, precision: 6);
        Assert.Single(merged.DirtyRects);
        Assert.Equal(new ScreenDirtyRect(64, 0, 128, 64), merged.DirtyRects[0]);
        Assert.Equal(new ScreenDirtyRect(64, 0, 128, 64), merged.UnionBounds);

        ScreenDiffResult unmerged = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, tile, mergeHorizontalRuns: false);
        Assert.Equal(2, unmerged.DirtyRects.Count);
    }
}
