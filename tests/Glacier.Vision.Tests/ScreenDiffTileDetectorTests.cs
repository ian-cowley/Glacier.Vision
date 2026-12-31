namespace Glacier.Vision.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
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

    [Fact]
    public void ToleranceDiff_IgnoresSubThresholdShimmerAndDetectsRealChange()
    {
        const int w = 256, h = 128, tile = 64;
        byte[] prev = new byte[w * h * 4];
        Array.Fill(prev, (byte)100);
        byte[] curr = (byte[])prev.Clone();

        // Add +/-2 shimmer across tile (0,0) - below tolerance 3.
        for (int i = 0; i < 128; i++)
            curr[i] = (byte)(i % 2 == 0 ? 102 : 98);

        var reusable = new List<ScreenDirtyRect>(16);
        ScreenDiffResult shimmer = ScreenDiffTileDetector.CompareBgra32(
            prev, curr, w, h, reusable, tile, channelTolerance: 3);
        Assert.False(shimmer.HasChanged);
        Assert.Equal(0, shimmer.DirtyTiles);

        // Real change (+12) in tile (3,1) must be detected.
        curr[(80 * w + 210) * 4 + 1] = 112;
        ScreenDiffResult changed = ScreenDiffTileDetector.CompareBgra32(
            prev, curr, w, h, reusable, tile, channelTolerance: 3);
        Assert.True(changed.HasChanged);
        Assert.Equal(1, changed.DirtyTiles);
        Assert.Same(reusable, changed.DirtyRects);
        Assert.Equal(new ScreenDirtyRect(192, 64, 64, 64), changed.DirtyRects[0]);
    }

    [Fact]
    public void TelemetryAndRegionHash_TrackSkipRatiosAndDetectContentMutation()
    {
        const int w = 128, h = 128;
        byte[] prev = new byte[w * h * 4];
        byte[] curr = (byte[])prev.Clone();
        var rects = new List<ScreenDirtyRect>();
        var telemetry = new ScreenDiffTelemetry();

        var r1 = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, rects, tileSize: 64);
        telemetry.Record(r1, 100);
        ulong h1 = ScreenDiffTileDetector.ComputeRegionHashBgra32(prev, w, h, new ScreenDirtyRect(0, 0, 64, 64));

        curr[(10 * w + 10) * 4] = 200;
        var r2 = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, rects, tileSize: 64);
        telemetry.Record(r2, 200);
        ulong h2 = ScreenDiffTileDetector.ComputeRegionHashBgra32(curr, w, h, new ScreenDirtyRect(0, 0, 64, 64));

        Assert.NotEqual(h1, h2);
        Assert.Equal(2, telemetry.FramesCompared);
        Assert.Equal(1, telemetry.UnchangedFramesSkipped);
        Assert.Equal(8, telemetry.TotalTilesEvaluated);
        Assert.Equal(1, telemetry.DirtyTilesDetected);
        Assert.Equal(0.5, telemetry.FrameSkipRatio, precision: 6);
        Assert.Equal(0.875, telemetry.TileSkipRatio, precision: 6);
    }

    [Fact]
    public void FullHd1080p_DirtyTileDiff_CompletesUnder10Ms()
    {
        const int w = 1920, h = 1080;
        byte[] prev = new byte[w * h * 4];
        byte[] curr = (byte[])prev.Clone();
        curr[(540 * w + 960) * 4 + 2] = 255;

        var rects = new List<ScreenDirtyRect>(64);
        // Warmup JIT
        _ = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, rects, tileSize: 64);

        var sw = Stopwatch.StartNew();
        const int iterations = 10;
        for (int i = 0; i < iterations; i++)
        {
            var res = ScreenDiffTileDetector.CompareBgra32(prev, curr, w, h, rects, tileSize: 64);
            Assert.Equal(1, res.DirtyTiles);
        }
        sw.Stop();
        double avgMs = sw.Elapsed.TotalMilliseconds / iterations;
        Assert.True(avgMs < 10.0, $"Expected 1080p dirty-tile diff < 10 ms, actual: {avgMs:F3} ms");
    }
}
