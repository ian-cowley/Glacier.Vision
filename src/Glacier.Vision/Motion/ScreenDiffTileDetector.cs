namespace Glacier.Vision.Motion;

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;

/// <summary>
/// Bounding rectangle (in pixels) for a dirty region detected between consecutive BGRA32 screen frames.
/// </summary>
public readonly record struct ScreenDirtyRect(int X, int Y, int Width, int Height)
{
    public int Right => X + Width;
    public int Bottom => Y + Height;
    public long Area => (long)Width * Height;
}

/// <summary>
/// Summary of dirty tiles between two BGRA32 frames for AI-driven UI (FlashCUA) VLM frame skipping.
/// </summary>
public sealed record ScreenDiffResult(
    int Width,
    int Height,
    int TileSize,
    int TotalTiles,
    int DirtyTiles,
    IReadOnlyList<ScreenDirtyRect> DirtyRects)
{
    public bool HasChanged => DirtyTiles > 0;
    public double SkipRatio => TotalTiles > 0 ? 1.0 - (DirtyTiles / (double)TotalTiles) : 1.0;

    /// <summary>Minimal bounding box enclosing all dirty tiles, or <c>null</c> when unchanged.</summary>
    public ScreenDirtyRect? UnionBounds
    {
        get
        {
            if (DirtyRects.Count == 0) return null;
            int minX = int.MaxValue, minY = int.MaxValue;
            int maxX = 0, maxY = 0;
            for (int i = 0; i < DirtyRects.Count; i++)
            {
                ScreenDirtyRect r = DirtyRects[i];
                if (r.X < minX) minX = r.X;
                if (r.Y < minY) minY = r.Y;
                if (r.Right > maxX) maxX = r.Right;
                if (r.Bottom > maxY) maxY = r.Bottom;
            }
            return new ScreenDirtyRect(minX, minY, maxX - minX, maxY - minY);
        }
    }
}

/// <summary>
/// SIMD-accelerated BGRA32 dirty-tile detector. Divides consecutive frames into fixed-size tiles
/// and uses vectorized comparisons to skip unchanged tiles with minimal CPU overhead.
/// </summary>
public static class ScreenDiffTileDetector
{
    public static ScreenDiffResult CompareBgra32(
        ReadOnlySpan<byte> previous,
        ReadOnlySpan<byte> current,
        int width,
        int height,
        int tileSize = 64,
        int strideBytes = 0,
        bool mergeHorizontalRuns = true)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if (tileSize <= 0) throw new ArgumentOutOfRangeException(nameof(tileSize));

        int minStride = checked(width * 4);
        int stride = strideBytes == 0 ? minStride : strideBytes;
        if (stride < minStride)
            throw new ArgumentOutOfRangeException(nameof(strideBytes), "Stride must be at least width * 4 bytes.");

        long requiredBytes = (long)(height - 1) * stride + minStride;
        if (previous.Length < requiredBytes || current.Length < requiredBytes)
            throw new ArgumentException("Frame buffers are smaller than required for the specified dimensions and stride.");

        int tilesX = (width + tileSize - 1) / tileSize;
        int tilesY = (height + tileSize - 1) / tileSize;
        int totalTiles = checked(tilesX * tilesY);
        int dirtyCount = 0;
        var rects = new List<ScreenDirtyRect>();

        for (int ty = 0; ty < tilesY; ty++)
        {
            int y0 = ty * tileSize;
            int tileH = Math.Min(tileSize, height - y0);
            int runStartX = -1;
            int runEndX = -1;

            for (int tx = 0; tx < tilesX; tx++)
            {
                int x0 = tx * tileSize;
                int tileW = Math.Min(tileSize, width - x0);
                bool dirty = IsTileDirty(previous, current, stride, x0, y0, tileW, tileH);

                if (dirty)
                {
                    dirtyCount++;
                    if (mergeHorizontalRuns)
                    {
                        if (runStartX < 0)
                            runStartX = x0;
                        runEndX = x0 + tileW;
                    }
                    else
                    {
                        rects.Add(new ScreenDirtyRect(x0, y0, tileW, tileH));
                    }
                }
                else if (mergeHorizontalRuns && runStartX >= 0)
                {
                    rects.Add(new ScreenDirtyRect(runStartX, y0, runEndX - runStartX, tileH));
                    runStartX = -1;
                }
            }

            if (mergeHorizontalRuns && runStartX >= 0)
                rects.Add(new ScreenDirtyRect(runStartX, y0, runEndX - runStartX, tileH));
        }

        return new ScreenDiffResult(width, height, tileSize, totalTiles, dirtyCount, rects);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsTileDirty(
        ReadOnlySpan<byte> prev,
        ReadOnlySpan<byte> curr,
        int stride,
        int x0,
        int y0,
        int tileW,
        int tileH)
    {
        int rowBytes = tileW * 4;
        int xOffset = x0 * 4;
        for (int dy = 0; dy < tileH; dy++)
        {
            int offset = (y0 + dy) * stride + xOffset;
            if (!prev.Slice(offset, rowBytes).SequenceEqual(curr.Slice(offset, rowBytes)))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Fast whole-frame vectorized equality check for identical static desktops.
    /// </summary>
    public static bool AreFramesIdentical(ReadOnlySpan<byte> previous, ReadOnlySpan<byte> current)
    {
        if (previous.Length != current.Length)
            return false;

        int i = 0;
        if (Vector.IsHardwareAccelerated && previous.Length >= Vector<byte>.Count)
        {
            int vecEnd = previous.Length - Vector<byte>.Count;
            while (i <= vecEnd)
            {
                var va = new Vector<byte>(previous.Slice(i, Vector<byte>.Count));
                var vb = new Vector<byte>(current.Slice(i, Vector<byte>.Count));
                if (va != vb)
                    return false;
                i += Vector<byte>.Count;
            }
        }

        return previous[i..].SequenceEqual(current[i..]);
    }
}
