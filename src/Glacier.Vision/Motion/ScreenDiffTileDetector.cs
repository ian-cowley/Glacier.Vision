namespace Glacier.Vision.Motion;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;

/// <summary>
/// Thread-safe rolling telemetry for <see cref="ScreenDiffTileDetector"/> frame comparisons.
/// </summary>
public sealed class ScreenDiffTelemetry
{
    private long _framesCompared;
    private long _unchangedFramesSkipped;
    private long _totalTilesEvaluated;
    private long _dirtyTilesDetected;
    private long _totalElapsedTicks;
    private long _lastElapsedTicks;

    public long FramesCompared => Volatile.Read(ref _framesCompared);
    public long UnchangedFramesSkipped => Volatile.Read(ref _unchangedFramesSkipped);
    public long TotalTilesEvaluated => Volatile.Read(ref _totalTilesEvaluated);
    public long DirtyTilesDetected => Volatile.Read(ref _dirtyTilesDetected);
    public long LastElapsedTicks => Volatile.Read(ref _lastElapsedTicks);

    public double LastDiffElapsedMs => Volatile.Read(ref _lastElapsedTicks) * 1000.0 / Stopwatch.Frequency;
    public double AverageDiffElapsedMs
    {
        get
        {
            long frames = Volatile.Read(ref _framesCompared);
            return frames > 0 ? Volatile.Read(ref _totalElapsedTicks) * 1000.0 / (Stopwatch.Frequency * frames) : 0.0;
        }
    }

    public double FrameSkipRatio
    {
        get
        {
            long frames = Volatile.Read(ref _framesCompared);
            return frames > 0 ? Volatile.Read(ref _unchangedFramesSkipped) / (double)frames : 0.0;
        }
    }

    public double TileSkipRatio
    {
        get
        {
            long total = Volatile.Read(ref _totalTilesEvaluated);
            return total > 0 ? 1.0 - (Volatile.Read(ref _dirtyTilesDetected) / (double)total) : 1.0;
        }
    }

    public void Record(ScreenDiffResult result, long elapsedTicks)
    {
        ArgumentNullException.ThrowIfNull(result);
        Interlocked.Increment(ref _framesCompared);
        if (!result.HasChanged)
            Interlocked.Increment(ref _unchangedFramesSkipped);
        Interlocked.Add(ref _totalTilesEvaluated, result.TotalTiles);
        Interlocked.Add(ref _dirtyTilesDetected, result.DirtyTiles);
        Interlocked.Add(ref _totalElapsedTicks, Math.Max(0, elapsedTicks));
        Volatile.Write(ref _lastElapsedTicks, Math.Max(0, elapsedTicks));
    }

    public void Reset()
    {
        Interlocked.Exchange(ref _framesCompared, 0);
        Interlocked.Exchange(ref _unchangedFramesSkipped, 0);
        Interlocked.Exchange(ref _totalTilesEvaluated, 0);
        Interlocked.Exchange(ref _dirtyTilesDetected, 0);
        Interlocked.Exchange(ref _totalElapsedTicks, 0);
        Volatile.Write(ref _lastElapsedTicks, 0);
    }
}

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
        var rects = new List<ScreenDirtyRect>();
        return CompareBgra32(previous, current, width, height, rects, tileSize, strideBytes, mergeHorizontalRuns, channelTolerance: 0);
    }

    /// <summary>
    /// Zero-steady-state-allocation dirty-tile diff that reuses a caller-owned <paramref name="destination"/> list
    /// and optionally ignores per-channel shimmer noise up to <paramref name="channelTolerance"/>.
    /// </summary>
    public static ScreenDiffResult CompareBgra32(
        ReadOnlySpan<byte> previous,
        ReadOnlySpan<byte> current,
        int width,
        int height,
        List<ScreenDirtyRect> destination,
        int tileSize = 64,
        int strideBytes = 0,
        bool mergeHorizontalRuns = true,
        byte channelTolerance = 0)
    {
        ArgumentNullException.ThrowIfNull(destination);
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

        destination.Clear();

        int tilesX = (width + tileSize - 1) / tileSize;
        int tilesY = (height + tileSize - 1) / tileSize;
        int totalTiles = checked(tilesX * tilesY);
        int dirtyCount = 0;

        byte[]? pooledMask = tilesX > 256 ? System.Buffers.ArrayPool<byte>.Shared.Rent(tilesX) : null;
        Span<byte> rowDirtyMask = pooledMask is not null ? pooledMask.AsSpan(0, tilesX) : stackalloc byte[tilesX];

        try
        {
            for (int ty = 0; ty < tilesY; ty++)
            {
                int y0 = ty * tileSize;
                int tileH = Math.Min(tileSize, height - y0);
                rowDirtyMask.Clear();
                int dirtyInBand = 0;

                for (int dy = 0; dy < tileH && dirtyInBand < tilesX; dy++)
                {
                    int rowOffset = (y0 + dy) * stride;
                    ReadOnlySpan<byte> pFull = previous.Slice(rowOffset, minStride);
                    ReadOnlySpan<byte> cFull = current.Slice(rowOffset, minStride);

                    // Fast path: skip the entire scanline in one vectorized call when unchanged.
                    if (channelTolerance == 0)
                    {
                        if (pFull.SequenceEqual(cFull))
                            continue;
                    }
                    else if (!IsRowDirtyWithTolerance(pFull, cFull, channelTolerance))
                    {
                        continue;
                    }

                    for (int tx = 0; tx < tilesX; tx++)
                    {
                        if (rowDirtyMask[tx] != 0)
                            continue;
                        int x0 = tx * tileSize;
                        int tileW = Math.Min(tileSize, width - x0);
                        int xOff = x0 * 4;
                        int segBytes = tileW * 4;
                        bool segDirty = channelTolerance == 0
                            ? !pFull.Slice(xOff, segBytes).SequenceEqual(cFull.Slice(xOff, segBytes))
                            : IsRowDirtyWithTolerance(pFull.Slice(xOff, segBytes), cFull.Slice(xOff, segBytes), channelTolerance);
                        if (segDirty)
                        {
                            rowDirtyMask[tx] = 1;
                            dirtyInBand++;
                        }
                    }
                }

                if (dirtyInBand == 0)
                    continue;

                dirtyCount += dirtyInBand;
                int runStartX = -1;
                int runEndX = -1;
                for (int tx = 0; tx < tilesX; tx++)
                {
                    int x0 = tx * tileSize;
                    int tileW = Math.Min(tileSize, width - x0);
                    if (rowDirtyMask[tx] != 0)
                    {
                        if (mergeHorizontalRuns)
                        {
                            if (runStartX < 0)
                                runStartX = x0;
                            runEndX = x0 + tileW;
                        }
                        else
                        {
                            destination.Add(new ScreenDirtyRect(x0, y0, tileW, tileH));
                        }
                    }
                    else if (mergeHorizontalRuns && runStartX >= 0)
                    {
                        destination.Add(new ScreenDirtyRect(runStartX, y0, runEndX - runStartX, tileH));
                        runStartX = -1;
                    }
                }

                if (mergeHorizontalRuns && runStartX >= 0)
                    destination.Add(new ScreenDirtyRect(runStartX, y0, runEndX - runStartX, tileH));
            }
        }
        finally
        {
            if (pooledMask is not null)
                System.Buffers.ArrayPool<byte>.Shared.Return(pooledMask);
        }

        return new ScreenDiffResult(width, height, tileSize, totalTiles, dirtyCount, destination);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsRowDirtyWithTolerance(
        ReadOnlySpan<byte> pRow,
        ReadOnlySpan<byte> cRow,
        byte tolerance)
    {
        int len = pRow.Length;
        bool useSimd = Vector.IsHardwareAccelerated && len >= Vector<byte>.Count;
        Vector<byte> tolVec = useSimd ? new Vector<byte>(tolerance) : default;
        int vecLen = Vector<byte>.Count;
        int i = 0;

        if (useSimd)
        {
            int vecEnd = len - vecLen;
            while (i <= vecEnd)
            {
                Vector<byte> va = new(pRow.Slice(i, vecLen));
                Vector<byte> vb = new(cRow.Slice(i, vecLen));
                Vector<byte> diff = Vector.Max(va, vb) - Vector.Min(va, vb);
                if (Vector.GreaterThanAny(diff, tolVec))
                    return true;
                i += vecLen;
            }
        }

        for (; i < len; i++)
        {
            int d = pRow[i] - cRow[i];
            if (d < 0) d = -d;
            if (d > tolerance)
                return true;
        }
        return false;
    }

    /// <summary>
    /// Computes a fast deterministic 64-bit FNV-1a digest over a BGRA32 region for dirty-tile deduplication.
    /// </summary>
    public static ulong ComputeRegionHashBgra32(
        ReadOnlySpan<byte> frame,
        int width,
        int height,
        ScreenDirtyRect rect,
        int strideBytes = 0)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        int minStride = checked(width * 4);
        int stride = strideBytes == 0 ? minStride : strideBytes;
        if (stride < minStride)
            throw new ArgumentOutOfRangeException(nameof(strideBytes), "Stride must be at least width * 4 bytes.");

        int x0 = Math.Clamp(rect.X, 0, width);
        int y0 = Math.Clamp(rect.Y, 0, height);
        int x1 = Math.Clamp(rect.Right, 0, width);
        int y1 = Math.Clamp(rect.Bottom, 0, height);
        int rowBytes = Math.Max(0, (x1 - x0) * 4);
        int xOffset = x0 * 4;

        const ulong fnvOffsetBasis = 14695981039346656037UL;
        const ulong fnvPrime = 1099511628211UL;
        ulong hash = fnvOffsetBasis;

        for (int y = y0; y < y1; y++)
        {
            ReadOnlySpan<byte> row = frame.Slice(y * stride + xOffset, rowBytes);
            int i = 0;
            while (i + 8 <= row.Length)
            {
                ulong word = BitConverter.ToUInt64(row.Slice(i, 8));
                hash ^= word;
                hash *= fnvPrime;
                i += 8;
            }
            for (; i < row.Length; i++)
            {
                hash ^= row[i];
                hash *= fnvPrime;
            }
        }
        return hash;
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
