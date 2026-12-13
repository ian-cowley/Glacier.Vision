using System.Buffers;
using System.Runtime.CompilerServices;

namespace Glacier.Vision.Core;

internal static class VisionValidation
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureSameSize<TSrc, TDst>(ReadOnlyImageView<TSrc> src, ImageView<TDst> dst)
        where TSrc : unmanaged
        where TDst : unmanaged
    {
        if (src.Width != dst.Width || src.Height != dst.Height)
            throw new ArgumentException(
                $"Source dimensions ({src.Width}x{src.Height}) must match destination dimensions ({dst.Width}x{dst.Height}).");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureSameSize<TSrc, TDst>(ReadOnlyImageView<TSrc> src, ReadOnlyImageView<TDst> dst)
        where TSrc : unmanaged
        where TDst : unmanaged
    {
        if (src.Width != dst.Width || src.Height != dst.Height)
            throw new ArgumentException(
                $"Source dimensions ({src.Width}x{src.Height}) must match destination dimensions ({dst.Width}x{dst.Height}).");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureNonEmpty<T>(ReadOnlyImageView<T> view, string paramName = "src")
        where T : unmanaged
    {
        if (view.IsEmpty)
            throw new ArgumentException("Image view must be non-empty.", paramName);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureNonEmpty<T>(ImageView<T> view, string paramName = "dst")
        where T : unmanaged
    {
        if (view.IsEmpty)
            throw new ArgumentException("Image view must be non-empty.", paramName);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ClampMirror(int idx, int maxExclusive)
    {
        if (maxExclusive <= 1) return 0;
        while (idx < 0 || idx >= maxExclusive)
        {
            if (idx < 0) idx = -idx;
            if (idx >= maxExclusive) idx = (maxExclusive - 1) * 2 - idx;
        }
        return idx;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ClampEdge(int idx, int maxExclusive)
        => idx < 0 ? 0 : (idx >= maxExclusive ? maxExclusive - 1 : idx);
}

internal ref struct PooledScratch<T> where T : unmanaged
{
    private T[]? _array;
    public Span<T> Span { get; }

    public PooledScratch(int length)
    {
        _array = ArrayPool<T>.Shared.Rent(length);
        Span = _array.AsSpan(0, length);
    }

    public void Dispose()
    {
        T[]? arr = _array;
        if (arr is not null)
        {
            _array = null;
            ArrayPool<T>.Shared.Return(arr);
        }
    }
}
