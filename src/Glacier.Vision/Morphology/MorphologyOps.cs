using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;

namespace Glacier.Vision.Morphology;

/// <summary>
/// Morphological structuring element shapes.
/// </summary>
public enum MorphShape : byte
{
    Box = 0,
    Cross = 1,
    Ellipse = 2
}

/// <summary>
/// SIMD-accelerated morphological operators (Erode, Dilate, Open, Close, Gradient, TopHat, BlackHat).
/// Steady-state calls allocate zero managed heap bytes.
/// </summary>
public static class MorphologyOps
{
    /// <summary>
    /// Erodes a <see cref="Gray8"/> image using the specified structuring element shape and radius.
    /// </summary>
    public static void Erode(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        MorphCore(src, dst, radius, shape, isDilate: false);
    }

    /// <summary>
    /// Dilates a <see cref="Gray8"/> image using the specified structuring element shape and radius.
    /// </summary>
    public static void Dilate(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        MorphCore(src, dst, radius, shape, isDilate: true);
    }

    /// <summary>
    /// Applies morphological opening (Erode followed by Dilate).
    /// </summary>
    public static void Open(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var tmpPool = new PooledScratch<byte>(w * h);
        var tmpView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(tmpPool.Span), w, h, w);
        Erode(src, tmpView, radius, shape);
        Dilate(tmpView.AsReadOnly(), dst, radius, shape);
    }

    /// <summary>
    /// Applies morphological closing (Dilate followed by Erode).
    /// </summary>
    public static void Close(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var tmpPool = new PooledScratch<byte>(w * h);
        var tmpView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(tmpPool.Span), w, h, w);
        Dilate(src, tmpView, radius, shape);
        Erode(tmpView.AsReadOnly(), dst, radius, shape);
    }

    /// <summary>
    /// Computes the morphological gradient: Dilate(src) - Erode(src).
    /// </summary>
    public static void MorphGradient(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var dilPool = new PooledScratch<byte>(w * h);
        using var eroPool = new PooledScratch<byte>(w * h);
        var dilView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(dilPool.Span), w, h, w);
        var eroView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(eroPool.Span), w, h, w);

        Dilate(src, dilView, radius, shape);
        Erode(src, eroView, radius, shape);
        SubtractClamped(dilView.AsReadOnly(), eroView.AsReadOnly(), dst);
    }

    /// <summary>
    /// Computes morphological Top-Hat: src - Open(src).
    /// </summary>
    public static void TopHat(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var openPool = new PooledScratch<byte>(w * h);
        var openView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(openPool.Span), w, h, w);
        Open(src, openView, radius, shape);
        SubtractClamped(src, openView.AsReadOnly(), dst);
    }

    /// <summary>
    /// Computes morphological Black-Hat: Close(src) - src.
    /// </summary>
    public static void BlackHat(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1, MorphShape shape = MorphShape.Box)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var closePool = new PooledScratch<byte>(w * h);
        var closeView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(closePool.Span), w, h, w);
        Close(src, closeView, radius, shape);
        SubtractClamped(closeView.AsReadOnly(), src, dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void SubtractClamped(ReadOnlyImageView<Gray8> a, ReadOnlyImageView<Gray8> b, ImageView<Gray8> dst)
    {
        int w = a.Width;
        int h = a.Height;
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> aRow = a.GetRowBytes(y);
            ReadOnlySpan<byte> bRow = b.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);

            fixed (byte* pA = aRow)
            fixed (byte* pB = bRow)
            fixed (byte* pD = dRow)
            {
                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    for (; x + 64 <= w; x += 64)
                    {
                        var va = Unsafe.ReadUnaligned<Vector512<byte>>(pA + x);
                        var vb = Unsafe.ReadUnaligned<Vector512<byte>>(pB + x);
                        var clampedB = Vector512.Min(va, vb);
                        Unsafe.WriteUnaligned(pD + x, va - clampedB);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    for (; x + 32 <= w; x += 32)
                    {
                        var va = Unsafe.ReadUnaligned<Vector256<byte>>(pA + x);
                        var vb = Unsafe.ReadUnaligned<Vector256<byte>>(pB + x);
                        var clampedB = Vector256.Min(va, vb);
                        Unsafe.WriteUnaligned(pD + x, va - clampedB);
                    }
                }
                for (; x < w; x++)
                {
                    int diff = pA[x] - pB[x];
                    pD[x] = (byte)(diff > 0 ? diff : 0);
                }
            }
        }
    }

    private static void MorphCore(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius, MorphShape shape, bool isDilate)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (src.IsEmpty) return;

        if (shape == MorphShape.Box)
        {
            MorphBoxSeparable(src, dst, radius, isDilate);
            return;
        }

        MorphNonSeparable(src, dst, radius, shape, isDilate);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void MorphBoxSeparable(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius, bool isDilate)
    {
        int w = src.Width;
        int h = src.Height;
        using var tempPool = new PooledScratch<byte>(w * h);
        Span<byte> temp = tempPool.Span;

        // Horizontal pass
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            Span<byte> tRow = temp.Slice(y * w, w);

            int leftEnd = Math.Min(radius, w);
            for (int x = 0; x < leftEnd; x++)
            {
                byte acc = sRow[x];
                for (int k = -radius; k <= radius; k++)
                {
                    byte v = sRow[VisionValidation.ClampEdge(x + k, w)];
                    acc = isDilate ? (v > acc ? v : acc) : (v < acc ? v : acc);
                }
                tRow[x] = acc;
            }

            int interiorEnd = w - radius;
            if (interiorEnd > leftEnd)
            {
                fixed (byte* pSrc = sRow)
                fixed (byte* pTmp = tRow)
                {
                    int x = leftEnd;
                    if (Vector512.IsHardwareAccelerated)
                    {
                        for (; x + 64 <= interiorEnd; x += 64)
                        {
                            var acc = Unsafe.ReadUnaligned<Vector512<byte>>(pSrc + x - radius);
                            for (int k = -radius + 1; k <= radius; k++)
                            {
                                var v = Unsafe.ReadUnaligned<Vector512<byte>>(pSrc + x + k);
                                acc = isDilate ? Vector512.Max(acc, v) : Vector512.Min(acc, v);
                            }
                            Unsafe.WriteUnaligned(pTmp + x, acc);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated)
                    {
                        for (; x + 32 <= interiorEnd; x += 32)
                        {
                            var acc = Unsafe.ReadUnaligned<Vector256<byte>>(pSrc + x - radius);
                            for (int k = -radius + 1; k <= radius; k++)
                            {
                                var v = Unsafe.ReadUnaligned<Vector256<byte>>(pSrc + x + k);
                                acc = isDilate ? Vector256.Max(acc, v) : Vector256.Min(acc, v);
                            }
                            Unsafe.WriteUnaligned(pTmp + x, acc);
                        }
                    }
                    if (Vector128.IsHardwareAccelerated)
                    {
                        for (; x + 16 <= interiorEnd; x += 16)
                        {
                            var acc = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x - radius);
                            for (int k = -radius + 1; k <= radius; k++)
                            {
                                var v = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x + k);
                                acc = isDilate ? Vector128.Max(acc, v) : Vector128.Min(acc, v);
                            }
                            Unsafe.WriteUnaligned(pTmp + x, acc);
                        }
                    }
                    for (; x < interiorEnd; x++)
                    {
                        byte acc = pSrc[x - radius];
                        for (int k = -radius + 1; k <= radius; k++)
                        {
                            byte v = pSrc[x + k];
                            acc = isDilate ? (v > acc ? v : acc) : (v < acc ? v : acc);
                        }
                        pTmp[x] = acc;
                    }
                }
            }

            for (int x = Math.Max(leftEnd, interiorEnd); x < w; x++)
            {
                byte acc = sRow[x];
                for (int k = -radius; k <= radius; k++)
                {
                    byte v = sRow[VisionValidation.ClampEdge(x + k, w)];
                    acc = isDilate ? (v > acc ? v : acc) : (v < acc ? v : acc);
                }
                tRow[x] = acc;
            }
        }

        // Vertical pass with full SIMD row sweeps
        fixed (byte* pTemp = temp)
        {
            for (int y = 0; y < h; y++)
            {
                Span<byte> dRow = dst.GetRowBytes(y);
                fixed (byte* pDst = dRow)
                {
                    byte* r0 = pTemp + VisionValidation.ClampEdge(y - radius, h) * w;
                    Buffer.MemoryCopy(r0, pDst, w, w);

                    for (int k = -radius + 1; k <= radius; k++)
                    {
                        byte* rk = pTemp + VisionValidation.ClampEdge(y + k, h) * w;
                        AccumulateRowMinMax(pDst, rk, w, isDilate);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AccumulateRowMinMax(byte* dst, byte* src, int w, bool isDilate)
    {
        int x = 0;
        if (Vector512.IsHardwareAccelerated)
        {
            for (; x + 64 <= w; x += 64)
            {
                var a = Unsafe.ReadUnaligned<Vector512<byte>>(dst + x);
                var b = Unsafe.ReadUnaligned<Vector512<byte>>(src + x);
                Unsafe.WriteUnaligned(dst + x, isDilate ? Vector512.Max(a, b) : Vector512.Min(a, b));
            }
        }
        if (Vector256.IsHardwareAccelerated)
        {
            for (; x + 32 <= w; x += 32)
            {
                var a = Unsafe.ReadUnaligned<Vector256<byte>>(dst + x);
                var b = Unsafe.ReadUnaligned<Vector256<byte>>(src + x);
                Unsafe.WriteUnaligned(dst + x, isDilate ? Vector256.Max(a, b) : Vector256.Min(a, b));
            }
        }
        if (Vector128.IsHardwareAccelerated)
        {
            for (; x + 16 <= w; x += 16)
            {
                var a = Unsafe.ReadUnaligned<Vector128<byte>>(dst + x);
                var b = Unsafe.ReadUnaligned<Vector128<byte>>(src + x);
                Unsafe.WriteUnaligned(dst + x, isDilate ? Vector128.Max(a, b) : Vector128.Min(a, b));
            }
        }
        for (; x < w; x++)
        {
            byte a = dst[x];
            byte b = src[x];
            dst[x] = isDilate ? (b > a ? b : a) : (b < a ? b : a);
        }
    }

    private static void MorphNonSeparable(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius, MorphShape shape, bool isDilate)
    {
        int w = src.Width;
        int h = src.Height;
        int rSq = radius * radius;
        byte initVal = isDilate ? (byte)0 : (byte)255;

        for (int y = 0; y < h; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < w; x++)
            {
                byte acc = initVal;
                for (int dy = -radius; dy <= radius; dy++)
                {
                    ReadOnlySpan<byte> sRow = src.GetRowBytes(VisionValidation.ClampEdge(y + dy, h));
                    for (int dx = -radius; dx <= radius; dx++)
                    {
                        bool inKernel = shape == MorphShape.Cross
                            ? (dx == 0 || dy == 0)
                            : (dx * dx + dy * dy <= rSq);
                        if (!inKernel) continue;

                        byte v = sRow[VisionValidation.ClampEdge(x + dx, w)];
                        acc = isDilate ? (v > acc ? v : acc) : (v < acc ? v : acc);
                    }
                }
                dRow[x] = acc;
            }
        }
    }
}
