using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;

namespace Glacier.Vision.Color;

/// <summary>
/// Colormap palettes for visualizing scalar depth, disparity, or confidence maps.
/// </summary>
public enum DepthColormap : byte
{
    Inferno = 0,
    Viridis = 1,
    Turbo = 2,
    Grayscale = 3
}

/// <summary>
/// Hardware-SIMD color space conversions across Gray8, Rgb24, Bgr24, Rgba32, Bgra32, Nv12, HsvF, LabF, and NCHW neural tensors.
/// Steady-state operations execute with zero managed heap allocations.
/// </summary>
public static class ColorConverter
{
    private static readonly Vector128<byte> Rgb0ShuffleR = Vector128.Create((byte)0, 3, 6, 9, 12, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleR = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 2, 5, 8, 11, 14, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleR = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 7, 10, 13);

    private static readonly Vector128<byte> Rgb0ShuffleG = Vector128.Create((byte)1, 4, 7, 10, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleG_Full = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleG = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 5, 8, 11, 14);

    private static readonly Vector128<byte> Rgb0ShuffleB = Vector128.Create((byte)2, 5, 8, 11, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleB = Vector128.Create((byte)0, 0, 0, 0, 0, 1, 4, 7, 10, 13, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleB_With10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15);

    private static readonly Vector128<byte> Mask0_6 = Vector128.Create((byte)0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_6_10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask2_11_15 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);
    private static readonly Vector128<byte> Mask0_5 = Vector128.Create((byte)0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_5_10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_5_10_Full = Vector128.Create((byte)0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask2_10_15 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);

    private static readonly Vector128<byte> SwapRb15 = Vector128.Create((byte)2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, 15);
    private static readonly float[] SrgbToLinearLut = BuildSrgbToLinearLut();
    private static readonly Rgb24[] InfernoLut = BuildGradientLut(
    [
        (0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21), (250, 193, 39), (252, 255, 164)
    ]);
    private static readonly Rgb24[] ViridisLut = BuildGradientLut(
    [
        (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142), (53, 183, 121), (144, 215, 67), (253, 231, 37)
    ]);
    private static readonly Rgb24[] TurboLut = BuildGradientLut(
    [
        (48, 18, 59), (65, 98, 214), (39, 181, 232), (49, 235, 147), (162, 252, 60), (245, 198, 58), (235, 92, 34), (122, 4, 3)
    ]);

    private static float[] BuildSrgbToLinearLut()
    {
        var lut = new float[256];
        for (int i = 0; i < 256; i++)
            lut[i] = SrgbToLinear(i / 255f);
        return lut;
    }

    private static Rgb24[] BuildGradientLut((byte R, byte G, byte B)[] stops)
    {
        var lut = new Rgb24[256];
        int segs = stops.Length - 1;
        for (int i = 0; i < 256; i++)
        {
            float t = (i / 255f) * segs;
            int idx = Math.Clamp((int)t, 0, segs - 1);
            float f = t - idx;
            var a = stops[idx];
            var b = stops[idx + 1];
            lut[i] = new Rgb24(
                (byte)Math.Clamp((int)MathF.Round(a.R + (b.R - a.R) * f), 0, 255),
                (byte)Math.Clamp((int)MathF.Round(a.G + (b.G - a.G) * f), 0, 255),
                (byte)Math.Clamp((int)MathF.Round(a.B + (b.B - a.B) * f), 0, 255));
        }
        return lut;
    }

    /// <summary>
    /// Converts an <see cref="Rgb24"/> image to <see cref="Gray8"/> using BT.601 fixed-point SIMD weights.
    /// </summary>
    public static void Rgb24ToGray8(ReadOnlyImageView<Rgb24> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        int height = src.Height;

        for (int y = 0; y < height; y++)
            ConvertRgb24RowToGray8(src.GetRowBytes(y), dst.GetRowBytes(y), width, bgrOrder: false);
    }

    /// <summary>
    /// Converts a <see cref="Bgr24"/> image to <see cref="Gray8"/> using BT.601 fixed-point SIMD weights.
    /// </summary>
    public static void Bgr24ToGray8(ReadOnlyImageView<Bgr24> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        int height = src.Height;

        for (int y = 0; y < height; y++)
            ConvertRgb24RowToGray8(src.GetRowBytes(y), dst.GetRowBytes(y), width, bgrOrder: true);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvertRgb24RowToGray8(ReadOnlySpan<byte> sBytes, Span<byte> dBytes, int width, bool bgrOrder)
    {
        int x = 0;
        fixed (byte* pSrc = sBytes)
        fixed (byte* pDst = dBytes)
        {
            if (Vector512.IsHardwareAccelerated && width >= 32)
            {
                Vector512<ushort> wR = Vector512.Create(bgrOrder ? (ushort)29 : (ushort)77);
                Vector512<ushort> wG = Vector512.Create((ushort)150);
                Vector512<ushort> wB = Vector512.Create(bgrOrder ? (ushort)77 : (ushort)29);
                Vector512<ushort> bias = Vector512.Create((ushort)128);

                for (; x + 32 <= width; x += 32)
                {
                    Unpack16Rgb(pSrc + x * 3, out Vector128<byte> r0, out Vector128<byte> g0, out Vector128<byte> b0);
                    Unpack16Rgb(pSrc + (x + 16) * 3, out Vector128<byte> r1, out Vector128<byte> g1, out Vector128<byte> b1);

                    Vector512<ushort> r512 = Widen32ToUInt16(r0, r1);
                    Vector512<ushort> g512 = Widen32ToUInt16(g0, g1);
                    Vector512<ushort> b512 = Widen32ToUInt16(b0, b1);

                    Vector512<ushort> gray16 = (r512 * wR + g512 * wG + b512 * wB + bias) >> 8;
                    Vector512<byte> packed = Vector512.Narrow(gray16, gray16);
                    Unsafe.WriteUnaligned(pDst + x, packed.GetLower());
                }
            }

            if (Vector128.IsHardwareAccelerated)
            {
                Vector256<ushort> wR = Vector256.Create(bgrOrder ? (ushort)29 : (ushort)77);
                Vector256<ushort> wG = Vector256.Create((ushort)150);
                Vector256<ushort> wB = Vector256.Create(bgrOrder ? (ushort)77 : (ushort)29);
                Vector256<ushort> bias = Vector256.Create((ushort)128);

                for (; x + 16 <= width; x += 16)
                {
                    Unpack16Rgb(pSrc + x * 3, out Vector128<byte> rBytes, out Vector128<byte> gBytes, out Vector128<byte> bBytes);
                    var (rLo, rHi) = Vector128.Widen(rBytes);
                    var (gLo, gHi) = Vector128.Widen(gBytes);
                    var (bLo, bHi) = Vector128.Widen(bBytes);

                    Vector256<ushort> gray16 = (Vector256.Create(rLo, rHi) * wR + Vector256.Create(gLo, gHi) * wG + Vector256.Create(bLo, bHi) * wB + bias) >> 8;
                    Vector128<byte> gray8 = Vector256.Narrow(gray16, gray16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, gray8);
                }
            }

            int wr = bgrOrder ? 29 : 77;
            int wb = bgrOrder ? 77 : 29;
            for (; x < width; x++)
            {
                int i = x * 3;
                pDst[x] = (byte)((wr * pSrc[i] + 150 * pSrc[i + 1] + wb * pSrc[i + 2] + 128) >> 8);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Unpack16Rgb(byte* s, out Vector128<byte> r, out Vector128<byte> g, out Vector128<byte> b)
    {
        Vector128<byte> v0 = Unsafe.ReadUnaligned<Vector128<byte>>(s);
        Vector128<byte> v1 = Unsafe.ReadUnaligned<Vector128<byte>>(s + 16);
        Vector128<byte> v2 = Unsafe.ReadUnaligned<Vector128<byte>>(s + 32);

        r = (Vector128.Shuffle(v0, Rgb0ShuffleR) & Mask0_6) |
            (Vector128.Shuffle(v1, Rgb1ShuffleR) & Mask1_6_10) |
            (Vector128.Shuffle(v2, Rgb2ShuffleR) & Mask2_11_15);

        g = (Vector128.Shuffle(v0, Rgb0ShuffleG) & Mask0_5) |
            (Vector128.Shuffle(v1, Rgb1ShuffleG_Full) & Mask1_5_10_Full) |
            (Vector128.Shuffle(v2, Rgb2ShuffleG) & Mask2_11_15);

        b = (Vector128.Shuffle(v0, Rgb0ShuffleB) & Mask0_5) |
            (Vector128.Shuffle(v1, Rgb1ShuffleB) & Mask1_5_10) |
            (Vector128.Shuffle(v2, Rgb2ShuffleB_With10) & Mask2_10_15);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<ushort> Widen32ToUInt16(Vector128<byte> lo16, Vector128<byte> hi16)
    {
        var (a0, a1) = Vector128.Widen(lo16);
        var (b0, b1) = Vector128.Widen(hi16);
        return Vector512.Create(Vector256.Create(a0, a1), Vector256.Create(b0, b1));
    }

    /// <summary>
    /// Converts an <see cref="Rgba32"/> image to <see cref="Gray8"/> using BT.601 fixed-point SIMD weights.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Rgba32ToGray8(ReadOnlyImageView<Rgba32> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        int height = src.Height;

        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<uint> sRow = MemoryMarshal.Cast<Rgba32, uint>(src.GetRow(y));
            Span<byte> dRow = dst.GetRowBytes(y);

            fixed (uint* pSrc = sRow)
            fixed (byte* pDst = dRow)
            {
                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    Vector512<uint> mask = Vector512.Create(0xFFu);
                    Vector512<uint> wR = Vector512.Create(77u);
                    Vector512<uint> wG = Vector512.Create(150u);
                    Vector512<uint> wB = Vector512.Create(29u);
                    Vector512<uint> bias = Vector512.Create(128u);

                    for (; x + 16 <= width; x += 16)
                    {
                        Vector512<uint> px = Unsafe.ReadUnaligned<Vector512<uint>>(pSrc + x);
                        Vector512<uint> r = px & mask;
                        Vector512<uint> g = (px >> 8) & mask;
                        Vector512<uint> b = (px >> 16) & mask;
                        Vector512<uint> lum = (r * wR + g * wG + b * wB + bias) >> 8;

                        Vector512<ushort> lum16 = Vector512.Narrow(lum, lum);
                        Vector256<byte> lum8 = Vector512.Narrow(lum16, lum16).GetLower();
                        Unsafe.WriteUnaligned(pDst + x, lum8.GetLower());
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<uint> mask = Vector256.Create(0xFFu);
                    Vector256<uint> wR = Vector256.Create(77u);
                    Vector256<uint> wG = Vector256.Create(150u);
                    Vector256<uint> wB = Vector256.Create(29u);
                    Vector256<uint> bias = Vector256.Create(128u);

                    for (; x + 8 <= width; x += 8)
                    {
                        Vector256<uint> px = Unsafe.ReadUnaligned<Vector256<uint>>(pSrc + x);
                        Vector256<uint> r = px & mask;
                        Vector256<uint> g = (px >> 8) & mask;
                        Vector256<uint> b = (px >> 16) & mask;
                        Vector256<uint> lum = (r * wR + g * wG + b * wB + bias) >> 8;

                        Vector256<ushort> lum16 = Vector256.Narrow(lum, lum);
                        Vector128<byte> lum8 = Vector256.Narrow(lum16, lum16).GetLower();
                        Unsafe.WriteUnaligned(pDst + x, lum8.AsUInt64().GetElement(0));
                    }
                }
                if (Vector128.IsHardwareAccelerated)
                {
                    Vector128<uint> mask = Vector128.Create(0xFFu);
                    Vector128<uint> wR = Vector128.Create(77u);
                    Vector128<uint> wG = Vector128.Create(150u);
                    Vector128<uint> wB = Vector128.Create(29u);
                    Vector128<uint> bias = Vector128.Create(128u);

                    for (; x + 4 <= width; x += 4)
                    {
                        Vector128<uint> px = Unsafe.ReadUnaligned<Vector128<uint>>(pSrc + x);
                        Vector128<uint> r = px & mask;
                        Vector128<uint> g = (px >> 8) & mask;
                        Vector128<uint> b = (px >> 16) & mask;
                        Vector128<uint> lum = (r * wR + g * wG + b * wB + bias) >> 8;

                        Vector128<ushort> lum16 = Vector128.Narrow(lum, lum);
                        Vector128<byte> lum8 = Vector128.Narrow(lum16, lum16);
                        Unsafe.WriteUnaligned(pDst + x, lum8.AsUInt32().GetElement(0));
                    }
                }

                for (; x < width; x++)
                {
                    uint px = pSrc[x];
                    uint r = px & 0xFFu;
                    uint g = (px >> 8) & 0xFFu;
                    uint b = (px >> 16) & 0xFFu;
                    pDst[x] = (byte)((77u * r + 150u * g + 29u * b + 128u) >> 8);
                }
            }
        }
    }

    /// <summary>
    /// Converts <see cref="Gray8"/> to <see cref="Rgb24"/> by replicating luminance across R, G, and B channels.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Gray8ToRgb24(ReadOnlyImageView<Gray8> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        Vector128<byte> shuf0 = Vector128.Create((byte)0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
        Vector128<byte> shuf1 = Vector128.Create((byte)5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
        Vector128<byte> shuf2 = Vector128.Create((byte)10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15);

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> s = src.GetRowBytes(y);
            Span<byte> d = dst.GetRowBytes(y);
            fixed (byte* pSrc = s)
            fixed (byte* pDst = d)
            {
                int x = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    for (; x + 16 <= width; x += 16)
                    {
                        Vector128<byte> g = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x);
                        byte* outPtr = pDst + x * 3;
                        Unsafe.WriteUnaligned(outPtr, Vector128.Shuffle(g, shuf0));
                        Unsafe.WriteUnaligned(outPtr + 16, Vector128.Shuffle(g, shuf1));
                        Unsafe.WriteUnaligned(outPtr + 32, Vector128.Shuffle(g, shuf2));
                    }
                }
                for (; x < width; x++)
                {
                    byte v = pSrc[x];
                    int o = x * 3;
                    pDst[o] = v;
                    pDst[o + 1] = v;
                    pDst[o + 2] = v;
                }
            }
        }
    }

    /// <summary>
    /// Converts <see cref="Gray8"/> to <see cref="Rgba32"/> with SIMD alpha-packed broadcast.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Gray8ToRgba32(ReadOnlyImageView<Gray8> src, ImageView<Rgba32> dst, byte alpha = 255)
    {
        VisionValidation.EnsureSameSize(src, dst);
        uint alphaMask = (uint)alpha << 24;
        int width = src.Width;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> s = src.GetRowBytes(y);
            Span<uint> d = MemoryMarshal.Cast<Rgba32, uint>(dst.GetRow(y));
            fixed (byte* pSrc = s)
            fixed (uint* pDst = d)
            {
                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    Vector512<uint> vAlpha = Vector512.Create(alphaMask);
                    for (; x + 16 <= width; x += 16)
                    {
                        Vector128<byte> v8 = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x);
                        var (v16Lo, v16Hi) = Vector128.Widen(v8);
                        var (v32_0, v32_1) = Vector128.Widen(v16Lo);
                        var (v32_2, v32_3) = Vector128.Widen(v16Hi);
                        Vector512<uint> gray = Vector512.Create(Vector256.Create(v32_0, v32_1), Vector256.Create(v32_2, v32_3));
                        Unsafe.WriteUnaligned(pDst + x, gray | (gray << 8) | (gray << 16) | vAlpha);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<uint> vAlpha = Vector256.Create(alphaMask);
                    for (; x + 8 <= width; x += 8)
                    {
                        ulong packed8 = Unsafe.ReadUnaligned<ulong>(pSrc + x);
                        Vector128<byte> v8 = Vector128.Create(packed8, 0).AsByte();
                        var (v16, _) = Vector128.Widen(v8);
                        var (v32Lo, v32Hi) = Vector128.Widen(v16);
                        Vector256<uint> gray = Vector256.Create(v32Lo, v32Hi);
                        Vector256<uint> rgba = gray | (gray << 8) | (gray << 16) | vAlpha;
                        Unsafe.WriteUnaligned(pDst + x, rgba);
                    }
                }
                for (; x < width; x++)
                {
                    uint v = pSrc[x];
                    pDst[x] = v | (v << 8) | (v << 16) | alphaMask;
                }
            }
        }
    }

    /// <summary>
    /// Converts <see cref="Rgb24"/> to <see cref="Rgba32"/> with specified alpha using SIMD shuffle packing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Rgb24ToRgba32(ReadOnlyImageView<Rgb24> src, ImageView<Rgba32> dst, byte alpha = 255)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        Vector128<byte> shuf = Vector128.Create((byte)0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80);
        Vector128<byte> alphaVec = Vector128.Create((byte)0, 0, 0, alpha, 0, 0, 0, alpha, 0, 0, 0, alpha, 0, 0, 0, alpha);

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> s = src.GetRowBytes(y);
            Span<byte> d = dst.GetRowBytes(y);
            fixed (byte* pSrc = s)
            fixed (byte* pDst = d)
            {
                int x = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    for (; x + 4 <= width && x * 3 + 16 <= s.Length; x += 4)
                    {
                        Vector128<byte> chunk = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x * 3);
                        Vector128<byte> rgba = Vector128.Shuffle(chunk, shuf) | alphaVec;
                        Unsafe.WriteUnaligned(pDst + x * 4, rgba);
                    }
                }
                for (; x < width; x++)
                {
                    int si = x * 3;
                    int di = x * 4;
                    pDst[di] = pSrc[si];
                    pDst[di + 1] = pSrc[si + 1];
                    pDst[di + 2] = pSrc[si + 2];
                    pDst[di + 3] = alpha;
                }
            }
        }
    }

    /// <summary>
    /// Converts <see cref="Rgba32"/> to <see cref="Rgb24"/> by dropping alpha with SIMD shuffles.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Rgba32ToRgb24(ReadOnlyImageView<Rgba32> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        Vector128<byte> shuf = Vector128.Create((byte)0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0);

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> s = src.GetRowBytes(y);
            Span<byte> d = dst.GetRowBytes(y);
            fixed (byte* pSrc = s)
            fixed (byte* pDst = d)
            {
                int x = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    for (; x + 4 <= width && x * 3 + 16 <= d.Length; x += 4)
                    {
                        Vector128<byte> rgba = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x * 4);
                        Vector128<byte> rgb = Vector128.Shuffle(rgba, shuf);
                        Unsafe.WriteUnaligned(pDst + x * 3, rgb.AsUInt64().GetElement(0));
                        Unsafe.WriteUnaligned(pDst + x * 3 + 8, rgb.AsUInt32().GetElement(2));
                    }
                }
                for (; x < width; x++)
                {
                    int si = x * 4;
                    int di = x * 3;
                    pDst[di] = pSrc[si];
                    pDst[di + 1] = pSrc[si + 1];
                    pDst[di + 2] = pSrc[si + 2];
                }
            }
        }
    }

    /// <summary>
    /// Swaps Red and Blue channels between <see cref="Rgb24"/> and <see cref="Bgr24"/> via SIMD shuffles.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Rgb24ToBgr24(ReadOnlyImageView<Rgb24> src, ImageView<Bgr24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        SwapRgbChannels(src.Width, src.Height, src, dst);
    }

    /// <summary>
    /// Swaps Blue and Red channels between <see cref="Bgr24"/> and <see cref="Rgb24"/> via SIMD shuffles.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Bgr24ToRgb24(ReadOnlyImageView<Bgr24> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        SwapRgbChannels(src.Width, src.Height, src, dst);
    }

    private static unsafe void SwapRgbChannels<TSrc, TDst>(
        int width, int height,
        ReadOnlyImageView<TSrc> src, ImageView<TDst> dst)
        where TSrc : unmanaged
        where TDst : unmanaged
    {
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> s = src.GetRowBytes(y);
            Span<byte> d = dst.GetRowBytes(y);
            fixed (byte* pSrc = s)
            fixed (byte* pDst = d)
            {
                int x = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    for (; x + 6 <= width; x += 5)
                    {
                        Vector128<byte> v = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x * 3);
                        Vector128<byte> swapped = Vector128.Shuffle(v, SwapRb15);
                        byte* outPtr = pDst + x * 3;
                        Unsafe.WriteUnaligned(outPtr, swapped);
                        // Repair byte 15 written speculatively by 16-byte store
                        outPtr[15] = pSrc[x * 3 + 17];
                    }
                }
                for (; x < width; x++)
                {
                    int o = x * 3;
                    byte c0 = pSrc[o];
                    pDst[o] = pSrc[o + 2];
                    pDst[o + 1] = pSrc[o + 1];
                    pDst[o + 2] = c0;
                }
            }
        }
    }

    /// <summary>
    /// Converts semi-planar NV12 (Y plane + interleaved UV plane) BT.601 video frames to <see cref="Rgb24"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Nv12ToRgb24(
        ReadOnlySpan<byte> yPlane, int yStride,
        ReadOnlySpan<byte> uvPlane, int uvStride,
        ImageView<Rgb24> dst)
    {
        if (dst.IsEmpty) return;
        int w = dst.Width;
        int h = dst.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> yRow = yPlane.Slice(y * yStride, w);
            ReadOnlySpan<byte> uvRow = uvPlane.Slice((y >> 1) * uvStride, ((w + 1) & ~1));
            Span<Rgb24> dRow = dst.GetRow(y);

            for (int x = 0; x < w; x++)
            {
                int uvIdx = (x & ~1);
                int c = yRow[x] - 16;
                int d = uvRow[uvIdx] - 128;
                int e = uvRow[uvIdx + 1] - 128;

                int c298 = 298 * c + 128;
                int r = (c298 + 409 * e) >> 8;
                int g = (c298 - 100 * d - 208 * e) >> 8;
                int b = (c298 + 516 * d) >> 8;

                dRow[x] = new Rgb24(
                    (byte)(r < 0 ? 0 : (r > 255 ? 255 : r)),
                    (byte)(g < 0 ? 0 : (g > 255 ? 255 : g)),
                    (byte)(b < 0 ? 0 : (b > 255 ? 255 : b)));
            }
        }
    }

    /// <summary>
    /// Fused SIMD HWC-to-NCHW tensor preprocessor for neural inference (<c>Glacier.Onnx</c>):
    /// converts <see cref="Rgb24"/> into normalized planar <c>[1, 3, H, W]</c> floats with zero heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void ToPlanarTensor(
        ReadOnlyImageView<Rgb24> src,
        Span<float> dstNchw,
        float scale = 1f / 255f,
        float meanR = 0f, float meanG = 0f, float meanB = 0f,
        float invStdR = 1f, float invStdG = 1f, float invStdB = 1f,
        bool swapRB = false)
    {
        if (src.IsEmpty) return;
        int w = src.Width;
        int h = src.Height;
        int plane = checked(w * h);
        if (dstNchw.Length < plane * 3)
            throw new ArgumentException($"Destination NCHW span must have at least {plane * 3} elements.", nameof(dstNchw));

        float sR = scale * invStdR;
        float sG = scale * invStdG;
        float sB = scale * invStdB;
        float bR = -meanR * invStdR;
        float bG = -meanG * invStdG;
        float bB = -meanB * invStdB;

        Span<float> plane0 = dstNchw.Slice(0, plane);
        Span<float> plane1 = dstNchw.Slice(plane, plane);
        Span<float> plane2 = dstNchw.Slice(plane * 2, plane);

        fixed (float* p0Base = plane0)
        fixed (float* p1Base = plane1)
        fixed (float* p2Base = plane2)
        {
            for (int y = 0; y < h; y++)
            {
                ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
                int rowOff = y * w;
                float* dR = (swapRB ? p2Base : p0Base) + rowOff;
                float* dG = p1Base + rowOff;
                float* dB = (swapRB ? p0Base : p2Base) + rowOff;

                fixed (byte* pSrc = sRow)
                {
                    int x = 0;
                    if (Vector256.IsHardwareAccelerated)
                    {
                        Vector256<float> vsR = Vector256.Create(sR);
                        Vector256<float> vsG = Vector256.Create(sG);
                        Vector256<float> vsB = Vector256.Create(sB);
                        Vector256<float> vbR = Vector256.Create(bR);
                        Vector256<float> vbG = Vector256.Create(bG);
                        Vector256<float> vbB = Vector256.Create(bB);

                        for (; x + 16 <= w; x += 16)
                        {
                            Unpack16Rgb(pSrc + x * 3, out Vector128<byte> r8, out Vector128<byte> g8, out Vector128<byte> b8);
                            WriteNormalized16(r8, vsR, vbR, dR + x);
                            WriteNormalized16(g8, vsG, vbG, dG + x);
                            WriteNormalized16(b8, vsB, vbB, dB + x);
                        }
                    }

                    for (; x < w; x++)
                    {
                        int i = x * 3;
                        dR[x] = pSrc[i] * sR + bR;
                        dG[x] = pSrc[i + 1] * sG + bG;
                        dB[x] = pSrc[i + 2] * sB + bB;
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void WriteNormalized16(Vector128<byte> v8, Vector256<float> scale, Vector256<float> bias, float* dst)
    {
        var (v16Lo, v16Hi) = Vector128.Widen(v8);
        var (v32_0, v32_1) = Vector128.Widen(v16Lo);
        var (v32_2, v32_3) = Vector128.Widen(v16Hi);

        Vector256<float> f0 = Vector256.ConvertToSingle(Vector256.Create(v32_0, v32_1).AsInt32());
        Vector256<float> f1 = Vector256.ConvertToSingle(Vector256.Create(v32_2, v32_3).AsInt32());

        Unsafe.WriteUnaligned(dst, f0 * scale + bias);
        Unsafe.WriteUnaligned(dst + 8, f1 * scale + bias);
    }

    /// <summary>
    /// Colorizes a <see cref="Float32"/> depth or disparity map into an <see cref="Rgb24"/> heatmap using a 256-entry LUT.
    /// </summary>
    public static void ColorizeDepth(
        ReadOnlyImageView<Float32> src,
        ImageView<Rgb24> dst,
        DepthColormap colormap = DepthColormap.Inferno,
        float minVal = float.NaN,
        float maxVal = float.NaN)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        if (float.IsNaN(minVal) || float.IsNaN(maxVal))
        {
            float lo = float.PositiveInfinity;
            float hi = float.NegativeInfinity;
            for (int y = 0; y < src.Height; y++)
            {
                ReadOnlySpan<float> row = MemoryMarshal.Cast<Float32, float>(src.GetRow(y));
                for (int x = 0; x < row.Length; x++)
                {
                    float v = row[x];
                    if (float.IsFinite(v))
                    {
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                }
            }
            if (float.IsNaN(minVal)) minVal = float.IsInfinity(lo) ? 0f : lo;
            if (float.IsNaN(maxVal)) maxVal = float.IsInfinity(hi) ? 1f : hi;
        }

        float invRange = maxVal > minVal + 1e-8f ? 255f / (maxVal - minVal) : 0f;
        Rgb24[]? lut = colormap switch
        {
            DepthColormap.Inferno => InfernoLut,
            DepthColormap.Viridis => ViridisLut,
            DepthColormap.Turbo => TurboLut,
            _ => null
        };

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(y));
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < sRow.Length; x++)
            {
                float norm = (sRow[x] - minVal) * invRange;
                int idx = Math.Clamp((int)MathF.Round(norm), 0, 255);
                dRow[x] = lut is not null ? lut[idx] : new Rgb24((byte)idx, (byte)idx, (byte)idx);
            }
        }
    }

    /// <summary>
    /// Converts <see cref="Rgb24"/> to floating-point <see cref="HsvF"/> (H in [0, 360), S in [0, 1], V in [0, 1]).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Rgb24ToHsv(ReadOnlyImageView<Rgb24> src, ImageView<HsvF> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        const float inv255 = 1f / 255f;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgb24> s = src.GetRow(y);
            Span<HsvF> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                float r = s[x].R * inv255;
                float g = s[x].G * inv255;
                float b = s[x].B * inv255;

                float max = MathF.Max(r, MathF.Max(g, b));
                float min = MathF.Min(r, MathF.Min(g, b));
                float delta = max - min;

                float h = 0f;
                if (delta > 1e-6f)
                {
                    if (max == r)
                        h = 60f * (((g - b) / delta) % 6f);
                    else if (max == g)
                        h = 60f * (((b - r) / delta) + 2f);
                    else
                        h = 60f * (((r - g) / delta) + 4f);
                    if (h < 0f) h += 360f;
                }

                float sat = max > 1e-6f ? delta / max : 0f;
                d[x] = new HsvF(h, sat, max);
            }
        }
    }

    /// <summary>
    /// Converts floating-point <see cref="HsvF"/> back to <see cref="Rgb24"/>.
    /// </summary>
    public static void HsvToRgb24(ReadOnlyImageView<HsvF> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<HsvF> s = src.GetRow(y);
            Span<Rgb24> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                float h = s[x].H % 360f;
                if (h < 0f) h += 360f;
                float sat = Math.Clamp(s[x].S, 0f, 1f);
                float val = Math.Clamp(s[x].V, 0f, 1f);

                float c = val * sat;
                float xVal = c * (1f - MathF.Abs((h / 60f) % 2f - 1f));
                float m = val - c;

                (float rf, float gf, float bf) = h switch
                {
                    < 60f => (c, xVal, 0f),
                    < 120f => (xVal, c, 0f),
                    < 180f => (0f, c, xVal),
                    < 240f => (0f, xVal, c),
                    < 300f => (xVal, 0f, c),
                    _ => (c, 0f, xVal)
                };

                d[x] = new Rgb24(
                    (byte)Math.Clamp((int)MathF.Round((rf + m) * 255f), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round((gf + m) * 255f), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round((bf + m) * 255f), 0, 255));
            }
        }
    }

    /// <summary>
    /// Converts sRGB <see cref="Rgb24"/> to CIE L*a*b* (<see cref="LabF"/>, D65 reference white) using a precomputed linear-sRGB LUT.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Rgb24ToLab(ReadOnlyImageView<Rgb24> src, ImageView<LabF> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        const float invXn = 1f / 0.95047f;
        const float invYn = 1f / 1.00000f;
        const float invZn = 1f / 1.08883f;
        ReadOnlySpan<float> lut = SrgbToLinearLut;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgb24> s = src.GetRow(y);
            Span<LabF> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                float r = lut[s[x].R];
                float g = lut[s[x].G];
                float b = lut[s[x].B];

                float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) * invXn;
                float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) * invYn;
                float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) * invZn;

                float fx = LabForward(X);
                float fy = LabForward(Y);
                float fz = LabForward(Z);

                d[x] = new LabF(
                    116f * fy - 16f,
                    500f * (fx - fy),
                    200f * (fy - fz));
            }
        }
    }

    /// <summary>
    /// Converts CIE L*a*b* (<see cref="LabF"/>, D65) back to sRGB <see cref="Rgb24"/>.
    /// </summary>
    public static void LabToRgb24(ReadOnlyImageView<LabF> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        const float xn = 0.95047f;
        const float yn = 1.00000f;
        const float zn = 1.08883f;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<LabF> s = src.GetRow(y);
            Span<Rgb24> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                float fy = (s[x].L + 16f) / 116f;
                float fx = s[x].A / 500f + fy;
                float fz = fy - s[x].B / 200f;

                float X = xn * LabInverse(fx);
                float Y = yn * LabInverse(fy);
                float Z = zn * LabInverse(fz);

                float rLin = 3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z;
                float gLin = -0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z;
                float bLin = 0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z;

                d[x] = new Rgb24(
                    LinearToSrgbByte(rLin),
                    LinearToSrgbByte(gLin),
                    LinearToSrgbByte(bLin));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SrgbToLinear(float c)
        => c <= 0.04045f ? c / 12.92f : MathF.Pow((c + 0.055f) / 1.055f, 2.4f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte LinearToSrgbByte(float c)
    {
        c = Math.Clamp(c, 0f, 1f);
        float s = c <= 0.0031308f ? 12.92f * c : 1.055f * MathF.Pow(c, 1f / 2.4f) - 0.055f;
        return (byte)Math.Clamp((int)MathF.Round(s * 255f), 0, 255);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float LabForward(float t)
    {
        const float eps = 216f / 24389f;
        const float kappa = 24389f / 27f;
        return t > eps ? MathF.Cbrt(t) : (kappa * t + 16f) / 116f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float LabInverse(float f)
    {
        const float delta = 6f / 29f;
        return f > delta ? f * f * f : 3f * delta * delta * (f - 4f / 29f);
    }
}
