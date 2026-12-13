using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;

namespace Glacier.Vision.Color;

/// <summary>
/// Hardware-SIMD color space conversions across Gray8, Rgb24, Rgba32, HsvF, and LabF.
/// Steady-state operations execute with zero managed heap allocations.
/// </summary>
public static class ColorConverter
{
    private static readonly Vector128<byte> Rgb0ShuffleR = Vector128.Create((byte)0, 3, 6, 9, 12, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleR = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 2, 5, 8, 11, 14, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleR = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 7, 10, 13);

    private static readonly Vector128<byte> Rgb0ShuffleG = Vector128.Create((byte)1, 4, 7, 10, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleG = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleG = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 5, 8, 11, 14);

    private static readonly Vector128<byte> Rgb0ShuffleB = Vector128.Create((byte)2, 5, 8, 11, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb1ShuffleB = Vector128.Create((byte)0, 0, 0, 0, 0, 1, 4, 7, 10, 13, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Rgb2ShuffleB = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15);

    private static readonly Vector128<byte> Mask0_6 = Vector128.Create((byte)0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_6_10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask2_11_15 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);

    private static readonly Vector128<byte> Mask0_5 = Vector128.Create((byte)0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_5_10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0);

    // For G: v0 has G0..G4 (0..4), v1 has G5 (idx 0) + G6..G10 (3,6,9,12,15) -> Wait: pixel 5 is at byte 15,16,17 -> G5 is byte 16 (idx 0 of v1)!
    private static readonly Vector128<byte> Rgb1ShuffleG_Full = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> Mask1_5_10_Full = Vector128.Create((byte)0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0);
    // For B: B0..B4 (2,5,8,11,14 in v0), B5..B9 (1,4,7,10,13 in v1), B10 (idx 0 in v2) + B11..B15 (3,6,9,12,15 in v2)
    private static readonly Vector128<byte> Rgb2ShuffleB_Full = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15);
    private static readonly Vector128<byte> Mask2_10_15 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);
    private static readonly Vector128<byte> Rgb2ShuffleB_With10 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15);

    /// <summary>
    /// Converts an <see cref="Rgb24"/> image to <see cref="Gray8"/> using BT.601 fixed-point SIMD weights.
    /// </summary>
    public static void Rgb24ToGray8(ReadOnlyImageView<Rgb24> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        int width = src.Width;
        int height = src.Height;

        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> sBytes = src.GetRowBytes(y);
            Span<byte> dBytes = dst.GetRowBytes(y);
            ConvertRgb24RowToGray8(sBytes, dBytes, width);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvertRgb24RowToGray8(ReadOnlySpan<byte> sBytes, Span<byte> dBytes, int width)
    {
        int x = 0;
        fixed (byte* pSrc = sBytes)
        fixed (byte* pDst = dBytes)
        {
            if (Vector128.IsHardwareAccelerated)
            {
                Vector256<ushort> wR = Vector256.Create((ushort)77);
                Vector256<ushort> wG = Vector256.Create((ushort)150);
                Vector256<ushort> wB = Vector256.Create((ushort)29);
                Vector256<ushort> bias = Vector256.Create((ushort)128);

                for (; x + 16 <= width; x += 16)
                {
                    byte* s = pSrc + x * 3;
                    Vector128<byte> v0 = Unsafe.ReadUnaligned<Vector128<byte>>(s);
                    Vector128<byte> v1 = Unsafe.ReadUnaligned<Vector128<byte>>(s + 16);
                    Vector128<byte> v2 = Unsafe.ReadUnaligned<Vector128<byte>>(s + 32);

                    // R indices: v0[0,3,6,9,12,15], v1[2,5,8,11,14], v2[1,4,7,10,13]
                    Vector128<byte> rBytes =
                        (Vector128.Shuffle(v0, Rgb0ShuffleR) & Mask0_6) |
                        (Vector128.Shuffle(v1, Rgb1ShuffleR) & Mask1_6_10) |
                        (Vector128.Shuffle(v2, Rgb2ShuffleR) & Mask2_11_15);

                    // G indices: v0[1,4,7,10,13], v1[0,3,6,9,12,15], v2[2,5,8,11,14]
                    Vector128<byte> gBytes =
                        (Vector128.Shuffle(v0, Rgb0ShuffleG) & Mask0_5) |
                        (Vector128.Shuffle(v1, Rgb1ShuffleG_Full) & Mask1_5_10_Full) |
                        (Vector128.Shuffle(v2, Rgb2ShuffleG) & Mask2_11_15);

                    // B indices: v0[2,5,8,11,14], v1[1,4,7,10,13], v2[0,3,6,9,12,15]
                    Vector128<byte> bShuffle2 = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15);
                    Vector128<byte> bBytes =
                        (Vector128.Shuffle(v0, Rgb0ShuffleB) & Mask0_5) |
                        (Vector128.Shuffle(v1, Rgb1ShuffleB) & Mask1_5_10) |
                        (Vector128.Shuffle(v2, bShuffle2) & Mask2_10_15);

                    var (rLo, rHi) = Vector128.Widen(rBytes);
                    var (gLo, gHi) = Vector128.Widen(gBytes);
                    var (bLo, bHi) = Vector128.Widen(bBytes);

                    Vector256<ushort> r256 = Vector256.Create(rLo, rHi);
                    Vector256<ushort> g256 = Vector256.Create(gLo, gHi);
                    Vector256<ushort> b256 = Vector256.Create(bLo, bHi);

                    Vector256<ushort> gray16 = (r256 * wR + g256 * wG + b256 * wB + bias) >> 8;
                    Vector128<byte> gray8 = Vector256.Narrow(gray16, gray16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, gray8);
                }
            }

            for (; x < width; x++)
            {
                int i = x * 3;
                pDst[x] = (byte)((77 * pSrc[i] + 150 * pSrc[i + 1] + 29 * pSrc[i + 2] + 128) >> 8);
            }
        }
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
    public static void Gray8ToRgb24(ReadOnlyImageView<Gray8> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Gray8> s = src.GetRow(y);
            Span<Rgb24> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                byte v = s[x].Value;
                d[x] = new Rgb24(v, v, v);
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
    /// Converts <see cref="Rgb24"/> to <see cref="Rgba32"/> with specified alpha.
    /// </summary>
    public static void Rgb24ToRgba32(ReadOnlyImageView<Rgb24> src, ImageView<Rgba32> dst, byte alpha = 255)
    {
        VisionValidation.EnsureSameSize(src, dst);
        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgb24> s = src.GetRow(y);
            Span<Rgba32> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
                d[x] = new Rgba32(s[x].R, s[x].G, s[x].B, alpha);
        }
    }

    /// <summary>
    /// Converts <see cref="Rgba32"/> to <see cref="Rgb24"/> by dropping alpha.
    /// </summary>
    public static void Rgba32ToRgb24(ReadOnlyImageView<Rgba32> src, ImageView<Rgb24> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgba32> s = src.GetRow(y);
            Span<Rgb24> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
                d[x] = new Rgb24(s[x].R, s[x].G, s[x].B);
        }
    }

    /// <summary>
    /// Converts <see cref="Rgb24"/> to floating-point <see cref="HsvF"/> (H in [0, 360), S in [0, 1], V in [0, 1]).
    /// </summary>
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
    /// Converts sRGB <see cref="Rgb24"/> to CIE L*a*b* (<see cref="LabF"/>, D65 reference white).
    /// </summary>
    public static void Rgb24ToLab(ReadOnlyImageView<Rgb24> src, ImageView<LabF> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        const float inv255 = 1f / 255f;
        const float xn = 0.95047f;
        const float yn = 1.00000f;
        const float zn = 1.08883f;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgb24> s = src.GetRow(y);
            Span<LabF> d = dst.GetRow(y);
            for (int x = 0; x < s.Length; x++)
            {
                float r = SrgbToLinear(s[x].R * inv255);
                float g = SrgbToLinear(s[x].G * inv255);
                float b = SrgbToLinear(s[x].B * inv255);

                float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / xn;
                float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / yn;
                float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / zn;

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
