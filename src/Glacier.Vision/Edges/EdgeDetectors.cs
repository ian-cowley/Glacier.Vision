using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;
using Glacier.Vision.Filters;

namespace Glacier.Vision.Edges;

/// <summary>
/// SIMD-accelerated edge detection algorithms: Sobel, Scharr, Laplacian, and Canny.
/// Steady-state calls execute with zero managed heap allocations via <see cref="VisionArena"/>.
/// </summary>
public static class EdgeDetectors
{
    private const float Tan22_5 = 0.41421356f;
    private const float Tan67_5 = 2.41421356f;

    /// <summary>
    /// Computes 3x3 Sobel gradient magnitude on a <see cref="Gray8"/> image with zero steady-state allocation.
    /// </summary>
    public static void Sobel(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> gxRow = VisionArena.ThreadShared.AllocateSpan<float>(w);
        Span<float> gyRow = VisionArena.ThreadShared.AllocateSpan<float>(w);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            Span<byte> dRow = dst.GetRowBytes(y);

            ComputeSobelRow(r0, r1, r2, gxRow, gyRow, w);
            CombineMagnitudeRow(gxRow, gyRow, dRow, w);
        }
    }

    /// <summary>
    /// Computes signed 3x3 Sobel horizontal (<paramref name="gx"/>) and vertical (<paramref name="gy"/>) gradients.
    /// </summary>
    public static void SobelGradients(ReadOnlyImageView<Gray8> src, ImageView<Float32> gx, ImageView<Float32> gy)
    {
        VisionValidation.EnsureSameSize(src, gx);
        VisionValidation.EnsureSameSize(src, gy);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            Span<float> gxRow = MemoryMarshal.Cast<Float32, float>(gx.GetRow(y));
            Span<float> gyRow = MemoryMarshal.Cast<Float32, float>(gy.GetRow(y));
            ComputeSobelRow(r0, r1, r2, gxRow, gyRow, w);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ComputeSobelRow(
        ReadOnlySpan<byte> r0,
        ReadOnlySpan<byte> r1,
        ReadOnlySpan<byte> r2,
        Span<float> gxRow,
        Span<float> gyRow,
        int w)
    {
        if (w <= 2)
        {
            for (int ix = 0; ix < w; ix++)
            {
                int xm = VisionValidation.ClampEdge(ix - 1, w);
                int xp = VisionValidation.ClampEdge(ix + 1, w);
                gxRow[ix] = (r0[xp] + 2 * r1[xp] + r2[xp]) - (r0[xm] + 2 * r1[xm] + r2[xm]);
                gyRow[ix] = (r2[xm] + 2 * r2[ix] + r2[xp]) - (r0[xm] + 2 * r0[ix] + r0[xp]);
            }
            return;
        }

        gxRow[0] = (r0[1] + 2 * r1[1] + r2[1]) - (r0[0] + 2 * r1[0] + r2[0]);
        gyRow[0] = (r2[0] + 2 * r2[0] + r2[1]) - (r0[0] + 2 * r0[0] + r0[1]);

        int xEnd = w - 1;
        int x = 1;

        fixed (byte* p0 = r0)
        fixed (byte* p1 = r1)
        fixed (byte* p2 = r2)
        fixed (float* pGx = gxRow)
        fixed (float* pGy = gyRow)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<short> two = Vector512.Create((short)2);
                for (; x + 32 <= xEnd; x += 32)
                {
                    Vector512<short> s_l0 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x - 1));
                    Vector512<short> s_c0 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x));
                    Vector512<short> s_u0 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x + 1));

                    Vector512<short> s_l1 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p1 + x - 1));
                    Vector512<short> s_u1 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p1 + x + 1));

                    Vector512<short> s_l2 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x - 1));
                    Vector512<short> s_c2 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x));
                    Vector512<short> s_u2 = Widen32ToInt16(Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x + 1));

                    Vector512<short> gx16 = (s_u0 + two * s_u1 + s_u2) - (s_l0 + two * s_l1 + s_l2);
                    Vector512<short> gy16 = (s_l2 + two * s_c2 + s_u2) - (s_l0 + two * s_c0 + s_u0);

                    var (gxLo, gxHi) = Vector512.Widen(gx16);
                    var (gyLo, gyHi) = Vector512.Widen(gy16);

                    Unsafe.WriteUnaligned(pGx + x, Vector512.ConvertToSingle(gxLo));
                    Unsafe.WriteUnaligned(pGx + x + 16, Vector512.ConvertToSingle(gxHi));
                    Unsafe.WriteUnaligned(pGy + x, Vector512.ConvertToSingle(gyLo));
                    Unsafe.WriteUnaligned(pGy + x + 16, Vector512.ConvertToSingle(gyHi));
                }
            }

            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<short> two = Vector256.Create((short)2);
                for (; x + 16 <= xEnd; x += 16)
                {
                    Vector256<short> s_l0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x - 1));
                    Vector256<short> s_c0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x));
                    Vector256<short> s_u0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x + 1));

                    Vector256<short> s_l1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x - 1));
                    Vector256<short> s_u1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x + 1));

                    Vector256<short> s_l2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x - 1));
                    Vector256<short> s_c2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x));
                    Vector256<short> s_u2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x + 1));

                    Vector256<short> gx16 = (s_u0 + two * s_u1 + s_u2) - (s_l0 + two * s_l1 + s_l2);
                    Vector256<short> gy16 = (s_l2 + two * s_c2 + s_u2) - (s_l0 + two * s_c0 + s_u0);

                    var (gxLo, gxHi) = Vector256.Widen(gx16);
                    var (gyLo, gyHi) = Vector256.Widen(gy16);

                    Unsafe.WriteUnaligned(pGx + x, Vector256.ConvertToSingle(gxLo));
                    Unsafe.WriteUnaligned(pGx + x + 8, Vector256.ConvertToSingle(gxHi));
                    Unsafe.WriteUnaligned(pGy + x, Vector256.ConvertToSingle(gyLo));
                    Unsafe.WriteUnaligned(pGy + x + 8, Vector256.ConvertToSingle(gyHi));
                }
            }

            for (; x < xEnd; x++)
            {
                pGx[x] = (p0[x + 1] + 2 * p1[x + 1] + p2[x + 1]) - (p0[x - 1] + 2 * p1[x - 1] + p2[x - 1]);
                pGy[x] = (p2[x - 1] + 2 * p2[x] + p2[x + 1]) - (p0[x - 1] + 2 * p0[x] + p0[x + 1]);
            }
        }

        gxRow[w - 1] = (r0[w - 1] + 2 * r1[w - 1] + r2[w - 1]) - (r0[w - 2] + 2 * r1[w - 2] + r2[w - 2]);
        gyRow[w - 1] = (r2[w - 2] + 2 * r2[w - 1] + r2[w - 1]) - (r0[w - 2] + 2 * r0[w - 1] + r0[w - 1]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> WidenToInt16(Vector128<byte> v)
    {
        var (lo, hi) = Vector128.Widen(v);
        return Vector256.Create(lo, hi).AsInt16();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<short> Widen32ToInt16(Vector256<byte> v)
    {
        var (lo, hi) = Vector256.Widen(v);
        return Vector512.Create(lo, hi).AsInt16();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void CombineMagnitudeRow(ReadOnlySpan<float> gx, ReadOnlySpan<float> gy, Span<byte> dst, int w)
    {
        fixed (float* pGx = gx)
        fixed (float* pGy = gy)
        fixed (byte* pDst = dst)
        {
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> zero = Vector512<float>.Zero;
                Vector512<float> max255 = Vector512.Create(255f);
                for (; x + 16 <= w; x += 16)
                {
                    Vector512<float> vx = Unsafe.ReadUnaligned<Vector512<float>>(pGx + x);
                    Vector512<float> vy = Unsafe.ReadUnaligned<Vector512<float>>(pGy + x);
                    Vector512<float> mag = Vector512.Sqrt(vx * vx + vy * vy);
                    mag = Vector512.Min(Vector512.Max(mag, zero), max255);
                    Vector512<int> i32 = Vector512.ConvertToInt32(mag);
                    Vector512<ushort> u16 = Vector512.Narrow(i32.AsUInt32(), i32.AsUInt32());
                    Vector256<byte> u8 = Vector512.Narrow(u16, u16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, u8.GetLower());
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> zero = Vector256<float>.Zero;
                Vector256<float> max255 = Vector256.Create(255f);
                for (; x + 8 <= w; x += 8)
                {
                    Vector256<float> vx = Unsafe.ReadUnaligned<Vector256<float>>(pGx + x);
                    Vector256<float> vy = Unsafe.ReadUnaligned<Vector256<float>>(pGy + x);
                    Vector256<float> mag = Vector256.Sqrt(vx * vx + vy * vy);
                    mag = Vector256.Min(Vector256.Max(mag, zero), max255);
                    Vector256<int> i32 = Vector256.ConvertToInt32(mag);
                    Vector256<ushort> u16 = Vector256.Narrow(i32.AsUInt32(), i32.AsUInt32());
                    Vector128<byte> u8 = Vector256.Narrow(u16, u16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, u8.AsUInt64().GetElement(0));
                }
            }
            for (; x < w; x++)
            {
                float m = MathF.Sqrt(pGx[x] * pGx[x] + pGy[x] * pGy[x]);
                int iv = (int)MathF.Round(m);
                pDst[x] = (byte)(iv > 255 ? 255 : iv);
            }
        }
    }

    /// <summary>
    /// Computes 3x3 Scharr gradient magnitude with [3, 10, 3] rotational symmetry weights using SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Scharr(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        const float scale = 1f / 4f;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> gxRow = VisionArena.ThreadShared.AllocateSpan<float>(w);
        Span<float> gyRow = VisionArena.ThreadShared.AllocateSpan<float>(w);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            Span<byte> dRow = dst.GetRowBytes(y);

            if (w <= 2)
            {
                for (int x = 0; x < w; x++)
                {
                    int xm = VisionValidation.ClampEdge(x - 1, w);
                    int xp = VisionValidation.ClampEdge(x + 1, w);
                    gxRow[x] = ((3 * r0[xp] + 10 * r1[xp] + 3 * r2[xp]) - (3 * r0[xm] + 10 * r1[xm] + 3 * r2[xm])) * scale;
                    gyRow[x] = ((3 * r2[xm] + 10 * r2[x] + 3 * r2[xp]) - (3 * r0[xm] + 10 * r0[x] + 3 * r0[xp])) * scale;
                }
            }
            else
            {
                gxRow[0] = ((3 * r0[1] + 10 * r1[1] + 3 * r2[1]) - (3 * r0[0] + 10 * r1[0] + 3 * r2[0])) * scale;
                gyRow[0] = ((3 * r2[0] + 10 * r2[0] + 3 * r2[1]) - (3 * r0[0] + 10 * r0[0] + 3 * r0[1])) * scale;

                fixed (byte* p0 = r0)
                fixed (byte* p1 = r1)
                fixed (byte* p2 = r2)
                fixed (float* pGx = gxRow)
                fixed (float* pGy = gyRow)
                {
                    int x = 1;
                    int xEnd = w - 1;
                    if (Vector256.IsHardwareAccelerated)
                    {
                        Vector256<short> w3 = Vector256.Create((short)3);
                        Vector256<short> w10 = Vector256.Create((short)10);
                        Vector256<float> vScale = Vector256.Create(scale);
                        for (; x + 16 <= xEnd; x += 16)
                        {
                            Vector256<short> s_l0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x - 1));
                            Vector256<short> s_c0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x));
                            Vector256<short> s_u0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x + 1));

                            Vector256<short> s_l1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x - 1));
                            Vector256<short> s_u1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x + 1));

                            Vector256<short> s_l2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x - 1));
                            Vector256<short> s_c2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x));
                            Vector256<short> s_u2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x + 1));

                            Vector256<short> gx16 = (w3 * (s_u0 + s_u2) + w10 * s_u1) - (w3 * (s_l0 + s_l2) + w10 * s_l1);
                            Vector256<short> gy16 = (w3 * (s_l2 + s_u2) + w10 * s_c2) - (w3 * (s_l0 + s_u0) + w10 * s_c0);

                            var (gxLo, gxHi) = Vector256.Widen(gx16);
                            var (gyLo, gyHi) = Vector256.Widen(gy16);
                            Unsafe.WriteUnaligned(pGx + x, Vector256.ConvertToSingle(gxLo) * vScale);
                            Unsafe.WriteUnaligned(pGx + x + 8, Vector256.ConvertToSingle(gxHi) * vScale);
                            Unsafe.WriteUnaligned(pGy + x, Vector256.ConvertToSingle(gyLo) * vScale);
                            Unsafe.WriteUnaligned(pGy + x + 8, Vector256.ConvertToSingle(gyHi) * vScale);
                        }
                    }
                    for (; x < xEnd; x++)
                    {
                        pGx[x] = ((3 * p0[x + 1] + 10 * p1[x + 1] + 3 * p2[x + 1]) - (3 * p0[x - 1] + 10 * p1[x - 1] + 3 * p2[x - 1])) * scale;
                        pGy[x] = ((3 * p2[x - 1] + 10 * p2[x] + 3 * p2[x + 1]) - (3 * p0[x - 1] + 10 * p0[x] + 3 * p0[x + 1])) * scale;
                    }
                }

                gxRow[w - 1] = ((3 * r0[w - 1] + 10 * r1[w - 1] + 3 * r2[w - 1]) - (3 * r0[w - 2] + 10 * r1[w - 2] + 3 * r2[w - 2])) * scale;
                gyRow[w - 1] = ((3 * r2[w - 2] + 10 * r2[w - 1] + 3 * r2[w - 1]) - (3 * r0[w - 2] + 10 * r0[w - 1] + 3 * r0[w - 1])) * scale;
            }

            CombineMagnitudeRow(gxRow, gyRow, dRow, w);
        }
    }

    /// <summary>
    /// Computes discrete 3x3 Laplacian magnitude on a <see cref="Gray8"/> image using SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Laplacian(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, bool eightNeighbor = false)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            Span<byte> dRow = dst.GetRowBytes(y);

            if (w <= 2)
            {
                for (int x = 0; x < w; x++)
                {
                    int xm = VisionValidation.ClampEdge(x - 1, w);
                    int xp = VisionValidation.ClampEdge(x + 1, w);
                    int lap = eightNeighbor
                        ? (r0[xm] + r0[x] + r0[xp] + r1[xm] + r1[xp] + r2[xm] + r2[x] + r2[xp]) - 8 * r1[x]
                        : (r0[x] + r1[xm] + r1[xp] + r2[x]) - 4 * r1[x];
                    int abs = Math.Abs(lap);
                    dRow[x] = (byte)(abs > 255 ? 255 : abs);
                }
                continue;
            }

            {
                int lap0 = eightNeighbor
                    ? (r0[0] + r0[0] + r0[1] + r1[0] + r1[1] + r2[0] + r2[0] + r2[1]) - 8 * r1[0]
                    : (r0[0] + r1[0] + r1[1] + r2[0]) - 4 * r1[0];
                dRow[0] = (byte)Math.Min(255, Math.Abs(lap0));
            }

            fixed (byte* p0 = r0)
            fixed (byte* p1 = r1)
            fixed (byte* p2 = r2)
            fixed (byte* pD = dRow)
            {
                int x = 1;
                int xEnd = w - 1;
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<short> k4 = Vector256.Create((short)4);
                    Vector256<short> k8 = Vector256.Create((short)8);
                    Vector256<short> max255 = Vector256.Create((short)255);

                    for (; x + 16 <= xEnd; x += 16)
                    {
                        Vector256<short> c0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x));
                        Vector256<short> l1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x - 1));
                        Vector256<short> c1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x));
                        Vector256<short> u1 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x + 1));
                        Vector256<short> c2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x));

                        Vector256<short> lap;
                        if (eightNeighbor)
                        {
                            Vector256<short> l0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x - 1));
                            Vector256<short> u0 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x + 1));
                            Vector256<short> l2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x - 1));
                            Vector256<short> u2 = WidenToInt16(Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x + 1));
                            lap = (l0 + c0 + u0 + l1 + u1 + l2 + c2 + u2) - k8 * c1;
                        }
                        else
                        {
                            lap = (c0 + l1 + u1 + c2) - k4 * c1;
                        }

                        Vector256<short> abs = Vector256.Min(Vector256.Abs(lap), max255);
                        Vector128<byte> packed = Vector256.Narrow(abs.AsUInt16(), abs.AsUInt16()).GetLower();
                        Unsafe.WriteUnaligned(pD + x, packed);
                    }
                }
                for (; x < xEnd; x++)
                {
                    int lap = eightNeighbor
                        ? (p0[x - 1] + p0[x] + p0[x + 1] + p1[x - 1] + p1[x + 1] + p2[x - 1] + p2[x] + p2[x + 1]) - 8 * p1[x]
                        : (p0[x] + p1[x - 1] + p1[x + 1] + p2[x]) - 4 * p1[x];
                    int abs = Math.Abs(lap);
                    pD[x] = (byte)(abs > 255 ? 255 : abs);
                }
            }

            {
                int xm = w - 2;
                int xp = w - 1;
                int lapEnd = eightNeighbor
                    ? (r0[xm] + r0[xp] + r0[xp] + r1[xm] + r1[xp] + r2[xm] + r2[xp] + r2[xp]) - 8 * r1[xp]
                    : (r0[xp] + r1[xm] + r1[xp] + r2[xp]) - 4 * r1[xp];
                dRow[xp] = (byte)Math.Min(255, Math.Abs(lapEnd));
            }
        }
    }

    /// <summary>
    /// Runs the 4-stage Canny edge detector with zero steady-state heap allocation:
    /// Gaussian smoothing, SIMD Sobel gradients + tangent-sector orientation (no Atan2), NMS, and iterative hysteresis.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Canny(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        float lowThreshold = 50f,
        float highThreshold = 150f,
        float sigma = 1.4f)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (highThreshold < lowThreshold)
            (lowThreshold, highThreshold) = (highThreshold, lowThreshold);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int count = w * h;

        using var scope = VisionArena.ThreadShared.EnterScope();
        var smoothView = VisionArena.ThreadShared.AllocateView<Gray8>(w, h);
        ImageFilters.GaussianBlur(src, smoothView, sigma);
        ReadOnlyImageView<Gray8> smooth = smoothView.AsReadOnly();

        Span<float> mag = VisionArena.ThreadShared.AllocateSpan<float>(count);
        Span<byte> dir = VisionArena.ThreadShared.AllocateSpan<byte>(count);
        Span<float> gxRow = VisionArena.ThreadShared.AllocateSpan<float>(w);
        Span<float> gyRow = VisionArena.ThreadShared.AllocateSpan<float>(w);

        // Stage 1: Sobel magnitude & exact tangent-ratio 4-bucket orientation (0, 45, 90, 135) in SIMD
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = smooth.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = smooth.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = smooth.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            ComputeSobelRow(r0, r1, r2, gxRow, gyRow, w);

            int rowOff = y * w;
            fixed (float* pGx = gxRow)
            fixed (float* pGy = gyRow)
            fixed (float* pMag = mag)
            fixed (byte* pDir = dir)
            {
                float* pMagRow = pMag + rowOff;
                byte* pDirRow = pDir + rowOff;
                int x = 0;

                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<float> t22 = Vector256.Create(Tan22_5);
                    Vector256<float> t67 = Vector256.Create(Tan67_5);
                    Vector256<float> zero = Vector256<float>.Zero;

                    for (; x + 8 <= w; x += 8)
                    {
                        Vector256<float> gx = Unsafe.ReadUnaligned<Vector256<float>>(pGx + x);
                        Vector256<float> gy = Unsafe.ReadUnaligned<Vector256<float>>(pGy + x);
                        Vector256<float> m = Vector256.Sqrt(gx * gx + gy * gy);
                        Unsafe.WriteUnaligned(pMagRow + x, m);

                        Vector256<float> ax = Vector256.Abs(gx);
                        Vector256<float> ay = Vector256.Abs(gy);

                        // Bucket 0: ay <= tan(22.5)*ax
                        // Bucket 2: ay >= tan(67.5)*ax
                        // Else diagonal: same sign -> 1 (45 deg), opposite sign -> 3 (135 deg)
                        Vector256<int> isHoriz = Vector256.LessThanOrEqual(ay, ax * t22).AsInt32();
                        Vector256<int> isVert = Vector256.GreaterThanOrEqual(ay, ax * t67).AsInt32();
                        Vector256<int> sameSign = Vector256.GreaterThanOrEqual(gx * gy, zero).AsInt32();

                        Vector256<int> diagBucket = Vector256.ConditionalSelect(sameSign, Vector256.Create(1), Vector256.Create(3));
                        Vector256<int> bucket = Vector256.ConditionalSelect(isVert, Vector256.Create(2), diagBucket);
                        bucket = Vector256.ConditionalSelect(isHoriz, Vector256<int>.Zero, bucket);

                        Vector256<ushort> u16 = Vector256.Narrow(bucket.AsUInt32(), bucket.AsUInt32());
                        Vector128<byte> u8 = Vector256.Narrow(u16, u16).GetLower();
                        Unsafe.WriteUnaligned(pDirRow + x, u8.AsUInt64().GetElement(0));
                    }
                }

                for (; x < w; x++)
                {
                    float gx = pGx[x];
                    float gy = pGy[x];
                    pMagRow[x] = MathF.Sqrt(gx * gx + gy * gy);
                    float ax = MathF.Abs(gx);
                    float ay = MathF.Abs(gy);
                    pDirRow[x] = ay <= ax * Tan22_5 ? (byte)0
                               : ay >= ax * Tan67_5 ? (byte)2
                               : (gx * gy >= 0f ? (byte)1 : (byte)3);
                }
            }
        }

        // Stage 2: Non-Maximum Suppression + Double Threshold classification
        Span<int> stack = VisionArena.ThreadShared.AllocateSpan<int>(count);
        int sp = 0;

        fixed (float* pMag = mag)
        fixed (byte* pDir = dir)
        fixed (int* pStack = stack)
        {
            for (int y = 0; y < h; y++)
            {
                Span<byte> dRow = dst.GetRowBytes(y);
                if (y == 0 || y == h - 1)
                {
                    dRow.Clear();
                    continue;
                }

                dRow[0] = 0;
                dRow[w - 1] = 0;
                int rowOff = y * w;

                for (int x = 1; x < w - 1; x++)
                {
                    int idx = rowOff + x;
                    float m = pMag[idx];
                    if (m < lowThreshold)
                    {
                        dRow[x] = 0;
                        continue;
                    }

                    float n1, n2;
                    switch (pDir[idx])
                    {
                        case 0:
                            n1 = pMag[idx - 1];
                            n2 = pMag[idx + 1];
                            break;
                        case 1:
                            n1 = pMag[idx - w + 1];
                            n2 = pMag[idx + w - 1];
                            break;
                        case 2:
                            n1 = pMag[idx - w];
                            n2 = pMag[idx + w];
                            break;
                        default:
                            n1 = pMag[idx - w - 1];
                            n2 = pMag[idx + w + 1];
                            break;
                    }

                    if (m < n1 || m < n2)
                    {
                        dRow[x] = 0;
                    }
                    else if (m >= highThreshold)
                    {
                        dRow[x] = 255;
                        pStack[sp++] = idx;
                    }
                    else
                    {
                        dRow[x] = 128;
                    }
                }
            }

            // Stage 3: Iterative Hysteresis edge tracking
            while (sp > 0)
            {
                int idx = pStack[--sp];
                int cx = idx % w;
                int cy = idx / w;

                for (int dy = -1; dy <= 1; dy++)
                {
                    int ny = cy + dy;
                    if ((uint)ny >= (uint)h) continue;
                    Span<byte> nRow = dst.GetRowBytes(ny);
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dx == 0 && dy == 0) continue;
                        int nx = cx + dx;
                        if ((uint)nx >= (uint)w) continue;
                        if (nRow[nx] == 128)
                        {
                            nRow[nx] = 255;
                            pStack[sp++] = ny * w + nx;
                        }
                    }
                }
            }
        }

        // Stage 4: Suppress remaining weak edges via SIMD compare-select
        for (int y = 0; y < h; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            fixed (byte* pD = dRow)
            {
                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    Vector512<byte> v255 = Vector512.Create((byte)255);
                    for (; x + 64 <= w; x += 64)
                    {
                        Vector512<byte> v = Unsafe.ReadUnaligned<Vector512<byte>>(pD + x);
                        Unsafe.WriteUnaligned(pD + x, Vector512.Equals(v, v255) & v255);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<byte> v255 = Vector256.Create((byte)255);
                    for (; x + 32 <= w; x += 32)
                    {
                        Vector256<byte> v = Unsafe.ReadUnaligned<Vector256<byte>>(pD + x);
                        Unsafe.WriteUnaligned(pD + x, Vector256.Equals(v, v255) & v255);
                    }
                }
                for (; x < w; x++)
                {
                    if (pD[x] != 255)
                        pD[x] = 0;
                }
            }
        }
    }
}
