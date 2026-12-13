using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;
using Glacier.Vision.Filters;

namespace Glacier.Vision.Edges;

/// <summary>
/// SIMD-accelerated edge detection algorithms: Sobel, Scharr, Laplacian, and Canny.
/// </summary>
public static class EdgeDetectors
{
    /// <summary>
    /// Computes 3x3 Sobel gradient magnitude on a <see cref="Gray8"/> image with zero steady-state allocation.
    /// </summary>
    public static void Sobel(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;

        using var gxPool = new PooledScratch<float>(w);
        using var gyPool = new PooledScratch<float>(w);
        Span<float> gxRow = gxPool.Span;
        Span<float> gyRow = gyPool.Span;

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
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<short> two = Vector256.Create((short)2);
                for (; x + 16 <= xEnd; x += 16)
                {
                    Vector128<byte> l0 = Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x - 1);
                    Vector128<byte> c0 = Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x);
                    Vector128<byte> u0 = Unsafe.ReadUnaligned<Vector128<byte>>(p0 + x + 1);

                    Vector128<byte> l1 = Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x - 1);
                    Vector128<byte> u1 = Unsafe.ReadUnaligned<Vector128<byte>>(p1 + x + 1);

                    Vector128<byte> l2 = Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x - 1);
                    Vector128<byte> c2 = Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x);
                    Vector128<byte> u2 = Unsafe.ReadUnaligned<Vector128<byte>>(p2 + x + 1);

                    Vector256<short> s_l0 = WidenToInt16(l0);
                    Vector256<short> s_c0 = WidenToInt16(c0);
                    Vector256<short> s_u0 = WidenToInt16(u0);

                    Vector256<short> s_l1 = WidenToInt16(l1);
                    Vector256<short> s_u1 = WidenToInt16(u1);

                    Vector256<short> s_l2 = WidenToInt16(l2);
                    Vector256<short> s_c2 = WidenToInt16(c2);
                    Vector256<short> s_u2 = WidenToInt16(u2);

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
    /// Computes 3x3 Scharr gradient magnitude with [3, 10, 3] rotational symmetry weights.
    /// </summary>
    public static void Scharr(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        const float scale = 1f / 4f; // Keeps magnitude visually comparable to Sobel

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            Span<byte> dRow = dst.GetRowBytes(y);

            for (int x = 0; x < w; x++)
            {
                int xm = VisionValidation.ClampEdge(x - 1, w);
                int xp = VisionValidation.ClampEdge(x + 1, w);

                float gx = (3 * r0[xp] + 10 * r1[xp] + 3 * r2[xp]) - (3 * r0[xm] + 10 * r1[xm] + 3 * r2[xm]);
                float gy = (3 * r2[xm] + 10 * r2[x] + 3 * r2[xp]) - (3 * r0[xm] + 10 * r0[x] + 3 * r0[xp]);
                float mag = MathF.Sqrt(gx * gx + gy * gy) * scale;
                int v = (int)MathF.Round(mag);
                dRow[x] = (byte)(v > 255 ? 255 : v);
            }
        }
    }

    /// <summary>
    /// Computes discrete 3x3 Laplacian magnitude on a <see cref="Gray8"/> image.
    /// </summary>
    public static void Laplacian(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, bool eightNeighbor = false)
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
        }
    }

    /// <summary>
    /// Runs the 4-stage Canny edge detector: Gaussian smoothing, Sobel gradients, Non-Maximum Suppression, and hysteresis thresholding.
    /// </summary>
    public static void Canny(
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

        using var smoothPool = new PooledScratch<byte>(count);
        var smoothView = new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(smoothPool.Span), w, h, w);
        ImageFilters.GaussianBlur(src, smoothView, sigma);
        ReadOnlyImageView<Gray8> smooth = smoothView.AsReadOnly();

        using var magPool = new PooledScratch<float>(count);
        using var dirPool = new PooledScratch<byte>(count);
        using var gxPool = new PooledScratch<float>(w);
        using var gyPool = new PooledScratch<float>(w);

        Span<float> mag = magPool.Span;
        Span<byte> dir = dirPool.Span;
        Span<float> gxRow = gxPool.Span;
        Span<float> gyRow = gyPool.Span;

        // Stage 1: Sobel magnitude & 4-bucket quantized gradient orientation (0, 45, 90, 135)
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> r0 = smooth.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
            ReadOnlySpan<byte> r1 = smooth.GetRowBytes(y);
            ReadOnlySpan<byte> r2 = smooth.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
            ComputeSobelRow(r0, r1, r2, gxRow, gyRow, w);

            int rowOff = y * w;
            for (int x = 0; x < w; x++)
            {
                float gx = gxRow[x];
                float gy = gyRow[x];
                mag[rowOff + x] = MathF.Sqrt(gx * gx + gy * gy);

                float angle = MathF.Atan2(gy, gx) * (180f / MathF.PI);
                if (angle < 0f) angle += 180f;

                byte bucket = angle switch
                {
                    < 22.5f or >= 157.5f => 0,
                    < 67.5f => 1,
                    < 112.5f => 2,
                    _ => 3
                };
                dir[rowOff + x] = bucket;
            }
        }

        // Stage 2: Non-Maximum Suppression + Double Threshold classification
        // State stored in dst: 0 = suppressed, 128 = weak edge, 255 = strong edge
        using var stackPool = new PooledScratch<int>(count);
        Span<int> stack = stackPool.Span;
        int sp = 0;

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
                float m = mag[idx];
                if (m < lowThreshold)
                {
                    dRow[x] = 0;
                    continue;
                }

                float n1, n2;
                switch (dir[idx])
                {
                    case 0: // Horizontal gradient -> vertical edge
                        n1 = mag[idx - 1];
                        n2 = mag[idx + 1];
                        break;
                    case 1: // 45 deg
                        n1 = mag[idx - w + 1];
                        n2 = mag[idx + w - 1];
                        break;
                    case 2: // 90 deg
                        n1 = mag[idx - w];
                        n2 = mag[idx + w];
                        break;
                    default: // 135 deg
                        n1 = mag[idx - w - 1];
                        n2 = mag[idx + w + 1];
                        break;
                }

                if (m < n1 || m < n2)
                {
                    dRow[x] = 0;
                }
                else if (m >= highThreshold)
                {
                    dRow[x] = 255;
                    stack[sp++] = idx;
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
            int idx = stack[--sp];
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
                        stack[sp++] = ny * w + nx;
                    }
                }
            }
        }

        // Stage 4: Suppress remaining weak edges
        for (int y = 0; y < h; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < w; x++)
            {
                if (dRow[x] != 255)
                    dRow[x] = 0;
            }
        }
    }
}
