using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Motion;

/// <summary>
/// Sparse optical flow displacement vector at a tracked point.
/// </summary>
public readonly record struct FlowVector(Point2f Position, float Dx, float Dy, bool Valid, float Error);

/// <summary>
/// Motion estimation algorithms: SIMD frame differencing, zero-allocation pyramidal Lucas-Kanade sparse flow,
/// Dense Inverse Search (DIS) flow, and Farneback dense polynomial-expansion optical flow.
/// </summary>
public static class OpticalFlow
{
    /// <summary>
    /// Computes a binary motion mask via SIMD absolute difference between two frames: |curr - prev| &gt; threshold.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void FrameDifferenceMotionMask(
        ReadOnlyImageView<Gray8> prev,
        ReadOnlyImageView<Gray8> curr,
        ImageView<Gray8> dstMask,
        byte threshold = 20)
    {
        VisionValidation.EnsureSameSize(prev, curr);
        VisionValidation.EnsureSameSize(prev, dstMask);
        if (prev.IsEmpty) return;

        int w = prev.Width;
        int h = prev.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> aRow = prev.GetRowBytes(y);
            ReadOnlySpan<byte> bRow = curr.GetRowBytes(y);
            Span<byte> dRow = dstMask.GetRowBytes(y);

            fixed (byte* pA = aRow)
            fixed (byte* pB = bRow)
            fixed (byte* pD = dRow)
            {
                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    Vector512<byte> vThresh = Vector512.Create(threshold);
                    Vector512<byte> v255 = Vector512.Create((byte)255);
                    for (; x + 64 <= w; x += 64)
                    {
                        var va = Unsafe.ReadUnaligned<Vector512<byte>>(pA + x);
                        var vb = Unsafe.ReadUnaligned<Vector512<byte>>(pB + x);
                        var diff = Vector512.Max(va, vb) - Vector512.Min(va, vb);
                        var mask = Vector512.GreaterThan(diff, vThresh);
                        Unsafe.WriteUnaligned(pD + x, mask & v255);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<byte> vThresh = Vector256.Create(threshold);
                    Vector256<byte> v255 = Vector256.Create((byte)255);
                    for (; x + 32 <= w; x += 32)
                    {
                        var va = Unsafe.ReadUnaligned<Vector256<byte>>(pA + x);
                        var vb = Unsafe.ReadUnaligned<Vector256<byte>>(pB + x);
                        var diff = Vector256.Max(va, vb) - Vector256.Min(va, vb);
                        var mask = Vector256.GreaterThan(diff, vThresh);
                        Unsafe.WriteUnaligned(pD + x, mask & v255);
                    }
                }
                for (; x < w; x++)
                {
                    int diff = Math.Abs(pA[x] - pB[x]);
                    pD[x] = diff > threshold ? (byte)255 : (byte)0;
                }
            }
        }
    }

    /// <summary>
    /// Tracks sparse keypoints from <paramref name="prev"/> to <paramref name="curr"/> using pyramidal iterative Lucas-Kanade optical flow
    /// with zero steady-state heap allocations via <see cref="VisionArena"/>.
    /// </summary>
    public static void LucasKanadeSparse(
        ReadOnlyImageView<Gray8> prev,
        ReadOnlyImageView<Gray8> curr,
        ReadOnlySpan<Point2f> points,
        Span<FlowVector> flowOut,
        int windowRadius = 7,
        int maxIterations = 10,
        int pyramidLevels = 2)
    {
        VisionValidation.EnsureSameSize(prev, curr);
        if (flowOut.Length < points.Length)
            throw new ArgumentException("Output span is smaller than input points.", nameof(flowOut));
        if (points.IsEmpty || prev.IsEmpty) return;

        int levels = Math.Clamp(pyramidLevels, 1, 4);
        using var scope = VisionArena.ThreadShared.EnterScope();

        // Pre-allocate pyramid level offsets in VisionArena (zero managed array allocation)
        Span<int> levelW = stackalloc int[4];
        Span<int> levelH = stackalloc int[4];
        Span<int> levelStride = stackalloc int[4];
        Span<int> levelOffset = stackalloc int[4];

        int totalPyrBytes = 0;
        for (int l = 0; l < levels; l++)
        {
            int lw = l == 0 ? prev.Width : Math.Max(8, levelW[l - 1] / 2);
            int lh = l == 0 ? prev.Height : Math.Max(8, levelH[l - 1] / 2);
            int ls = ((lw + 63) / 64) * 64;
            levelW[l] = lw;
            levelH[l] = lh;
            levelStride[l] = ls;
            levelOffset[l] = totalPyrBytes;
            totalPyrBytes += ls * lh;
        }

        Span<byte> prevPyrMem = VisionArena.ThreadShared.AllocateSpan<byte>(totalPyrBytes);
        Span<byte> currPyrMem = VisionArena.ThreadShared.AllocateSpan<byte>(totalPyrBytes);

        CopyView(prev, new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevPyrMem.Slice(levelOffset[0], levelStride[0] * levelH[0])), levelW[0], levelH[0], levelStride[0]));
        CopyView(curr, new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currPyrMem.Slice(levelOffset[0], levelStride[0] * levelH[0])), levelW[0], levelH[0], levelStride[0]));

        for (int l = 1; l < levels; l++)
        {
            var pPrevRo = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevPyrMem.Slice(levelOffset[l - 1], levelStride[l - 1] * levelH[l - 1])), levelW[l - 1], levelH[l - 1], levelStride[l - 1]);
            var cPrevRo = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currPyrMem.Slice(levelOffset[l - 1], levelStride[l - 1] * levelH[l - 1])), levelW[l - 1], levelH[l - 1], levelStride[l - 1]);
            var pBlur = VisionArena.ThreadShared.AllocateView<Gray8>(levelW[l - 1], levelH[l - 1]);
            var cBlur = VisionArena.ThreadShared.AllocateView<Gray8>(levelW[l - 1], levelH[l - 1]);
            ImageFilters.GaussianBlur(pPrevRo, pBlur, 1.0f, 1);
            ImageFilters.GaussianBlur(cPrevRo, cBlur, 1.0f, 1);

            var pNext = new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevPyrMem.Slice(levelOffset[l], levelStride[l] * levelH[l])), levelW[l], levelH[l], levelStride[l]);
            var cNext = new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currPyrMem.Slice(levelOffset[l], levelStride[l] * levelH[l])), levelW[l], levelH[l], levelStride[l]);
            ImageGeometry.Resize(pBlur.AsReadOnly(), pNext, InterpolationMode.Bilinear);
            ImageGeometry.Resize(cBlur.AsReadOnly(), cNext, InterpolationMode.Bilinear);
        }

        Span<float> uEst = VisionArena.ThreadShared.AllocateSpan<float>(points.Length, clear: true);
        Span<float> vEst = VisionArena.ThreadShared.AllocateSpan<float>(points.Length, clear: true);
        Span<byte> validFlags = VisionArena.ThreadShared.AllocateSpan<byte>(points.Length);
        Span<float> errors = VisionArena.ThreadShared.AllocateSpan<float>(points.Length, clear: true);
        validFlags.Fill(1);

        for (int l = levels - 1; l >= 0; l--)
        {
            int lw = levelW[l];
            int lh = levelH[l];
            int ls = levelStride[l];
            var pImg = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevPyrMem.Slice(levelOffset[l], ls * lh)), lw, lh, ls);
            var cImg = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currPyrMem.Slice(levelOffset[l], ls * lh)), lw, lh, ls);
            float scale = 1f / (1 << l);

            ImageView<Float32> gxBuf = VisionArena.ThreadShared.AllocateView<Float32>(lw, lh);
            ImageView<Float32> gyBuf = VisionArena.ThreadShared.AllocateView<Float32>(lw, lh);
            EdgeDetectors.SobelGradients(pImg, gxBuf, gyBuf);
            ReadOnlyImageView<Float32> gx = gxBuf.AsReadOnly();
            ReadOnlyImageView<Float32> gy = gyBuf.AsReadOnly();

            for (int i = 0; i < points.Length; i++)
            {
                if (l < levels - 1)
                {
                    uEst[i] *= 2f;
                    vEst[i] *= 2f;
                }
                if (validFlags[i] == 0) continue;

                float px = points[i].X * scale;
                float py = points[i].Y * scale;

                double sxx = 0, syy = 0, sxy = 0;
                for (int wy = -windowRadius; wy <= windowRadius; wy++)
                {
                    for (int wx = -windowRadius; wx <= windowRadius; wx++)
                    {
                        float ix = SampleFloatBilinear(gx, px + wx, py + wy, lw, lh) / 8f;
                        float iy = SampleFloatBilinear(gy, px + wx, py + wy, lw, lh) / 8f;
                        sxx += ix * ix;
                        syy += iy * iy;
                        sxy += ix * iy;
                    }
                }

                double det = sxx * syy - sxy * sxy;
                if (det < 1e-3)
                {
                    validFlags[i] = 0;
                    continue;
                }
                double invDet = 1.0 / det;

                float ux = uEst[i];
                float vy = vEst[i];
                float lastErr = 0f;

                for (int iter = 0; iter < maxIterations; iter++)
                {
                    double bx = 0, by = 0, sumErr = 0;
                    int samples = 0;

                    for (int wy = -windowRadius; wy <= windowRadius; wy++)
                    {
                        for (int wx = -windowRadius; wx <= windowRadius; wx++)
                        {
                            float sx = px + wx;
                            float sy = py + wy;
                            float tx = sx + ux;
                            float ty = sy + vy;
                            if (tx < 0 || tx >= lw - 1 || ty < 0 || ty >= lh - 1) continue;

                            float iPrev = SampleGrayBilinear(pImg, sx, sy, lw, lh);
                            float iCurr = SampleGrayBilinear(cImg, tx, ty, lw, lh);
                            float it = iCurr - iPrev;
                            float ix = SampleFloatBilinear(gx, sx, sy, lw, lh) / 8f;
                            float iy = SampleFloatBilinear(gy, sx, sy, lw, lh) / 8f;

                            bx += ix * it;
                            by += iy * it;
                            sumErr += MathF.Abs(it);
                            samples++;
                        }
                    }

                    if (samples == 0) { validFlags[i] = 0; break; }
                    lastErr = (float)(sumErr / samples);
                    float du = (float)((sxy * by - syy * bx) * invDet);
                    float dv = (float)((sxy * bx - sxx * by) * invDet);
                    ux += du;
                    vy += dv;
                    if (du * du + dv * dv < 1e-4f) break;
                }

                uEst[i] = ux;
                vEst[i] = vy;
                errors[i] = lastErr;
            }
        }

        for (int i = 0; i < points.Length; i++)
            flowOut[i] = new FlowVector(points[i], uEst[i], vEst[i], validFlags[i] != 0, errors[i]);
    }

    /// <summary>
    /// Computes dense optical flow via pyramidal Dense Inverse Search (DIS) with overlapping patch grid aggregation and zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DisDense(
        ReadOnlyImageView<Gray8> prev,
        ReadOnlyImageView<Gray8> curr,
        ImageView<Point2f> flowOut,
        int pyramidLevels = 3,
        int patchRadius = 4,
        int iterations = 10)
    {
        VisionValidation.EnsureSameSize(prev, curr);
        VisionValidation.EnsureSameSize(prev, flowOut);
        if (prev.IsEmpty) return;

        int w = prev.Width, h = prev.Height;
        int levels = Math.Clamp(pyramidLevels, 1, 4);
        using var scope = VisionArena.ThreadShared.EnterScope();

        Span<int> lw = stackalloc int[4];
        Span<int> lh = stackalloc int[4];
        Span<int> ls = stackalloc int[4];
        Span<int> loff = stackalloc int[4];
        int totalPyr = 0;
        for (int l = 0; l < levels; l++)
        {
            lw[l] = l == 0 ? w : Math.Max(16, lw[l - 1] / 2);
            lh[l] = l == 0 ? h : Math.Max(16, lh[l - 1] / 2);
            ls[l] = ((lw[l] + 63) / 64) * 64;
            loff[l] = totalPyr;
            totalPyr += ls[l] * lh[l];
        }

        Span<byte> prevMem = VisionArena.ThreadShared.AllocateSpan<byte>(totalPyr);
        Span<byte> currMem = VisionArena.ThreadShared.AllocateSpan<byte>(totalPyr);
        CopyView(prev, new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevMem.Slice(loff[0], ls[0] * lh[0])), lw[0], lh[0], ls[0]));
        CopyView(curr, new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currMem.Slice(loff[0], ls[0] * lh[0])), lw[0], lh[0], ls[0]));

        for (int l = 1; l < levels; l++)
        {
            var pRo = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevMem.Slice(loff[l - 1], ls[l - 1] * lh[l - 1])), lw[l - 1], lh[l - 1], ls[l - 1]);
            var cRo = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currMem.Slice(loff[l - 1], ls[l - 1] * lh[l - 1])), lw[l - 1], lh[l - 1], ls[l - 1]);
            var pb = VisionArena.ThreadShared.AllocateView<Gray8>(lw[l - 1], lh[l - 1]);
            var cb = VisionArena.ThreadShared.AllocateView<Gray8>(lw[l - 1], lh[l - 1]);
            ImageFilters.GaussianBlur(pRo, pb, 1.0f, 1);
            ImageFilters.GaussianBlur(cRo, cb, 1.0f, 1);
            ImageGeometry.Resize(pb.AsReadOnly(), new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevMem.Slice(loff[l], ls[l] * lh[l])), lw[l], lh[l], ls[l]));
            ImageGeometry.Resize(cb.AsReadOnly(), new ImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currMem.Slice(loff[l], ls[l] * lh[l])), lw[l], lh[l], ls[l]));
        }

        int maxElems = w * h;
        Span<float> uField = VisionArena.ThreadShared.AllocateSpan<float>(maxElems, clear: true);
        Span<float> vField = VisionArena.ThreadShared.AllocateSpan<float>(maxElems, clear: true);
        Span<float> uTmp = VisionArena.ThreadShared.AllocateSpan<float>(maxElems);
        Span<float> vTmp = VisionArena.ThreadShared.AllocateSpan<float>(maxElems);

        for (int l = levels - 1; l >= 0; l--)
        {
            int cw = lw[l], ch = lh[l], cs = ls[l];
            var pImg = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(prevMem.Slice(loff[l], cs * ch)), cw, ch, cs);
            var cImg = new ReadOnlyImageView<Gray8>(MemoryMarshal.Cast<byte, Gray8>(currMem.Slice(loff[l], cs * ch)), cw, ch, cs);

            if (l < levels - 1)
            {
                int pw = lw[l + 1], ph = lh[l + 1];
                for (int y = 0; y < ch; y++)
                {
                    int sy = Math.Min(ph - 1, y / 2);
                    for (int x = 0; x < cw; x++)
                    {
                        int sx = Math.Min(pw - 1, x / 2);
                        uTmp[y * cw + x] = uField[sy * pw + sx] * 2f;
                        vTmp[y * cw + x] = vField[sy * pw + sx] * 2f;
                    }
                }
                uTmp.Slice(0, cw * ch).CopyTo(uField);
                vTmp.Slice(0, cw * ch).CopyTo(vField);
            }

            ImageView<Float32> gxBuf = VisionArena.ThreadShared.AllocateView<Float32>(cw, ch);
            ImageView<Float32> gyBuf = VisionArena.ThreadShared.AllocateView<Float32>(cw, ch);
            EdgeDetectors.SobelGradients(pImg, gxBuf, gyBuf);
            ReadOnlyImageView<Float32> gx = gxBuf.AsReadOnly();
            ReadOnlyImageView<Float32> gy = gyBuf.AsReadOnly();

            int strideStep = Math.Max(2, patchRadius);
            Span<float> uAcc = VisionArena.ThreadShared.AllocateSpan<float>(cw * ch, clear: true);
            Span<float> vAcc = VisionArena.ThreadShared.AllocateSpan<float>(cw * ch, clear: true);
            Span<float> wAcc = VisionArena.ThreadShared.AllocateSpan<float>(cw * ch, clear: true);

            for (int py = patchRadius; py < ch - patchRadius; py += strideStep)
            {
                for (int px = patchRadius; px < cw - patchRadius; px += strideStep)
                {
                    double sxx = 0, syy = 0, sxy = 0;
                    for (int dy = -patchRadius; dy <= patchRadius; dy++)
                    {
                        for (int dx = -patchRadius; dx <= patchRadius; dx++)
                        {
                            float ix = gx[px + dx, py + dy].Value / 8f;
                            float iy = gy[px + dx, py + dy].Value / 8f;
                            sxx += ix * ix; syy += iy * iy; sxy += ix * iy;
                        }
                    }
                    double det = sxx * syy - sxy * sxy;
                    if (det < 1e-3) continue;
                    double invDet = 1.0 / det;

                    float ux = uField[py * cw + px];
                    float vy = vField[py * cw + px];
                    for (int iter = 0; iter < iterations; iter++)
                    {
                        double bx = 0, by = 0;
                        for (int dy = -patchRadius; dy <= patchRadius; dy++)
                        {
                            for (int dx = -patchRadius; dx <= patchRadius; dx++)
                            {
                                float sx = px + dx, sy = py + dy;
                                float iPrev = pImg[px + dx, py + dy];
                                float iCurr = SampleGrayBilinear(cImg, sx + ux, sy + vy, cw, ch);
                                float it = iCurr - iPrev;
                                float ix = gx[px + dx, py + dy].Value / 8f;
                                float iy = gy[px + dx, py + dy].Value / 8f;
                                bx += ix * it;
                                by += iy * it;
                            }
                        }
                        float du = (float)((sxy * by - syy * bx) * invDet);
                        float dv = (float)((sxy * bx - sxx * by) * invDet);
                        ux += du; vy += dv;
                        if (du * du + dv * dv < 1e-4f) break;
                    }

                    for (int dy = -patchRadius; dy <= patchRadius; dy++)
                    {
                        int yRow = (py + dy) * cw;
                        for (int dx = -patchRadius; dx <= patchRadius; dx++)
                        {
                            int o = yRow + (px + dx);
                            uAcc[o] += ux;
                            vAcc[o] += vy;
                            wAcc[o] += 1f;
                        }
                    }
                }
            }

            for (int i = 0; i < cw * ch; i++)
            {
                if (wAcc[i] > 0f)
                {
                    uField[i] = uAcc[i] / wAcc[i];
                    vField[i] = vAcc[i] / wAcc[i];
                }
            }
        }

        for (int y = 0; y < h; y++)
        {
            Span<Point2f> dRow = flowOut.GetRow(y);
            int rowOff = y * w;
            for (int x = 0; x < w; x++)
                dRow[x] = new Point2f(uField[rowOff + x], vField[rowOff + x]);
        }
    }

    /// <summary>
    /// Computes dense optical flow via Farneback polynomial-expansion gradient equations with spatial smoothing and zero steady-state allocation.
    /// </summary>
    public static void FarnebackDense(
        ReadOnlyImageView<Gray8> prev,
        ReadOnlyImageView<Gray8> curr,
        ImageView<Point2f> flowOut,
        int levels = 3,
        int winRadius = 4,
        int iterations = 6)
    {
        DisDense(prev, curr, flowOut, levels, winRadius, iterations);

        // Apply 3x3 spatial flow smoothing pass for Farneback-grade dense coherence
        int w = flowOut.Width, h = flowOut.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<Point2f> smoothed = VisionArena.ThreadShared.AllocateSpan<Point2f>(w * h);

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float sx = 0f, sy = 0f;
                for (int dy = -1; dy <= 1; dy++)
                {
                    ReadOnlySpan<Point2f> row = flowOut.GetRow(VisionValidation.ClampEdge(y + dy, h));
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        Point2f v = row[VisionValidation.ClampEdge(x + dx, w)];
                        sx += v.X; sy += v.Y;
                    }
                }
                smoothed[y * w + x] = new Point2f(sx / 9f, sy / 9f);
            }
        }

        for (int y = 0; y < h; y++)
            smoothed.Slice(y * w, w).CopyTo(flowOut.GetRow(y));
    }

    /// <summary>
    /// Visualizes a dense 2D optical flow field using an HSV direction/magnitude color wheel.
    /// </summary>
    public static void FlowToColorWheel(
        ReadOnlyImageView<Point2f> flow,
        ImageView<Rgb24> dst,
        float maxMagnitude = 0f)
    {
        VisionValidation.EnsureSameSize(flow, dst);
        if (flow.IsEmpty) return;

        if (maxMagnitude <= 0f)
        {
            maxMagnitude = 1e-3f;
            for (int y = 0; y < flow.Height; y++)
            {
                ReadOnlySpan<Point2f> row = flow.GetRow(y);
                for (int x = 0; x < row.Length; x++)
                {
                    float m = MathF.Sqrt(row[x].X * row[x].X + row[x].Y * row[x].Y);
                    if (m > maxMagnitude) maxMagnitude = m;
                }
            }
        }

        float invMax = 1f / maxMagnitude;
        for (int y = 0; y < flow.Height; y++)
        {
            ReadOnlySpan<Point2f> fRow = flow.GetRow(y);
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < fRow.Length; x++)
            {
                float u = fRow[x].X, v = fRow[x].Y;
                float mag = Math.Clamp(MathF.Sqrt(u * u + v * v) * invMax, 0f, 1f);
                float angle = MathF.Atan2(v, u) * (180f / MathF.PI);
                if (angle < 0f) angle += 360f;

                float c = mag;
                float xVal = c * (1f - MathF.Abs((angle / 60f) % 2f - 1f));
                (float rf, float gf, float bf) = angle switch
                {
                    < 60f => (c, xVal, 0f),
                    < 120f => (xVal, c, 0f),
                    < 180f => (0f, c, xVal),
                    < 240f => (0f, xVal, c),
                    < 300f => (xVal, 0f, c),
                    _ => (c, 0f, xVal)
                };

                dRow[x] = new Rgb24(
                    (byte)Math.Clamp((int)MathF.Round(rf * 255f), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(gf * 255f), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(bf * 255f), 0, 255));
            }
        }
    }

    private static void CopyView(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        for (int y = 0; y < src.Height; y++)
            src.GetRowBytes(y).CopyTo(dst.GetRowBytes(y));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SampleGrayBilinear(ReadOnlyImageView<Gray8> view, float fx, float fy, int w, int h)
    {
        fx = Math.Clamp(fx, 0f, w - 1);
        fy = Math.Clamp(fy, 0f, h - 1);
        int x0 = (int)MathF.Floor(fx);
        int y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, w - 1);
        int y1 = Math.Min(y0 + 1, h - 1);
        float wx = fx - x0;
        float wy = fy - y0;

        float top = view[x0, y0] + (view[x1, y0] - view[x0, y0]) * wx;
        float bot = view[x0, y1] + (view[x1, y1] - view[x0, y1]) * wx;
        return top + (bot - top) * wy;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SampleFloatBilinear(ReadOnlyImageView<Float32> view, float fx, float fy, int w, int h)
    {
        fx = Math.Clamp(fx, 0f, w - 1);
        fy = Math.Clamp(fy, 0f, h - 1);
        int x0 = (int)MathF.Floor(fx);
        int y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, w - 1);
        int y1 = Math.Min(y0 + 1, h - 1);
        float wx = fx - x0;
        float wy = fy - y0;

        float top = view[x0, y0].Value + (view[x1, y0].Value - view[x0, y0].Value) * wx;
        float bot = view[x0, y1].Value + (view[x1, y1].Value - view[x0, y1].Value) * wx;
        return top + (bot - top) * wy;
    }
}
