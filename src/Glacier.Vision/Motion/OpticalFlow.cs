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
/// Motion estimation algorithms: SIMD frame differencing and pyramidal Lucas-Kanade sparse optical flow.
/// </summary>
public static class OpticalFlow
{
    /// <summary>
    /// Computes a binary motion mask via SIMD absolute difference between two frames: |curr - prev| > threshold.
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
    /// Tracks sparse keypoints from <paramref name="prev"/> to <paramref name="curr"/> using pyramidal iterative Lucas-Kanade optical flow.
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
        var prevPyr = new ImageBuffer<Gray8>[levels];
        var currPyr = new ImageBuffer<Gray8>[levels];

        try
        {
            prevPyr[0] = new ImageBuffer<Gray8>(prev.Width, prev.Height);
            currPyr[0] = new ImageBuffer<Gray8>(curr.Width, curr.Height);
            CopyView(prev, prevPyr[0].AsView());
            CopyView(curr, currPyr[0].AsView());

            for (int l = 1; l < levels; l++)
            {
                int pw = Math.Max(8, prevPyr[l - 1].Width / 2);
                int ph = Math.Max(8, prevPyr[l - 1].Height / 2);
                prevPyr[l] = new ImageBuffer<Gray8>(pw, ph);
                currPyr[l] = new ImageBuffer<Gray8>(pw, ph);

                using var pBlur = new ImageBuffer<Gray8>(prevPyr[l - 1].Width, prevPyr[l - 1].Height);
                using var cBlur = new ImageBuffer<Gray8>(currPyr[l - 1].Width, currPyr[l - 1].Height);
                ImageFilters.GaussianBlur(prevPyr[l - 1].AsReadOnlyView(), pBlur.AsView(), 1.0f, 1);
                ImageFilters.GaussianBlur(currPyr[l - 1].AsReadOnlyView(), cBlur.AsView(), 1.0f, 1);
                ImageGeometry.Resize(pBlur.AsReadOnlyView(), prevPyr[l].AsView(), InterpolationMode.Bilinear);
                ImageGeometry.Resize(cBlur.AsReadOnlyView(), currPyr[l].AsView(), InterpolationMode.Bilinear);
            }

            Span<float> uAcc = stackalloc float[points.Length <= 2048 ? points.Length : 1];
            using var uPool = points.Length > 2048 ? new PooledScratch<float>(points.Length) : default;
            Span<float> uEst = points.Length <= 2048 ? uAcc : uPool.Span;

            Span<float> vAcc = stackalloc float[points.Length <= 2048 ? points.Length : 1];
            using var vPool = points.Length > 2048 ? new PooledScratch<float>(points.Length) : default;
            Span<float> vEst = points.Length <= 2048 ? vAcc : vPool.Span;

            Span<byte> validAcc = stackalloc byte[points.Length <= 2048 ? points.Length : 1];
            using var validPool = points.Length > 2048 ? new PooledScratch<byte>(points.Length) : default;
            Span<byte> validFlags = points.Length <= 2048 ? validAcc : validPool.Span;

            Span<float> errAcc = stackalloc float[points.Length <= 2048 ? points.Length : 1];
            using var errPool = points.Length > 2048 ? new PooledScratch<float>(points.Length) : default;
            Span<float> errors = points.Length <= 2048 ? errAcc : errPool.Span;

            uEst.Clear();
            vEst.Clear();
            validFlags.Fill(1);
            errors.Clear();

            for (int l = levels - 1; l >= 0; l--)
            {
                ReadOnlyImageView<Gray8> pImg = prevPyr[l].AsReadOnlyView();
                ReadOnlyImageView<Gray8> cImg = currPyr[l].AsReadOnlyView();
                int lw = pImg.Width;
                int lh = pImg.Height;
                float scale = 1f / (1 << l);

                using var gxBuf = new ImageBuffer<Float32>(lw, lh);
                using var gyBuf = new ImageBuffer<Float32>(lw, lh);
                EdgeDetectors.SobelGradients(pImg, gxBuf.AsView(), gyBuf.AsView());
                ReadOnlyImageView<Float32> gx = gxBuf.AsReadOnlyView();
                ReadOnlyImageView<Float32> gy = gyBuf.AsReadOnlyView();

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

                    // Build 2x2 spatial gradient tensor G in the window around (px, py)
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
                        double bx = 0, by = 0;
                        double sumErr = 0;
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

                        if (samples == 0)
                        {
                            validFlags[i] = 0;
                            break;
                        }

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
        finally
        {
            for (int l = 0; l < levels; l++)
            {
                prevPyr[l]?.Dispose();
                currPyr[l]?.Dispose();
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
