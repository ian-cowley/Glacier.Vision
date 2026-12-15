using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;

namespace Glacier.Vision.Geometry;

/// <summary>
/// Resampling interpolation modes for geometric image transformations.
/// </summary>
public enum InterpolationMode : byte
{
    Nearest = 0,
    Bilinear = 1,
    Bicubic = 2,
    Area = 3,
    Lanczos3 = 4
}

/// <summary>
/// Similarity metric modes for template matching.
/// </summary>
public enum TemplateMatchMode : byte
{
    Ncc = 0,
    Ssd = 1
}

/// <summary>
/// 2x3 affine transform matrix mapping destination coordinates or source coordinates:
/// [x'] = [M00 M01 M02] [x]
/// [y']   [M10 M11 M12] [y]
/// </summary>
public readonly record struct AffineMatrix(float M00, float M01, float M02, float M10, float M11, float M12)
{
    public static readonly AffineMatrix Identity = new(1f, 0f, 0f, 0f, 1f, 0f);

    public static AffineMatrix CreateRotationAround(float angleDegrees, float cx, float cy)
    {
        float rad = angleDegrees * (MathF.PI / 180f);
        float c = MathF.Cos(rad);
        float s = MathF.Sin(rad);
        float tx = cx - c * cx + s * cy;
        float ty = cy - s * cx - c * cy;
        return new AffineMatrix(c, -s, tx, s, c, ty);
    }

    public bool TryInvert(out AffineMatrix inv)
    {
        float det = M00 * M11 - M01 * M10;
        if (MathF.Abs(det) < 1e-8f)
        {
            inv = Identity;
            return false;
        }
        float invDet = 1f / det;
        float i00 = M11 * invDet;
        float i01 = -M01 * invDet;
        float i10 = -M10 * invDet;
        float i11 = M00 * invDet;
        float i02 = -(i00 * M02 + i01 * M12);
        float i12 = -(i10 * M02 + i11 * M12);
        inv = new AffineMatrix(i00, i01, i02, i10, i11, i12);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Point2f Transform(float x, float y)
        => new(M00 * x + M01 * y + M02, M10 * x + M11 * y + M12);
}

/// <summary>
/// 3x3 projective homography matrix.
/// </summary>
public readonly record struct HomographyMatrix(
    float H00, float H01, float H02,
    float H10, float H11, float H12,
    float H20, float H21, float H22)
{
    public static readonly HomographyMatrix Identity = new(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Point2f Transform(float x, float y)
    {
        float w = H20 * x + H21 * y + H22;
        if (MathF.Abs(w) < 1e-9f) return new Point2f(0f, 0f);
        float invW = 1f / w;
        return new Point2f((H00 * x + H01 * y + H02) * invW, (H10 * x + H11 * y + H12) * invW);
    }

    public bool TryInvert(out HomographyMatrix inv)
    {
        double a = H00, b = H01, c = H02;
        double d = H10, e = H11, f = H12;
        double g = H20, h = H21, i = H22;

        double c00 = e * i - f * h;
        double c01 = -(d * i - f * g);
        double c02 = d * h - e * g;

        double c10 = -(b * i - c * h);
        double c11 = a * i - c * g;
        double c12 = -(a * h - b * g);

        double c20 = b * f - c * e;
        double c21 = -(a * f - c * d);
        double c22 = a * e - b * d;

        double det = a * c00 + b * c01 + c * c02;
        if (Math.Abs(det) < 1e-12)
        {
            inv = Identity;
            return false;
        }

        double invDet = 1.0 / det;
        inv = new HomographyMatrix(
            (float)(c00 * invDet), (float)(c10 * invDet), (float)(c20 * invDet),
            (float)(c01 * invDet), (float)(c11 * invDet), (float)(c21 * invDet),
            (float)(c02 * invDet), (float)(c12 * invDet), (float)(c22 * invDet));
        return true;
    }
}

/// <summary>
/// SIMD-accelerated geometric transforms (Resize, Rotate, WarpAffine, WarpPerspective, Remap, Hartley/RANSAC FindHomography) and Template Matching.
/// Steady-state calls allocate zero managed heap bytes via <see cref="VisionArena"/>.
/// </summary>
public static class ImageGeometry
{
    /// <summary>
    /// Resizes a <see cref="Gray8"/> image using Nearest, Bilinear, Bicubic, Area, or Lanczos3 interpolation with zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Resize(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, InterpolationMode mode = InterpolationMode.Bilinear)
    {
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;
        float scaleX = (float)sw / dw;
        float scaleY = (float)sh / dh;

        if (mode == InterpolationMode.Nearest)
        {
            using var scope = VisionArena.ThreadShared.EnterScope();
            Span<int> sxLut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            for (int x = 0; x < dw; x++)
                sxLut[x] = Math.Clamp((int)((x + 0.5f) * scaleX), 0, sw - 1);

            for (int y = 0; y < dh; y++)
            {
                int sy = Math.Clamp((int)((y + 0.5f) * scaleY), 0, sh - 1);
                ReadOnlySpan<byte> sRow = src.GetRowBytes(sy);
                Span<byte> dRow = dst.GetRowBytes(y);
                for (int x = 0; x < dw; x++)
                    dRow[x] = sRow[sxLut[x]];
            }
            return;
        }

        if (mode == InterpolationMode.Bilinear)
        {
            using var scope = VisionArena.ThreadShared.EnterScope();
            Span<int> x0Lut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            Span<int> x1Lut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            Span<float> wxLut = VisionArena.ThreadShared.AllocateSpan<float>(dw);
            Span<float> row0 = VisionArena.ThreadShared.AllocateSpan<float>(dw);
            Span<float> row1 = VisionArena.ThreadShared.AllocateSpan<float>(dw);

            for (int x = 0; x < dw; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, sw - 1);
                x0Lut[x] = x0;
                x1Lut[x] = Math.Min(x0 + 1, sw - 1);
                wxLut[x] = Math.Clamp(fx - x0, 0f, 1f);
            }

            fixed (float* pR0 = row0)
            fixed (float* pR1 = row1)
            {
                for (int y = 0; y < dh; y++)
                {
                    float fy = (y + 0.5f) * scaleY - 0.5f;
                    int y0 = Math.Clamp((int)MathF.Floor(fy), 0, sh - 1);
                    int y1 = Math.Min(y0 + 1, sh - 1);
                    float wy = Math.Clamp(fy - y0, 0f, 1f);

                    ReadOnlySpan<byte> sr0 = src.GetRowBytes(y0);
                    ReadOnlySpan<byte> sr1 = src.GetRowBytes(y1);
                    for (int x = 0; x < dw; x++)
                    {
                        int x0 = x0Lut[x];
                        int x1 = x1Lut[x];
                        float wx = wxLut[x];
                        pR0[x] = sr0[x0] + (sr0[x1] - sr0[x0]) * wx;
                        pR1[x] = sr1[x0] + (sr1[x1] - sr1[x0]) * wx;
                    }

                    Span<byte> dRow = dst.GetRowBytes(y);
                    fixed (byte* pD = dRow)
                    {
                        int x = 0;
                        if (Vector512.IsHardwareAccelerated)
                        {
                            Vector512<float> vWy = Vector512.Create(wy);
                            Vector512<float> half = Vector512.Create(0.5f);
                            Vector512<float> zero = Vector512<float>.Zero;
                            Vector512<float> max255 = Vector512.Create(255f);
                            for (; x + 16 <= dw; x += 16)
                            {
                                Vector512<float> t = Unsafe.ReadUnaligned<Vector512<float>>(pR0 + x);
                                Vector512<float> b = Unsafe.ReadUnaligned<Vector512<float>>(pR1 + x);
                                Vector512<float> v = Vector512.Min(Vector512.Max(t + (b - t) * vWy + half, zero), max255);
                                Vector512<int> i32 = Vector512.ConvertToInt32(v);
                                Vector512<ushort> u16 = Vector512.Narrow(i32.AsUInt32(), i32.AsUInt32());
                                Vector256<byte> u8 = Vector512.Narrow(u16, u16).GetLower();
                                Unsafe.WriteUnaligned(pD + x, u8.GetLower());
                            }
                        }
                        if (Vector256.IsHardwareAccelerated)
                        {
                            Vector256<float> vWy = Vector256.Create(wy);
                            Vector256<float> half = Vector256.Create(0.5f);
                            Vector256<float> zero = Vector256<float>.Zero;
                            Vector256<float> max255 = Vector256.Create(255f);
                            for (; x + 8 <= dw; x += 8)
                            {
                                Vector256<float> t = Unsafe.ReadUnaligned<Vector256<float>>(pR0 + x);
                                Vector256<float> b = Unsafe.ReadUnaligned<Vector256<float>>(pR1 + x);
                                Vector256<float> v = Vector256.Min(Vector256.Max(t + (b - t) * vWy + half, zero), max255);
                                Vector256<int> i32 = Vector256.ConvertToInt32(v);
                                Vector256<ushort> u16 = Vector256.Narrow(i32.AsUInt32(), i32.AsUInt32());
                                Vector128<byte> u8 = Vector256.Narrow(u16, u16).GetLower();
                                Unsafe.WriteUnaligned(pD + x, u8.AsUInt64().GetElement(0));
                            }
                        }
                        for (; x < dw; x++)
                        {
                            int iv = (int)MathF.Round(pR0[x] + (pR1[x] - pR0[x]) * wy);
                            pD[x] = (byte)Math.Clamp(iv, 0, 255);
                        }
                    }
                }
            }
            return;
        }

        if (mode == InterpolationMode.Area)
        {
            for (int y = 0; y < dh; y++)
            {
                float sy0 = y * scaleY;
                float sy1 = Math.Min(sh, (y + 1) * scaleY);
                int iy0 = Math.Clamp((int)MathF.Floor(sy0), 0, sh - 1);
                int iy1 = Math.Clamp((int)MathF.Ceiling(sy1) - 1, iy0, sh - 1);
                Span<byte> dRow = dst.GetRowBytes(y);

                for (int x = 0; x < dw; x++)
                {
                    float sx0 = x * scaleX;
                    float sx1 = Math.Min(sw, (x + 1) * scaleX);
                    int ix0 = Math.Clamp((int)MathF.Floor(sx0), 0, sw - 1);
                    int ix1 = Math.Clamp((int)MathF.Ceiling(sx1) - 1, ix0, sw - 1);

                    float sum = 0f, wSum = 0f;
                    for (int iy = iy0; iy <= iy1; iy++)
                    {
                        float wy = MathF.Min(iy + 1, sy1) - MathF.Max(iy, sy0);
                        if (wy <= 0f) wy = 1f;
                        ReadOnlySpan<byte> sRow = src.GetRowBytes(iy);
                        for (int ix = ix0; ix <= ix1; ix++)
                        {
                            float wx = MathF.Min(ix + 1, sx1) - MathF.Max(ix, sx0);
                            if (wx <= 0f) wx = 1f;
                            float wt = wx * wy;
                            sum += sRow[ix] * wt;
                            wSum += wt;
                        }
                    }
                    dRow[x] = (byte)Math.Clamp((int)MathF.Round(sum / MathF.Max(1e-6f, wSum)), 0, 255);
                }
            }
            return;
        }

        // Bicubic (Catmull-Rom) or Lanczos3
        int rad = mode == InterpolationMode.Lanczos3 ? 3 : 2;
        for (int y = 0; y < dh; y++)
        {
            float fy = (y + 0.5f) * scaleY - 0.5f;
            int iyBase = (int)MathF.Floor(fy);
            Span<byte> dRow = dst.GetRowBytes(y);

            for (int x = 0; x < dw; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int ixBase = (int)MathF.Floor(fx);
                float sum = 0f, wSum = 0f;

                for (int dy = -rad + 1; dy <= rad; dy++)
                {
                    int sy = VisionValidation.ClampEdge(iyBase + dy, sh);
                    float wy = EvalKernel(fy - (iyBase + dy), mode);
                    ReadOnlySpan<byte> sRow = src.GetRowBytes(sy);
                    for (int dx = -rad + 1; dx <= rad; dx++)
                    {
                        int sx = VisionValidation.ClampEdge(ixBase + dx, sw);
                        float wt = wy * EvalKernel(fx - (ixBase + dx), mode);
                        sum += sRow[sx] * wt;
                        wSum += wt;
                    }
                }
                dRow[x] = (byte)Math.Clamp((int)MathF.Round(sum / MathF.Max(1e-6f, wSum)), 0, 255);
            }
        }
    }

    /// <summary>
    /// Resizes an <see cref="Rgb24"/> image using Nearest, Bilinear, Bicubic, Area, or Lanczos3 interpolation with zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Resize(ReadOnlyImageView<Rgb24> src, ImageView<Rgb24> dst, InterpolationMode mode = InterpolationMode.Bilinear)
    {
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;
        float scaleX = (float)sw / dw;
        float scaleY = (float)sh / dh;

        if (mode == InterpolationMode.Nearest)
        {
            using var scope = VisionArena.ThreadShared.EnterScope();
            Span<int> sxLut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            for (int x = 0; x < dw; x++)
                sxLut[x] = Math.Clamp((int)((x + 0.5f) * scaleX), 0, sw - 1);

            for (int y = 0; y < dh; y++)
            {
                int sy = Math.Clamp((int)((y + 0.5f) * scaleY), 0, sh - 1);
                ReadOnlySpan<Rgb24> sRow = src.GetRow(sy);
                Span<Rgb24> dRow = dst.GetRow(y);
                for (int x = 0; x < dw; x++)
                    dRow[x] = sRow[sxLut[x]];
            }
            return;
        }

        if (mode == InterpolationMode.Bilinear)
        {
            using var scope = VisionArena.ThreadShared.EnterScope();
            Span<int> x0Lut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            Span<int> x1Lut = VisionArena.ThreadShared.AllocateSpan<int>(dw);
            Span<float> wxLut = VisionArena.ThreadShared.AllocateSpan<float>(dw);

            for (int x = 0; x < dw; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, sw - 1);
                x0Lut[x] = x0;
                x1Lut[x] = Math.Min(x0 + 1, sw - 1);
                wxLut[x] = Math.Clamp(fx - x0, 0f, 1f);
            }

            for (int y = 0; y < dh; y++)
            {
                float fy = (y + 0.5f) * scaleY - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(fy), 0, sh - 1);
                int y1 = Math.Min(y0 + 1, sh - 1);
                float wy = Math.Clamp(fy - y0, 0f, 1f);
                ReadOnlySpan<Rgb24> r0 = src.GetRow(y0);
                ReadOnlySpan<Rgb24> r1 = src.GetRow(y1);
                Span<Rgb24> dRow = dst.GetRow(y);

                for (int x = 0; x < dw; x++)
                    dRow[x] = BilinearRgb(r0[x0Lut[x]], r0[x1Lut[x]], r1[x0Lut[x]], r1[x1Lut[x]], wxLut[x], wy);
            }
            return;
        }

        if (mode == InterpolationMode.Area)
        {
            for (int y = 0; y < dh; y++)
            {
                float sy0 = y * scaleY;
                float sy1 = Math.Min(sh, (y + 1) * scaleY);
                int iy0 = Math.Clamp((int)MathF.Floor(sy0), 0, sh - 1);
                int iy1 = Math.Clamp((int)MathF.Ceiling(sy1) - 1, iy0, sh - 1);
                Span<Rgb24> dRow = dst.GetRow(y);

                for (int x = 0; x < dw; x++)
                {
                    float sx0 = x * scaleX;
                    float sx1 = Math.Min(sw, (x + 1) * scaleX);
                    int ix0 = Math.Clamp((int)MathF.Floor(sx0), 0, sw - 1);
                    int ix1 = Math.Clamp((int)MathF.Ceiling(sx1) - 1, ix0, sw - 1);

                    float sr = 0f, sg = 0f, sb = 0f, wSum = 0f;
                    for (int iy = iy0; iy <= iy1; iy++)
                    {
                        float wy = MathF.Min(iy + 1, sy1) - MathF.Max(iy, sy0);
                        if (wy <= 0f) wy = 1f;
                        ReadOnlySpan<Rgb24> sRow = src.GetRow(iy);
                        for (int ix = ix0; ix <= ix1; ix++)
                        {
                            float wx = MathF.Min(ix + 1, sx1) - MathF.Max(ix, sx0);
                            if (wx <= 0f) wx = 1f;
                            float wt = wx * wy;
                            Rgb24 px = sRow[ix];
                            sr += px.R * wt; sg += px.G * wt; sb += px.B * wt;
                            wSum += wt;
                        }
                    }
                    float invW = 1f / MathF.Max(1e-6f, wSum);
                    dRow[x] = new Rgb24(
                        (byte)Math.Clamp((int)MathF.Round(sr * invW), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(sg * invW), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(sb * invW), 0, 255));
                }
            }
            return;
        }

        int rad = mode == InterpolationMode.Lanczos3 ? 3 : 2;
        for (int y = 0; y < dh; y++)
        {
            float fy = (y + 0.5f) * scaleY - 0.5f;
            int iyBase = (int)MathF.Floor(fy);
            Span<Rgb24> dRow = dst.GetRow(y);

            for (int x = 0; x < dw; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int ixBase = (int)MathF.Floor(fx);
                float sr = 0f, sg = 0f, sb = 0f, wSum = 0f;

                for (int dy = -rad + 1; dy <= rad; dy++)
                {
                    int sy = VisionValidation.ClampEdge(iyBase + dy, sh);
                    float wy = EvalKernel(fy - (iyBase + dy), mode);
                    ReadOnlySpan<Rgb24> sRow = src.GetRow(sy);
                    for (int dx = -rad + 1; dx <= rad; dx++)
                    {
                        int sx = VisionValidation.ClampEdge(ixBase + dx, sw);
                        float wt = wy * EvalKernel(fx - (ixBase + dx), mode);
                        Rgb24 px = sRow[sx];
                        sr += px.R * wt; sg += px.G * wt; sb += px.B * wt;
                        wSum += wt;
                    }
                }
                float invW = 1f / MathF.Max(1e-6f, wSum);
                dRow[x] = new Rgb24(
                    (byte)Math.Clamp((int)MathF.Round(sr * invW), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(sg * invW), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(sb * invW), 0, 255));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EvalKernel(float t, InterpolationMode mode)
    {
        float x = MathF.Abs(t);
        if (mode == InterpolationMode.Bicubic)
        {
            const float a = -0.5f;
            if (x < 1f) return ((a + 2f) * x - (a + 3f)) * x * x + 1f;
            if (x < 2f) return ((a * x - 5f * a) * x + 8f * a) * x - 4f * a;
            return 0f;
        }
        // Lanczos3
        if (x < 1e-5f) return 1f;
        if (x >= 3f) return 0f;
        float pix = MathF.PI * x;
        return (MathF.Sin(pix) / pix) * (MathF.Sin(pix / 3f) / (pix / 3f));
    }

    /// <summary>
    /// Rotates a <see cref="Gray8"/> image around its center by <paramref name="angleDegrees"/>.
    /// </summary>
    public static void Rotate(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        float angleDegrees,
        InterpolationMode mode = InterpolationMode.Bilinear)
    {
        float cx = (dst.Width - 1) * 0.5f;
        float cy = (dst.Height - 1) * 0.5f;
        var forward = AffineMatrix.CreateRotationAround(angleDegrees, cx, cy);
        WarpAffine(src, dst, forward, mode);
    }

    /// <summary>
    /// Rotates an <see cref="Rgb24"/> image around its center by <paramref name="angleDegrees"/>.
    /// </summary>
    public static void Rotate(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        float angleDegrees,
        InterpolationMode mode = InterpolationMode.Bilinear)
    {
        float cx = (dst.Width - 1) * 0.5f;
        float cy = (dst.Height - 1) * 0.5f;
        var forward = AffineMatrix.CreateRotationAround(angleDegrees, cx, cy);
        WarpAffine(src, dst, forward, mode);
    }

    /// <summary>
    /// Applies a 2x3 forward affine transformation to a <see cref="Gray8"/> image via SIMD-accelerated row stepping and inverse mapping.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void WarpAffine(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        AffineMatrix forwardMatrix,
        InterpolationMode mode = InterpolationMode.Bilinear,
        byte borderValue = 0)
    {
        if (src.IsEmpty || dst.IsEmpty) return;
        if (!forwardMatrix.TryInvert(out AffineMatrix inv))
            throw new ArgumentException("Affine matrix is singular and cannot be inverted.", nameof(forwardMatrix));

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> xs = VisionArena.ThreadShared.AllocateSpan<float>(dw);
        Span<float> ys = VisionArena.ThreadShared.AllocateSpan<float>(dw);
        Span<float> xIdxBase = VisionArena.ThreadShared.AllocateSpan<float>(dw);
        for (int x = 0; x < dw; x++) xIdxBase[x] = x;

        fixed (float* pXIdx = xIdxBase)
        fixed (float* pXs = xs)
        fixed (float* pYs = ys)
        {
            for (int y = 0; y < dh; y++)
            {
                float bx = inv.M01 * y + inv.M02;
                float by = inv.M11 * y + inv.M12;

                int x = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    Vector512<float> m00 = Vector512.Create(inv.M00);
                    Vector512<float> m10 = Vector512.Create(inv.M10);
                    Vector512<float> vBx = Vector512.Create(bx);
                    Vector512<float> vBy = Vector512.Create(by);
                    for (; x + 16 <= dw; x += 16)
                    {
                        Vector512<float> vx = Unsafe.ReadUnaligned<Vector512<float>>(pXIdx + x);
                        Unsafe.WriteUnaligned(pXs + x, vx * m00 + vBx);
                        Unsafe.WriteUnaligned(pYs + x, vx * m10 + vBy);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    Vector256<float> m00 = Vector256.Create(inv.M00);
                    Vector256<float> m10 = Vector256.Create(inv.M10);
                    Vector256<float> vBx = Vector256.Create(bx);
                    Vector256<float> vBy = Vector256.Create(by);
                    for (; x + 8 <= dw; x += 8)
                    {
                        Vector256<float> vx = Unsafe.ReadUnaligned<Vector256<float>>(pXIdx + x);
                        Unsafe.WriteUnaligned(pXs + x, vx * m00 + vBx);
                        Unsafe.WriteUnaligned(pYs + x, vx * m10 + vBy);
                    }
                }
                for (; x < dw; x++)
                {
                    pXs[x] = inv.M00 * x + bx;
                    pYs[x] = inv.M10 * x + by;
                }

                Span<byte> dRow = dst.GetRowBytes(y);
                for (int ix = 0; ix < dw; ix++)
                    dRow[ix] = SampleGray8(src, pXs[ix], pYs[ix], sw, sh, mode, borderValue);
            }
        }
    }

    /// <summary>
    /// Applies a 2x3 forward affine transformation to an <see cref="Rgb24"/> image via inverse mapping.
    /// </summary>
    public static void WarpAffine(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        AffineMatrix forwardMatrix,
        InterpolationMode mode = InterpolationMode.Bilinear,
        Rgb24 borderValue = default)
    {
        if (src.IsEmpty || dst.IsEmpty) return;
        if (!forwardMatrix.TryInvert(out AffineMatrix inv))
            throw new ArgumentException("Affine matrix is singular.", nameof(forwardMatrix));

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;

        for (int y = 0; y < dh; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            float bx = inv.M01 * y + inv.M02;
            float by = inv.M11 * y + inv.M12;
            for (int x = 0; x < dw; x++)
                dRow[x] = SampleRgb24(src, inv.M00 * x + bx, inv.M10 * x + by, sw, sh, mode, borderValue);
        }
    }

    /// <summary>
    /// Applies a 3x3 forward projective homography to a <see cref="Gray8"/> image via inverse mapping.
    /// </summary>
    public static void WarpPerspective(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        HomographyMatrix forwardHomography,
        InterpolationMode mode = InterpolationMode.Bilinear,
        byte borderValue = 0)
    {
        if (src.IsEmpty || dst.IsEmpty) return;
        if (!forwardHomography.TryInvert(out HomographyMatrix inv))
            throw new ArgumentException("Homography matrix is singular.", nameof(forwardHomography));

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;

        for (int y = 0; y < dh; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < dw; x++)
            {
                Point2f p = inv.Transform(x, y);
                dRow[x] = SampleGray8(src, p.X, p.Y, sw, sh, mode, borderValue);
            }
        }
    }

    /// <summary>
    /// Applies a 3x3 forward projective homography to an <see cref="Rgb24"/> image via inverse mapping.
    /// </summary>
    public static void WarpPerspective(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        HomographyMatrix forwardHomography,
        InterpolationMode mode = InterpolationMode.Bilinear,
        Rgb24 borderValue = default)
    {
        if (src.IsEmpty || dst.IsEmpty) return;
        if (!forwardHomography.TryInvert(out HomographyMatrix inv))
            throw new ArgumentException("Homography matrix is singular.", nameof(forwardHomography));

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;

        for (int y = 0; y < dh; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < dw; x++)
            {
                Point2f p = inv.Transform(x, y);
                dRow[x] = SampleRgb24(src, p.X, p.Y, sw, sh, mode, borderValue);
            }
        }
    }

    /// <summary>
    /// Remaps a <see cref="Gray8"/> image using dense coordinate lookup maps (<paramref name="mapX"/>, <paramref name="mapY"/>) with zero steady-state allocation.
    /// </summary>
    public static void Remap(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        ReadOnlyImageView<Float32> mapX,
        ReadOnlyImageView<Float32> mapY,
        InterpolationMode mode = InterpolationMode.Bilinear,
        byte borderValue = 0)
    {
        VisionValidation.EnsureSameSize(mapX, dst);
        VisionValidation.EnsureSameSize(mapY, dst);
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        for (int y = 0; y < dst.Height; y++)
        {
            ReadOnlySpan<float> mx = MemoryMarshal.Cast<Float32, float>(mapX.GetRow(y));
            ReadOnlySpan<float> my = MemoryMarshal.Cast<Float32, float>(mapY.GetRow(y));
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < dst.Width; x++)
                dRow[x] = SampleGray8(src, mx[x], my[x], sw, sh, mode, borderValue);
        }
    }

    /// <summary>
    /// Remaps an <see cref="Rgb24"/> image using dense coordinate lookup maps (<paramref name="mapX"/>, <paramref name="mapY"/>) with zero steady-state allocation.
    /// </summary>
    public static void Remap(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        ReadOnlyImageView<Float32> mapX,
        ReadOnlyImageView<Float32> mapY,
        InterpolationMode mode = InterpolationMode.Bilinear,
        Rgb24 borderValue = default)
    {
        VisionValidation.EnsureSameSize(mapX, dst);
        VisionValidation.EnsureSameSize(mapY, dst);
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        for (int y = 0; y < dst.Height; y++)
        {
            ReadOnlySpan<float> mx = MemoryMarshal.Cast<Float32, float>(mapX.GetRow(y));
            ReadOnlySpan<float> my = MemoryMarshal.Cast<Float32, float>(mapY.GetRow(y));
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < dst.Width; x++)
                dRow[x] = SampleRgb24(src, mx[x], my[x], sw, sh, mode, borderValue);
        }
    }

    /// <summary>
    /// Solves a 3x3 projective homography from 4+ corresponding point pairs using Hartley-normalized DLT with zero steady-state allocation.
    /// </summary>
    public static HomographyMatrix FindHomography(ReadOnlySpan<Point2f> srcPoints, ReadOnlySpan<Point2f> dstPoints)
    {
        if (srcPoints.Length < 4 || srcPoints.Length != dstPoints.Length)
            throw new ArgumentException("At least 4 matching point pairs are required.");

        int n = srcPoints.Length;
        ComputeNormalization(srcPoints, out double sxMean, out double syMean, out double sScale);
        ComputeNormalization(dstPoints, out double dxMean, out double dyMean, out double dScale);

        Span<double> ata = stackalloc double[64];
        Span<double> atb = stackalloc double[8];
        Span<double> r1 = stackalloc double[8];
        Span<double> r2 = stackalloc double[8];
        ata.Clear();
        atb.Clear();

        for (int k = 0; k < n; k++)
        {
            double x = (srcPoints[k].X - sxMean) * sScale;
            double y = (srcPoints[k].Y - syMean) * sScale;
            double u = (dstPoints[k].X - dxMean) * dScale;
            double v = (dstPoints[k].Y - dyMean) * dScale;

            r1[0] = x; r1[1] = y; r1[2] = 1; r1[3] = 0; r1[4] = 0; r1[5] = 0; r1[6] = -u * x; r1[7] = -u * y;
            r2[0] = 0; r2[1] = 0; r2[2] = 0; r2[3] = x; r2[4] = y; r2[5] = 1; r2[6] = -v * x; r2[7] = -v * y;

            for (int i = 0; i < 8; i++)
            {
                atb[i] += r1[i] * u + r2[i] * v;
                int rowOff = i * 8;
                for (int j = 0; j < 8; j++)
                    ata[rowOff + j] += r1[i] * r1[j] + r2[i] * r2[j];
            }
        }

        Span<double> sol = stackalloc double[8];
        SolveLinear8x8(ata, atb, sol);

        // Denormalize: H = T_dst^-1 * H_norm * T_src
        double h00 = sol[0], h01 = sol[1], h02 = sol[2];
        double h10 = sol[3], h11 = sol[4], h12 = sol[5];
        double h20 = sol[6], h21 = sol[7], h22 = 1.0;

        // M = H_norm * T_src where T_src = [sScale, 0, -sScale*sxMean; 0, sScale, -sScale*syMean; 0, 0, 1]
        double m00 = h00 * sScale, m01 = h01 * sScale, m02 = -sScale * (h00 * sxMean + h01 * syMean) + h02;
        double m10 = h10 * sScale, m11 = h11 * sScale, m12 = -sScale * (h10 * sxMean + h11 * syMean) + h12;
        double m20 = h20 * sScale, m21 = h21 * sScale, m22 = -sScale * (h20 * sxMean + h21 * syMean) + h22;

        // T_dst^-1 = [1/dScale, 0, dxMean; 0, 1/dScale, dyMean; 0, 0, 1]
        double invD = 1.0 / dScale;
        double f00 = invD * m00 + dxMean * m20;
        double f01 = invD * m01 + dxMean * m21;
        double f02 = invD * m02 + dxMean * m22;
        double f10 = invD * m10 + dyMean * m20;
        double f11 = invD * m11 + dyMean * m21;
        double f12 = invD * m12 + dyMean * m22;
        double f20 = m20;
        double f21 = m21;
        double f22 = m22;

        double norm = Math.Abs(f22) > 1e-12 ? 1.0 / f22 : 1.0;
        return new HomographyMatrix(
            (float)(f00 * norm), (float)(f01 * norm), (float)(f02 * norm),
            (float)(f10 * norm), (float)(f11 * norm), (float)(f12 * norm),
            (float)(f20 * norm), (float)(f21 * norm), (float)(f22 * norm));
    }

    /// <summary>
    /// Robustly estimates a 3x3 projective homography under outliers using deterministic RANSAC and least-squares refit over inliers.
    /// </summary>
    public static int FindHomographyRansac(
        ReadOnlySpan<Point2f> srcPoints,
        ReadOnlySpan<Point2f> dstPoints,
        Span<byte> inlierMaskOut,
        out HomographyMatrix homography,
        float reprojectionThreshold = 3.0f,
        int maxIterations = 500,
        int seed = 42)
    {
        if (srcPoints.Length < 4 || srcPoints.Length != dstPoints.Length)
            throw new ArgumentException("At least 4 matching point pairs are required.");
        if (inlierMaskOut.Length < srcPoints.Length)
            throw new ArgumentException("Inlier mask span must be at least as large as srcPoints.", nameof(inlierMaskOut));

        int n = srcPoints.Length;
        float threshSq = reprojectionThreshold * reprojectionThreshold;
        homography = HomographyMatrix.Identity;
        int bestInliers = 0;
        double bestErrSum = double.MaxValue;

        if (n == 4)
        {
            homography = FindHomography(srcPoints, dstPoints);
            inlierMaskOut.Slice(0, 4).Fill(1);
            return 4;
        }

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<byte> bestMask = VisionArena.ThreadShared.AllocateSpan<byte>(n, clear: true);
        Span<Point2f> sSample = stackalloc Point2f[4];
        Span<Point2f> dSample = stackalloc Point2f[4];
        Span<int> chosen = stackalloc int[4];

        uint rng = (uint)(seed == 0 ? 1 : seed);
        for (int iter = 0; iter < maxIterations; iter++)
        {
            for (int k = 0; k < 4; k++)
            {
                int idx;
                bool dup;
                int tries = 0;
                do
                {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    idx = (int)(rng % (uint)n);
                    dup = false;
                    for (int j = 0; j < k; j++) if (chosen[j] == idx) { dup = true; break; }
                } while (dup && ++tries < 16);
                chosen[k] = idx;
                sSample[k] = srcPoints[idx];
                dSample[k] = dstPoints[idx];
            }

            HomographyMatrix cand;
            try
            {
                cand = FindHomography(sSample, dSample);
            }
            catch (InvalidOperationException)
            {
                continue;
            }

            int inliers = 0;
            double errSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                Point2f p = cand.Transform(srcPoints[i].X, srcPoints[i].Y);
                float dx = p.X - dstPoints[i].X;
                float dy = p.Y - dstPoints[i].Y;
                float dSq = dx * dx + dy * dy;
                if (dSq <= threshSq)
                {
                    inliers++;
                    errSum += dSq;
                }
            }

            if (inliers > bestInliers || (inliers == bestInliers && errSum < bestErrSum))
            {
                bestInliers = inliers;
                bestErrSum = errSum;
                homography = cand;
                for (int i = 0; i < n; i++)
                {
                    Point2f p = cand.Transform(srcPoints[i].X, srcPoints[i].Y);
                    float dx = p.X - dstPoints[i].X;
                    float dy = p.Y - dstPoints[i].Y;
                    bestMask[i] = (dx * dx + dy * dy <= threshSq) ? (byte)1 : (byte)0;
                }
            }
        }

        if (bestInliers >= 4)
        {
            Span<Point2f> inSrc = VisionArena.ThreadShared.AllocateSpan<Point2f>(bestInliers);
            Span<Point2f> inDst = VisionArena.ThreadShared.AllocateSpan<Point2f>(bestInliers);
            int m = 0;
            for (int i = 0; i < n; i++)
            {
                inlierMaskOut[i] = bestMask[i];
                if (bestMask[i] != 0)
                {
                    inSrc[m] = srcPoints[i];
                    inDst[m] = dstPoints[i];
                    m++;
                }
            }
            homography = FindHomography(inSrc, inDst);
        }
        else
        {
            inlierMaskOut.Slice(0, n).Clear();
        }

        return bestInliers;
    }

    private static void ComputeNormalization(ReadOnlySpan<Point2f> pts, out double mx, out double my, out double scale)
    {
        double sx = 0, sy = 0;
        for (int i = 0; i < pts.Length; i++) { sx += pts[i].X; sy += pts[i].Y; }
        mx = sx / pts.Length;
        my = sy / pts.Length;

        double distSum = 0;
        for (int i = 0; i < pts.Length; i++)
        {
            double dx = pts[i].X - mx;
            double dy = pts[i].Y - my;
            distSum += Math.Sqrt(dx * dx + dy * dy);
        }
        double meanDist = distSum / pts.Length;
        scale = meanDist > 1e-9 ? Math.Sqrt(2.0) / meanDist : 1.0;
    }

    private static void SolveLinear8x8(Span<double> m, Span<double> rhs, Span<double> x)
    {
        const int n = 8;
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxVal = Math.Abs(m[col * n + col]);
            for (int r = col + 1; r < n; r++)
            {
                double val = Math.Abs(m[r * n + col]);
                if (val > maxVal) { maxVal = val; pivot = r; }
            }
            if (maxVal < 1e-12)
                throw new InvalidOperationException("Degenerate point configuration for homography.");

            if (pivot != col)
            {
                for (int c = col; c < n; c++)
                    (m[col * n + c], m[pivot * n + c]) = (m[pivot * n + c], m[col * n + c]);
                (rhs[col], rhs[pivot]) = (rhs[pivot], rhs[col]);
            }

            double diag = m[col * n + col];
            for (int r = col + 1; r < n; r++)
            {
                double factor = m[r * n + col] / diag;
                for (int c = col; c < n; c++) m[r * n + c] -= factor * m[col * n + c];
                rhs[r] -= factor * rhs[col];
            }
        }

        for (int r = n - 1; r >= 0; r--)
        {
            double sum = rhs[r];
            for (int c = r + 1; c < n; c++) sum -= m[r * n + c] * x[c];
            x[r] = sum / m[r * n + r];
        }
    }

    /// <summary>
    /// Computes an NCC or SSD template matching score map using integral-image window energy and SIMD row dot products with zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void MatchTemplate(
        ReadOnlyImageView<Gray8> image,
        ReadOnlyImageView<Gray8> template,
        ImageView<Float32> result,
        TemplateMatchMode mode = TemplateMatchMode.Ncc)
    {
        if (template.Width > image.Width || template.Height > image.Height)
            throw new ArgumentException("Template must fit inside target image.");
        int outW = image.Width - template.Width + 1;
        int outH = image.Height - template.Height + 1;
        if (result.Width != outW || result.Height != outH)
            throw new ArgumentException($"Result dimensions must be {outW}x{outH}.", nameof(result));

        int iw = image.Width, ih = image.Height;
        int tw = template.Width, th = template.Height;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> imgF = VisionArena.ThreadShared.AllocateSpan<float>(iw * ih);
        Span<float> tplF = VisionArena.ThreadShared.AllocateSpan<float>(tw * th);

        for (int y = 0; y < ih; y++)
        {
            ReadOnlySpan<byte> row = image.GetRowBytes(y);
            Span<float> fRow = imgF.Slice(y * iw, iw);
            for (int x = 0; x < iw; x++) fRow[x] = row[x];
        }

        double tplNormSq = 0.0;
        for (int ty = 0; ty < th; ty++)
        {
            ReadOnlySpan<byte> tRow = template.GetRowBytes(ty);
            Span<float> fRow = tplF.Slice(ty * tw, tw);
            for (int tx = 0; tx < tw; tx++)
            {
                float v = tRow[tx];
                fRow[tx] = v;
                tplNormSq += v * v;
            }
        }

        // Precompute 2D integral image of I^2 for O(1) window energy lookup
        int satW = iw + 1;
        Span<double> satSq = VisionArena.ThreadShared.AllocateSpan<double>((iw + 1) * (ih + 1), clear: true);
        for (int y = 0; y < ih; y++)
        {
            double rowSumSq = 0.0;
            ReadOnlySpan<float> fRow = imgF.Slice(y * iw, iw);
            int curBase = (y + 1) * satW;
            int prevBase = y * satW;
            for (int x = 0; x < iw; x++)
            {
                double v = fRow[x];
                rowSumSq += v * v;
                satSq[curBase + x + 1] = satSq[prevBase + x + 1] + rowSumSq;
            }
        }

        fixed (float* pImg = imgF)
        fixed (float* pTpl = tplF)
        {
            for (int y = 0; y < outH; y++)
            {
                Span<float> dRow = MemoryMarshal.Cast<Float32, float>(result.GetRow(y));
                int sy0 = y * satW;
                int sy1 = (y + th) * satW;

                for (int x = 0; x < outW; x++)
                {
                    float dotF = 0f;
                    for (int ty = 0; ty < th; ty++)
                    {
                        float* iPtr = pImg + (y + ty) * iw + x;
                        float* tPtr = pTpl + ty * tw;
                        int tx = 0;
                        if (Vector512.IsHardwareAccelerated && tw >= 16)
                        {
                            Vector512<float> acc = Vector512<float>.Zero;
                            for (; tx + 16 <= tw; tx += 16)
                                acc += Unsafe.ReadUnaligned<Vector512<float>>(iPtr + tx) * Unsafe.ReadUnaligned<Vector512<float>>(tPtr + tx);
                            dotF += Vector512.Sum(acc);
                        }
                        if (Vector256.IsHardwareAccelerated && tw - tx >= 8)
                        {
                            Vector256<float> acc = Vector256<float>.Zero;
                            for (; tx + 8 <= tw; tx += 8)
                                acc += Unsafe.ReadUnaligned<Vector256<float>>(iPtr + tx) * Unsafe.ReadUnaligned<Vector256<float>>(tPtr + tx);
                            dotF += Vector256.Sum(acc);
                        }
                        for (; tx < tw; tx++)
                            dotF += iPtr[tx] * tPtr[tx];
                    }

                    double imgNormSq = satSq[sy1 + x + tw] - satSq[sy0 + x + tw] - satSq[sy1 + x] + satSq[sy0 + x];
                    if (mode == TemplateMatchMode.Ncc)
                    {
                        double denom = Math.Sqrt(Math.Max(0.0, imgNormSq) * tplNormSq);
                        dRow[x] = denom > 1e-9 ? (float)(dotF / denom) : 0f;
                    }
                    else
                    {
                        double ssd = Math.Max(0.0, imgNormSq + tplNormSq - 2.0 * dotF);
                        dRow[x] = (float)ssd;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Finds the optimal location in a <see cref="MatchTemplate"/> response map (max for NCC, min for SSD).
    /// </summary>
    public static (PointI Location, float Score) FindBestMatch(ReadOnlyImageView<Float32> scoreMap, TemplateMatchMode mode = TemplateMatchMode.Ncc)
    {
        if (scoreMap.IsEmpty) return (new PointI(0, 0), 0f);

        bool maximize = mode == TemplateMatchMode.Ncc;
        float bestVal = maximize ? float.NegativeInfinity : float.PositiveInfinity;
        int bestX = 0, bestY = 0;

        for (int y = 0; y < scoreMap.Height; y++)
        {
            ReadOnlySpan<float> row = MemoryMarshal.Cast<Float32, float>(scoreMap.GetRow(y));
            for (int x = 0; x < row.Length; x++)
            {
                float v = row[x];
                if (maximize ? v > bestVal : v < bestVal)
                {
                    bestVal = v;
                    bestX = x;
                    bestY = y;
                }
            }
        }
        return (new PointI(bestX, bestY), bestVal);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static byte SampleGray8(ReadOnlyImageView<Gray8> src, float fx, float fy, int w, int h, InterpolationMode mode, byte border)
    {
        if (fx < 0f || fy < 0f || fx > w - 1 || fy > h - 1)
            return border;

        if (mode == InterpolationMode.Nearest)
            return src[(int)MathF.Round(fx), (int)MathF.Round(fy)];

        if (mode is InterpolationMode.Bicubic or InterpolationMode.Lanczos3)
        {
            int rad = mode == InterpolationMode.Lanczos3 ? 3 : 2;
            int ixBase = (int)MathF.Floor(fx);
            int iyBase = (int)MathF.Floor(fy);
            float sum = 0f, wSum = 0f;
            for (int dy = -rad + 1; dy <= rad; dy++)
            {
                int sy = VisionValidation.ClampEdge(iyBase + dy, h);
                float wy = EvalKernel(fy - (iyBase + dy), mode);
                for (int dx = -rad + 1; dx <= rad; dx++)
                {
                    int sx = VisionValidation.ClampEdge(ixBase + dx, w);
                    float wt = wy * EvalKernel(fx - (ixBase + dx), mode);
                    sum += src[sx, sy] * wt;
                    wSum += wt;
                }
            }
            return (byte)Math.Clamp((int)MathF.Round(sum / MathF.Max(1e-6f, wSum)), 0, 255);
        }

        int x0 = (int)MathF.Floor(fx);
        int y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, w - 1);
        int y1 = Math.Min(y0 + 1, h - 1);
        float wx = fx - x0;
        float wy2 = fy - y0;

        float p00 = src[x0, y0];
        float p10 = src[x1, y0];
        float p01 = src[x0, y1];
        float p11 = src[x1, y1];

        float top = p00 + (p10 - p00) * wx;
        float bot = p01 + (p11 - p01) * wx;
        return (byte)Math.Clamp((int)MathF.Round(top + (bot - top) * wy2), 0, 255);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Rgb24 SampleRgb24(ReadOnlyImageView<Rgb24> src, float fx, float fy, int w, int h, InterpolationMode mode, Rgb24 border)
    {
        if (fx < 0f || fy < 0f || fx > w - 1 || fy > h - 1)
            return border;

        if (mode == InterpolationMode.Nearest)
            return src[(int)MathF.Round(fx), (int)MathF.Round(fy)];

        int x0 = (int)MathF.Floor(fx);
        int y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, w - 1);
        int y1 = Math.Min(y0 + 1, h - 1);
        float wx = fx - x0;
        float wy = fy - y0;

        return BilinearRgb(src[x0, y0], src[x1, y0], src[x0, y1], src[x1, y1], wx, wy);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Rgb24 BilinearRgb(Rgb24 c00, Rgb24 c10, Rgb24 c01, Rgb24 c11, float wx, float wy)
    {
        float r = (c00.R + (c10.R - c00.R) * wx) * (1f - wy) + (c01.R + (c11.R - c01.R) * wx) * wy;
        float g = (c00.G + (c10.G - c00.G) * wx) * (1f - wy) + (c01.G + (c11.G - c01.G) * wx) * wy;
        float b = (c00.B + (c10.B - c00.B) * wx) * (1f - wy) + (c01.B + (c11.B - c01.B) * wx) * wy;
        return new Rgb24(
            (byte)Math.Clamp((int)MathF.Round(r), 0, 255),
            (byte)Math.Clamp((int)MathF.Round(g), 0, 255),
            (byte)Math.Clamp((int)MathF.Round(b), 0, 255));
    }
}
