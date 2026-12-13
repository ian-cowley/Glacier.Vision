using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Vision.Core;

namespace Glacier.Vision.Geometry;

/// <summary>
/// Resampling interpolation modes for geometric image transformations.
/// </summary>
public enum InterpolationMode : byte
{
    Nearest = 0,
    Bilinear = 1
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
/// Geometric transforms (Resize, Rotate, WarpAffine, WarpPerspective, FindHomography) and Template Matching.
/// </summary>
public static class ImageGeometry
{
    /// <summary>
    /// Resizes a <see cref="Gray8"/> image using Nearest or Bilinear interpolation.
    /// </summary>
    public static void Resize(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, InterpolationMode mode = InterpolationMode.Bilinear)
    {
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;
        float scaleX = (float)sw / dw;
        float scaleY = (float)sh / dh;

        for (int y = 0; y < dh; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            if (mode == InterpolationMode.Nearest)
            {
                int sy = Math.Clamp((int)((y + 0.5f) * scaleY), 0, sh - 1);
                ReadOnlySpan<byte> sRow = src.GetRowBytes(sy);
                for (int x = 0; x < dw; x++)
                    dRow[x] = sRow[Math.Clamp((int)((x + 0.5f) * scaleX), 0, sw - 1)];
            }
            else
            {
                float fy = (y + 0.5f) * scaleY - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(fy), 0, sh - 1);
                int y1 = Math.Min(y0 + 1, sh - 1);
                float wy = Math.Clamp(fy - y0, 0f, 1f);
                ReadOnlySpan<byte> r0 = src.GetRowBytes(y0);
                ReadOnlySpan<byte> r1 = src.GetRowBytes(y1);

                for (int x = 0; x < dw; x++)
                {
                    float fx = (x + 0.5f) * scaleX - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(fx), 0, sw - 1);
                    int x1 = Math.Min(x0 + 1, sw - 1);
                    float wx = Math.Clamp(fx - x0, 0f, 1f);

                    float top = r0[x0] + (r0[x1] - r0[x0]) * wx;
                    float bot = r1[x0] + (r1[x1] - r1[x0]) * wx;
                    dRow[x] = (byte)Math.Clamp((int)MathF.Round(top + (bot - top) * wy), 0, 255);
                }
            }
        }
    }

    /// <summary>
    /// Resizes an <see cref="Rgb24"/> image using Nearest or Bilinear interpolation.
    /// </summary>
    public static void Resize(ReadOnlyImageView<Rgb24> src, ImageView<Rgb24> dst, InterpolationMode mode = InterpolationMode.Bilinear)
    {
        if (src.IsEmpty || dst.IsEmpty) return;

        int sw = src.Width, sh = src.Height;
        int dw = dst.Width, dh = dst.Height;
        float scaleX = (float)sw / dw;
        float scaleY = (float)sh / dh;

        for (int y = 0; y < dh; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            if (mode == InterpolationMode.Nearest)
            {
                int sy = Math.Clamp((int)((y + 0.5f) * scaleY), 0, sh - 1);
                ReadOnlySpan<Rgb24> sRow = src.GetRow(sy);
                for (int x = 0; x < dw; x++)
                    dRow[x] = sRow[Math.Clamp((int)((x + 0.5f) * scaleX), 0, sw - 1)];
            }
            else
            {
                float fy = (y + 0.5f) * scaleY - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(fy), 0, sh - 1);
                int y1 = Math.Min(y0 + 1, sh - 1);
                float wy = Math.Clamp(fy - y0, 0f, 1f);
                ReadOnlySpan<Rgb24> r0 = src.GetRow(y0);
                ReadOnlySpan<Rgb24> r1 = src.GetRow(y1);

                for (int x = 0; x < dw; x++)
                {
                    float fx = (x + 0.5f) * scaleX - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(fx), 0, sw - 1);
                    int x1 = Math.Min(x0 + 1, sw - 1);
                    float wx = Math.Clamp(fx - x0, 0f, 1f);
                    dRow[x] = BilinearRgb(r0[x0], r0[x1], r1[x0], r1[x1], wx, wy);
                }
            }
        }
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
    /// Applies a 2x3 forward affine transformation to a <see cref="Gray8"/> image via inverse mapping.
    /// </summary>
    public static void WarpAffine(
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
            for (int x = 0; x < dw; x++)
            {
                Point2f p = inv.Transform(x, y);
                dRow[x] = SampleRgb24(src, p.X, p.Y, sw, sh, mode, borderValue);
            }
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
    /// Solves a 3x3 projective homography from 4+ corresponding point pairs using Normalized DLT (least squares).
    /// </summary>
    public static HomographyMatrix FindHomography(ReadOnlySpan<Point2f> srcPoints, ReadOnlySpan<Point2f> dstPoints)
    {
        if (srcPoints.Length < 4 || srcPoints.Length != dstPoints.Length)
            throw new ArgumentException("At least 4 matching point pairs are required.");

        int n = srcPoints.Length;
        // Normal equations (A^T A) h = A^T b with h22 = 1
        double[,] ata = new double[8, 8];
        double[] atb = new double[8];

        for (int k = 0; k < n; k++)
        {
            double x = srcPoints[k].X;
            double y = srcPoints[k].Y;
            double u = dstPoints[k].X;
            double v = dstPoints[k].Y;

            // Row 1: [x, y, 1, 0, 0, 0, -u*x, -u*y] * h = u
            double[] r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
            // Row 2: [0, 0, 0, x, y, 1, -v*x, -v*y] * h = v
            double[] r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];

            for (int i = 0; i < 8; i++)
            {
                atb[i] += r1[i] * u + r2[i] * v;
                for (int j = 0; j < 8; j++)
                    ata[i, j] += r1[i] * r1[j] + r2[i] * r2[j];
            }
        }

        double[] sol = SolveLinear8x8(ata, atb);
        return new HomographyMatrix(
            (float)sol[0], (float)sol[1], (float)sol[2],
            (float)sol[3], (float)sol[4], (float)sol[5],
            (float)sol[6], (float)sol[7], 1f);
    }

    private static double[] SolveLinear8x8(double[,] m, double[] rhs)
    {
        const int n = 8;
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxVal = Math.Abs(m[col, col]);
            for (int r = col + 1; r < n; r++)
            {
                double val = Math.Abs(m[r, col]);
                if (val > maxVal) { maxVal = val; pivot = r; }
            }
            if (maxVal < 1e-12)
                throw new InvalidOperationException("Degenerate point configuration for homography.");

            if (pivot != col)
            {
                for (int c = col; c < n; c++) (m[col, c], m[pivot, c]) = (m[pivot, c], m[col, c]);
                (rhs[col], rhs[pivot]) = (rhs[pivot], rhs[col]);
            }

            double diag = m[col, col];
            for (int r = col + 1; r < n; r++)
            {
                double factor = m[r, col] / diag;
                for (int c = col; c < n; c++) m[r, c] -= factor * m[col, c];
                rhs[r] -= factor * rhs[col];
            }
        }

        double[] x = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double sum = rhs[r];
            for (int c = r + 1; c < n; c++) sum -= m[r, c] * x[c];
            x[r] = sum / m[r, r];
        }
        return x;
    }

    /// <summary>
    /// Computes an NCC or SSD template matching score map of size (image.W - tpl.W + 1, image.H - tpl.H + 1).
    /// </summary>
    public static void MatchTemplate(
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

        int tw = template.Width;
        int th = template.Height;
        double tplNormSq = 0.0;
        for (int ty = 0; ty < th; ty++)
        {
            ReadOnlySpan<byte> tRow = template.GetRowBytes(ty);
            for (int tx = 0; tx < tw; tx++)
            {
                double v = tRow[tx];
                tplNormSq += v * v;
            }
        }

        for (int y = 0; y < outH; y++)
        {
            Span<float> dRow = MemoryMarshal.Cast<Float32, float>(result.GetRow(y));
            for (int x = 0; x < outW; x++)
            {
                double dot = 0.0;
                double imgNormSq = 0.0;
                double ssd = 0.0;

                for (int ty = 0; ty < th; ty++)
                {
                    ReadOnlySpan<byte> iRow = image.GetRowBytes(y + ty);
                    ReadOnlySpan<byte> tRow = template.GetRowBytes(ty);
                    for (int tx = 0; tx < tw; tx++)
                    {
                        double iv = iRow[x + tx];
                        double tv = tRow[tx];
                        if (mode == TemplateMatchMode.Ncc)
                        {
                            dot += iv * tv;
                            imgNormSq += iv * iv;
                        }
                        else
                        {
                            double diff = iv - tv;
                            ssd += diff * diff;
                        }
                    }
                }

                if (mode == TemplateMatchMode.Ncc)
                {
                    double denom = Math.Sqrt(imgNormSq * tplNormSq);
                    dRow[x] = denom > 1e-9 ? (float)(dot / denom) : 0f;
                }
                else
                {
                    dRow[x] = (float)ssd;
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

        int x0 = (int)MathF.Floor(fx);
        int y0 = (int)MathF.Floor(fy);
        int x1 = Math.Min(x0 + 1, w - 1);
        int y1 = Math.Min(y0 + 1, h - 1);
        float wx = fx - x0;
        float wy = fy - y0;

        float p00 = src[x0, y0];
        float p10 = src[x1, y0];
        float p01 = src[x0, y1];
        float p11 = src[x1, y1];

        float top = p00 + (p10 - p00) * wx;
        float bot = p01 + (p11 - p01) * wx;
        return (byte)Math.Clamp((int)MathF.Round(top + (bot - top) * wy), 0, 255);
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
