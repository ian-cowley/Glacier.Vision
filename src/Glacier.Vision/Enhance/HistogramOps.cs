using Glacier.Vision.Core;

namespace Glacier.Vision.Enhance;

/// <summary>
/// Summary intensity statistics for an 8-bit grayscale image.
/// </summary>
public readonly record struct ImageStats(byte Min, byte Max, double Mean, double StdDev);

/// <summary>
/// Contrast enhancement and intensity distribution operators: 256-bin Histogram, Equalization, and CLAHE.
/// </summary>
public static class HistogramOps
{
    /// <summary>
    /// Computes a 256-bin intensity histogram for a <see cref="Gray8"/> image.
    /// </summary>
    public static void ComputeHistogram(ReadOnlyImageView<Gray8> src, Span<int> bins256)
    {
        if (bins256.Length < 256)
            throw new ArgumentException("Histogram span must have at least 256 elements.", nameof(bins256));
        bins256.Slice(0, 256).Clear();
        if (src.IsEmpty) return;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> row = src.GetRowBytes(y);
            for (int x = 0; x < row.Length; x++)
                bins256[row[x]]++;
        }
    }

    /// <summary>
    /// Computes separate 256-bin R, G, and B histograms for an <see cref="Rgb24"/> image.
    /// </summary>
    public static void ComputeRgbHistogram(
        ReadOnlyImageView<Rgb24> src,
        Span<int> red256,
        Span<int> green256,
        Span<int> blue256)
    {
        if (red256.Length < 256 || green256.Length < 256 || blue256.Length < 256)
            throw new ArgumentException("Histogram spans must each have at least 256 elements.");

        red256.Slice(0, 256).Clear();
        green256.Slice(0, 256).Clear();
        blue256.Slice(0, 256).Clear();
        if (src.IsEmpty) return;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<Rgb24> row = src.GetRow(y);
            for (int x = 0; x < row.Length; x++)
            {
                red256[row[x].R]++;
                green256[row[x].G]++;
                blue256[row[x].B]++;
            }
        }
    }

    /// <summary>
    /// Computes min, max, mean, and standard deviation of pixel intensities.
    /// </summary>
    public static ImageStats ComputeStats(ReadOnlyImageView<Gray8> src)
    {
        if (src.IsEmpty) return new ImageStats(0, 0, 0, 0);

        Span<int> hist = stackalloc int[256];
        ComputeHistogram(src, hist);

        int total = src.Width * src.Height;
        byte min = 255, max = 0;
        double sum = 0, sumSq = 0;

        for (int i = 0; i < 256; i++)
        {
            int count = hist[i];
            if (count == 0) continue;
            if (i < min) min = (byte)i;
            if (i > max) max = (byte)i;
            sum += (double)i * count;
            sumSq += (double)i * i * count;
        }

        double mean = sum / total;
        double variance = Math.Max(0.0, sumSq / total - mean * mean);
        return new ImageStats(min, max, mean, Math.Sqrt(variance));
    }

    /// <summary>
    /// Equalizes global contrast of a <see cref="Gray8"/> image via CDF remapping.
    /// </summary>
    public static void EqualizeHistogram(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        Span<int> hist = stackalloc int[256];
        ComputeHistogram(src, hist);

        int total = src.Width * src.Height;
        int cdfMin = 0;
        for (int i = 0; i < 256; i++)
        {
            if (hist[i] > 0) { cdfMin = hist[i]; break; }
        }

        Span<byte> lut = stackalloc byte[256];
        int denom = total - cdfMin;
        if (denom <= 0)
        {
            for (int i = 0; i < 256; i++) lut[i] = (byte)i;
        }
        else
        {
            int cdf = 0;
            for (int i = 0; i < 256; i++)
            {
                cdf += hist[i];
                int mapped = (int)Math.Round(((double)(cdf - cdfMin) / denom) * 255.0);
                lut[i] = (byte)Math.Clamp(mapped, 0, 255);
            }
        }

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < sRow.Length; x++)
                dRow[x] = lut[sRow[x]];
        }
    }

    /// <summary>
    /// Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) with bilinear tile blending.
    /// </summary>
    public static void Clahe(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        float clipLimit = 2.5f,
        int tilesX = 8,
        int tilesY = 8)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tilesX);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tilesY);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int gx = Math.Min(tilesX, w);
        int gy = Math.Min(tilesY, h);

        using var lutsPool = new PooledScratch<byte>(gx * gy * 256);
        Span<byte> luts = lutsPool.Span;
        Span<int> hist = stackalloc int[256];

        // 1. Compute clipped and normalized CDF LUT for each tile
        for (int ty = 0; ty < gy; ty++)
        {
            int y0 = (ty * h) / gy;
            int y1 = ((ty + 1) * h) / gy;
            for (int tx = 0; tx < gx; tx++)
            {
                int x0 = (tx * w) / gx;
                int x1 = ((tx + 1) * w) / gx;
                int tilePixels = Math.Max(1, (x1 - x0) * (y1 - y0));

                hist.Clear();
                for (int y = y0; y < y1; y++)
                {
                    ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
                    for (int x = x0; x < x1; x++)
                        hist[sRow[x]]++;
                }

                // Clip & redistribute excess counts uniformly
                if (clipLimit > 0f)
                {
                    int limit = Math.Max(1, (int)MathF.Round(clipLimit * tilePixels / 256f));
                    int excess = 0;
                    for (int i = 0; i < 256; i++)
                    {
                        if (hist[i] > limit)
                        {
                            excess += hist[i] - limit;
                            hist[i] = limit;
                        }
                    }

                    int stepAdd = excess / 256;
                    int remainder = excess % 256;
                    for (int i = 0; i < 256; i++)
                        hist[i] += stepAdd + (i < remainder ? 1 : 0);
                }

                Span<byte> lut = luts.Slice((ty * gx + tx) * 256, 256);
                int cdf = 0;
                for (int i = 0; i < 256; i++)
                {
                    cdf += hist[i];
                    int v = (int)Math.Round(((double)cdf / tilePixels) * 255.0);
                    lut[i] = (byte)Math.Clamp(v, 0, 255);
                }
            }
        }

        // 2. Bilinear interpolation across neighboring tile centers
        float tileW = (float)w / gx;
        float tileH = (float)h / gy;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);

            float tyPos = (y + 0.5f) / tileH - 0.5f;
            int ty0 = Math.Clamp((int)MathF.Floor(tyPos), 0, gy - 1);
            int ty1 = Math.Min(ty0 + 1, gy - 1);
            float wy = Math.Clamp(tyPos - ty0, 0f, 1f);

            for (int x = 0; x < w; x++)
            {
                float txPos = (x + 0.5f) / tileW - 0.5f;
                int tx0 = Math.Clamp((int)MathF.Floor(txPos), 0, gx - 1);
                int tx1 = Math.Min(tx0 + 1, gx - 1);
                float wx = Math.Clamp(txPos - tx0, 0f, 1f);

                byte val = sRow[x];
                byte c00 = luts[(ty0 * gx + tx0) * 256 + val];
                byte c10 = luts[(ty0 * gx + tx1) * 256 + val];
                byte c01 = luts[(ty1 * gx + tx0) * 256 + val];
                byte c11 = luts[(ty1 * gx + tx1) * 256 + val];

                float top = c00 + (c10 - c00) * wx;
                float bot = c01 + (c11 - c01) * wx;
                dRow[x] = (byte)Math.Clamp((int)MathF.Round(top + (bot - top) * wy), 0, 255);
            }
        }
    }

    /// <summary>
    /// Applies luminance-preserving CLAHE to an <see cref="Rgb24"/> image by scaling RGB channels proportionally.
    /// </summary>
    public static void Clahe(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        float clipLimit = 2.5f,
        int tilesX = 8,
        int tilesY = 8)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var graySrc = new ImageBuffer<Gray8>(w, h);
        using var grayDst = new ImageBuffer<Gray8>(w, h);
        Color.ColorConverter.Rgb24ToGray8(src, graySrc.AsView());
        Clahe(graySrc.AsReadOnlyView(), grayDst.AsView(), clipLimit, tilesX, tilesY);

        ReadOnlyImageView<Gray8> gs = graySrc.AsReadOnlyView();
        ReadOnlyImageView<Gray8> gd = grayDst.AsReadOnlyView();

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> sRow = src.GetRow(y);
            ReadOnlySpan<byte> oldY = gs.GetRowBytes(y);
            ReadOnlySpan<byte> newY = gd.GetRowBytes(y);
            Span<Rgb24> dRow = dst.GetRow(y);

            for (int x = 0; x < w; x++)
            {
                byte oy = oldY[x];
                byte ny = newY[x];
                if (oy == 0)
                {
                    dRow[x] = new Rgb24(ny, ny, ny);
                }
                else
                {
                    float scale = (float)ny / oy;
                    dRow[x] = new Rgb24(
                        (byte)Math.Clamp((int)MathF.Round(sRow[x].R * scale), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(sRow[x].G * scale), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(sRow[x].B * scale), 0, 255));
                }
            }
        }
    }
}
