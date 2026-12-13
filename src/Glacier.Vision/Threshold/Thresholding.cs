using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;
using Glacier.Vision.Filters;

namespace Glacier.Vision.Threshold;

/// <summary>
/// Thresholding modes for grayscale binarization and clamping.
/// </summary>
public enum ThresholdMode : byte
{
    Binary = 0,
    BinaryInv = 1,
    Trunc = 2,
    ToZero = 3,
    ToZeroInv = 4
}

/// <summary>
/// SIMD-accelerated global and adaptive image thresholding (Binary, Otsu, Adaptive Mean, Adaptive Gaussian).
/// </summary>
public static class Thresholding
{
    /// <summary>
    /// Applies global thresholding to a <see cref="Gray8"/> image using SIMD comparisons.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Binary(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        byte threshold,
        byte maxValue = 255,
        ThresholdMode mode = ThresholdMode.Binary)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);

            if (mode is ThresholdMode.Binary or ThresholdMode.BinaryInv)
            {
                byte hiVal = mode == ThresholdMode.Binary ? maxValue : (byte)0;
                byte loVal = mode == ThresholdMode.Binary ? (byte)0 : maxValue;

                fixed (byte* pSrc = sRow)
                fixed (byte* pDst = dRow)
                {
                    int x = 0;
                    if (Vector512.IsHardwareAccelerated)
                    {
                        Vector512<byte> vThresh = Vector512.Create(threshold);
                        Vector512<byte> vHi = Vector512.Create(hiVal);
                        Vector512<byte> vLo = Vector512.Create(loVal);
                        for (; x + 64 <= w; x += 64)
                        {
                            Vector512<byte> v = Unsafe.ReadUnaligned<Vector512<byte>>(pSrc + x);
                            Vector512<byte> mask = Vector512.GreaterThan(v, vThresh);
                            Vector512<byte> res = Vector512.ConditionalSelect(mask, vHi, vLo);
                            Unsafe.WriteUnaligned(pDst + x, res);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated)
                    {
                        Vector256<byte> vThresh = Vector256.Create(threshold);
                        Vector256<byte> vHi = Vector256.Create(hiVal);
                        Vector256<byte> vLo = Vector256.Create(loVal);
                        for (; x + 32 <= w; x += 32)
                        {
                            Vector256<byte> v = Unsafe.ReadUnaligned<Vector256<byte>>(pSrc + x);
                            Vector256<byte> mask = Vector256.GreaterThan(v, vThresh);
                            Vector256<byte> res = Vector256.ConditionalSelect(mask, vHi, vLo);
                            Unsafe.WriteUnaligned(pDst + x, res);
                        }
                    }
                    if (Vector128.IsHardwareAccelerated)
                    {
                        Vector128<byte> vThresh = Vector128.Create(threshold);
                        Vector128<byte> vHi = Vector128.Create(hiVal);
                        Vector128<byte> vLo = Vector128.Create(loVal);
                        for (; x + 16 <= w; x += 16)
                        {
                            Vector128<byte> v = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x);
                            Vector128<byte> mask = Vector128.GreaterThan(v, vThresh);
                            Vector128<byte> res = Vector128.ConditionalSelect(mask, vHi, vLo);
                            Unsafe.WriteUnaligned(pDst + x, res);
                        }
                    }
                    for (; x < w; x++)
                        pDst[x] = pSrc[x] > threshold ? hiVal : loVal;
                }
                continue;
            }

            for (int x = 0; x < w; x++)
            {
                byte v = sRow[x];
                dRow[x] = mode switch
                {
                    ThresholdMode.Trunc => v > threshold ? threshold : v,
                    ThresholdMode.ToZero => v > threshold ? v : (byte)0,
                    ThresholdMode.ToZeroInv => v > threshold ? (byte)0 : v,
                    _ => v > threshold ? maxValue : (byte)0
                };
            }
        }
    }

    /// <summary>
    /// Computes the optimal Otsu threshold maximizing inter-class variance.
    /// </summary>
    public static byte ComputeOtsuThreshold(ReadOnlyImageView<Gray8> src)
    {
        if (src.IsEmpty) return 0;

        Span<int> hist = stackalloc int[256];
        hist.Clear();
        int total = src.Width * src.Height;

        for (int y = 0; y < src.Height; y++)
        {
            ReadOnlySpan<byte> row = src.GetRowBytes(y);
            for (int x = 0; x < row.Length; x++)
                hist[row[x]]++;
        }

        double totalSum = 0;
        for (int i = 0; i < 256; i++)
            totalSum += (double)i * hist[i];

        double sumB = 0;
        int wB = 0;
        double maxVariance = -1.0;
        byte bestThreshold = 0;

        for (int t = 0; t < 256; t++)
        {
            wB += hist[t];
            if (wB == 0) continue;

            int wF = total - wB;
            if (wF == 0) break;

            sumB += (double)t * hist[t];
            double mB = sumB / wB;
            double mF = (totalSum - sumB) / wF;
            double diff = mB - mF;
            double betweenVar = (double)wB * wF * diff * diff;

            if (betweenVar > maxVariance)
            {
                maxVariance = betweenVar;
                bestThreshold = (byte)t;
            }
        }

        return bestThreshold;
    }

    /// <summary>
    /// Computes Otsu's threshold and applies binary thresholding in one call, returning the chosen threshold.
    /// </summary>
    public static byte Otsu(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, byte maxValue = 255, bool invert = false)
    {
        VisionValidation.EnsureSameSize(src, dst);
        byte t = ComputeOtsuThreshold(src);
        Binary(src, dst, t, maxValue, invert ? ThresholdMode.BinaryInv : ThresholdMode.Binary);
        return t;
    }

    /// <summary>
    /// Applies adaptive local mean thresholding: pixel > (localMean - c).
    /// </summary>
    public static void AdaptiveMean(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        int blockSize = 11,
        float c = 2f,
        byte maxValue = 255,
        bool invert = false)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (blockSize < 3 || (blockSize & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), "Block size must be an odd integer >= 3.");
        if (src.IsEmpty) return;

        using var meanPool = new PooledScratch<byte>(src.Width * src.Height);
        var meanView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(meanPool.Span), src.Width, src.Height, src.Width);
        ImageFilters.BoxBlur(src, meanView, blockSize / 2);
        ApplyAdaptiveCompare(src, meanView.AsReadOnly(), dst, c, maxValue, invert);
    }

    /// <summary>
    /// Applies adaptive local Gaussian-weighted thresholding: pixel > (localGaussianMean - c).
    /// </summary>
    public static void AdaptiveGaussian(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        int blockSize = 11,
        float c = 2f,
        byte maxValue = 255,
        bool invert = false)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (blockSize < 3 || (blockSize & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), "Block size must be an odd integer >= 3.");
        if (src.IsEmpty) return;

        int radius = blockSize / 2;
        float sigma = MathF.Max(0.8f, 0.3f * ((blockSize - 1) * 0.5f - 1f) + 0.8f);
        using var gaussPool = new PooledScratch<byte>(src.Width * src.Height);
        var gaussView = new ImageView<Gray8>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Gray8>(gaussPool.Span), src.Width, src.Height, src.Width);
        ImageFilters.GaussianBlur(src, gaussView, sigma, radius);
        ApplyAdaptiveCompare(src, gaussView.AsReadOnly(), dst, c, maxValue, invert);
    }

    private static void ApplyAdaptiveCompare(
        ReadOnlyImageView<Gray8> src,
        ReadOnlyImageView<Gray8> localMean,
        ImageView<Gray8> dst,
        float c,
        byte maxValue,
        bool invert)
    {
        int w = src.Width;
        int h = src.Height;
        int cInt = (int)MathF.Round(c);
        byte hiVal = invert ? (byte)0 : maxValue;
        byte loVal = invert ? maxValue : (byte)0;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            ReadOnlySpan<byte> mRow = localMean.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < w; x++)
            {
                int thresh = mRow[x] - cInt;
                dRow[x] = sRow[x] > thresh ? hiVal : loVal;
            }
        }
    }
}
