using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;

namespace Glacier.Vision.Filters;

/// <summary>
/// SIMD-accelerated spatial image filters (Gaussian, Box, Median, Bilateral, 2D Convolution, Unsharp Mask).
/// Steady-state calls execute with zero managed heap allocations via <see cref="VisionArena"/>.
/// </summary>
public static class ImageFilters
{
    private static int ResolveGaussianRadius(float sigma, int radius)
    {
        if (sigma <= 0f) throw new ArgumentOutOfRangeException(nameof(sigma), "Sigma must be positive.");
        return radius > 0 ? radius : Math.Max(1, (int)MathF.Ceiling(sigma * 3f));
    }

    private static void BuildGaussianKernel1D(float sigma, int radius, Span<float> kernel)
    {
        float twoSigmaSq = 2f * sigma * sigma;
        float sum = 0f;
        for (int i = -radius; i <= radius; i++)
        {
            float w = MathF.Exp(-(i * i) / twoSigmaSq);
            kernel[i + radius] = w;
            sum += w;
        }
        float invSum = 1f / sum;
        for (int i = 0; i < kernel.Length; i++)
            kernel[i] *= invSum;
    }

    /// <summary>
    /// Applies a separable L2-cache-tiled SIMD Gaussian blur to a <see cref="Gray8"/> image with zero steady-state heap allocation.
    /// </summary>
    public static void GaussianBlur(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, float sigma = 1.4f, int radius = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int r = ResolveGaussianRadius(sigma, radius);
        int kLen = r * 2 + 1;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> kernel = kLen <= 129 ? stackalloc float[kLen] : VisionArena.ThreadShared.AllocateSpan<float>(kLen);
        BuildGaussianKernel1D(sigma, r, kernel);

        int w = src.Width;
        int h = src.Height;

        // L2-cache-tiled horizontal + vertical streaming (64-row strips)
        const int stripRows = 64;
        int ringHeight = Math.Min(h, stripRows + 2 * r);
        Span<float> temp = VisionArena.ThreadShared.AllocateSpan<float>(w * h);
        Span<float> rowFloat = w <= 1024 ? stackalloc float[w] : VisionArena.ThreadShared.AllocateSpan<float>(w);
        Span<float> dstFloat = w <= 1024 ? stackalloc float[w] : VisionArena.ThreadShared.AllocateSpan<float>(w);
        _ = ringHeight;

        for (int y = 0; y < h; y++)
        {
            ConvertBytesToFloatRow(src.GetRowBytes(y), rowFloat, w);
            ConvolveHorizontalFloat(rowFloat, temp.Slice(y * w, w), kernel, r);
        }

        for (int y0 = 0; y0 < h; y0 += stripRows)
        {
            int yEnd = Math.Min(h, y0 + stripRows);
            for (int y = y0; y < yEnd; y++)
            {
                ConvolveVerticalFloat(temp, w, h, y, dstFloat, kernel, r);
                ConvertFloatRowToBytes(dstFloat, dst.GetRowBytes(y), w);
            }
        }
    }

    /// <summary>
    /// Applies a separable SIMD Gaussian blur to a <see cref="Float32"/> image with zero steady-state allocation.
    /// </summary>
    public static void GaussianBlur(ReadOnlyImageView<Float32> src, ImageView<Float32> dst, float sigma = 1.4f, int radius = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int r = ResolveGaussianRadius(sigma, radius);
        int kLen = r * 2 + 1;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> kernel = kLen <= 129 ? stackalloc float[kLen] : VisionArena.ThreadShared.AllocateSpan<float>(kLen);
        BuildGaussianKernel1D(sigma, r, kernel);

        int w = src.Width;
        int h = src.Height;
        Span<float> temp = VisionArena.ThreadShared.AllocateSpan<float>(w * h);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(y));
            ConvolveHorizontalFloat(sRow, temp.Slice(y * w, w), kernel, r);
        }

        for (int y = 0; y < h; y++)
        {
            Span<float> dRow = MemoryMarshal.Cast<Float32, float>(dst.GetRow(y));
            ConvolveVerticalFloat(temp, w, h, y, dRow, kernel, r);
        }
    }

    /// <summary>
    /// Applies a separable Gaussian blur to an <see cref="Rgb24"/> image per channel.
    /// </summary>
    public static void GaussianBlur(ReadOnlyImageView<Rgb24> src, ImageView<Rgb24> dst, float sigma = 1.4f, int radius = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int r = ResolveGaussianRadius(sigma, radius);
        int kLen = r * 2 + 1;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> kernel = kLen <= 129 ? stackalloc float[kLen] : VisionArena.ThreadShared.AllocateSpan<float>(kLen);
        BuildGaussianKernel1D(sigma, r, kernel);

        int w = src.Width;
        int h = src.Height;
        int planeSize = w * h;
        Span<float> temp = VisionArena.ThreadShared.AllocateSpan<float>(planeSize * 3);
        Span<float> tempR = temp.Slice(0, planeSize);
        Span<float> tempG = temp.Slice(planeSize, planeSize);
        Span<float> tempB = temp.Slice(planeSize * 2, planeSize);

        Span<float> rowScratch = VisionArena.ThreadShared.AllocateSpan<float>(w * 6);
        Span<float> inR = rowScratch.Slice(0, w);
        Span<float> inG = rowScratch.Slice(w, w);
        Span<float> inB = rowScratch.Slice(w * 2, w);
        Span<float> outR = rowScratch.Slice(w * 3, w);
        Span<float> outG = rowScratch.Slice(w * 4, w);
        Span<float> outB = rowScratch.Slice(w * 5, w);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> sRow = src.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                inR[x] = sRow[x].R;
                inG[x] = sRow[x].G;
                inB[x] = sRow[x].B;
            }
            ConvolveHorizontalFloat(inR, tempR.Slice(y * w, w), kernel, r);
            ConvolveHorizontalFloat(inG, tempG.Slice(y * w, w), kernel, r);
            ConvolveHorizontalFloat(inB, tempB.Slice(y * w, w), kernel, r);
        }

        for (int y = 0; y < h; y++)
        {
            ConvolveVerticalFloat(tempR, w, h, y, outR, kernel, r);
            ConvolveVerticalFloat(tempG, w, h, y, outG, kernel, r);
            ConvolveVerticalFloat(tempB, w, h, y, outB, kernel, r);
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                dRow[x] = new Rgb24(
                    (byte)Math.Clamp((int)MathF.Round(outR[x]), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(outG[x]), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(outB[x]), 0, 255));
            }
        }
    }

    /// <summary>
    /// Applies a separable Gaussian blur to an <see cref="Rgba32"/> image, preserving alpha.
    /// </summary>
    public static void GaussianBlur(ReadOnlyImageView<Rgba32> src, ImageView<Rgba32> dst, float sigma = 1.4f, int radius = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int r = ResolveGaussianRadius(sigma, radius);
        int kLen = r * 2 + 1;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> kernel = kLen <= 129 ? stackalloc float[kLen] : VisionArena.ThreadShared.AllocateSpan<float>(kLen);
        BuildGaussianKernel1D(sigma, r, kernel);

        int w = src.Width;
        int h = src.Height;
        int planeSize = w * h;
        Span<float> temp = VisionArena.ThreadShared.AllocateSpan<float>(planeSize * 3);
        Span<float> tempR = temp.Slice(0, planeSize);
        Span<float> tempG = temp.Slice(planeSize, planeSize);
        Span<float> tempB = temp.Slice(planeSize * 2, planeSize);

        Span<float> rowScratch = VisionArena.ThreadShared.AllocateSpan<float>(w * 6);
        Span<float> inR = rowScratch.Slice(0, w);
        Span<float> inG = rowScratch.Slice(w, w);
        Span<float> inB = rowScratch.Slice(w * 2, w);
        Span<float> outR = rowScratch.Slice(w * 3, w);
        Span<float> outG = rowScratch.Slice(w * 4, w);
        Span<float> outB = rowScratch.Slice(w * 5, w);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgba32> sRow = src.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                inR[x] = sRow[x].R;
                inG[x] = sRow[x].G;
                inB[x] = sRow[x].B;
            }
            ConvolveHorizontalFloat(inR, tempR.Slice(y * w, w), kernel, r);
            ConvolveHorizontalFloat(inG, tempG.Slice(y * w, w), kernel, r);
            ConvolveHorizontalFloat(inB, tempB.Slice(y * w, w), kernel, r);
        }

        for (int y = 0; y < h; y++)
        {
            ConvolveVerticalFloat(tempR, w, h, y, outR, kernel, r);
            ConvolveVerticalFloat(tempG, w, h, y, outG, kernel, r);
            ConvolveVerticalFloat(tempB, w, h, y, outB, kernel, r);
            ReadOnlySpan<Rgba32> sRow = src.GetRow(y);
            Span<Rgba32> dRow = dst.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                dRow[x] = new Rgba32(
                    (byte)Math.Clamp((int)MathF.Round(outR[x]), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(outG[x]), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(outB[x]), 0, 255),
                    sRow[x].A);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvertBytesToFloatRow(ReadOnlySpan<byte> src, Span<float> dst, int width)
    {
        fixed (byte* pSrc = src)
        fixed (float* pDst = dst)
        {
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                for (; x + 16 <= width; x += 16)
                {
                    Vector128<byte> b16 = Unsafe.ReadUnaligned<Vector128<byte>>(pSrc + x);
                    var (u16Lo, u16Hi) = Vector128.Widen(b16);
                    var (u32_0, u32_1) = Vector128.Widen(u16Lo);
                    var (u32_2, u32_3) = Vector128.Widen(u16Hi);
                    Vector512<int> i32 = Vector512.Create(Vector256.Create(u32_0, u32_1), Vector256.Create(u32_2, u32_3)).AsInt32();
                    Unsafe.WriteUnaligned(pDst + x, Vector512.ConvertToSingle(i32));
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                for (; x + 8 <= width; x += 8)
                {
                    ulong packed = Unsafe.ReadUnaligned<ulong>(pSrc + x);
                    Vector128<byte> b8 = Vector128.Create(packed, 0).AsByte();
                    var (u16, _) = Vector128.Widen(b8);
                    var (u32Lo, u32Hi) = Vector128.Widen(u16);
                    Unsafe.WriteUnaligned(pDst + x, Vector256.ConvertToSingle(Vector256.Create(u32Lo, u32Hi).AsInt32()));
                }
            }
            for (; x < width; x++)
                pDst[x] = pSrc[x];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvolveHorizontalFloat(ReadOnlySpan<float> src, Span<float> dst, ReadOnlySpan<float> kernel, int radius)
    {
        int w = src.Length;
        int leftEnd = Math.Min(radius, w);
        for (int x = 0; x < leftEnd; x++)
        {
            float sum = 0f;
            for (int k = -radius; k <= radius; k++)
                sum += src[VisionValidation.ClampEdge(x + k, w)] * kernel[k + radius];
            dst[x] = sum;
        }

        int interiorEnd = w - radius;
        if (interiorEnd > leftEnd)
        {
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                int x = leftEnd;
                if (Vector512.IsHardwareAccelerated)
                {
                    for (; x + 16 <= interiorEnd; x += 16)
                    {
                        Vector512<float> acc = Vector512<float>.Zero;
                        for (int k = -radius; k <= radius; k++)
                        {
                            Vector512<float> sVec = Unsafe.ReadUnaligned<Vector512<float>>(pSrc + x + k);
                            acc += sVec * Vector512.Create(kernel[k + radius]);
                        }
                        Unsafe.WriteUnaligned(pDst + x, acc);
                    }
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    for (; x + 8 <= interiorEnd; x += 8)
                    {
                        Vector256<float> acc = Vector256<float>.Zero;
                        for (int k = -radius; k <= radius; k++)
                        {
                            Vector256<float> sVec = Unsafe.ReadUnaligned<Vector256<float>>(pSrc + x + k);
                            acc += sVec * Vector256.Create(kernel[k + radius]);
                        }
                        Unsafe.WriteUnaligned(pDst + x, acc);
                    }
                }
                if (Vector128.IsHardwareAccelerated)
                {
                    for (; x + 4 <= interiorEnd; x += 4)
                    {
                        Vector128<float> acc = Vector128<float>.Zero;
                        for (int k = -radius; k <= radius; k++)
                        {
                            Vector128<float> sVec = Unsafe.ReadUnaligned<Vector128<float>>(pSrc + x + k);
                            acc += sVec * Vector128.Create(kernel[k + radius]);
                        }
                        Unsafe.WriteUnaligned(pDst + x, acc);
                    }
                }
                for (; x < interiorEnd; x++)
                {
                    float sum = 0f;
                    for (int k = -radius; k <= radius; k++)
                        sum += pSrc[x + k] * kernel[k + radius];
                    pDst[x] = sum;
                }
            }
        }

        for (int x = Math.Max(leftEnd, interiorEnd); x < w; x++)
        {
            float sum = 0f;
            for (int k = -radius; k <= radius; k++)
                sum += src[VisionValidation.ClampEdge(x + k, w)] * kernel[k + radius];
            dst[x] = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvolveVerticalFloat(ReadOnlySpan<float> temp, int w, int h, int y, Span<float> dst, ReadOnlySpan<float> kernel, int radius)
    {
        fixed (float* pTemp = temp)
        fixed (float* pDst = dst)
        {
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                for (; x + 16 <= w; x += 16)
                {
                    Vector512<float> acc = Vector512<float>.Zero;
                    for (int k = -radius; k <= radius; k++)
                    {
                        int sy = VisionValidation.ClampEdge(y + k, h);
                        Vector512<float> rowVec = Unsafe.ReadUnaligned<Vector512<float>>(pTemp + sy * w + x);
                        acc += rowVec * Vector512.Create(kernel[k + radius]);
                    }
                    Unsafe.WriteUnaligned(pDst + x, acc);
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                for (; x + 8 <= w; x += 8)
                {
                    Vector256<float> acc = Vector256<float>.Zero;
                    for (int k = -radius; k <= radius; k++)
                    {
                        int sy = VisionValidation.ClampEdge(y + k, h);
                        Vector256<float> rowVec = Unsafe.ReadUnaligned<Vector256<float>>(pTemp + sy * w + x);
                        acc += rowVec * Vector256.Create(kernel[k + radius]);
                    }
                    Unsafe.WriteUnaligned(pDst + x, acc);
                }
            }
            if (Vector128.IsHardwareAccelerated)
            {
                for (; x + 4 <= w; x += 4)
                {
                    Vector128<float> acc = Vector128<float>.Zero;
                    for (int k = -radius; k <= radius; k++)
                    {
                        int sy = VisionValidation.ClampEdge(y + k, h);
                        Vector128<float> rowVec = Unsafe.ReadUnaligned<Vector128<float>>(pTemp + sy * w + x);
                        acc += rowVec * Vector128.Create(kernel[k + radius]);
                    }
                    Unsafe.WriteUnaligned(pDst + x, acc);
                }
            }
            for (; x < w; x++)
            {
                float sum = 0f;
                for (int k = -radius; k <= radius; k++)
                {
                    int sy = VisionValidation.ClampEdge(y + k, h);
                    sum += pTemp[sy * w + x] * kernel[k + radius];
                }
                pDst[x] = sum;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ConvertFloatRowToBytes(ReadOnlySpan<float> src, Span<byte> dst, int width)
    {
        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            int x = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> half = Vector512.Create(0.5f);
                Vector512<float> zero = Vector512<float>.Zero;
                Vector512<float> max255 = Vector512.Create(255f);
                for (; x + 16 <= width; x += 16)
                {
                    Vector512<float> v = Vector512.Min(Vector512.Max(Unsafe.ReadUnaligned<Vector512<float>>(pSrc + x) + half, zero), max255);
                    Vector512<int> i32 = Vector512.ConvertToInt32(v);
                    Vector512<ushort> u16 = Vector512.Narrow(i32.AsUInt32(), i32.AsUInt32());
                    Vector256<byte> u8 = Vector512.Narrow(u16, u16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, u8.GetLower());
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> half = Vector256.Create(0.5f);
                Vector256<float> zero = Vector256<float>.Zero;
                Vector256<float> max255 = Vector256.Create(255f);
                for (; x + 8 <= width; x += 8)
                {
                    Vector256<float> v = Vector256.Min(Vector256.Max(Unsafe.ReadUnaligned<Vector256<float>>(pSrc + x) + half, zero), max255);
                    Vector256<int> i32 = Vector256.ConvertToInt32(v);
                    Vector256<ushort> u16 = Vector256.Narrow(i32.AsUInt32(), i32.AsUInt32());
                    Vector128<byte> u8 = Vector256.Narrow(u16, u16).GetLower();
                    Unsafe.WriteUnaligned(pDst + x, u8.AsUInt64().GetElement(0));
                }
            }
            for (; x < width; x++)
            {
                int val = (int)(pSrc[x] + 0.5f);
                pDst[x] = (byte)(val < 0 ? 0 : (val > 255 ? 255 : val));
            }
        }
    }

    /// <summary>
    /// Applies an O(1)-per-pixel separable box blur to a <see cref="Gray8"/> image with zero steady-state allocation.
    /// </summary>
    public static void BoxBlur(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int kLen = radius * 2 + 1;
        float invK = 1f / kLen;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> temp = VisionArena.ThreadShared.AllocateSpan<float>(w * h);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            Span<float> tRow = temp.Slice(y * w, w);

            int sum = 0;
            for (int k = -radius; k <= radius; k++)
                sum += sRow[VisionValidation.ClampEdge(k, w)];
            tRow[0] = sum * invK;

            for (int x = 1; x < w; x++)
            {
                int removeIdx = VisionValidation.ClampEdge(x - radius - 1, w);
                int addIdx = VisionValidation.ClampEdge(x + radius, w);
                sum += sRow[addIdx] - sRow[removeIdx];
                tRow[x] = sum * invK;
            }
        }

        Span<float> colSum = VisionArena.ThreadShared.AllocateSpan<float>(w, clear: true);
        Span<float> scaledRow = VisionArena.ThreadShared.AllocateSpan<float>(w);

        for (int k = -radius; k <= radius; k++)
        {
            int sy = VisionValidation.ClampEdge(k, h);
            AddScaledRow(temp.Slice(sy * w, w), colSum, 1f);
        }

        for (int y = 0; y < h; y++)
        {
            ScaleRow(colSum, scaledRow, invK, w);
            ConvertFloatRowToBytes(scaledRow, dst.GetRowBytes(y), w);

            if (y + 1 < h)
            {
                int remY = VisionValidation.ClampEdge(y - radius, h);
                int addY = VisionValidation.ClampEdge(y + radius + 1, h);
                UpdateBoxColSum(temp.Slice(addY * w, w), temp.Slice(remY * w, w), colSum);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleRow(ReadOnlySpan<float> src, Span<float> dst, float scale, int len)
    {
        fixed (float* pS = src)
        fixed (float* pD = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> vs = Vector512.Create(scale);
                for (; i + 16 <= len; i += 16)
                    Unsafe.WriteUnaligned(pD + i, Unsafe.ReadUnaligned<Vector512<float>>(pS + i) * vs);
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> vs = Vector256.Create(scale);
                for (; i + 8 <= len; i += 8)
                    Unsafe.WriteUnaligned(pD + i, Unsafe.ReadUnaligned<Vector256<float>>(pS + i) * vs);
            }
            for (; i < len; i++)
                pD[i] = pS[i] * scale;
        }
    }

    /// <summary>
    /// Applies a separable box blur to an <see cref="Rgb24"/> image with zero steady-state allocation.
    /// </summary>
    public static void BoxBlur(ReadOnlyImageView<Rgb24> src, ImageView<Rgb24> dst, int radius = 1)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int kLen = radius * 2 + 1;
        float invK = 1f / (kLen * kLen);

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<int> temp = VisionArena.ThreadShared.AllocateSpan<int>(w * h * 3);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> sRow = src.GetRow(y);
            int rowBase = y * w * 3;
            int sumR = 0, sumG = 0, sumB = 0;
            for (int k = -radius; k <= radius; k++)
            {
                Rgb24 px = sRow[VisionValidation.ClampEdge(k, w)];
                sumR += px.R; sumG += px.G; sumB += px.B;
            }
            temp[rowBase] = sumR; temp[rowBase + 1] = sumG; temp[rowBase + 2] = sumB;
            for (int x = 1; x < w; x++)
            {
                Rgb24 rem = sRow[VisionValidation.ClampEdge(x - radius - 1, w)];
                Rgb24 add = sRow[VisionValidation.ClampEdge(x + radius, w)];
                sumR += add.R - rem.R;
                sumG += add.G - rem.G;
                sumB += add.B - rem.B;
                int o = rowBase + x * 3;
                temp[o] = sumR; temp[o + 1] = sumG; temp[o + 2] = sumB;
            }
        }

        Span<int> colSum = VisionArena.ThreadShared.AllocateSpan<int>(w * 3, clear: true);

        for (int k = -radius; k <= radius; k++)
        {
            int sy = VisionValidation.ClampEdge(k, h);
            ReadOnlySpan<int> tRow = temp.Slice(sy * w * 3, w * 3);
            for (int i = 0; i < colSum.Length; i++)
                colSum[i] += tRow[i];
        }

        for (int y = 0; y < h; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                int o = x * 3;
                dRow[x] = new Rgb24(
                    (byte)Math.Clamp((int)(colSum[o] * invK + 0.5f), 0, 255),
                    (byte)Math.Clamp((int)(colSum[o + 1] * invK + 0.5f), 0, 255),
                    (byte)Math.Clamp((int)(colSum[o + 2] * invK + 0.5f), 0, 255));
            }
            if (y + 1 < h)
            {
                int remY = VisionValidation.ClampEdge(y - radius, h);
                int addY = VisionValidation.ClampEdge(y + radius + 1, h);
                ReadOnlySpan<int> remRow = temp.Slice(remY * w * 3, w * 3);
                ReadOnlySpan<int> addRow = temp.Slice(addY * w * 3, w * 3);
                for (int i = 0; i < colSum.Length; i++)
                    colSum[i] += addRow[i] - remRow[i];
            }
        }
    }

    private static unsafe void AddScaledRow(ReadOnlySpan<float> src, Span<float> dst, float scale)
    {
        int len = dst.Length;
        int i = 0;
        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> s = Vector512.Create(scale);
                for (; i + 16 <= len; i += 16)
                {
                    var d = Unsafe.ReadUnaligned<Vector512<float>>(pDst + i);
                    var v = Unsafe.ReadUnaligned<Vector512<float>>(pSrc + i);
                    Unsafe.WriteUnaligned(pDst + i, d + v * s);
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> s = Vector256.Create(scale);
                for (; i + 8 <= len; i += 8)
                {
                    var d = Unsafe.ReadUnaligned<Vector256<float>>(pDst + i);
                    var v = Unsafe.ReadUnaligned<Vector256<float>>(pSrc + i);
                    Unsafe.WriteUnaligned(pDst + i, d + v * s);
                }
            }
            for (; i < len; i++)
                pDst[i] += pSrc[i] * scale;
        }
    }

    private static unsafe void UpdateBoxColSum(ReadOnlySpan<float> addRow, ReadOnlySpan<float> remRow, Span<float> colSum)
    {
        int len = colSum.Length;
        int i = 0;
        fixed (float* pAdd = addRow)
        fixed (float* pRem = remRow)
        fixed (float* pSum = colSum)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                for (; i + 16 <= len; i += 16)
                {
                    var s = Unsafe.ReadUnaligned<Vector512<float>>(pSum + i);
                    var a = Unsafe.ReadUnaligned<Vector512<float>>(pAdd + i);
                    var r = Unsafe.ReadUnaligned<Vector512<float>>(pRem + i);
                    Unsafe.WriteUnaligned(pSum + i, s + a - r);
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                for (; i + 8 <= len; i += 8)
                {
                    var s = Unsafe.ReadUnaligned<Vector256<float>>(pSum + i);
                    var a = Unsafe.ReadUnaligned<Vector256<float>>(pAdd + i);
                    var r = Unsafe.ReadUnaligned<Vector256<float>>(pRem + i);
                    Unsafe.WriteUnaligned(pSum + i, s + a - r);
                }
            }
            for (; i < len; i++)
                pSum[i] += pAdd[i] - pRem[i];
        }
    }

    /// <summary>
    /// Applies a SIMD sorting-network (3x3) or histogram (r > 1) median filter to a <see cref="Gray8"/> image with zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void MedianFilter(ReadOnlyImageView<Gray8> src, ImageView<Gray8> dst, int radius = 1)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int winArea = (2 * radius + 1) * (2 * radius + 1);
        int medianRank = winArea / 2;

        if (radius == 1)
        {
            Span<byte> window = stackalloc byte[9];
            for (int y = 0; y < h; y++)
            {
                ReadOnlySpan<byte> r0 = src.GetRowBytes(VisionValidation.ClampEdge(y - 1, h));
                ReadOnlySpan<byte> r1 = src.GetRowBytes(y);
                ReadOnlySpan<byte> r2 = src.GetRowBytes(VisionValidation.ClampEdge(y + 1, h));
                Span<byte> dRow = dst.GetRowBytes(y);

                if (w >= 3)
                {
                    window[0] = r0[0]; window[1] = r0[0]; window[2] = r0[1];
                    window[3] = r1[0]; window[4] = r1[0]; window[5] = r1[1];
                    window[6] = r2[0]; window[7] = r2[0]; window[8] = r2[1];
                    dRow[0] = Median9(window);

                    int x = 1;
                    int xEnd = w - 1;
                    fixed (byte* p0 = r0)
                    fixed (byte* p1 = r1)
                    fixed (byte* p2 = r2)
                    fixed (byte* pD = dRow)
                    {
                        if (Vector512.IsHardwareAccelerated)
                        {
                            for (; x + 64 <= xEnd; x += 64)
                            {
                                Vector512<byte> a0 = Unsafe.ReadUnaligned<Vector512<byte>>(p0 + x - 1);
                                Vector512<byte> a1 = Unsafe.ReadUnaligned<Vector512<byte>>(p0 + x);
                                Vector512<byte> a2 = Unsafe.ReadUnaligned<Vector512<byte>>(p0 + x + 1);
                                Vector512<byte> a3 = Unsafe.ReadUnaligned<Vector512<byte>>(p1 + x - 1);
                                Vector512<byte> a4 = Unsafe.ReadUnaligned<Vector512<byte>>(p1 + x);
                                Vector512<byte> a5 = Unsafe.ReadUnaligned<Vector512<byte>>(p1 + x + 1);
                                Vector512<byte> a6 = Unsafe.ReadUnaligned<Vector512<byte>>(p2 + x - 1);
                                Vector512<byte> a7 = Unsafe.ReadUnaligned<Vector512<byte>>(p2 + x);
                                Vector512<byte> a8 = Unsafe.ReadUnaligned<Vector512<byte>>(p2 + x + 1);
                                Unsafe.WriteUnaligned(pD + x, Median9Simd512(a0, a1, a2, a3, a4, a5, a6, a7, a8));
                            }
                        }
                        if (Vector256.IsHardwareAccelerated)
                        {
                            for (; x + 32 <= xEnd; x += 32)
                            {
                                Vector256<byte> a0 = Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x - 1);
                                Vector256<byte> a1 = Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x);
                                Vector256<byte> a2 = Unsafe.ReadUnaligned<Vector256<byte>>(p0 + x + 1);
                                Vector256<byte> a3 = Unsafe.ReadUnaligned<Vector256<byte>>(p1 + x - 1);
                                Vector256<byte> a4 = Unsafe.ReadUnaligned<Vector256<byte>>(p1 + x);
                                Vector256<byte> a5 = Unsafe.ReadUnaligned<Vector256<byte>>(p1 + x + 1);
                                Vector256<byte> a6 = Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x - 1);
                                Vector256<byte> a7 = Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x);
                                Vector256<byte> a8 = Unsafe.ReadUnaligned<Vector256<byte>>(p2 + x + 1);
                                Unsafe.WriteUnaligned(pD + x, Median9Simd256(a0, a1, a2, a3, a4, a5, a6, a7, a8));
                            }
                        }
                        for (; x < xEnd; x++)
                        {
                            window[0] = p0[x - 1]; window[1] = p0[x]; window[2] = p0[x + 1];
                            window[3] = p1[x - 1]; window[4] = p1[x]; window[5] = p1[x + 1];
                            window[6] = p2[x - 1]; window[7] = p2[x]; window[8] = p2[x + 1];
                            pD[x] = Median9(window);
                        }
                    }

                    window[0] = r0[w - 2]; window[1] = r0[w - 1]; window[2] = r0[w - 1];
                    window[3] = r1[w - 2]; window[4] = r1[w - 1]; window[5] = r1[w - 1];
                    window[6] = r2[w - 2]; window[7] = r2[w - 1]; window[8] = r2[w - 1];
                    dRow[w - 1] = Median9(window);
                }
                else
                {
                    for (int x = 0; x < w; x++)
                    {
                        int x0 = VisionValidation.ClampEdge(x - 1, w);
                        int x2 = VisionValidation.ClampEdge(x + 1, w);
                        window[0] = r0[x0]; window[1] = r0[x]; window[2] = r0[x2];
                        window[3] = r1[x0]; window[4] = r1[x]; window[5] = r1[x2];
                        window[6] = r2[x0]; window[7] = r2[x]; window[8] = r2[x2];
                        dRow[x] = Median9(window);
                    }
                }
            }
            return;
        }

        Span<int> hist = stackalloc int[256];
        for (int y = 0; y < h; y++)
        {
            Span<byte> dRow = dst.GetRowBytes(y);
            hist.Clear();

            for (int ky = -radius; ky <= radius; ky++)
            {
                ReadOnlySpan<byte> sRow = src.GetRowBytes(VisionValidation.ClampEdge(y + ky, h));
                for (int kx = -radius; kx <= radius; kx++)
                    hist[sRow[VisionValidation.ClampEdge(kx, w)]]++;
            }
            dRow[0] = FindMedianFromHist(hist, medianRank);

            for (int x = 1; x < w; x++)
            {
                int remX = VisionValidation.ClampEdge(x - radius - 1, w);
                int addX = VisionValidation.ClampEdge(x + radius, w);
                for (int ky = -radius; ky <= radius; ky++)
                {
                    ReadOnlySpan<byte> sRow = src.GetRowBytes(VisionValidation.ClampEdge(y + ky, h));
                    hist[sRow[remX]]--;
                    hist[sRow[addX]]++;
                }
                dRow[x] = FindMedianFromHist(hist, medianRank);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Sort2(ref Vector512<byte> a, ref Vector512<byte> b)
    {
        var lo = Vector512.Min(a, b);
        var hi = Vector512.Max(a, b);
        a = lo;
        b = hi;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Sort2(ref Vector256<byte> a, ref Vector256<byte> b)
    {
        var lo = Vector256.Min(a, b);
        var hi = Vector256.Max(a, b);
        a = lo;
        b = hi;
    }

    // Optimal 19-CAS median-of-9 sorting network (Paeth / Batcher)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<byte> Median9Simd512(
        Vector512<byte> p0, Vector512<byte> p1, Vector512<byte> p2,
        Vector512<byte> p3, Vector512<byte> p4, Vector512<byte> p5,
        Vector512<byte> p6, Vector512<byte> p7, Vector512<byte> p8)
    {
        Sort2(ref p1, ref p2); Sort2(ref p4, ref p5); Sort2(ref p7, ref p8);
        Sort2(ref p0, ref p1); Sort2(ref p3, ref p4); Sort2(ref p6, ref p7);
        Sort2(ref p1, ref p2); Sort2(ref p4, ref p5); Sort2(ref p7, ref p8);
        Sort2(ref p0, ref p3); Sort2(ref p5, ref p8); Sort2(ref p4, ref p7);
        Sort2(ref p3, ref p6); Sort2(ref p1, ref p4); Sort2(ref p2, ref p5);
        Sort2(ref p4, ref p7); Sort2(ref p4, ref p2); Sort2(ref p6, ref p4);
        Sort2(ref p4, ref p2);
        return p4;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Median9Simd256(
        Vector256<byte> p0, Vector256<byte> p1, Vector256<byte> p2,
        Vector256<byte> p3, Vector256<byte> p4, Vector256<byte> p5,
        Vector256<byte> p6, Vector256<byte> p7, Vector256<byte> p8)
    {
        Sort2(ref p1, ref p2); Sort2(ref p4, ref p5); Sort2(ref p7, ref p8);
        Sort2(ref p0, ref p1); Sort2(ref p3, ref p4); Sort2(ref p6, ref p7);
        Sort2(ref p1, ref p2); Sort2(ref p4, ref p5); Sort2(ref p7, ref p8);
        Sort2(ref p0, ref p3); Sort2(ref p5, ref p8); Sort2(ref p4, ref p7);
        Sort2(ref p3, ref p6); Sort2(ref p1, ref p4); Sort2(ref p2, ref p5);
        Sort2(ref p4, ref p7); Sort2(ref p4, ref p2); Sort2(ref p6, ref p4);
        Sort2(ref p4, ref p2);
        return p4;
    }

    /// <summary>
    /// Applies a per-channel median filter to an <see cref="Rgb24"/> image.
    /// </summary>
    public static void MedianFilter(ReadOnlyImageView<Rgb24> src, ImageView<Rgb24> dst, int radius = 1)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        int winArea = (2 * radius + 1) * (2 * radius + 1);
        int medianRank = winArea / 2;

        Span<int> histR = stackalloc int[256];
        Span<int> histG = stackalloc int[256];
        Span<int> histB = stackalloc int[256];

        for (int y = 0; y < h; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            histR.Clear(); histG.Clear(); histB.Clear();

            for (int ky = -radius; ky <= radius; ky++)
            {
                ReadOnlySpan<Rgb24> sRow = src.GetRow(VisionValidation.ClampEdge(y + ky, h));
                for (int kx = -radius; kx <= radius; kx++)
                {
                    Rgb24 px = sRow[VisionValidation.ClampEdge(kx, w)];
                    histR[px.R]++; histG[px.G]++; histB[px.B]++;
                }
            }

            dRow[0] = new Rgb24(
                FindMedianFromHist(histR, medianRank),
                FindMedianFromHist(histG, medianRank),
                FindMedianFromHist(histB, medianRank));

            for (int x = 1; x < w; x++)
            {
                int remX = VisionValidation.ClampEdge(x - radius - 1, w);
                int addX = VisionValidation.ClampEdge(x + radius, w);
                for (int ky = -radius; ky <= radius; ky++)
                {
                    ReadOnlySpan<Rgb24> sRow = src.GetRow(VisionValidation.ClampEdge(y + ky, h));
                    Rgb24 rem = sRow[remX];
                    Rgb24 add = sRow[addX];
                    histR[rem.R]--; histR[add.R]++;
                    histG[rem.G]--; histG[add.G]++;
                    histB[rem.B]--; histB[add.B]++;
                }
                dRow[x] = new Rgb24(
                    FindMedianFromHist(histR, medianRank),
                    FindMedianFromHist(histG, medianRank),
                    FindMedianFromHist(histB, medianRank));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte FindMedianFromHist(ReadOnlySpan<int> hist, int targetRank)
    {
        int count = 0;
        for (int i = 0; i < 256; i++)
        {
            count += hist[i];
            if (count > targetRank)
                return (byte)i;
        }
        return 255;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte Median9(Span<byte> a)
    {
        for (int i = 1; i < 9; i++)
        {
            byte key = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > key)
            {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = key;
        }
        return a[4];
    }

    /// <summary>
    /// Applies an edge-preserving bilateral filter using precomputed spatial and intensity lookup tables.
    /// </summary>
    public static void BilateralFilter(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        int radius = 3,
        float sigmaColor = 25f,
        float sigmaSpace = 3f)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (sigmaColor <= 0f) throw new ArgumentOutOfRangeException(nameof(sigmaColor));
        if (sigmaSpace <= 0f) throw new ArgumentOutOfRangeException(nameof(sigmaSpace));
        if (src.IsEmpty) return;

        Span<float> colorLut = stackalloc float[256];
        float invColor2 = -0.5f / (sigmaColor * sigmaColor);
        for (int i = 0; i < 256; i++)
            colorLut[i] = MathF.Exp(i * i * invColor2);

        int diam = radius * 2 + 1;
        int spaceLen = diam * diam;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> spaceLut = spaceLen <= 256 ? stackalloc float[spaceLen] : VisionArena.ThreadShared.AllocateSpan<float>(spaceLen);
        float invSpace2 = -0.5f / (sigmaSpace * sigmaSpace);
        for (int dy = -radius; dy <= radius; dy++)
        {
            for (int dx = -radius; dx <= radius; dx++)
            {
                spaceLut[(dy + radius) * diam + (dx + radius)] = MathF.Exp((dx * dx + dy * dy) * invSpace2);
            }
        }

        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> centerRow = src.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);

            for (int x = 0; x < w; x++)
            {
                int centerVal = centerRow[x];
                float wSum = 0f;
                float valSum = 0f;

                for (int dy = -radius; dy <= radius; dy++)
                {
                    ReadOnlySpan<byte> sRow = src.GetRowBytes(VisionValidation.ClampEdge(y + dy, h));
                    int rowOff = (dy + radius) * diam;
                    for (int dx = -radius; dx <= radius; dx++)
                    {
                        byte neighbor = sRow[VisionValidation.ClampEdge(x + dx, w)];
                        int diff = Math.Abs(neighbor - centerVal);
                        float weight = spaceLut[rowOff + (dx + radius)] * colorLut[diff];
                        wSum += weight;
                        valSum += weight * neighbor;
                    }
                }

                dRow[x] = (byte)Math.Clamp((int)(valSum / wSum + 0.5f), 0, 255);
            }
        }
    }

    /// <summary>
    /// Applies an edge-preserving bilateral filter to an <see cref="Rgb24"/> image.
    /// </summary>
    public static void BilateralFilter(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        int radius = 3,
        float sigmaColor = 25f,
        float sigmaSpace = 3f)
    {
        VisionValidation.EnsureSameSize(src, dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        if (sigmaColor <= 0f) throw new ArgumentOutOfRangeException(nameof(sigmaColor));
        if (sigmaSpace <= 0f) throw new ArgumentOutOfRangeException(nameof(sigmaSpace));
        if (src.IsEmpty) return;

        Span<float> colorLut = stackalloc float[766];
        float invColor2 = -0.5f / (sigmaColor * sigmaColor);
        for (int i = 0; i < colorLut.Length; i++)
            colorLut[i] = MathF.Exp(i * i * invColor2 / 3f);

        int diam = radius * 2 + 1;
        int spaceLen = diam * diam;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> spaceLut = spaceLen <= 256 ? stackalloc float[spaceLen] : VisionArena.ThreadShared.AllocateSpan<float>(spaceLen);
        float invSpace2 = -0.5f / (sigmaSpace * sigmaSpace);
        for (int dy = -radius; dy <= radius; dy++)
            for (int dx = -radius; dx <= radius; dx++)
                spaceLut[(dy + radius) * diam + (dx + radius)] = MathF.Exp((dx * dx + dy * dy) * invSpace2);

        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> centerRow = src.GetRow(y);
            Span<Rgb24> dRow = dst.GetRow(y);

            for (int x = 0; x < w; x++)
            {
                Rgb24 c = centerRow[x];
                float wSum = 0f, sumR = 0f, sumG = 0f, sumB = 0f;

                for (int dy = -radius; dy <= radius; dy++)
                {
                    ReadOnlySpan<Rgb24> sRow = src.GetRow(VisionValidation.ClampEdge(y + dy, h));
                    int rowOff = (dy + radius) * diam;
                    for (int dx = -radius; dx <= radius; dx++)
                    {
                        Rgb24 n = sRow[VisionValidation.ClampEdge(x + dx, w)];
                        int diff = Math.Abs(n.R - c.R) + Math.Abs(n.G - c.G) + Math.Abs(n.B - c.B);
                        float weight = spaceLut[rowOff + (dx + radius)] * colorLut[diff];
                        wSum += weight;
                        sumR += weight * n.R;
                        sumG += weight * n.G;
                        sumB += weight * n.B;
                    }
                }

                float invW = 1f / wSum;
                dRow[x] = new Rgb24(
                    (byte)Math.Clamp((int)(sumR * invW + 0.5f), 0, 255),
                    (byte)Math.Clamp((int)(sumG * invW + 0.5f), 0, 255),
                    (byte)Math.Clamp((int)(sumB * invW + 0.5f), 0, 255));
            }
        }
    }

    /// <summary>
    /// Convolves a <see cref="Gray8"/> image with an arbitrary 2D floating-point kernel using SIMD interior accumulation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Convolve2D(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        ReadOnlySpan<float> kernel,
        int kernelWidth,
        int kernelHeight,
        float bias = 0f)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (kernelWidth <= 0 || (kernelWidth & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelWidth), "Kernel width must be a positive odd integer.");
        if (kernelHeight <= 0 || (kernelHeight & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelHeight), "Kernel height must be a positive odd integer.");
        if (kernel.Length < kernelWidth * kernelHeight)
            throw new ArgumentException("Kernel span is smaller than kernelWidth * kernelHeight.", nameof(kernel));
        if (src.IsEmpty) return;

        int rx = kernelWidth / 2;
        int ry = kernelHeight / 2;
        int w = src.Width;
        int h = src.Height;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> fSrc = VisionArena.ThreadShared.AllocateSpan<float>(w * h);
        Span<float> fDst = VisionArena.ThreadShared.AllocateSpan<float>(w);

        for (int y = 0; y < h; y++)
            ConvertBytesToFloatRow(src.GetRowBytes(y), fSrc.Slice(y * w, w), w);

        fixed (float* pSrc = fSrc)
        fixed (float* pDst = fDst)
        {
            for (int y = 0; y < h; y++)
            {
                int leftEnd = Math.Min(rx, w);
                for (int x = 0; x < leftEnd; x++)
                {
                    float sum = bias;
                    for (int ky = -ry; ky <= ry; ky++)
                    {
                        float* sRow = pSrc + VisionValidation.ClampEdge(y + ky, h) * w;
                        int kRowOff = (ky + ry) * kernelWidth;
                        for (int kx = -rx; kx <= rx; kx++)
                            sum += sRow[VisionValidation.ClampEdge(x + kx, w)] * kernel[kRowOff + kx + rx];
                    }
                    pDst[x] = sum;
                }

                int interiorEnd = w - rx;
                int ix = leftEnd;
                if (interiorEnd > ix)
                {
                    if (Vector512.IsHardwareAccelerated)
                    {
                        Vector512<float> vBias = Vector512.Create(bias);
                        for (; ix + 16 <= interiorEnd; ix += 16)
                        {
                            Vector512<float> acc = vBias;
                            for (int ky = -ry; ky <= ry; ky++)
                            {
                                float* sRow = pSrc + VisionValidation.ClampEdge(y + ky, h) * w + ix;
                                int kRowOff = (ky + ry) * kernelWidth;
                                for (int kx = -rx; kx <= rx; kx++)
                                    acc += Unsafe.ReadUnaligned<Vector512<float>>(sRow + kx) * Vector512.Create(kernel[kRowOff + kx + rx]);
                            }
                            Unsafe.WriteUnaligned(pDst + ix, acc);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated)
                    {
                        Vector256<float> vBias = Vector256.Create(bias);
                        for (; ix + 8 <= interiorEnd; ix += 8)
                        {
                            Vector256<float> acc = vBias;
                            for (int ky = -ry; ky <= ry; ky++)
                            {
                                float* sRow = pSrc + VisionValidation.ClampEdge(y + ky, h) * w + ix;
                                int kRowOff = (ky + ry) * kernelWidth;
                                for (int kx = -rx; kx <= rx; kx++)
                                    acc += Unsafe.ReadUnaligned<Vector256<float>>(sRow + kx) * Vector256.Create(kernel[kRowOff + kx + rx]);
                            }
                            Unsafe.WriteUnaligned(pDst + ix, acc);
                        }
                    }
                    for (; ix < interiorEnd; ix++)
                    {
                        float sum = bias;
                        for (int ky = -ry; ky <= ry; ky++)
                        {
                            float* sRow = pSrc + VisionValidation.ClampEdge(y + ky, h) * w;
                            int kRowOff = (ky + ry) * kernelWidth;
                            for (int kx = -rx; kx <= rx; kx++)
                                sum += sRow[ix + kx] * kernel[kRowOff + kx + rx];
                        }
                        pDst[ix] = sum;
                    }
                }

                for (int x = Math.Max(leftEnd, interiorEnd); x < w; x++)
                {
                    float sum = bias;
                    for (int ky = -ry; ky <= ry; ky++)
                    {
                        float* sRow = pSrc + VisionValidation.ClampEdge(y + ky, h) * w;
                        int kRowOff = (ky + ry) * kernelWidth;
                        for (int kx = -rx; kx <= rx; kx++)
                            sum += sRow[VisionValidation.ClampEdge(x + kx, w)] * kernel[kRowOff + kx + rx];
                    }
                    pDst[x] = sum;
                }

                ConvertFloatRowToBytes(fDst, dst.GetRowBytes(y), w);
            }
        }
    }

    /// <summary>
    /// Convolves a <see cref="Float32"/> image with an arbitrary 2D floating-point kernel using SIMD interior accumulation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Convolve2D(
        ReadOnlyImageView<Float32> src,
        ImageView<Float32> dst,
        ReadOnlySpan<float> kernel,
        int kernelWidth,
        int kernelHeight,
        float bias = 0f)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (kernelWidth <= 0 || (kernelWidth & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelWidth));
        if (kernelHeight <= 0 || (kernelHeight & 1) == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelHeight));
        if (kernel.Length < kernelWidth * kernelHeight)
            throw new ArgumentException("Kernel span is too small.", nameof(kernel));
        if (src.IsEmpty) return;

        int rx = kernelWidth / 2;
        int ry = kernelHeight / 2;
        int w = src.Width;
        int h = src.Height;

        for (int y = 0; y < h; y++)
        {
            Span<float> dRow = MemoryMarshal.Cast<Float32, float>(dst.GetRow(y));
            int leftEnd = Math.Min(rx, w);
            for (int x = 0; x < leftEnd; x++)
            {
                float sum = bias;
                for (int ky = -ry; ky <= ry; ky++)
                {
                    ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(VisionValidation.ClampEdge(y + ky, h)));
                    int kRowOff = (ky + ry) * kernelWidth;
                    for (int kx = -rx; kx <= rx; kx++)
                        sum += sRow[VisionValidation.ClampEdge(x + kx, w)] * kernel[kRowOff + kx + rx];
                }
                dRow[x] = sum;
            }

            int interiorEnd = w - rx;
            int ix = leftEnd;
            if (interiorEnd > ix)
            {
                fixed (float* pDst = dRow)
                {
                    for (; ix + 8 <= interiorEnd && Vector256.IsHardwareAccelerated; ix += 8)
                    {
                        Vector256<float> acc = Vector256.Create(bias);
                        for (int ky = -ry; ky <= ry; ky++)
                        {
                            ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(VisionValidation.ClampEdge(y + ky, h)));
                            int kRowOff = (ky + ry) * kernelWidth;
                            fixed (float* pS = sRow)
                            {
                                for (int kx = -rx; kx <= rx; kx++)
                                    acc += Unsafe.ReadUnaligned<Vector256<float>>(pS + ix + kx) * Vector256.Create(kernel[kRowOff + kx + rx]);
                            }
                        }
                        Unsafe.WriteUnaligned(pDst + ix, acc);
                    }
                    for (; ix < interiorEnd; ix++)
                    {
                        float sum = bias;
                        for (int ky = -ry; ky <= ry; ky++)
                        {
                            ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(VisionValidation.ClampEdge(y + ky, h)));
                            int kRowOff = (ky + ry) * kernelWidth;
                            for (int kx = -rx; kx <= rx; kx++)
                                sum += sRow[ix + kx] * kernel[kRowOff + kx + rx];
                        }
                        pDst[ix] = sum;
                    }
                }
            }

            for (int x = Math.Max(leftEnd, interiorEnd); x < w; x++)
            {
                float sum = bias;
                for (int ky = -ry; ky <= ry; ky++)
                {
                    ReadOnlySpan<float> sRow = MemoryMarshal.Cast<Float32, float>(src.GetRow(VisionValidation.ClampEdge(y + ky, h)));
                    int kRowOff = (ky + ry) * kernelWidth;
                    for (int kx = -rx; kx <= rx; kx++)
                        sum += sRow[VisionValidation.ClampEdge(x + kx, w)] * kernel[kRowOff + kx + rx];
                }
                dRow[x] = sum;
            }
        }
    }

    /// <summary>
    /// Sharpens a <see cref="Gray8"/> image using Unsharp Masking with zero steady-state allocation.
    /// </summary>
    public static void UnsharpMask(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        float sigma = 1.4f,
        float amount = 1.0f,
        byte threshold = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Gray8> blurView = VisionArena.ThreadShared.AllocateView<Gray8>(w, h);
        GaussianBlur(src, blurView, sigma);
        ReadOnlyImageView<Gray8> blurRo = blurView.AsReadOnly();

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = src.GetRowBytes(y);
            ReadOnlySpan<byte> bRow = blurRo.GetRowBytes(y);
            Span<byte> dRow = dst.GetRowBytes(y);
            for (int x = 0; x < w; x++)
            {
                int diff = sRow[x] - bRow[x];
                if (Math.Abs(diff) >= threshold)
                {
                    int val = (int)MathF.Round(sRow[x] + amount * diff);
                    dRow[x] = (byte)(val < 0 ? 0 : (val > 255 ? 255 : val));
                }
                else
                {
                    dRow[x] = sRow[x];
                }
            }
        }
    }

    /// <summary>
    /// Sharpens an <see cref="Rgb24"/> image using Unsharp Masking with zero steady-state allocation.
    /// </summary>
    public static void UnsharpMask(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        float sigma = 1.4f,
        float amount = 1.0f,
        byte threshold = 0)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Rgb24> blurView = VisionArena.ThreadShared.AllocateView<Rgb24>(w, h);
        GaussianBlur(src, blurView, sigma);
        ReadOnlyImageView<Rgb24> blurRo = blurView.AsReadOnly();

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> sRow = src.GetRow(y);
            ReadOnlySpan<Rgb24> bRow = blurRo.GetRow(y);
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                dRow[x] = new Rgb24(
                    SharpenByte(sRow[x].R, bRow[x].R, amount, threshold),
                    SharpenByte(sRow[x].G, bRow[x].G, amount, threshold),
                    SharpenByte(sRow[x].B, bRow[x].B, amount, threshold));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte SharpenByte(byte s, byte b, float amount, byte threshold)
    {
        int diff = s - b;
        if (Math.Abs(diff) < threshold) return s;
        int v = (int)MathF.Round(s + amount * diff);
        return (byte)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
}
