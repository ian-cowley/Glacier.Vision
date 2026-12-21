using Glacier.Tensor.Core;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Vision.Tests;

public sealed class MetalVisionTests
{
    private readonly ITestOutputHelper _output;

    public MetalVisionTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void MetalBackend_OnNonAppleHost_IsIsolatedAndThrowsPlatformNotSupported()
    {
        if (OperatingSystem.IsMacOS())
            return;

        Assert.False(VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Metal));
        Assert.Throws<PlatformNotSupportedException>(() => VisionGpuContext.Create(VisionGpuBackend.Metal));
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_DeviceDiscovery_AndUnsupportedKernelHonesty()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        Assert.True(VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Metal), "Expected Apple Metal backend on macOS.");
        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        Assert.Equal(VisionGpuBackend.Metal, ctx.Backend);
        Assert.True(ctx.DeviceInfo.IsUnifiedMemory);
        Assert.Equal(32, ctx.MetalThreadExecutionWidth);
        Assert.False(string.IsNullOrWhiteSpace(ctx.DeviceName));

        _output.WriteLine($"[METAL] device={ctx.DeviceName}, arch={ctx.Architecture}, warp={ctx.MetalThreadExecutionWidth}, maxWorkingSet={ctx.DeviceInfo.TotalMemoryBytes}");

        using var src = GpuImageBuffer<Gray8>.AllocateImage(ctx, 32, 32, PixelFormat.Gray8);
        using var dst = GpuImageBuffer<Gray8>.AllocateImage(ctx, 32, 32, PixelFormat.Gray8);
        Assert.Throws<NotSupportedException>(() => GpuVisionOps.BoxMorphology(src, dst, radius: 1, dilate: true));
        Assert.Throws<NotSupportedException>(() => GpuVisionOps.BinaryThreshold(src, dst, 128));
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_Rgb24ToGray8_MatchesCpuParity()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        const int w = 192;
        const int h = 144;
        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(w, h);
        using var cpuGray = new ImageBuffer<Gray8>(w, h);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), cpuGray.AsView());

        using var gpuRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, srcRgb);
        using var gpuGray = GpuImageBuffer<Gray8>.AllocateImage(ctx, w, h, PixelFormat.Gray8);
        GpuVisionOps.Rgb24ToGray8(gpuRgb, gpuGray);
        using var gpuGrayHost = gpuGray.ToHostImage();

        (double maxAbsErr, double cosSim) = ComputeImageParity(cpuGray.AsReadOnlyView(), gpuGrayHost.AsReadOnlyView());
        _output.WriteLine($"[PARITY] vision_rgb24_to_gray8: maxAbsErr={maxAbsErr:F4}, cosSim={cosSim:F6}");

        Assert.True(maxAbsErr <= 0.0, $"vision_rgb24_to_gray8 maxAbsErr={maxAbsErr}");
        Assert.True(cosSim >= 0.9999, $"vision_rgb24_to_gray8 cosSim={cosSim}");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_ResizeBilinearU8_MatchesCpuParity()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        const int srcW = 192;
        const int srcH = 144;
        const int dstW = 97;
        const int dstH = 73;

        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(srcW, srcH);
        using var srcGray = new ImageBuffer<Gray8>(srcW, srcH);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), srcGray.AsView());

        using var cpuResized = new ImageBuffer<Gray8>(dstW, dstH);
        ImageGeometry.Resize(srcGray.AsReadOnlyView(), cpuResized.AsView(), InterpolationMode.Bilinear);

        using var gpuSrc = GpuImageBuffer<Gray8>.FromHostImage(ctx, srcGray);
        using var gpuDst = GpuImageBuffer<Gray8>.AllocateImage(ctx, dstW, dstH, PixelFormat.Gray8);
        GpuVisionOps.ResizeBilinear(gpuSrc, gpuDst);
        using var gpuResizedHost = gpuDst.ToHostImage();

        (double maxAbsErr, double cosSim) = ComputeImageParity(cpuResized.AsReadOnlyView(), gpuResizedHost.AsReadOnlyView());
        _output.WriteLine($"[PARITY] vision_resize_bilinear_u8: maxAbsErr={maxAbsErr:F4}, cosSim={cosSim:F6}");

        Assert.True(maxAbsErr <= 1.0, $"vision_resize_bilinear_u8 maxAbsErr={maxAbsErr}");
        Assert.True(cosSim >= 0.9999, $"vision_resize_bilinear_u8 cosSim={cosSim}");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_GaussianBlurU8_MatchesCpuParity()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        const int w = 192;
        const int h = 144;
        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(w, h);
        using var srcGray = new ImageBuffer<Gray8>(w, h);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), srcGray.AsView());

        using var cpuBlur = new ImageBuffer<Gray8>(w, h);
        ImageFilters.GaussianBlur(srcGray.AsReadOnlyView(), cpuBlur.AsView(), sigma: 1.2f, radius: 2);

        using var gpuSrc = GpuImageBuffer<Gray8>.FromHostImage(ctx, srcGray);
        using var gpuDst = GpuImageBuffer<Gray8>.AllocateImage(ctx, w, h, PixelFormat.Gray8);
        GpuVisionOps.GaussianBlur(gpuSrc, gpuDst, radius: 2, sigma: 1.2f);
        using var gpuBlurHost = gpuDst.ToHostImage();

        (double maxAbsErr, double cosSim) = ComputeImageParity(cpuBlur.AsReadOnlyView(), gpuBlurHost.AsReadOnlyView());
        _output.WriteLine($"[PARITY] vision_gaussian_blur_u8: maxAbsErr={maxAbsErr:F4}, cosSim={cosSim:F6}");

        Assert.True(maxAbsErr <= 2.0, $"vision_gaussian_blur_u8 maxAbsErr={maxAbsErr}");
        Assert.True(cosSim >= 0.9999, $"vision_gaussian_blur_u8 cosSim={cosSim}");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_SobelU8_MatchesCpuParity()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        const int w = 192;
        const int h = 144;
        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(w, h);
        using var srcGray = new ImageBuffer<Gray8>(w, h);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), srcGray.AsView());

        using var cpuSobel = new ImageBuffer<Gray8>(w, h);
        EdgeDetectors.Sobel(srcGray.AsReadOnlyView(), cpuSobel.AsView());

        using var gpuSrc = GpuImageBuffer<Gray8>.FromHostImage(ctx, srcGray);
        using var gpuDst = GpuImageBuffer<Gray8>.AllocateImage(ctx, w, h, PixelFormat.Gray8);
        GpuVisionOps.Sobel(gpuSrc, gpuDst);
        using var gpuSobelHost = gpuDst.ToHostImage();

        (double maxAbsErr, double cosSim) = ComputeImageParity(cpuSobel.AsReadOnlyView(), gpuSobelHost.AsReadOnlyView());
        _output.WriteLine($"[PARITY] vision_sobel_u8: maxAbsErr={maxAbsErr:F4}, cosSim={cosSim:F6}");

        Assert.True(maxAbsErr <= 1.0, $"vision_sobel_u8 maxAbsErr={maxAbsErr}");
        Assert.True(cosSim >= 0.9999, $"vision_sobel_u8 cosSim={cosSim}");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_FusedPreprocessNchw_MatchesCpuParity_AndExposesZeroCopyTensor()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        const int srcW = 192;
        const int srcH = 144;
        const int dstW = 128;
        const int dstH = 96;
        const float scale = 1f / 255f;
        const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
        const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;

        using var ctx = VisionGpuContext.Create(VisionGpuBackend.Metal);
        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(srcW, srcH);
        using var gpuRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, srcRgb);

        // 1) Same-size path vs ColorConverter.ToPlanarTensor
        using var gpuSame = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, srcW, srcH, 3);
        using DeviceResidentTensor<float> sameTensor = GpuVisionOps.FusedPreprocessToTensor(
            gpuRgb, gpuSame,
            scale: scale,
            meanR: meanR, meanG: meanG, meanB: meanB,
            stdR: stdR, stdG: stdG, stdB: stdB,
            swapRB: false);

        Assert.Equal(4, sameTensor.Rank);
        Assert.Equal(1, sameTensor.Shape[0]);
        Assert.Equal(3, sameTensor.Shape[1]);
        Assert.Equal(srcH, sameTensor.Shape[2]);
        Assert.Equal(srcW, sameTensor.Shape[3]);
        Assert.NotEqual(0UL, sameTensor.Buffer.GpuVirtualAddress);

        float[] gpuSameData = new float[3 * srcW * srcH];
        float[] cpuSameData = new float[3 * srcW * srcH];
        gpuSame.DownloadElements(gpuSameData);
        ColorConverter.ToPlanarTensor(
            srcRgb.AsReadOnlyView(),
            cpuSameData,
            scale: scale,
            meanR: meanR, meanG: meanG, meanB: meanB,
            invStdR: 1f / stdR, invStdG: 1f / stdG, invStdB: 1f / stdB,
            swapRB: false);

        (double sameMaxErr, double sameCos, int sameNonFinite) = ComputeFloatParity(cpuSameData, gpuSameData);
        _output.WriteLine($"[PARITY] vision_fused_preprocess_nchw: maxAbsErr={sameMaxErr:E4}, cosSim={sameCos:F6}, nonFinite={sameNonFinite}");

        Assert.Equal(0, sameNonFinite);
        Assert.True(sameMaxErr <= 1e-4, $"vision_fused_preprocess_nchw (same-size) maxAbsErr={sameMaxErr}");
        Assert.True(sameCos >= 0.999999, $"vision_fused_preprocess_nchw (same-size) cosSim={sameCos}");

        // 2) Resized + swapRB path vs CPU bilinear + normalize reference
        using var gpuResized = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, dstW, dstH, 3);
        using DeviceResidentTensor<float> resizedTensor = GpuVisionOps.FusedPreprocessToTensor(
            gpuRgb, gpuResized,
            scale: scale,
            meanR: meanR, meanG: meanG, meanB: meanB,
            stdR: stdR, stdG: stdG, stdB: stdB,
            swapRB: true);

        Assert.Equal(dstH, resizedTensor.Shape[2]);
        Assert.Equal(dstW, resizedTensor.Shape[3]);

        float[] gpuResizedData = new float[3 * dstW * dstH];
        float[] cpuResizedData = new float[3 * dstW * dstH];
        gpuResized.DownloadElements(gpuResizedData);
        ComputeFusedPreprocessCpuRef(
            srcRgb.AsReadOnlyView(), cpuResizedData, dstW, dstH,
            scale, meanR, meanG, meanB, 1f / stdR, 1f / stdG, 1f / stdB, swapRB: true);

        (double resMaxErr, double resCos, int resNonFinite) = ComputeFloatParity(cpuResizedData, gpuResizedData);
        _output.WriteLine($"[PARITY] vision_fused_preprocess_nchw(resize+swapRB): maxAbsErr={resMaxErr:E4}, cosSim={resCos:F6}, nonFinite={resNonFinite}");

        Assert.Equal(0, resNonFinite);
        Assert.True(resMaxErr <= 1e-4, $"vision_fused_preprocess_nchw (resize+swapRB) maxAbsErr={resMaxErr}");
        Assert.True(resCos >= 0.999999, $"vision_fused_preprocess_nchw (resize+swapRB) cosSim={resCos}");
    }

    private static (double MaxAbsErr, double CosSim) ComputeImageParity(ReadOnlyImageView<Gray8> expected, ReadOnlyImageView<Gray8> actual)
    {
        Assert.Equal(expected.Width, actual.Width);
        Assert.Equal(expected.Height, actual.Height);

        double maxErr = 0.0;
        double dot = 0.0;
        double normE = 0.0;
        double normA = 0.0;

        for (int y = 0; y < expected.Height; y++)
        {
            ReadOnlySpan<Gray8> eRow = expected.GetRow(y);
            ReadOnlySpan<Gray8> aRow = actual.GetRow(y);
            for (int x = 0; x < expected.Width; x++)
            {
                double e = eRow[x].Value;
                double a = aRow[x].Value;
                double err = Math.Abs(e - a);
                if (err > maxErr) maxErr = err;
                dot += e * a;
                normE += e * e;
                normA += a * a;
            }
        }

        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        double cosSim = denom > 0.0 ? dot / denom : 1.0;
        return (maxErr, cosSim);
    }

    private static (double MaxAbsErr, double CosSim, int NonFinite) ComputeFloatParity(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxErr = 0.0;
        double dot = 0.0;
        double normE = 0.0;
        double normA = 0.0;
        int nonFinite = 0;

        for (int i = 0; i < expected.Length; i++)
        {
            float af = actual[i];
            if (!float.IsFinite(af))
            {
                nonFinite++;
                continue;
            }
            double e = expected[i];
            double a = af;
            double err = Math.Abs(e - a);
            if (err > maxErr) maxErr = err;
            dot += e * a;
            normE += e * e;
            normA += a * a;
        }

        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        double cosSim = denom > 0.0 ? dot / denom : 1.0;
        return (maxErr, cosSim, nonFinite);
    }

    private static void ComputeFusedPreprocessCpuRef(
        ReadOnlyImageView<Rgb24> src,
        Span<float> dstNchw,
        int dstW,
        int dstH,
        float scale,
        float meanR,
        float meanG,
        float meanB,
        float invStdR,
        float invStdG,
        float invStdB,
        bool swapRB)
    {
        int srcW = src.Width;
        int srcH = src.Height;
        int plane = dstW * dstH;

        for (int y = 0; y < dstH; y++)
        {
            float fy = (y + 0.5f) * ((float)srcH / dstH) - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, srcH - 1);
            int y1 = Math.Min(y0 + 1, srcH - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            ReadOnlySpan<Rgb24> r0 = src.GetRow(y0);
            ReadOnlySpan<Rgb24> r1 = src.GetRow(y1);

            for (int x = 0; x < dstW; x++)
            {
                float fx = (x + 0.5f) * ((float)srcW / dstW) - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, srcW - 1);
                int x1 = Math.Min(x0 + 1, srcW - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);

                Rgb24 p00 = r0[x0], p10 = r0[x1], p01 = r1[x0], p11 = r1[x1];
                float r = (p00.R + (p10.R - p00.R) * wx) * (1f - wy) + (p01.R + (p11.R - p01.R) * wx) * wy;
                float g = (p00.G + (p10.G - p00.G) * wx) * (1f - wy) + (p01.G + (p11.G - p01.G) * wx) * wy;
                float b = (p00.B + (p10.B - p00.B) * wx) * (1f - wy) + (p01.B + (p11.B - p01.B) * wx) * wy;

                float nr = (r * scale - meanR) * invStdR;
                float ng = (g * scale - meanG) * invStdG;
                float nb = (b * scale - meanB) * invStdB;

                int idx = y * dstW + x;
                if (swapRB)
                {
                    dstNchw[idx] = nb;
                    dstNchw[plane + idx] = ng;
                    dstNchw[plane * 2 + idx] = nr;
                }
                else
                {
                    dstNchw[idx] = nr;
                    dstNchw[plane + idx] = ng;
                    dstNchw[plane * 2 + idx] = nb;
                }
            }
        }
    }
}
