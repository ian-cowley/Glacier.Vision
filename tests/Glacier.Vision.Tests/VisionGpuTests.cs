using Glacier.Tensor.Core;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Glacier.Vision.Threshold;
using Xunit;

namespace Glacier.Vision.Tests;

public class VisionGpuTests
{
    public static IEnumerable<object[]> AvailableBackends()
    {
        foreach (VisionGpuBackend backend in new[]
        {
            VisionGpuBackend.Cuda,
            VisionGpuBackend.Hip,
            VisionGpuBackend.Vulkan,
            VisionGpuBackend.Direct3D12,
            VisionGpuBackend.Metal
        })
        {
            if (VisionGpuContext.IsBackendAvailable(backend))
                yield return [backend];
        }
    }

    [Fact]
    public void MetalBackend_OnNonAppleHost_HonestPlatformNotSupportedThrow()
    {
        if (OperatingSystem.IsMacOS())
            return;

        Assert.False(VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Metal));
        Assert.Throws<PlatformNotSupportedException>(() => VisionGpuContext.Create(VisionGpuBackend.Metal));
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AvailableBackends))]
    public void HardwareGpuBackend_MatchesCpuParity_AndExposesZeroCopyDeviceTensor(VisionGpuBackend backend)
    {
        using var ctx = VisionGpuContext.Create(backend);
        Assert.Equal(backend, ctx.Backend);
        Assert.False(string.IsNullOrWhiteSpace(ctx.DeviceName));

        using var srcRgb = ProceduralPatterns.CreateSyntheticScene(192, 144);
        using var cpuGray = new ImageBuffer<Gray8>(192, 144);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), cpuGray.AsView());

        using var gpuRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, srcRgb);
        using var gpuGray = GpuImageBuffer<Gray8>.AllocateImage(ctx, 192, 144, PixelFormat.Gray8);
        GpuVisionOps.Rgb24ToGray8(gpuRgb, gpuGray);
        using var gpuGrayHost = gpuGray.ToHostImage();

        AssertImageParity(cpuGray.AsReadOnlyView(), gpuGrayHost.AsReadOnlyView(), maxAllowedDiff: 1);

        // Gaussian blur parity
        using var cpuBlur = new ImageBuffer<Gray8>(192, 144);
        ImageFilters.GaussianBlur(cpuGray.AsReadOnlyView(), cpuBlur.AsView(), 1.2f, 2);
        using var gpuBlur = GpuImageBuffer<Gray8>.AllocateImage(ctx, 192, 144, PixelFormat.Gray8);
        GpuVisionOps.GaussianBlur(gpuGray, gpuBlur, radius: 2, sigma: 1.2f);
        using var gpuBlurHost = gpuBlur.ToHostImage();
        AssertImageParity(cpuBlur.AsReadOnlyView(), gpuBlurHost.AsReadOnlyView(), maxAllowedDiff: 2);

        // Sobel edge parity
        using var cpuSobel = new ImageBuffer<Gray8>(192, 144);
        EdgeDetectors.Sobel(cpuGray.AsReadOnlyView(), cpuSobel.AsView());
        using var gpuSobel = GpuImageBuffer<Gray8>.AllocateImage(ctx, 192, 144, PixelFormat.Gray8);
        GpuVisionOps.Sobel(gpuGray, gpuSobel);
        using var gpuSobelHost = gpuSobel.ToHostImage();
        AssertImageParity(cpuSobel.AsReadOnlyView(), gpuSobelHost.AsReadOnlyView(), maxAllowedDiff: 3);

        // Bilinear resize parity
        using var gpuSmall = GpuImageBuffer<Gray8>.AllocateImage(ctx, 96, 72, PixelFormat.Gray8);
        GpuVisionOps.ResizeBilinear(gpuGray, gpuSmall);
        using var gpuSmallHost = gpuSmall.ToHostImage();
        Assert.Equal(96, gpuSmallHost.Width);
        Assert.Equal(72, gpuSmallHost.Height);

        // Fused NCHW preprocessing + DeviceResidentTensor zero-copy bridge
        using var gpuTensorBuf = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, 192, 144, 3);
        using DeviceResidentTensor<float> devTensor = GpuVisionOps.FusedPreprocessToTensor(
            gpuRgb,
            gpuTensorBuf,
            scale: 1f / 255f,
            meanR: 0.485f, meanG: 0.456f, meanB: 0.406f,
            stdR: 0.229f, stdG: 0.224f, stdB: 0.225f);

        Assert.Equal(4, devTensor.Rank);
        Assert.Equal(1, devTensor.Shape[0]);
        Assert.Equal(3, devTensor.Shape[1]);
        Assert.Equal(144, devTensor.Shape[2]);
        Assert.Equal(192, devTensor.Shape[3]);

        float[] gpuNchw = new float[3 * 192 * 144];
        float[] cpuNchw = new float[3 * 192 * 144];
        gpuTensorBuf.DownloadElements(gpuNchw);
        ColorConverter.ToPlanarTensor(
            srcRgb.AsReadOnlyView(),
            cpuNchw,
            scale: 1f / 255f,
            meanR: 0.485f, meanG: 0.456f, meanB: 0.406f,
            invStdR: 1f / 0.229f, invStdG: 1f / 0.224f, invStdB: 1f / 0.225f);

        float maxTensorDiff = 0f;
        for (int i = 0; i < cpuNchw.Length; i++)
            maxTensorDiff = MathF.Max(maxTensorDiff, MathF.Abs(cpuNchw[i] - gpuNchw[i]));
        Assert.True(maxTensorDiff < 0.02f, $"Max NCHW fused preprocess diff {maxTensorDiff} on {backend}");

        // Morphology & Binary threshold on backends supporting them; Vulkan and Metal throw NotSupportedException honestly
        if (backend is VisionGpuBackend.Vulkan or VisionGpuBackend.Metal)
        {
            Assert.Throws<NotSupportedException>(() => GpuVisionOps.BinaryThreshold(gpuGray, gpuBlur, 128));
        }
        else
        {
            GpuVisionOps.BoxMorphology(gpuGray, gpuBlur, radius: 1, dilate: true);
            GpuVisionOps.BinaryThreshold(gpuBlur, gpuSobel, 128);
            using var morphHost = gpuBlur.ToHostImage();
            using var threshCpu = new ImageBuffer<Gray8>(gpuBlur.Width, gpuBlur.Height);
            Thresholding.Binary(morphHost.AsReadOnlyView(), threshCpu.AsView(), 128);
            using var threshHost = gpuSobel.ToHostImage();
            AssertImageParity(threshCpu.AsReadOnlyView(), threshHost.AsReadOnlyView(), maxAllowedDiff: 0);
        }
    }

    private static void AssertImageParity(ReadOnlyImageView<Gray8> expected, ReadOnlyImageView<Gray8> actual, int maxAllowedDiff)
    {
        Assert.Equal(expected.Width, actual.Width);
        Assert.Equal(expected.Height, actual.Height);
        // Ignore 1px outer border differences from different clamp conventions if any, compare interior strictly
        for (int y = 1; y < expected.Height - 1; y++)
        {
            var eRow = expected.GetRow(y);
            var aRow = actual.GetRow(y);
            for (int x = 1; x < expected.Width - 1; x++)
            {
                int diff = Math.Abs(eRow[x].Value - aRow[x].Value);
                Assert.True(diff <= maxAllowedDiff, $"Parity mismatch at ({x},{y}): expected {eRow[x].Value}, actual {aRow[x].Value}");
            }
        }
    }
}
