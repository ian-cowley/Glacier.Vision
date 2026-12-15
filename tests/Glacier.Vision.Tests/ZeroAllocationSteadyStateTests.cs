using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Morphology;
using Glacier.Vision.Motion;
using Glacier.Vision.Threshold;
using Xunit;

namespace Glacier.Vision.Tests;

public class ZeroAllocationSteadyStateTests
{
    [Fact]
    public void ColorRgb24AndRgba32ToGray8_SteadyState_AllocatesZeroBytes()
    {
        using var rgb = ProceduralPatternsLite(128, 128);
        using var rgba = new ImageBuffer<Rgba32>(128, 128);
        using var gray = new ImageBuffer<Gray8>(128, 128);

        ColorConverter.Rgb24ToRgba32(rgb.AsReadOnlyView(), rgba.AsView());

        // Warmup
        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
        ColorConverter.Rgba32ToGray8(rgba.AsReadOnlyView(), gray.AsView());

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
        {
            ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
            ColorConverter.Rgba32ToGray8(rgba.AsReadOnlyView(), gray.AsView());
        }
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0L, b2 - b1);
    }

    [Fact]
    public void GaussianBlur_SteadyState_AllocatesZeroBytes()
    {
        using var src = new ImageBuffer<Gray8>(128, 128);
        using var dst = new ImageBuffer<Gray8>(128, 128);
        src.AsView().Fill(120);

        // Warmup ArrayPool buckets
        ImageFilters.GaussianBlur(src.AsReadOnlyView(), dst.AsView(), 1.4f);

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
            ImageFilters.GaussianBlur(src.AsReadOnlyView(), dst.AsView(), 1.4f);
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0L, b2 - b1);
    }

    [Fact]
    public void SobelEdgeDetector_SteadyState_AllocatesZeroBytes()
    {
        using var src = new ImageBuffer<Gray8>(128, 128);
        using var dst = new ImageBuffer<Gray8>(128, 128);
        src.AsView().Fill(64);

        EdgeDetectors.Sobel(src.AsReadOnlyView(), dst.AsView());

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
            EdgeDetectors.Sobel(src.AsReadOnlyView(), dst.AsView());
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0L, b2 - b1);
    }

    [Fact]
    public void MorphologyOps_SteadyState_AllocatesZeroBytes()
    {
        using var src = new ImageBuffer<Gray8>(128, 128);
        using var dst = new ImageBuffer<Gray8>(128, 128);
        src.AsView().Fill(90);

        MorphologyOps.Erode(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.Dilate(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.Open(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.Close(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.MorphGradient(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 5; i++)
        {
            MorphologyOps.Erode(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
            MorphologyOps.Dilate(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
            MorphologyOps.Open(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
            MorphologyOps.Close(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
            MorphologyOps.MorphGradient(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        }
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0L, b2 - b1);
    }

    [Fact]
    public void ThresholdAndFrameDiff_SteadyState_AllocatesZeroBytes()
    {
        using var a = new ImageBuffer<Gray8>(128, 128);
        using var b = new ImageBuffer<Gray8>(128, 128);
        using var dst = new ImageBuffer<Gray8>(128, 128);
        a.AsView().Fill(50);
        b.AsView().Fill(160);

        Thresholding.Binary(a.AsReadOnlyView(), dst.AsView(), 120);
        OpticalFlow.FrameDifferenceMotionMask(a.AsReadOnlyView(), b.AsReadOnlyView(), dst.AsView(), 20);

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
        {
            Thresholding.Binary(a.AsReadOnlyView(), dst.AsView(), 120);
            OpticalFlow.FrameDifferenceMotionMask(a.AsReadOnlyView(), b.AsReadOnlyView(), dst.AsView(), 20);
        }
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0L, b2 - b1);
    }

    [Fact]
    public void Vector512AndSpanFeatures_SteadyState_AllocatesZeroBytes()
    {
        using var rgb = ProceduralPatternsLite(128, 128);
        using var gray = new ImageBuffer<Gray8>(128, 128);
        using var dst = new ImageBuffer<Gray8>(128, 128);
        float[] nchw = new float[3 * 128 * 128];
        Features.CornerFeature[] corners = new Features.CornerFeature[256];
        Features.CornerFeature[] orbKps = new Features.CornerFeature[128];
        Features.Descriptor256[] orbDescA = new Features.Descriptor256[128];
        Features.Descriptor256[] orbDescB = new Features.Descriptor256[128];
        Features.DescriptorMatch[] matches = new Features.DescriptorMatch[128];

        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
        ColorConverter.ToPlanarTensor(rgb.AsReadOnlyView(), nchw);
        Filters.ImageFilters.GaussianBlur(gray.AsReadOnlyView(), dst.AsView(), 1.4f, 2);
        Filters.ImageFilters.MedianFilter(gray.AsReadOnlyView(), dst.AsView(), 1);
        Edges.EdgeDetectors.Canny(gray.AsReadOnlyView(), dst.AsView(), 30f, 90f, 1.0f);
        Enhance.HistogramOps.Clahe(gray.AsReadOnlyView(), dst.AsView(), 2.0f, 4, 4);
        int cCount = Features.FeatureDetectors.Fast9Corners(gray.AsReadOnlyView(), corners, 20);
        int oCount = Features.FeatureDetectors.ExtractOrbFeatures(gray.AsReadOnlyView(), orbKps, orbDescA, 20, pyramidLevels: 4);
        int oCountB = Features.FeatureDetectors.ExtractOrbFeatures(dst.AsReadOnlyView(), orbKps, orbDescB, 20, pyramidLevels: 4);
        _ = Features.FeatureDetectors.MatchDescriptorsHamming(orbDescA.AsSpan(0, oCount), orbDescB.AsSpan(0, oCountB), matches);

        long b1 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 3; i++)
        {
            ColorConverter.ToPlanarTensor(rgb.AsReadOnlyView(), nchw);
            Filters.ImageFilters.GaussianBlur(gray.AsReadOnlyView(), dst.AsView(), 1.4f, 2);
            Filters.ImageFilters.MedianFilter(gray.AsReadOnlyView(), dst.AsView(), 1);
            Edges.EdgeDetectors.Canny(gray.AsReadOnlyView(), dst.AsView(), 30f, 90f, 1.0f);
            Enhance.HistogramOps.Clahe(gray.AsReadOnlyView(), dst.AsView(), 2.0f, 4, 4);
            _ = Features.FeatureDetectors.Fast9Corners(gray.AsReadOnlyView(), corners, 20);
            _ = Features.FeatureDetectors.ExtractOrbFeatures(gray.AsReadOnlyView(), orbKps, orbDescA, 20, pyramidLevels: 4);
            _ = Features.FeatureDetectors.MatchDescriptorsHamming(orbDescA.AsSpan(0, oCount), orbDescB.AsSpan(0, oCountB), matches);
        }
        long b2 = GC.GetAllocatedBytesForCurrentThread();

        Assert.True(cCount >= 0);
        Assert.Equal(0L, b2 - b1);
    }

    private static ImageBuffer<Rgb24> ProceduralPatternsLite(int w, int h)
    {
        var img = new ImageBuffer<Rgb24>(w, h);
        ImageView<Rgb24> v = img.AsView();
        for (int y = 0; y < h; y++)
        {
            Span<Rgb24> row = v.GetRow(y);
            for (int x = 0; x < w; x++)
                row[x] = new Rgb24((byte)(x & 255), (byte)(y & 255), 128);
        }
        return img;
    }
}
