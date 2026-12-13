using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Morphology;
using Glacier.Vision.Threshold;
using Xunit;

namespace Glacier.Vision.Tests;

public class FiltersEdgesThresholdMorphologyTests
{
    [Fact]
    public void GaussianAndBoxBlur_AllFormatsAndGuards_Work()
    {
        // Non-SIMD-multiple 17x13 dimensions
        using var gSrc = new ImageBuffer<Gray8>(17, 13);
        using var gDst = new ImageBuffer<Gray8>(17, 13);
        gSrc.AsView().Fill(117);
        ImageFilters.GaussianBlur(gSrc.AsReadOnlyView(), gDst.AsView(), 1.5f);
        Assert.Equal((byte)117, gDst.AsReadOnlyView()[8, 6].Value);
        ImageFilters.BoxBlur(gSrc.AsReadOnlyView(), gDst.AsView(), 2);
        Assert.Equal((byte)117, gDst.AsReadOnlyView()[8, 6].Value);

        // Float32 GaussianBlur
        using var fSrc = new ImageBuffer<Float32>(17, 13);
        using var fDst = new ImageBuffer<Float32>(17, 13);
        fSrc.AsView().Fill(new Float32(42.5f));
        ImageFilters.GaussianBlur(fSrc.AsReadOnlyView(), fDst.AsView(), 1.2f);
        Assert.InRange(fDst.AsReadOnlyView()[8, 6].Value, 42.4f, 42.6f);

        // Rgb24 & Rgba32 GaussianBlur + Rgb24 BoxBlur
        using var rgbSrc = new ImageBuffer<Rgb24>(17, 13);
        using var rgbDst = new ImageBuffer<Rgb24>(17, 13);
        rgbSrc.AsView().Fill(new Rgb24(20, 120, 210));
        ImageFilters.GaussianBlur(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), 1.4f);
        Assert.Equal(new Rgb24(20, 120, 210), rgbDst.AsReadOnlyView()[8, 6]);
        ImageFilters.BoxBlur(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), 1);
        Assert.Equal(new Rgb24(20, 120, 210), rgbDst.AsReadOnlyView()[8, 6]);

        using var rgbaSrc = new ImageBuffer<Rgba32>(17, 13);
        using var rgbaDst = new ImageBuffer<Rgba32>(17, 13);
        rgbaSrc.AsView().Fill(new Rgba32(10, 80, 190, 144));
        ImageFilters.GaussianBlur(rgbaSrc.AsReadOnlyView(), rgbaDst.AsView(), 1.4f);
        Assert.Equal(new Rgba32(10, 80, 190, 144), rgbaDst.AsReadOnlyView()[8, 6]);

        // Guard checks
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.GaussianBlur(gSrc.AsReadOnlyView(), gDst.AsView(), 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.BoxBlur(gSrc.AsReadOnlyView(), gDst.AsView(), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.BoxBlur(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), 0));
    }

    [Fact]
    public void MedianBilateralConvolve2DAndUnsharpMask_GrayAndRgb_Work()
    {
        using var gSrc = new ImageBuffer<Gray8>(21, 17);
        using var gDst = new ImageBuffer<Gray8>(21, 17);
        gSrc.AsView().Fill(100);
        gSrc.AsView()[10, 8] = 255;
        gSrc.AsView()[4, 4] = 0;

        // radius=1 and radius=2 (histogram path)
        ImageFilters.MedianFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 1);
        Assert.Equal((byte)100, gDst.AsReadOnlyView()[10, 8].Value);
        ImageFilters.MedianFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 2);
        Assert.Equal((byte)100, gDst.AsReadOnlyView()[4, 4].Value);

        using var rgbSrc = new ImageBuffer<Rgb24>(21, 17);
        using var rgbDst = new ImageBuffer<Rgb24>(21, 17);
        rgbSrc.AsView().Fill(new Rgb24(80, 120, 160));
        rgbSrc.AsView()[10, 8] = new Rgb24(255, 0, 255);
        ImageFilters.MedianFilter(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), 1);
        Assert.Equal(new Rgb24(80, 120, 160), rgbDst.AsReadOnlyView()[10, 8]);

        // Bilateral Gray8 & Rgb24 step edge preservation
        for (int y = 0; y < 17; y++)
        {
            for (int x = 0; x < 21; x++)
            {
                gSrc.AsView()[x, y] = x < 10 ? (byte)30 : (byte)220;
                rgbSrc.AsView()[x, y] = x < 10 ? new Rgb24(30, 30, 30) : new Rgb24(220, 220, 220);
            }
        }
        ImageFilters.BilateralFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 2, 15f, 2f);
        Assert.True(gDst.AsReadOnlyView()[9, 8].Value < 40);
        Assert.True(gDst.AsReadOnlyView()[10, 8].Value > 210);

        ImageFilters.BilateralFilter(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), 2, 15f, 2f);
        Assert.True(rgbDst.AsReadOnlyView()[9, 8].R < 40);
        Assert.True(rgbDst.AsReadOnlyView()[10, 8].R > 210);

        // Convolve2D Gray8 & Float32
        float[] identity3x3 = [0, 0, 0, 0, 1, 0, 0, 0, 0];
        ImageFilters.Convolve2D(gSrc.AsReadOnlyView(), gDst.AsView(), identity3x3, 3, 3);
        Assert.Equal(gSrc.AsReadOnlyView()[10, 8], gDst.AsReadOnlyView()[10, 8]);

        using var fSrc = new ImageBuffer<Float32>(17, 13);
        using var fDst = new ImageBuffer<Float32>(17, 13);
        fSrc.AsView().Fill(new Float32(7.5f));
        ImageFilters.Convolve2D(fSrc.AsReadOnlyView(), fDst.AsView(), identity3x3, 3, 3, bias: 1.5f);
        Assert.Equal(9.0f, fDst.AsReadOnlyView()[5, 5].Value);

        // UnsharpMask Gray8 & Rgb24 (with threshold)
        ImageFilters.UnsharpMask(gSrc.AsReadOnlyView(), gDst.AsView(), sigma: 1.0f, amount: 1.5f, threshold: 5);
        ImageFilters.UnsharpMask(rgbSrc.AsReadOnlyView(), rgbDst.AsView(), sigma: 1.0f, amount: 1.5f, threshold: 5);
        Assert.True(gDst.AsReadOnlyView()[10, 8].Value >= 220);

        // Guards
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.MedianFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.BilateralFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 0, 10f, 2f));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.BilateralFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 2, 0f, 2f));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.BilateralFilter(gSrc.AsReadOnlyView(), gDst.AsView(), 2, 10f, 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.Convolve2D(gSrc.AsReadOnlyView(), gDst.AsView(), identity3x3, 2, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFilters.Convolve2D(gSrc.AsReadOnlyView(), gDst.AsView(), identity3x3, 3, 2));
        Assert.Throws<ArgumentException>(() => ImageFilters.Convolve2D(gSrc.AsReadOnlyView(), gDst.AsView(), identity3x3.AsSpan(0, 4), 3, 3));
    }

    [Fact]
    public void SobelTinyDimensionsScharrLaplacian8NeighborAndCannyDiagonal_Work()
    {
        // Tiny 2x2 Sobel hits w <= 2 branch
        using var tiny = new ImageBuffer<Gray8>(2, 2);
        using var tinyOut = new ImageBuffer<Gray8>(2, 2);
        tiny.AsView()[0, 0] = 0; tiny.AsView()[1, 0] = 255;
        EdgeDetectors.Sobel(tiny.AsReadOnlyView(), tinyOut.AsView());
        Assert.True(tinyOut.AsReadOnlyView()[0, 0].Value > 0);

        // Diagonal diamond to hit all 4 Canny orientation buckets + swapped thresholds + 8-neighbor Laplacian
        using var img = new ImageBuffer<Gray8>(64, 64);
        ImageView<Gray8> v = img.AsView();
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                v[x, y] = Math.Abs(x - 32) + Math.Abs(y - 32) <= 18 ? (byte)220 : (byte)20;

        using var scharr = new ImageBuffer<Gray8>(64, 64);
        using var lap8 = new ImageBuffer<Gray8>(64, 64);
        using var canny = new ImageBuffer<Gray8>(64, 64);
        EdgeDetectors.Scharr(img.AsReadOnlyView(), scharr.AsView());
        EdgeDetectors.Laplacian(img.AsReadOnlyView(), lap8.AsView(), eightNeighbor: true);
        EdgeDetectors.Canny(img.AsReadOnlyView(), canny.AsView(), lowThreshold: 140f, highThreshold: 40f, sigma: 1.0f);

        bool foundEdge = false;
        for (int y = 0; y < 64 && !foundEdge; y++)
            for (int x = 0; x < 64; x++)
                if (canny.AsReadOnlyView()[x, y].Value == 255) { foundEdge = true; break; }
        Assert.True(foundEdge);
    }

    [Fact]
    public void ThresholdModesAdaptiveGaussianAndMorphologyTopBlackHat_Work()
    {
        using var img = new ImageBuffer<Gray8>(35, 29);
        ImageView<Gray8> v = img.AsView();
        for (int y = 0; y < 29; y++)
            for (int x = 0; x < 35; x++)
                v[x, y] = (byte)(x * 7);

        using var dst = new ImageBuffer<Gray8>(35, 29);

        Thresholding.Binary(img.AsReadOnlyView(), dst.AsView(), 100, 255, ThresholdMode.BinaryInv);
        Assert.Equal((byte)255, dst.AsReadOnlyView()[0, 0].Value);
        Assert.Equal((byte)0, dst.AsReadOnlyView()[30, 0].Value);

        Thresholding.Binary(img.AsReadOnlyView(), dst.AsView(), 100, 255, ThresholdMode.Trunc);
        Assert.Equal((byte)100, dst.AsReadOnlyView()[30, 0].Value);

        Thresholding.Binary(img.AsReadOnlyView(), dst.AsView(), 100, 255, ThresholdMode.ToZero);
        Assert.Equal((byte)0, dst.AsReadOnlyView()[5, 0].Value);
        Assert.Equal((byte)210, dst.AsReadOnlyView()[30, 0].Value);

        Thresholding.Binary(img.AsReadOnlyView(), dst.AsView(), 100, 255, ThresholdMode.ToZeroInv);
        Assert.Equal((byte)35, dst.AsReadOnlyView()[5, 0].Value);
        Assert.Equal((byte)0, dst.AsReadOnlyView()[30, 0].Value);

        Thresholding.Otsu(img.AsReadOnlyView(), dst.AsView(), invert: true);
        Thresholding.AdaptiveGaussian(img.AsReadOnlyView(), dst.AsView(), blockSize: 7, c: 2f, invert: false);
        Assert.Throws<ArgumentOutOfRangeException>(() => Thresholding.AdaptiveMean(img.AsReadOnlyView(), dst.AsView(), blockSize: 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => Thresholding.AdaptiveGaussian(img.AsReadOnlyView(), dst.AsView(), blockSize: 2));

        // TopHat & BlackHat on speckle + pinhole
        v.Fill(10);
        for (int y = 8; y < 20; y++)
            for (int x = 10; x < 24; x++)
                v[x, y] = 220;
        v[2, 2] = 240; // small bright peak -> TopHat highlights it
        v[16, 14] = 0; // small dark pinhole -> BlackHat highlights it

        using var topHat = new ImageBuffer<Gray8>(35, 29);
        using var blackHat = new ImageBuffer<Gray8>(35, 29);
        MorphologyOps.TopHat(img.AsReadOnlyView(), topHat.AsView(), 1, MorphShape.Box);
        MorphologyOps.BlackHat(img.AsReadOnlyView(), blackHat.AsView(), 1, MorphShape.Box);
        Assert.True(topHat.AsReadOnlyView()[2, 2].Value > 200);
        Assert.True(blackHat.AsReadOnlyView()[16, 14].Value > 200);
        Assert.Throws<ArgumentOutOfRangeException>(() => MorphologyOps.Erode(img.AsReadOnlyView(), dst.AsView(), 0));
    }

    [Theory]
    [InlineData(7)]
    [InlineData(25)]
    [InlineData(75)]
    [InlineData(109)]
    public void SimdTiers_AllWidths_ExerciseVector512Vector256Vector128AndScalar(int width)
    {
        const int height = 6;
        using var src = new ImageBuffer<Gray8>(width, height);
        using var dst = new ImageBuffer<Gray8>(width, height);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                src.AsView()[x, y] = (byte)((x * 19 + y * 31) & 255);

        ImageFilters.GaussianBlur(src.AsReadOnlyView(), dst.AsView(), 1.0f, 1);
        ImageFilters.BoxBlur(src.AsReadOnlyView(), dst.AsView(), 1);
        ImageFilters.UnsharpMask(src.AsReadOnlyView(), dst.AsView(), 1.0f, 1.0f, threshold: 200);
        EdgeDetectors.Sobel(src.AsReadOnlyView(), dst.AsView());
        Thresholding.Binary(src.AsReadOnlyView(), dst.AsView(), 120);
        MorphologyOps.Erode(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.Dilate(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);
        MorphologyOps.MorphGradient(src.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box);

        Assert.Equal(width, dst.Width);
    }

    [Fact]
    public void EmptyViewsAndLargeWidthBranches_AreHandledCleanly()
    {
        using var g = new ImageBuffer<Gray8>(4, 4);
        using var f = new ImageBuffer<Float32>(4, 4);
        using var r = new ImageBuffer<Rgb24>(4, 4);
        using var a = new ImageBuffer<Rgba32>(4, 4);

        static void ExerciseEmpty(ImageBuffer<Gray8> g, ImageBuffer<Float32> f, ImageBuffer<Rgb24> r, ImageBuffer<Rgba32> a)
        {
            var eg = g.AsView().Slice(0, 0, 0, 0);
            var ero = g.AsReadOnlyView().Slice(0, 0, 0, 0);
            var ef = f.AsView().Slice(0, 0, 0, 0);
            var efro = f.AsReadOnlyView().Slice(0, 0, 0, 0);
            var er = r.AsView().Slice(0, 0, 0, 0);
            var erro = r.AsReadOnlyView().Slice(0, 0, 0, 0);
            var ea = a.AsView().Slice(0, 0, 0, 0);
            var earo = a.AsReadOnlyView().Slice(0, 0, 0, 0);
            float[] k1 = [1f];

            ImageFilters.GaussianBlur(ero, eg, 1f, 1);
            ImageFilters.GaussianBlur(efro, ef, 1f, 1);
            ImageFilters.GaussianBlur(erro, er, 1f, 1);
            ImageFilters.GaussianBlur(earo, ea, 1f, 1);
            ImageFilters.BoxBlur(ero, eg, 1);
            ImageFilters.BoxBlur(erro, er, 1);
            ImageFilters.MedianFilter(ero, eg, 1);
            ImageFilters.MedianFilter(erro, er, 1);
            ImageFilters.BilateralFilter(ero, eg, 1, 10f, 1f);
            ImageFilters.BilateralFilter(erro, er, 1, 10f, 1f);
            ImageFilters.Convolve2D(ero, eg, k1, 1, 1);
            ImageFilters.Convolve2D(efro, ef, k1, 1, 1);
            ImageFilters.UnsharpMask(ero, eg, 1f, 1f);
            ImageFilters.UnsharpMask(erro, er, 1f, 1f);

            EdgeDetectors.Sobel(ero, eg);
            EdgeDetectors.SobelGradients(ero, ef, ef);
            EdgeDetectors.Scharr(ero, eg);
            EdgeDetectors.Laplacian(ero, eg);
            EdgeDetectors.Canny(ero, eg);

            Thresholding.Binary(ero, eg, 128);
            Assert.Equal(0, Thresholding.ComputeOtsuThreshold(ero));
            Thresholding.AdaptiveMean(ero, eg, 3, 1f);
            Thresholding.AdaptiveGaussian(ero, eg, 3, 1f);

            MorphologyOps.Erode(ero, eg, 1);
            MorphologyOps.Open(ero, eg, 1);
            MorphologyOps.Close(ero, eg, 1);
            MorphologyOps.MorphGradient(ero, eg, 1);
            MorphologyOps.TopHat(ero, eg, 1);
            MorphologyOps.BlackHat(ero, eg, 1);

            Glacier.Vision.Geometry.ImageGeometry.Resize(ero, eg);
            Glacier.Vision.Geometry.ImageGeometry.Resize(erro, er);
            Glacier.Vision.Geometry.ImageGeometry.WarpAffine(ero, eg, Glacier.Vision.Geometry.AffineMatrix.Identity);
            Glacier.Vision.Geometry.ImageGeometry.WarpAffine(erro, er, Glacier.Vision.Geometry.AffineMatrix.Identity);
            Glacier.Vision.Geometry.ImageGeometry.WarpPerspective(ero, eg, Glacier.Vision.Geometry.HomographyMatrix.Identity);
            Glacier.Vision.Geometry.ImageGeometry.WarpPerspective(erro, er, Glacier.Vision.Geometry.HomographyMatrix.Identity);
            _ = Glacier.Vision.Geometry.ImageGeometry.FindBestMatch(efro);

            int[] hist = new int[256];
            Glacier.Vision.Enhance.HistogramOps.ComputeHistogram(ero, hist);
            Glacier.Vision.Enhance.HistogramOps.ComputeRgbHistogram(erro, hist, hist, hist);
            _ = Glacier.Vision.Enhance.HistogramOps.ComputeStats(ero);
            Glacier.Vision.Enhance.HistogramOps.EqualizeHistogram(ero, eg);
            Glacier.Vision.Enhance.HistogramOps.Clahe(ero, eg, 2f, 2, 2);
            Glacier.Vision.Enhance.HistogramOps.Clahe(erro, er, 2f, 2, 2);

            Glacier.Vision.Motion.OpticalFlow.FrameDifferenceMotionMask(ero, ero, eg, 10);
            Glacier.Vision.Motion.OpticalFlow.LucasKanadeSparse(ero, ero, ReadOnlySpan<Point2f>.Empty, Span<Glacier.Vision.Motion.FlowVector>.Empty);
        }

        ExerciseEmpty(g, f, r, a);

        // Wide > 1024 row scratch path + > 2048 LucasKanade point scratch path
        using var wide = new ImageBuffer<Gray8>(1050, 3);
        using var wideOut = new ImageBuffer<Gray8>(1050, 3);
        wide.AsView().Fill(100);
        ImageFilters.GaussianBlur(wide.AsReadOnlyView(), wideOut.AsView(), 1.0f, 1);
        Assert.Equal((byte)100, wideOut.AsReadOnlyView()[500, 1].Value);

        using var lkA = new ImageBuffer<Gray8>(24, 24);
        lkA.AsView().Fill(50);
        Point2f[] manyPts = new Point2f[2050];
        Array.Fill(manyPts, new Point2f(12f, 12f));
        var manyFlow = new Glacier.Vision.Motion.FlowVector[2050];
        Glacier.Vision.Motion.OpticalFlow.LucasKanadeSparse(lkA.AsReadOnlyView(), lkA.AsReadOnlyView(), manyPts, manyFlow, windowRadius: 3, maxIterations: 2, pyramidLevels: 1);
        Assert.Equal(2050, manyFlow.Length);
    }
}
