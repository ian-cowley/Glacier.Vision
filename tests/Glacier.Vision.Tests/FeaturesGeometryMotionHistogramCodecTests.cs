using System.Buffers.Binary;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Geometry;
using Glacier.Vision.Io;
using Glacier.Vision.Motion;
using Xunit;

namespace Glacier.Vision.Tests;

public class FeaturesGeometryMotionHistogramCodecTests
{
    [Fact]
    public void ConnectedComponents_4And8ConnectedAndEmpty_Work()
    {
        using var empty = new ImageBuffer<Gray8>(16, 16);
        using var emptyLabels = new ImageBuffer<int>(16, 16);
        Assert.Empty(FeatureDetectors.ConnectedComponents(empty.AsReadOnlyView(), emptyLabels.AsView()));
        Assert.Empty(FeatureDetectors.FindContours(empty.AsReadOnlyView()));

        using var mask = new ImageBuffer<Gray8>(40, 40);
        ImageView<Gray8> mv = mask.AsView();
        for (int y = 5; y < 15; y++)
            for (int x = 5; x < 15; x++)
                mv[x, y] = 255;

        // Diagonal pixel touching corner at (15, 15) -> 1 component under 8-conn, 2 under 4-conn
        mv[15, 15] = 255;
        // Single isolated pixel at (30, 30) -> filtered out by minArea=4 in FindContours
        mv[30, 30] = 255;

        using var labels = new ImageBuffer<int>(40, 40);
        ComponentStats[] stats8 = FeatureDetectors.ConnectedComponents(mask.AsReadOnlyView(), labels.AsView(), eightConnected: true);
        Assert.Equal(2, stats8.Length);

        ComponentStats[] stats4 = FeatureDetectors.ConnectedComponents(mask.AsReadOnlyView(), labels.AsView(), eightConnected: false);
        Assert.Equal(3, stats4.Length);

        ContourInfo[] contours = FeatureDetectors.FindContours(mask.AsReadOnlyView(), minArea: 4);
        Assert.Single(contours);
        Assert.Equal(101.0, contours[0].Area);
        Assert.True(contours[0].Perimeter >= 36.0);
    }

    [Fact]
    public void HarrisFast9AndOrb_DetectCornersAndEdgeCases_Work()
    {
        using var tiny = new ImageBuffer<Gray8>(4, 4);
        Assert.Empty(FeatureDetectors.HarrisCorners(tiny.AsReadOnlyView()));
        Assert.Empty(FeatureDetectors.Fast9Corners(tiny.AsReadOnlyView()));
        Assert.Empty(FeatureDetectors.ExtractOrbFeatures(tiny.AsReadOnlyView()).Keypoints);
        Assert.Empty(FeatureDetectors.MatchDescriptorsHamming(ReadOnlySpan<Descriptor256>.Empty, ReadOnlySpan<Descriptor256>.Empty));

        using var flat = new ImageBuffer<Gray8>(48, 48);
        flat.AsView().Fill(100);
        Assert.Empty(FeatureDetectors.HarrisCorners(flat.AsReadOnlyView()));
        Assert.Empty(FeatureDetectors.Fast9Corners(flat.AsReadOnlyView()));

        using var boardRgb = ProceduralPatterns.CreateCheckerboard(128, 128, 32);
        using var boardGray = new ImageBuffer<Gray8>(128, 128);
        ColorConverter.Rgb24ToGray8(boardRgb.AsReadOnlyView(), boardGray.AsView());

        CornerFeature[] harris = FeatureDetectors.HarrisCorners(boardGray.AsReadOnlyView(), thresholdRatio: 0.02f, maxCorners: 5);
        Assert.Equal(5, harris.Length);

        using var shapesRgb = ProceduralPatterns.CreateGeometricShapes(160, 120);
        using var shapesGray = new ImageBuffer<Gray8>(160, 120);
        ColorConverter.Rgb24ToGray8(shapesRgb.AsReadOnlyView(), shapesGray.AsView());

        CornerFeature[] fastNoNms = FeatureDetectors.Fast9Corners(shapesGray.AsReadOnlyView(), threshold: 20, nonMaxSuppression: false, maxCorners: 20);
        Assert.NotEmpty(fastNoNms);
        Assert.InRange(fastNoNms.Length, 1, 20);

        var (kps, desc) = FeatureDetectors.ExtractOrbFeatures(shapesGray.AsReadOnlyView(), maxFeatures: 64, fastThreshold: 15);
        Assert.NotEmpty(kps);

        DescriptorMatch[] singleTrain = FeatureDetectors.MatchDescriptorsHamming(desc.AsSpan(0, 2), desc.AsSpan(0, 1), maxDistance: 64);
        Assert.NotEmpty(singleTrain);

        DescriptorMatch[] matches = FeatureDetectors.MatchDescriptorsHamming(desc, desc, maxDistance: 16, ratioThreshold: 0.99f);
        Assert.All(matches, m => Assert.Equal(0, m.Distance));
    }

    [Fact]
    public void Geometry_ResizeRotateAffinePerspectiveHomographyAndSsd_Work()
    {
        using var srcRgb = ProceduralPatterns.CreateGeometricShapes(64, 48);
        using var srcGray = new ImageBuffer<Gray8>(64, 48);
        ColorConverter.Rgb24ToGray8(srcRgb.AsReadOnlyView(), srcGray.AsView());

        // Resize Nearest & Bilinear (Gray8 + Rgb24)
        using var smallGray = new ImageBuffer<Gray8>(32, 24);
        using var smallRgb = new ImageBuffer<Rgb24>(32, 24);
        ImageGeometry.Resize(srcGray.AsReadOnlyView(), smallGray.AsView(), InterpolationMode.Nearest);
        ImageGeometry.Resize(srcGray.AsReadOnlyView(), smallGray.AsView(), InterpolationMode.Bilinear);
        ImageGeometry.Resize(srcRgb.AsReadOnlyView(), smallRgb.AsView(), InterpolationMode.Nearest);
        ImageGeometry.Resize(srcRgb.AsReadOnlyView(), smallRgb.AsView(), InterpolationMode.Bilinear);

        // Rotate + WarpAffine (Nearest & Bilinear, Gray8 & Rgb24)
        using var rotGray = new ImageBuffer<Gray8>(64, 48);
        using var rotRgb = new ImageBuffer<Rgb24>(64, 48);
        ImageGeometry.Rotate(srcGray.AsReadOnlyView(), rotGray.AsView(), 15f, InterpolationMode.Nearest);
        ImageGeometry.Rotate(srcGray.AsReadOnlyView(), rotGray.AsView(), 15f, InterpolationMode.Bilinear);
        ImageGeometry.Rotate(srcRgb.AsReadOnlyView(), rotRgb.AsView(), -20f, InterpolationMode.Bilinear);

        // Homography + WarpPerspective (Gray8 & Rgb24)
        Point2f[] srcPts = [new(10, 10), new(54, 10), new(54, 38), new(10, 38)];
        Point2f[] dstPts = [new(12, 12), new(52, 14), new(50, 36), new(8, 35)];
        HomographyMatrix h = ImageGeometry.FindHomography(srcPts, dstPts);

        for (int i = 0; i < 4; i++)
        {
            Point2f mapped = h.Transform(srcPts[i].X, srcPts[i].Y);
            Assert.InRange(MathF.Abs(mapped.X - dstPts[i].X), 0f, 0.05f);
            Assert.InRange(MathF.Abs(mapped.Y - dstPts[i].Y), 0f, 0.05f);
        }

        ImageGeometry.WarpPerspective(srcGray.AsReadOnlyView(), rotGray.AsView(), h, InterpolationMode.Bilinear, borderValue: 5);
        ImageGeometry.WarpPerspective(srcRgb.AsReadOnlyView(), rotRgb.AsView(), h, InterpolationMode.Nearest, borderValue: new Rgb24(1, 2, 3));

        // Singular / degenerate matrix guards
        var singularAffine = new AffineMatrix(0, 0, 0, 0, 0, 0);
        Assert.False(singularAffine.TryInvert(out _));
        Assert.Throws<ArgumentException>(() => ImageGeometry.WarpAffine(srcGray.AsReadOnlyView(), rotGray.AsView(), singularAffine));
        Assert.Throws<ArgumentException>(() => ImageGeometry.WarpAffine(srcRgb.AsReadOnlyView(), rotRgb.AsView(), singularAffine));

        var singularH = new HomographyMatrix(0, 0, 0, 0, 0, 0, 0, 0, 0);
        Assert.False(singularH.TryInvert(out _));
        Assert.Equal(new Point2f(0f, 0f), singularH.Transform(5f, 5f));
        Assert.Throws<ArgumentException>(() => ImageGeometry.WarpPerspective(srcGray.AsReadOnlyView(), rotGray.AsView(), singularH));
        Assert.Throws<ArgumentException>(() => ImageGeometry.WarpPerspective(srcRgb.AsReadOnlyView(), rotRgb.AsView(), singularH));
        Assert.Throws<ArgumentException>(() => ImageGeometry.FindHomography(srcPts.AsSpan(0, 3), dstPts.AsSpan(0, 3)));
        Point2f[] collinear = [new(0, 0), new(1, 1), new(2, 2), new(3, 3)];
        Assert.Throws<InvalidOperationException>(() => ImageGeometry.FindHomography(collinear, dstPts));

        // Template matching NCC & SSD + guards
        using var sceneRgb = ProceduralPatterns.CreateSyntheticScene(96, 72);
        using var sceneGray = new ImageBuffer<Gray8>(96, 72);
        ColorConverter.Rgb24ToGray8(sceneRgb.AsReadOnlyView(), sceneGray.AsView());

        ReadOnlyImageView<Gray8> tpl = sceneGray.AsReadOnlyView().Slice(31, 22, 16, 16);
        using var scoreMap = new ImageBuffer<Float32>(96 - 16 + 1, 72 - 16 + 1);
        ImageGeometry.MatchTemplate(sceneGray.AsReadOnlyView(), tpl, scoreMap.AsView(), TemplateMatchMode.Ncc);
        var (nccLoc, nccScore) = ImageGeometry.FindBestMatch(scoreMap.AsReadOnlyView(), TemplateMatchMode.Ncc);
        Assert.Equal(new PointI(31, 22), nccLoc);
        Assert.True(nccScore > 0.999f);

        ImageGeometry.MatchTemplate(sceneGray.AsReadOnlyView(), tpl, scoreMap.AsView(), TemplateMatchMode.Ssd);
        var (ssdLoc, ssdScore) = ImageGeometry.FindBestMatch(scoreMap.AsReadOnlyView(), TemplateMatchMode.Ssd);
        Assert.Equal(new PointI(31, 22), ssdLoc);
        Assert.Equal(0f, ssdScore);

        Assert.Throws<ArgumentException>(() => ImageGeometry.MatchTemplate(sceneGray.AsReadOnlyView().Slice(31, 22, 16, 16), sceneGray.AsReadOnlyView(), scoreMap.AsView()));
        Assert.Throws<ArgumentException>(() => ImageGeometry.MatchTemplate(sceneGray.AsReadOnlyView(), sceneGray.AsReadOnlyView().Slice(31, 22, 16, 16), new ImageBuffer<Float32>(4, 4).AsView()));
    }

    [Fact]
    public void OpticalFlow_RecoversMotionAndFlagsFlatRegionsInvalid()
    {
        var (prev, curr) = ProceduralPatterns.CreateShiftedPair(96, 96, dx: 3.0f, dy: -2.0f);
        using (prev)
        using (curr)
        {
            Point2f[] pts = [new(40, 40), new(60, 56)];
            FlowVector[] flow = new FlowVector[pts.Length];

            OpticalFlow.LucasKanadeSparse(prev.AsReadOnlyView(), curr.AsReadOnlyView(), pts, flow, windowRadius: 7, maxIterations: 15, pyramidLevels: 2);
            foreach (FlowVector f in flow)
            {
                Assert.True(f.Valid);
                Assert.InRange(MathF.Abs(f.Dx - 3.0f), 0f, 0.4f);
                Assert.InRange(MathF.Abs(f.Dy - (-2.0f)), 0f, 0.4f);
            }

            // Guard check
            Assert.Throws<ArgumentException>(() => OpticalFlow.LucasKanadeSparse(prev.AsReadOnlyView(), curr.AsReadOnlyView(), pts, Span<FlowVector>.Empty));
        }

        // Flat zero-gradient region produces Valid=false (det < 1e-3)
        using var flat = new ImageBuffer<Gray8>(40, 40);
        flat.AsView().Fill(120);
        Point2f[] fPts = [new(20, 20)];
        FlowVector[] fOut = new FlowVector[1];
        OpticalFlow.LucasKanadeSparse(flat.AsReadOnlyView(), flat.AsReadOnlyView(), fPts, fOut, windowRadius: 5, pyramidLevels: 1);
        Assert.False(fOut[0].Valid);

        // FrameDifferenceMotionMask small width < 32
        using var f1 = new ImageBuffer<Gray8>(17, 5);
        using var f2 = new ImageBuffer<Gray8>(17, 5);
        using var fMask = new ImageBuffer<Gray8>(17, 5);
        f1.AsView().Fill(10);
        f2.AsView().Fill(80);
        OpticalFlow.FrameDifferenceMotionMask(f1.AsReadOnlyView(), f2.AsReadOnlyView(), fMask.AsView(), 20);
        Assert.Equal((byte)255, fMask.AsReadOnlyView()[16, 4].Value);
    }

    [Fact]
    public void HistogramClaheAndCodecs_AllFormatsDiskRoundTripAndGuards_Work()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "glacier_vision_io_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);

        try
        {
            using var scene = ProceduralPatterns.CreateGeometricShapes(64, 48);
            using var gray = new ImageBuffer<Gray8>(64, 48);
            ColorConverter.Rgb24ToGray8(scene.AsReadOnlyView(), gray.AsView());

            // Disk BMP round-trip
            string bmpPath = Path.Combine(tempDir, "scene.bmp");
            File.WriteAllBytes(bmpPath, ImageCodecBridge.EncodeBmp(scene.AsReadOnlyView()));
            using var fromBmp = ImageCodecBridge.DecodeAuto(File.ReadAllBytes(bmpPath));
            Assert.Equal(scene.AsReadOnlyView()[20, 20], fromBmp.AsReadOnlyView()[20, 20]);

            // Top-down 32-bit BMP test
            byte[] bmp32 = CreateTopDown32BitBmp(4, 3, new Rgb24(11, 22, 33));
            using var decoded32 = ImageCodecBridge.DecodeBmp(bmp32);
            Assert.Equal(new Rgb24(11, 22, 33), decoded32.AsReadOnlyView()[2, 1]);

            // Disk PPM P6 & PGM P5 round-trips
            string ppmPath = Path.Combine(tempDir, "scene.ppm");
            File.WriteAllBytes(ppmPath, ImageCodecBridge.EncodePpm(scene.AsReadOnlyView()));
            using var fromPpm = ImageCodecBridge.DecodeAuto(File.ReadAllBytes(ppmPath));
            Assert.Equal(scene.AsReadOnlyView()[20, 20], fromPpm.AsReadOnlyView()[20, 20]);

            string pgmPath = Path.Combine(tempDir, "scene.pgm");
            File.WriteAllBytes(pgmPath, ImageCodecBridge.EncodePgm(gray.AsReadOnlyView()));
            using var fromPgm = ImageCodecBridge.DecodeAuto(File.ReadAllBytes(pgmPath));
            Assert.Equal(gray.AsReadOnlyView()[20, 20].Value, fromPgm.AsReadOnlyView()[20, 20].R);

            // Disk PNG round-trip (Rgb24 & Gray8)
            string pngPath = Path.Combine(tempDir, "scene.png");
            File.WriteAllBytes(pngPath, ImageCodecBridge.EncodePng(scene.AsReadOnlyView()));
            using var fromPng = ImageCodecBridge.DecodeAuto(File.ReadAllBytes(pngPath));
            Assert.Equal(scene.AsReadOnlyView()[20, 20], fromPng.AsReadOnlyView()[20, 20]);

            byte[] grayPng = ImageCodecBridge.EncodePng(gray.AsReadOnlyView());
            using var fromGrayPng = ImageCodecBridge.DecodePng(grayPng);
            Assert.Equal(gray.AsReadOnlyView()[20, 20].Value, fromGrayPng.AsReadOnlyView()[20, 20].R);

            // Disk JPEG decode via Glacier.Graphics JpegDecoder bridge
            string jpgPath = Path.Combine(tempDir, "tiny.jpg");
            File.WriteAllBytes(jpgPath, CreateMinimalBaselineJpeg(32, 16));
            using var fromJpg = ImageCodecBridge.DecodeAuto(File.ReadAllBytes(jpgPath));
            Assert.Equal(32, fromJpg.Width);
            Assert.Equal(16, fromJpg.Height);
            Assert.InRange(fromJpg.AsReadOnlyView()[4, 4].R, (byte)120, (byte)136);

            // Codec error guards & PNM comment support
            using var pnmComment = ImageCodecBridge.DecodePnm("P5\n# comment line\n2 1\n255\n\x10\x20"u8);
            Assert.Equal((byte)0x10, pnmComment.AsReadOnlyView()[0, 0].R);
            Assert.Throws<FormatException>(() => ImageCodecBridge.DecodeAuto([0x00, 0x01, 0x02, 0x03]));
            Assert.Throws<FormatException>(() => ImageCodecBridge.DecodeBmp([0x00, 0x01]));
            Assert.Throws<NotSupportedException>(() => ImageCodecBridge.DecodePnm("P3\n1 1\n255\n0 0 0"u8));
            Assert.Throws<FormatException>(() => ImageCodecBridge.DecodePnm("P5\n2 2\n255\n\x01"u8));
            Assert.Throws<FormatException>(() => ImageCodecBridge.DecodePnm("P5\n0 2\n255\n"u8));

            // Histogram, Equalize (Gray8 & uniform), CLAHE (Gray8 + Rgb24), RgbHistogram
            int[] rHist = new int[256], gHist = new int[256], bHist = new int[256];
            HistogramOps.ComputeRgbHistogram(scene.AsReadOnlyView(), rHist, gHist, bHist);
            Assert.Equal(64 * 48, rHist.Sum());

            using var eq = new ImageBuffer<Gray8>(64, 48);
            HistogramOps.EqualizeHistogram(gray.AsReadOnlyView(), eq.AsView());

            using var flat = new ImageBuffer<Gray8>(16, 16);
            using var flatOut = new ImageBuffer<Gray8>(16, 16);
            flat.AsView().Fill(77);
            HistogramOps.EqualizeHistogram(flat.AsReadOnlyView(), flatOut.AsView());
            Assert.Equal((byte)77, flatOut.AsReadOnlyView()[0, 0].Value);

            using var claheRgb = new ImageBuffer<Rgb24>(64, 48);
            HistogramOps.Clahe(scene.AsReadOnlyView(), claheRgb.AsView(), clipLimit: 2.5f, tilesX: 4, tilesY: 4);
            using var claheGray = new ImageBuffer<Gray8>(64, 48);
            HistogramOps.Clahe(gray.AsReadOnlyView(), claheGray.AsView(), clipLimit: 0f, tilesX: 4, tilesY: 4);
            ImageStats st = HistogramOps.ComputeStats(claheGray.AsReadOnlyView());
            Assert.True(st.Max > st.Min);

            Assert.Throws<ArgumentException>(() => HistogramOps.ComputeHistogram(gray.AsReadOnlyView(), new int[10]));
            Assert.Throws<ArgumentException>(() => HistogramOps.ComputeRgbHistogram(scene.AsReadOnlyView(), new int[10], gHist, bHist));
            Assert.Throws<ArgumentOutOfRangeException>(() => HistogramOps.Clahe(gray.AsReadOnlyView(), claheGray.AsView(), 2f, 0, 4));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    private static byte[] CreateTopDown32BitBmp(int w, int h, Rgb24 color)
    {
        int rowStride = w * 4;
        byte[] bmp = new byte[54 + rowStride * h];
        bmp[0] = (byte)'B'; bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(2, 4), bmp.Length);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(14, 4), 40);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), w);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), -h); // Negative => top-down
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(26, 2), 1);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(28, 2), 32);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int o = 54 + y * rowStride + x * 4;
                bmp[o] = color.B; bmp[o + 1] = color.G; bmp[o + 2] = color.R; bmp[o + 3] = 255;
            }
        }
        return bmp;
    }

    private static byte[] CreateMinimalBaselineJpeg(int width, int height)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        void W16(ushort v) { w.Write((byte)(v >> 8)); w.Write((byte)(v & 0xFF)); }

        w.Write((byte)0xFF); w.Write((byte)0xD8); // SOI
        w.Write((byte)0xFF); w.Write((byte)0xDB); W16(67); w.Write((byte)0);
        for (int i = 0; i < 64; i++) w.Write((byte)1);
        w.Write((byte)0xFF); w.Write((byte)0xDD); W16(4); W16(1); // DRI
        w.Write((byte)0xFF); w.Write((byte)0xC0); W16(17); w.Write((byte)8); W16((ushort)height); W16((ushort)width); w.Write((byte)3);
        w.Write((byte)1); w.Write((byte)0x22); w.Write((byte)0);
        w.Write((byte)2); w.Write((byte)0x11); w.Write((byte)0);
        w.Write((byte)3); w.Write((byte)0x11); w.Write((byte)0);
        w.Write((byte)0xFF); w.Write((byte)0xC4); W16(20); w.Write((byte)0x00); w.Write((byte)1);
        for (int i = 1; i < 16; i++) w.Write((byte)0);
        w.Write((byte)0);
        w.Write((byte)0xFF); w.Write((byte)0xC4); W16(20); w.Write((byte)0x10); w.Write((byte)1);
        for (int i = 1; i < 16; i++) w.Write((byte)0);
        w.Write((byte)0);
        w.Write((byte)0xFF); w.Write((byte)0xDA); W16(12); w.Write((byte)3);
        w.Write((byte)1); w.Write((byte)0x00);
        w.Write((byte)2); w.Write((byte)0x00);
        w.Write((byte)3); w.Write((byte)0x00);
        w.Write((byte)0); w.Write((byte)63); w.Write((byte)0);
        int mcus = ((width + 15) / 16) * ((height + 15) / 16);
        for (int m = 0; m < mcus; m++)
        {
            w.Write((byte)0x00); w.Write((byte)0x0F);
            if (m < mcus - 1) { w.Write((byte)0xFF); w.Write((byte)(0xD0 + (m & 7))); }
        }
        w.Write((byte)0xFF); w.Write((byte)0xD9);
        return ms.ToArray();
    }
}
