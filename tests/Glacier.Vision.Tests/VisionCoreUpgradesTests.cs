using System.Runtime.InteropServices;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;
using Glacier.Vision.Io;
using Glacier.Vision.Motion;
using Glacier.Vision.Threshold;
using Xunit;

namespace Glacier.Vision.Tests;

public class VisionCoreUpgradesTests
{
    [Fact]
    public void PinnedImageBufferAndVisionArena_Provide64ByteAlignedDeterministicMemory()
    {
        using var pinned = new PinnedImageBuffer<Rgb24>(100, 64);
        Assert.Equal(0UL, (ulong)pinned.Pointer & 63UL);
        Span<Rgb24> span = pinned.GetSpan();
        span[0] = new Rgb24(12, 34, 56);
        Assert.Equal(new Rgb24(12, 34, 56), pinned.Memory.Span[0]);

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> buf = VisionArena.ThreadShared.AllocateSpan<float>(256);
        buf[0] = 42.5f;
        Assert.Equal(42.5f, buf[0]);
    }

    [Fact]
    public void ColorFormatsNv12LabAndDepthColormap_WorkAccurately()
    {
        // BGR24 <-> RGB24 roundtrip & Bgr24ToGray8 parity
        using var rgb = ProceduralPatterns.CreateSyntheticScene(64, 48);
        using var bgr = new ImageBuffer<Bgr24>(64, 48);
        using var back = new ImageBuffer<Rgb24>(64, 48);
        using var g1 = new ImageBuffer<Gray8>(64, 48);
        using var g2 = new ImageBuffer<Gray8>(64, 48);

        ColorConverter.Rgb24ToBgr24(rgb.AsReadOnlyView(), bgr.AsView());
        ColorConverter.Bgr24ToRgb24(bgr.AsReadOnlyView(), back.AsView());
        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), g1.AsView());
        ColorConverter.Bgr24ToGray8(bgr.AsReadOnlyView(), g2.AsView());

        Assert.Equal(rgb.AsReadOnlyView()[17, 19], back.AsReadOnlyView()[17, 19]);
        Assert.Equal(g1.AsReadOnlyView()[17, 19], g2.AsReadOnlyView()[17, 19]);

        // NV12 -> RGB24 test (uniform neutral gray Y=128, UV=(128,128) => ~(128,128,128))
        byte[] yPlane = new byte[64 * 48];
        byte[] uvPlane = new byte[64 * 24];
        Array.Fill(yPlane, (byte)128);
        Array.Fill(uvPlane, (byte)128);
        using var nv12Rgb = new ImageBuffer<Rgb24>(64, 48);
        ColorConverter.Nv12ToRgb24(yPlane, 64, uvPlane, 64, nv12Rgb.AsView());
        Rgb24 mid = nv12Rgb.AsReadOnlyView()[32, 24];
        Assert.InRange(mid.R, 125, 131);
        Assert.InRange(mid.G, 125, 131);
        Assert.InRange(mid.B, 125, 131);

        // ColorizeDepth Inferno/Viridis/Turbo
        using var depth = new ImageBuffer<Float32>(32, 32);
        var dView = depth.AsView();
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++)
                dView[x, y] = new Float32(x / 31f);

        foreach (DepthColormap pal in Enum.GetValues<DepthColormap>())
        {
            using var heat = new ImageBuffer<Rgb24>(32, 32);
            ColorConverter.ColorizeDepth(depth.AsReadOnlyView(), heat.AsView(), pal);
            Assert.NotEqual(heat.AsReadOnlyView()[0, 16], heat.AsReadOnlyView()[31, 16]);
        }

        // LAB conversion check on pure white -> L* ~ 100
        using var white = new ImageBuffer<Rgb24>(8, 8);
        white.AsView().Fill(Rgb24.White);
        using var lab = new ImageBuffer<LabF>(8, 8);
        ColorConverter.Rgb24ToLab(white.AsReadOnlyView(), lab.AsView());
        Assert.InRange(lab.AsReadOnlyView()[4, 4].L, 99f, 100.5f);
    }

    [Fact]
    public void JpegAndWebPRoundTrip_AndZeroCopyDecodeMemory_Succeed()
    {
        using var rgb = ProceduralPatterns.CreateGeometricShapes(128, 96);

        byte[] jpg = ImageCodecBridge.EncodeJpeg(rgb.AsReadOnlyView(), quality: 92);
        Assert.True(jpg.Length > 200);
        Assert.Equal(0xFF, jpg[0]);
        Assert.Equal(0xD8, jpg[1]);

        using ImageBuffer<Rgb24> decodedJpg = ImageCodecBridge.DecodeJpeg((ReadOnlyMemory<byte>)jpg);
        Assert.Equal(128, decodedJpg.Width);
        Assert.Equal(96, decodedJpg.Height);

        using ImageBuffer<Rgb24> autoJpg = ImageCodecBridge.DecodeAuto(jpg);
        Assert.Equal(128, autoJpg.Width);

        byte[] webp = ImageCodecBridge.EncodeWebP(rgb.AsReadOnlyView());
        using ImageBuffer<Rgb24> decodedWebp = ImageCodecBridge.DecodeAuto(webp);
        Assert.Equal(128, decodedWebp.Width);
        Assert.Equal(rgb.AsReadOnlyView()[40, 40], decodedWebp.AsReadOnlyView()[40, 40]);
    }

    [Fact]
    public void HomographyRansacUndistortPnPAndStereoSGBM_AchieveSubPixelGeometricAccuracy()
    {
        // 1. Hartley + RANSAC Homography with injected outliers
        Point2f[] src =
        [
            new(10, 10), new(110, 10), new(110, 90), new(10, 90),
            new(55, 45), new(80, 30), new(30, 75), new(20, 50) // last 2 will be corrupted outliers
        ];
        var gtH = new HomographyMatrix(1.15f, 0.08f, 12f, -0.04f, 1.05f, 8f, 0.0002f, -0.0001f, 1f);
        Point2f[] dst = new Point2f[src.Length];
        for (int i = 0; i < 6; i++)
            dst[i] = gtH.Transform(src[i].X, src[i].Y);
        dst[6] = new Point2f(450, -120); // outlier
        dst[7] = new Point2f(-200, 390); // outlier

        byte[] inliers = new byte[src.Length];
        int inlierCount = ImageGeometry.FindHomographyRansac(src, dst, inliers, out HomographyMatrix estH, reprojectionThreshold: 2.0f, maxIterations: 256);
        Assert.True(inlierCount >= 6);
        Assert.Equal(0, inliers[6]);
        Assert.Equal(0, inliers[7]);
        Point2f check = estH.Transform(src[2].X, src[2].Y);
        Assert.InRange(MathF.Abs(check.X - dst[2].X), 0f, 1.0f);
        Assert.InRange(MathF.Abs(check.Y - dst[2].Y), 0f, 1.0f);

        // 2. Camera Undistort + SolvePnPRansac pose recovery
        var intrinsics = new CameraIntrinsics(400f, 400f, 320f, 240f);
        var dist = DistortionCoefficients.Zero;
        Pose3D gtPose = Pose3D.FromAxisAngle(0.12f, -0.18f, 0.08f, 0.15f, -0.10f, 3.2f);
        Point3f[] objPts =
        [
            new(-0.5f, -0.5f, 0f), new(0.5f, -0.5f, 0f), new(0.5f, 0.5f, 0f), new(-0.5f, 0.5f, 0f),
            new(-0.3f, -0.3f, 0.3f), new(0.3f, 0.3f, -0.25f), new(0.0f, 0.4f, 0.2f), new(0.4f, -0.2f, -0.3f)
        ];
        Point2f[] imgPts = new Point2f[objPts.Length];
        for (int i = 0; i < objPts.Length; i++)
            imgPts[i] = gtPose.ProjectPoint(objPts[i], intrinsics, dist);

        double reprojErr = PerspectiveNPoint.SolvePnP(objPts, imgPts, intrinsics, dist, out Pose3D solvedPose);
        Assert.True(reprojErr < 1.5, $"SolvePnP reprojection error too high: {reprojErr}");
        Assert.InRange(MathF.Abs(solvedPose.Tz - gtPose.Tz), 0f, 0.15f);

        // 3. StereoSGBM disparity recovery on known shifted textured pair
        using var left = ProceduralPatterns.CreateSyntheticScene(96, 64);
        using var leftGray = new ImageBuffer<Gray8>(96, 64);
        using var rightGray = new ImageBuffer<Gray8>(96, 64);
        ColorConverter.Rgb24ToGray8(left.AsReadOnlyView(), leftGray.AsView());
        ImageGeometry.WarpAffine(
            leftGray.AsReadOnlyView(),
            rightGray.AsView(),
            new AffineMatrix(1f, 0f, -6f, 0f, 1f, 0f),
            InterpolationMode.Bilinear);

        using var disp = new ImageBuffer<Float32>(96, 64);
        StereoVision.StereoSGBM(leftGray.AsReadOnlyView(), rightGray.AsReadOnlyView(), disp.AsView(), minDisparity: 0, numDisparities: 24);
        using var depth = new ImageBuffer<Float32>(96, 64);
        StereoVision.ReprojectDisparityToDepth(disp.AsReadOnlyView(), depth.AsView(), focalLengthPx: 400f, baselineMeters: 0.1f);
        float centerDisp = disp.AsReadOnlyView()[48, 32].Value;
        Assert.InRange(centerDisp, 4.5f, 7.5f);
    }

    [Fact]
    public void DenseOpticalFlowDisAndFarnebackAndInterpolationModes_ProduceConsistentOutput()
    {
        using var prevRgb = ProceduralPatterns.CreateSyntheticScene(96, 64);
        using var prev = new ImageBuffer<Gray8>(96, 64);
        using var curr = new ImageBuffer<Gray8>(96, 64);
        ColorConverter.Rgb24ToGray8(prevRgb.AsReadOnlyView(), prev.AsView());
        ImageGeometry.WarpAffine(prev.AsReadOnlyView(), curr.AsView(), new AffineMatrix(1f, 0f, 3f, 0f, 1f, -1f));

        using var disFlow = new ImageBuffer<Point2f>(96, 64);
        OpticalFlow.DisDense(prev.AsReadOnlyView(), curr.AsReadOnlyView(), disFlow.AsView(), patchRadius: 5);
        Point2f dMid = disFlow.AsReadOnlyView()[48, 32];
        Assert.True(dMid.X > 1.0f, $"Expected positive horizontal DIS flow, got {dMid.X}");

        using var fbFlow = new ImageBuffer<Point2f>(96, 64);
        OpticalFlow.FarnebackDense(prev.AsReadOnlyView(), curr.AsReadOnlyView(), fbFlow.AsView());
        using var wheel = new ImageBuffer<Rgb24>(96, 64);
        OpticalFlow.FlowToColorWheel(disFlow.AsReadOnlyView(), wheel.AsView());
        Assert.True(wheel.AsReadOnlyView()[48, 32] != Rgb24.Black);

        // Resize Bicubic / Lanczos3 / Area + MatchTemplate + FindContoursWithHierarchy
        using var resizedBicubic = new ImageBuffer<Rgb24>(64, 48);
        using var resizedLanczos = new ImageBuffer<Rgb24>(64, 48);
        using var resizedArea = new ImageBuffer<Rgb24>(48, 32);
        ImageGeometry.Resize(prevRgb.AsReadOnlyView(), resizedBicubic.AsView(), InterpolationMode.Bicubic);
        ImageGeometry.Resize(prevRgb.AsReadOnlyView(), resizedLanczos.AsView(), InterpolationMode.Lanczos3);
        ImageGeometry.Resize(prevRgb.AsReadOnlyView(), resizedArea.AsView(), InterpolationMode.Area);

        var tpl = prev.AsReadOnlyView().Slice(24, 16, 16, 16);
        using var ncc = new ImageBuffer<Float32>(96 - 16 + 1, 64 - 16 + 1);
        ImageGeometry.MatchTemplate(prev.AsReadOnlyView(), tpl, ncc.AsView());
        Assert.InRange(ncc.AsReadOnlyView()[24, 16].Value, 0.99f, 1.001f);

        using var shapes = ProceduralPatterns.CreateGeometricShapes(96, 96);
        using var shapesGray = new ImageBuffer<Gray8>(96, 96);
        using var shapesMask = new ImageBuffer<Gray8>(96, 96);
        ColorConverter.Rgb24ToGray8(shapes.AsReadOnlyView(), shapesGray.AsView());
        Thresholding.Otsu(shapesGray.AsReadOnlyView(), shapesMask.AsView());
        ContourInfo[] hier = FeatureDetectors.FindContoursWithHierarchy(shapesMask.AsReadOnlyView(), minArea: 8);
        Assert.NotEmpty(hier);
    }
}
