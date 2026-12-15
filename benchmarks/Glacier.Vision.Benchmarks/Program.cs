using System.Diagnostics;
using System.Runtime.Intrinsics;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using Glacier.Onnx.Ir;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Glacier.Vision.Morphology;
using Glacier.Vision.Motion;
using Glacier.Vision.Neural;
using Glacier.Vision.Threshold;

namespace Glacier.Vision.Benchmarks;

[MemoryDiagnoser]
public class VisionBenchmarks
{
    private ImageBuffer<Rgb24> _rgb = null!;
    private ImageBuffer<Gray8> _gray = null!;
    private ImageBuffer<Gray8> _gray2 = null!;
    private ImageBuffer<Gray8> _dst = null!;

    [Params(512, 1080)]
    public int Width { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        int h = Width == 512 ? 512 : 1080;
        int w = Width == 512 ? 512 : 1920;
        _rgb = ProceduralPatterns.CreateSyntheticScene(w, h);
        _gray = new ImageBuffer<Gray8>(w, h);
        _gray2 = new ImageBuffer<Gray8>(w, h);
        _dst = new ImageBuffer<Gray8>(w, h);
        ColorConverter.Rgb24ToGray8(_rgb.AsReadOnlyView(), _gray.AsView());
        ColorConverter.Rgb24ToGray8(_rgb.AsReadOnlyView(), _gray2.AsView());
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _rgb.Dispose();
        _gray.Dispose();
        _gray2.Dispose();
        _dst.Dispose();
    }

    [Benchmark]
    public void Rgb24ToGray8_Simd() => ColorConverter.Rgb24ToGray8(_rgb.AsReadOnlyView(), _dst.AsView());

    [Benchmark]
    public void GaussianBlur_Sigma14() => ImageFilters.GaussianBlur(_gray.AsReadOnlyView(), _dst.AsView(), 1.4f);

    [Benchmark]
    public void Sobel_Simd() => EdgeDetectors.Sobel(_gray.AsReadOnlyView(), _dst.AsView());

    [Benchmark]
    public void Canny_Pipeline() => EdgeDetectors.Canny(_gray.AsReadOnlyView(), _dst.AsView(), 45f, 130f, 1.4f);

    [Benchmark]
    public void Morphology_Open3x3() => MorphologyOps.Open(_gray.AsReadOnlyView(), _dst.AsView(), 1, MorphShape.Box);

    [Benchmark]
    public void BinaryThreshold_Simd() => Thresholding.Binary(_gray.AsReadOnlyView(), _dst.AsView(), 128);

    [Benchmark]
    public void Clahe_8x8() => HistogramOps.Clahe(_gray.AsReadOnlyView(), _dst.AsView(), 2.5f, 8, 8);
}

public static class Program
{
    public static void Main(string[] args)
    {
        if (args.Contains("--bdn"))
        {
            BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args.Where(a => a != "--bdn").ToArray());
            return;
        }

        RunDirectSuite();
    }

    private static void RunDirectSuite()
    {
        Console.WriteLine($"Glacier.Vision v2.0.0 Benchmark Suite (.NET {Environment.Version})");
        Console.WriteLine($"SIMD Capabilities: Vector512={Vector512.IsHardwareAccelerated}, Vector256={Vector256.IsHardwareAccelerated}, Vector128={Vector128.IsHardwareAccelerated}");
        Console.WriteLine($"OS: {Environment.OSVersion} | Processors: {Environment.ProcessorCount}");
        Console.WriteLine();

        RunForResolution(640, 480, iterations: 60);
        Console.WriteLine();
        RunForResolution(1920, 1080, iterations: 25);
        Console.WriteLine();
        RunGpuSuite(1920, 1080, iterations: 30);
        Console.WriteLine();
        RunNeuralSuite(iterations: 30);
    }

    private static void RunForResolution(int width, int height, int iterations)
    {
        Console.WriteLine($"--- CPU SIMD Resolution: {width}x{height} ({iterations} iterations) ---");
        using var rgb = ProceduralPatterns.CreateSyntheticScene(width, height);
        using var grayA = new ImageBuffer<Gray8>(width, height);
        using var grayB = new ImageBuffer<Gray8>(width, height);
        using var dst = new ImageBuffer<Gray8>(width, height);
        using var flow = new ImageBuffer<Point2f>(width, height);
        float[] nchw = new float[3 * width * height];
        CornerFeature[] corners = new CornerFeature[512];
        CornerFeature[] orbKps = new CornerFeature[256];
        Descriptor256[] orbDesc = new Descriptor256[256];

        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), grayA.AsView());
        ImageGeometry.WarpAffine(grayA.AsReadOnlyView(), grayB.AsView(), new AffineMatrix(1f, 0f, 2f, 0f, 1f, 0f));

        Measure("Rgb24ToGray8 (SIMD)", iterations, width * height, () =>
            ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), dst.AsView()));

        Measure("ToPlanarTensor (NCHW)", iterations, width * height, () =>
            ColorConverter.ToPlanarTensor(rgb.AsReadOnlyView(), nchw));

        Measure("GaussianBlur (sigma=1.4)", iterations, width * height, () =>
            ImageFilters.GaussianBlur(grayA.AsReadOnlyView(), dst.AsView(), 1.4f));

        Measure("MedianFilter (3x3 Batcher)", Math.Max(10, iterations / 2), width * height, () =>
            ImageFilters.MedianFilter(grayA.AsReadOnlyView(), dst.AsView(), 1));

        Measure("Sobel (SIMD)", iterations, width * height, () =>
            EdgeDetectors.Sobel(grayA.AsReadOnlyView(), dst.AsView()));

        Measure("Canny (4-stage)", Math.Max(10, iterations / 2), width * height, () =>
            EdgeDetectors.Canny(grayA.AsReadOnlyView(), dst.AsView(), 45f, 130f, 1.4f));

        Measure("BinaryThreshold (SIMD)", iterations, width * height, () =>
            Thresholding.Binary(grayA.AsReadOnlyView(), dst.AsView(), 128));

        Measure("Morphology.Erode (Box r=1)", iterations, width * height, () =>
            MorphologyOps.Erode(grayA.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box));

        Measure("Morphology.Open (Box r=1)", iterations, width * height, () =>
            MorphologyOps.Open(grayA.AsReadOnlyView(), dst.AsView(), 1, MorphShape.Box));

        Measure("CLAHE (8x8)", Math.Max(10, iterations / 2), width * height, () =>
            HistogramOps.Clahe(grayA.AsReadOnlyView(), dst.AsView(), 2.5f, 8, 8));

        Measure("Fast9Corners (Span)", Math.Max(10, iterations / 2), width * height, () =>
            _ = FeatureDetectors.Fast9Corners(grayA.AsReadOnlyView(), corners, 20));

        Measure("ORB 4-Octave (Span)", Math.Max(8, iterations / 3), width * height, () =>
            _ = FeatureDetectors.ExtractOrbFeatures(grayA.AsReadOnlyView(), orbKps, orbDesc, 20, pyramidLevels: 4));

        Measure("DIS Dense OpticalFlow", Math.Max(6, iterations / 4), width * height, () =>
            OpticalFlow.DisDense(grayA.AsReadOnlyView(), grayB.AsReadOnlyView(), flow.AsView()));

        Measure("EncodeJpeg (q=90)", Math.Max(6, iterations / 4), width * height, () =>
            _ = ImageCodecBridge.EncodeJpeg(rgb.AsReadOnlyView(), 90));
    }

    private static void RunGpuSuite(int width, int height, int iterations)
    {
        Console.WriteLine($"--- Hardware GPU Suite: {width}x{height} -> 640x640 NCHW ---");
        using var rgb = ProceduralPatterns.CreateSyntheticScene(width, height);

        foreach (VisionGpuBackend backend in new[]
        {
            VisionGpuBackend.Cuda,
            VisionGpuBackend.Hip,
            VisionGpuBackend.Vulkan,
            VisionGpuBackend.Direct3D12
        })
        {
            if (!VisionGpuContext.IsBackendAvailable(backend))
            {
                Console.WriteLine($"[{backend}] Not available on this host.");
                continue;
            }

            try
            {
                using var ctx = VisionGpuContext.Create(backend);
                Console.WriteLine($"[{backend}] {ctx.DeviceName} ({ctx.Architecture})");

                using var gRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, rgb);
                using var gGray = GpuImageBuffer<Gray8>.AllocateImage(ctx, width, height, PixelFormat.Gray8);
                using var gBlur = GpuImageBuffer<Gray8>.AllocateImage(ctx, width, height, PixelFormat.Gray8);
                using var gSobel = GpuImageBuffer<Gray8>.AllocateImage(ctx, width, height, PixelFormat.Gray8);
                using var gNchw = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, 640, 640, 3);

                Measure($"{backend} Rgb24ToGray8", iterations, width * height, () =>
                    GpuVisionOps.Rgb24ToGray8(gRgb, gGray));

                Measure($"{backend} GaussianBlur r=2", Math.Max(10, iterations / 2), width * height, () =>
                    GpuVisionOps.GaussianBlur(gGray, gBlur, 2, 1.4f));

                Measure($"{backend} Sobel 3x3", iterations, width * height, () =>
                    GpuVisionOps.Sobel(gGray, gSobel));

                Measure($"{backend} FusedNchw 640", iterations, 640 * 640, () =>
                    _ = GpuVisionOps.FusedPreprocessToTensor(gRgb, gNchw, 1f / 255f));
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[{backend}] Init error: {ex.Message}");
            }
        }
    }

    private static void RunNeuralSuite(int iterations)
    {
        Console.WriteLine("--- Neural ONNX Suite (Glacier.Onnx v2.0.0 VisionOnnxSession) ---");
        var g = new GlacierGraph { Name = "BenchEmbedder" };
        g.Inputs.Add(new GlacierValueInfo { Name = "images", DataType = GlacierDataType.Float32, Shape = [1, 3, 64, 64] });
        g.Outputs.Add(new GlacierValueInfo { Name = "emb", DataType = GlacierDataType.Float32, Shape = [1, 16] });
        float[] wd = new float[16 * 3 * 64 * 64];
        Array.Fill(wd, 0.001f);
        g.Initializers["w"] = GlacierTensor.FromFloats("w", wd, 16, 3, 64, 64);
        g.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Conv, Inputs = { "images", "w" }, Outputs = { "c" } });
        g.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Flatten, Inputs = { "c" }, Outputs = { "emb" } });

        using var img = ProceduralPatterns.CreateSyntheticScene(64, 64);
        using var cpuSess = VisionOnnxSession.Compile(g, VisionInferenceDevice.Cpu);
        using var cpuEmbed = new ImageEmbedder(cpuSess, 64, 64);

        Measure("ONNX Embed (CPU)", iterations, 64 * 64, () =>
            _ = cpuEmbed.ComputeEmbedding(img.AsReadOnlyView()));
    }

    private static void Measure(string name, int iterations, int pixelCount, Action action)
    {
        for (int i = 0; i < 3; i++) action();

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < iterations; i++)
            action();
        long t1 = Stopwatch.GetTimestamp();
        long allocAfter = GC.GetAllocatedBytesForCurrentThread();

        double msPerFrame = Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds / iterations;
        double fps = 1000.0 / msPerFrame;
        double mpixPerSec = (pixelCount / 1_000_000.0) * fps;
        long bytesPerFrame = Math.Max(0, (allocAfter - allocBefore) / iterations);

        Console.WriteLine($"| {name,-28} | {msPerFrame,7:F3} ms | {fps,8:F1} FPS | {mpixPerSec,7:F1} MP/s | {bytesPerFrame,6} B/op |");
    }
}
