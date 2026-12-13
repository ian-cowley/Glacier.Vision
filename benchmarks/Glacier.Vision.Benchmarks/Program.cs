using System.Diagnostics;
using System.Runtime.Intrinsics;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Io;
using Glacier.Vision.Morphology;
using Glacier.Vision.Motion;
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

    public int Height => Width == 512 ? 512 : 1920;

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
        Console.WriteLine($"Glacier.Vision Direct Benchmark Suite (.NET {Environment.Version})");
        Console.WriteLine($"SIMD Capabilities: Vector512={Vector512.IsHardwareAccelerated}, Vector256={Vector256.IsHardwareAccelerated}, Vector128={Vector128.IsHardwareAccelerated}");
        Console.WriteLine($"OS: {Environment.OSVersion} | Processors: {Environment.ProcessorCount}");
        Console.WriteLine();

        RunForResolution(640, 480, iterations: 100);
        Console.WriteLine();
        RunForResolution(1920, 1080, iterations: 40);
    }

    private static void RunForResolution(int width, int height, int iterations)
    {
        Console.WriteLine($"--- Resolution: {width}x{height} ({iterations} iterations) ---");
        using var rgb = ProceduralPatterns.CreateSyntheticScene(width, height);
        using var grayA = new ImageBuffer<Gray8>(width, height);
        using var grayB = new ImageBuffer<Gray8>(width, height);
        using var dst = new ImageBuffer<Gray8>(width, height);

        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), grayA.AsView());
        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), grayB.AsView());

        Measure("Rgb24ToGray8 (SIMD)", iterations, width * height, () =>
            ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), dst.AsView()));

        Measure("GaussianBlur (sigma=1.4)", iterations, width * height, () =>
            ImageFilters.GaussianBlur(grayA.AsReadOnlyView(), dst.AsView(), 1.4f));

        Measure("BoxBlur (radius=2)", iterations, width * height, () =>
            ImageFilters.BoxBlur(grayA.AsReadOnlyView(), dst.AsView(), 2));

        Measure("MedianFilter (3x3)", Math.Max(10, iterations / 2), width * height, () =>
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

        Measure("FrameDiffMotionMask (SIMD)", iterations, width * height, () =>
            OpticalFlow.FrameDifferenceMotionMask(grayA.AsReadOnlyView(), grayB.AsReadOnlyView(), dst.AsView(), 20));

        Measure("Fast9Corners", Math.Max(10, iterations / 2), width * height, () =>
            _ = FeatureDetectors.Fast9Corners(grayA.AsReadOnlyView(), 20));
    }

    private static void Measure(string name, int iterations, int pixelCount, Action action)
    {
        // Warmup (primes JIT + ArrayPool TLS)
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
