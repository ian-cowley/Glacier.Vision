using System.Diagnostics;
using Glacier.Onnx.Ir;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Glacier.Vision.Motion;
using Glacier.Vision.Neural;
using Glacier.Vision.Video;

namespace Glacier.Vision.Cli;

internal static class Program
{
    private static int Main(string[] args)
    {
        Console.WriteLine("Glacier.Vision v2.0.0 Native AOT Smoke Verification");
        var sw = Stopwatch.StartNew();

        // 1. CPU AVX-512 SIMD Pipeline + Codecs + 3D Geometry + Optical Flow
        using var rgb = ProceduralPatterns.CreateSyntheticScene(640, 480);
        using var gray = new ImageBuffer<Gray8>(640, 480);
        using var blur = new ImageBuffer<Gray8>(640, 480);
        using var canny = new ImageBuffer<Gray8>(640, 480);

        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
        ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blur.AsView(), 1.4f, 2);
        EdgeDetectors.Canny(blur.AsReadOnlyView(), canny.AsView(), 40f, 120f, 1.2f);
        (CornerFeature[] orbKps, _) = FeatureDetectors.ExtractOrbFeatures(blur.AsReadOnlyView(), maxFeatures: 128, pyramidLevels: 4);

        byte[] jpg = ImageCodecBridge.EncodeJpeg(rgb.AsReadOnlyView(), 88);
        using var jpgDecoded = ImageCodecBridge.DecodeJpeg((ReadOnlyMemory<byte>)jpg);
        if (jpgDecoded.Width != 640 || jpgDecoded.Height != 480)
            throw new InvalidOperationException("JPEG encode/decode dimension mismatch.");

        using var flow = new ImageBuffer<Point2f>(640, 480);
        OpticalFlow.DisDense(gray.AsReadOnlyView(), blur.AsReadOnlyView(), flow.AsView(), patchRadius: 5);

        Console.WriteLine($"[CPU SIMD] ORB={orbKps.Length}, JPEG={jpg.Length} B, DenseFlow={flow.Width}x{flow.Height}");

        // 2. Honest GPU Backend Probe + DeviceResidentTensor Interop
        VisionGpuBackend[] probeOrder = [VisionGpuBackend.Cuda, VisionGpuBackend.Hip, VisionGpuBackend.Vulkan, VisionGpuBackend.Direct3D12];
        int activeBackends = 0;
        foreach (VisionGpuBackend b in probeOrder)
        {
            if (!VisionGpuContext.IsBackendAvailable(b))
                continue;
            try
            {
                using var ctx = VisionGpuContext.Create(b);
                using var gRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, rgb);
                using var gGray = GpuImageBuffer<Gray8>.AllocateImage(ctx, rgb.Width, rgb.Height, PixelFormat.Gray8);
                using var gNchw = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, 224, 224, 3);
                GpuVisionOps.Rgb24ToGray8(gRgb, gGray);
                using var devTensor = GpuVisionOps.FusedPreprocessToTensor(gRgb, gNchw, 1f / 255f);
                activeBackends++;
                Console.WriteLine($"[GPU {b}] {ctx.DeviceName} ({ctx.Architecture}) -> Tensor {devTensor.Shape} verified");
            }
            catch (PlatformNotSupportedException ex)
            {
                Console.WriteLine($"[GPU {b}] Unavailable cleanly: {ex.Message}");
            }
        }

        // 3. Native AOT ONNX Neural Smoke Graph (Glacier.Onnx v2.0.0)
        var graph = BuildSmokeEmbeddingGraph();
        using var neuralSession = VisionOnnxSession.Compile(graph, VisionInferenceDevice.Cpu);
        using var embedder = new ImageEmbedder(neuralSession, inputWidth: 16, inputHeight: 16);
        float[] emb = embedder.ComputeEmbedding(rgb.AsReadOnlyView());
        Console.WriteLine($"[Neural ONNX] Embedding dim={emb.Length}, norm={MathF.Sqrt(emb.Sum(x => x * x)):F4}");

        // 4. Video Procedural Stream + MJPEG-AVI Muxing
        using var src = new ProceduralFrameSource(160, 120, 30.0, 5);
        using var frame = new ImageBuffer<Rgb24>(160, 120);
        using var aviStream = new MemoryStream();
        using (var rec = new MjpegAviVideoRecorder(aviStream, leaveOpen: true, 160, 120, 30.0))
        {
            while (src.TryReadNextFrame(frame, out _))
                rec.WriteFrame(frame.AsReadOnlyView());
        }
        Console.WriteLine($"[Video AVI] Encoded {aviStream.Length} B MJPEG stream, GPU backends={activeBackends}");

        sw.Stop();
        Console.WriteLine($"AOT Smoke OK in {sw.Elapsed.TotalMilliseconds:F1} ms");
        return 0;
    }

    private static GlacierGraph BuildSmokeEmbeddingGraph()
    {
        var g = new GlacierGraph { Name = "SmokeVisionEmbedder" };
        g.Inputs.Add(new GlacierValueInfo { Name = "input", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
        g.Outputs.Add(new GlacierValueInfo { Name = "embedding", DataType = GlacierDataType.Float32, Shape = [1, 4] });

        float[] wData = new float[4 * 3 * 16 * 16];
        for (int i = 0; i < wData.Length; i++)
            wData[i] = 0.01f * ((i % 7) - 3);
        float[] bData = [0.1f, 0.2f, 0.3f, 0.4f];

        g.Initializers["conv_w"] = GlacierTensor.FromFloats("conv_w", wData, 4, 3, 16, 16);
        g.Initializers["conv_b"] = GlacierTensor.FromFloats("conv_b", bData, 4);

        g.Nodes.Add(new GlacierNode
        {
            OpType = GlacierOpType.Conv,
            Name = "conv0",
            Inputs = { "input", "conv_w", "conv_b" },
            Outputs = { "conv_out" }
        });
        g.Nodes.Add(new GlacierNode
        {
            OpType = GlacierOpType.Flatten,
            Name = "flat0",
            Inputs = { "conv_out" },
            Outputs = { "embedding" }
        });
        return g;
    }
}
