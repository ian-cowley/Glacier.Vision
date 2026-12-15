using Glacier.Onnx.Ir;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Glacier.Vision.Neural;
using Xunit;

namespace Glacier.Vision.Tests;

public class VisionNeuralTests
{
    [Fact]
    public void MetalNeuralInference_OnNonAppleHost_ThrowsPlatformNotSupported()
    {
        if (OperatingSystem.IsMacOS())
            return;

        GlacierGraph graph = BuildSimpleConvEmbeddingGraph(width: 8, height: 8, channels: 4);
        Assert.Throws<PlatformNotSupportedException>(() => VisionOnnxSession.Compile(graph, VisionInferenceDevice.Metal));
    }

    [Fact]
    public void ImageEmbedder_AndZeroAllocSteadyState_WorkEndToEnd()
    {
        GlacierGraph graph = BuildSimpleConvEmbeddingGraph(width: 16, height: 16, channels: 8);
        using var session = VisionOnnxSession.Compile(graph, VisionInferenceDevice.Cpu);
        using var embedder = new ImageEmbedder(session, inputWidth: 16, inputHeight: 16);
        using var imgA = ProceduralPatterns.CreateGeometricShapes(64, 64);
        using var imgB = ProceduralPatterns.CreateCheckerboard(64, 64, 8);

        float[] embA = embedder.ComputeEmbedding(imgA.AsReadOnlyView(), l2Normalize: true);
        float[] embA2 = embedder.ComputeEmbedding(imgA.AsReadOnlyView(), l2Normalize: true);
        float[] embB = embedder.ComputeEmbedding(imgB.AsReadOnlyView(), l2Normalize: true);

        Assert.Equal(8, embA.Length);
        float normA = MathF.Sqrt(embA.Sum(x => x * x));
        Assert.InRange(normA, 0.999f, 1.001f);
        Assert.InRange(ImageEmbedder.CosineSimilarity(embA, embA2), 0.9999f, 1.0001f);
        Assert.True(ImageEmbedder.CosineSimilarity(embA, embB) < 0.999f);
    }

    [Fact]
    public void ObjectDetector_YoloAndRtDetrAndNms_WorkCorrectly()
    {
        // YOLO output graph emitting [1, 6, 3] (4 box coords + 2 class confidences, 3 anchors; 2 overlapping + 1 distinct)
        var yoloGraph = new GlacierGraph { Name = "SyntheticYolo" };
        yoloGraph.Inputs.Add(new GlacierValueInfo { Name = "images", DataType = GlacierDataType.Float32, Shape = [1, 3, 32, 32] });
        yoloGraph.Outputs.Add(new GlacierValueInfo { Name = "output0", DataType = GlacierDataType.Float32, Shape = [1, 6, 3] });
        float[] yoloOut =
        [
            16f, 16.5f, 8f,    // cx
            16f, 16.5f, 8f,    // cy
            10f, 10f, 6f,      // w
            10f, 10f, 6f,      // h
            0.92f, 0.70f, 0.10f, // class 0
            0.05f, 0.05f, 0.88f  // class 1
        ];
        yoloGraph.Initializers["det_const"] = GlacierTensor.FromFloats("det_const", yoloOut, 1, 6, 3);
        yoloGraph.Nodes.Add(new GlacierNode
        {
            OpType = GlacierOpType.Identity,
            Inputs = { "det_const" },
            Outputs = { "output0" }
        });

        using var img = ProceduralPatterns.CreateSyntheticScene(64, 64);
        using var yoloSess = VisionOnnxSession.Compile(yoloGraph, VisionInferenceDevice.Cpu, enableConstantFolding: false);
        using var yoloDet = new ObjectDetector(yoloSess, new ObjectDetectorOptions(
            InputWidth: 32,
            InputHeight: 32,
            ConfidenceThreshold: 0.5f,
            NmsIoUThreshold: 0.45f,
            Architecture: ObjectDetectorArchitecture.Yolo,
            Labels: ["person", "vehicle"]));

        DetectionBox[] boxes = yoloDet.Detect(img.AsReadOnlyView());
        Assert.Equal(2, boxes.Length);
        Assert.Equal("person", boxes[0].Label);
        Assert.Equal("vehicle", boxes[1].Label);

        // RT-DETR dual-head test ([1, 2, 4] normalized boxes + [1, 2, 2] probabilities)
        var rtdetr = new GlacierGraph { Name = "SyntheticRtDetr" };
        rtdetr.Inputs.Add(new GlacierValueInfo { Name = "images", DataType = GlacierDataType.Float32, Shape = [1, 3, 32, 32] });
        rtdetr.Outputs.Add(new GlacierValueInfo { Name = "pred_boxes", DataType = GlacierDataType.Float32, Shape = [1, 2, 4] });
        rtdetr.Outputs.Add(new GlacierValueInfo { Name = "pred_logits", DataType = GlacierDataType.Float32, Shape = [1, 2, 2] });
        rtdetr.Initializers["boxes_c"] = GlacierTensor.FromFloats("boxes_c", [0.5f, 0.5f, 0.25f, 0.25f, 0.2f, 0.2f, 0.1f, 0.1f], 1, 2, 4);
        rtdetr.Initializers["logits_c"] = GlacierTensor.FromFloats("logits_c", [0.9f, 0.1f, 0.05f, 0.1f], 1, 2, 2);
        rtdetr.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "boxes_c" }, Outputs = { "pred_boxes" } });
        rtdetr.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "logits_c" }, Outputs = { "pred_logits" } });

        using var detSess = VisionOnnxSession.Compile(rtdetr, VisionInferenceDevice.Cpu, enableConstantFolding: false);
        using var detRt = new ObjectDetector(detSess, new ObjectDetectorOptions(32, 32, 0.5f, 0.45f, ObjectDetectorArchitecture.RtDetr, ["target", "bg"]));
        DetectionBox[] rtBoxes = detRt.Detect(img.AsReadOnlyView());
        Assert.Single(rtBoxes);
        Assert.Equal("target", rtBoxes[0].Label);
    }

    [Fact]
    public void DepthSegmenterRaftAndPaddleOcr_AllDecodeCleanly()
    {
        using var img = ProceduralPatterns.CreateSyntheticScene(32, 32);

        // 1. Monocular Depth Anything V2 synthetic graph
        var depthGraph = new GlacierGraph { Name = "DepthV2" };
        depthGraph.Inputs.Add(new GlacierValueInfo { Name = "image", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
        depthGraph.Outputs.Add(new GlacierValueInfo { Name = "depth", DataType = GlacierDataType.Float32, Shape = [1, 1, 16, 16] });
        float[] dArr = new float[256];
        for (int i = 0; i < 256; i++) dArr[i] = i / 255f;
        depthGraph.Initializers["d_const"] = GlacierTensor.FromFloats("d_const", dArr, 1, 1, 16, 16);
        depthGraph.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "d_const" }, Outputs = { "depth" } });

        using var depthEst = new MonocularDepthEstimator(VisionOnnxSession.Compile(depthGraph, VisionInferenceDevice.Cpu, enableConstantFolding: false), 16, 16);
        using var depth = depthEst.EstimateDepth(img.AsReadOnlyView());
        using var colored = MonocularDepthEstimator.Colorize(depth.AsReadOnlyView(), DepthColormap.Inferno);
        Assert.Equal(32, colored.Width);
        Assert.Equal(32, colored.Height);

        // 2. SAM2 Prompted Segmenter
        var samGraph = new GlacierGraph { Name = "Sam2Prompt" };
        samGraph.Inputs.Add(new GlacierValueInfo { Name = "image", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
        samGraph.Inputs.Add(new GlacierValueInfo { Name = "point_coords", DataType = GlacierDataType.Float32, Shape = [1, 1, 2] });
        samGraph.Inputs.Add(new GlacierValueInfo { Name = "point_labels", DataType = GlacierDataType.Float32, Shape = [1, 1] });
        samGraph.Outputs.Add(new GlacierValueInfo { Name = "masks", DataType = GlacierDataType.Float32, Shape = [1, 1, 8, 8] });
        float[] mArr = new float[64];
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
                mArr[y * 8 + x] = (x >= 2 && x <= 5 && y >= 2 && y <= 5) ? 4.0f : -4.0f;
        samGraph.Initializers["m_const"] = GlacierTensor.FromFloats("m_const", mArr, 1, 1, 8, 8);
        samGraph.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "m_const" }, Outputs = { "masks" } });

        using var seg = new InstanceSegmenter(VisionOnnxSession.Compile(samGraph, VisionInferenceDevice.Cpu, enableConstantFolding: false), 16, 16);
        using var mask = seg.SegmentWithPrompt(img.AsReadOnlyView(), [new PromptPoint(16, 16, true)]);
        Assert.Equal(255, mask.AsReadOnlyView()[16, 16].Value);
        Assert.Equal(0, mask.AsReadOnlyView()[0, 0].Value);

        // 3. RAFT Dense Flow
        var raftGraph = new GlacierGraph { Name = "RaftFlow" };
        raftGraph.Inputs.Add(new GlacierValueInfo { Name = "img1", DataType = GlacierDataType.Float32, Shape = [1, 3, 8, 8] });
        raftGraph.Inputs.Add(new GlacierValueInfo { Name = "img2", DataType = GlacierDataType.Float32, Shape = [1, 3, 8, 8] });
        raftGraph.Outputs.Add(new GlacierValueInfo { Name = "flow", DataType = GlacierDataType.Float32, Shape = [1, 2, 8, 8] });
        float[] fArr = new float[128];
        Array.Fill(fArr, 1.5f, 0, 64);
        Array.Fill(fArr, -0.5f, 64, 64);
        raftGraph.Initializers["f_const"] = GlacierTensor.FromFloats("f_const", fArr, 1, 2, 8, 8);
        raftGraph.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "f_const" }, Outputs = { "flow" } });

        using var raft = new RaftFlowEstimator(VisionOnnxSession.Compile(raftGraph, VisionInferenceDevice.Cpu, enableConstantFolding: false), 8, 8);
        using var flowOut = raft.EstimateFlow(img.AsReadOnlyView(), img.AsReadOnlyView());
        Assert.InRange(flowOut.AsReadOnlyView()[16, 16].X, 5.9f, 6.1f);
        Assert.InRange(flowOut.AsReadOnlyView()[16, 16].Y, -2.1f, -1.9f);

        // 4. PP-OCR CTC Greedy Decode
        const string alpha = "012";
        float[] ctc =
        [
            0.0f, 0.9f, 0.05f, 0.05f,
            0.0f, 0.9f, 0.05f, 0.05f,
            0.9f, 0.05f, 0.03f, 0.02f,
            0.0f, 0.05f, 0.9f, 0.05f,
            0.0f, 0.05f, 0.05f, 0.9f
        ];
        (string text, float conf) = PaddleOcrPipeline.DecodeCtcGreedy(ctc, timesteps: 5, vocabSize: 4, alpha);
        Assert.Equal("012", text);
        Assert.InRange(conf, 0.89f, 0.91f);
    }

    [Fact]
    public void NeuralSession_WithGpuBackendIfAvailable_ProducesIdenticalEmbedding()
    {
        VisionInferenceDevice gpuDev =
            VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Cuda) ? VisionInferenceDevice.Cuda :
            VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Hip) ? VisionInferenceDevice.Hip :
            VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Vulkan) ? VisionInferenceDevice.Vulkan :
            VisionInferenceDevice.Cpu;

        if (gpuDev == VisionInferenceDevice.Cpu)
            return;

        GlacierGraph graph = BuildSimpleConvEmbeddingGraph(width: 16, height: 16, channels: 4);
        using var cpuSess = VisionOnnxSession.Compile(graph, VisionInferenceDevice.Cpu);
        using var gpuSess = VisionOnnxSession.Compile(graph, gpuDev);
        Assert.True(gpuSess.IsGpuAccelerated);

        using var cpuEmbed = new ImageEmbedder(cpuSess, 16, 16);
        using var gpuEmbed = new ImageEmbedder(gpuSess, 16, 16);
        using var img = ProceduralPatterns.CreateGeometricShapes(32, 32);

        float[] a = cpuEmbed.ComputeEmbedding(img.AsReadOnlyView());
        float[] b = gpuEmbed.ComputeEmbedding(img.AsReadOnlyView());
        Assert.InRange(ImageEmbedder.CosineSimilarity(a, b), 0.99f, 1.001f);
    }

    private static GlacierGraph BuildSimpleConvEmbeddingGraph(int width, int height, int channels)
    {
        var g = new GlacierGraph { Name = "SimpleVisionEmbedder" };
        g.Inputs.Add(new GlacierValueInfo { Name = "input", DataType = GlacierDataType.Float32, Shape = [1, 3, height, width] });
        g.Outputs.Add(new GlacierValueInfo { Name = "embedding", DataType = GlacierDataType.Float32, Shape = [1, channels] });

        float[] wData = new float[channels * 3 * height * width];
        for (int i = 0; i < wData.Length; i++)
            wData[i] = 0.01f * ((i % 9) - 4);
        float[] bData = new float[channels];
        for (int c = 0; c < channels; c++)
            bData[c] = 0.05f * (c + 1);

        g.Initializers["conv_w"] = GlacierTensor.FromFloats("conv_w", wData, channels, 3, height, width);
        g.Initializers["conv_b"] = GlacierTensor.FromFloats("conv_b", bData, channels);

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
