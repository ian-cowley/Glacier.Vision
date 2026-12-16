# Tutorial: Glacier.Vision 2.0 Deep Dive

This tutorial chains `Glacier.Vision 2.0` AVX-512 pipelines, `Glacier.Vision.Gpu` VRAM kernels, `Glacier.Vision.Neural` inference, 3D stereo reconstruction, and `Glacier.Vision.Video` frame streaming in pure C# `.NET 10`.

---

## Architecture Overview

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#0f1014', 'primaryColor': '#181a20', 'primaryTextColor': '#e6edf3', 'primaryBorderColor': '#06b6d4', 'lineColor': '#06b6d4', 'secondaryColor': '#181a20', 'tertiaryColor': '#0f1014'}}}%%
flowchart LR
    V["Video / ImageBuffer"] --> CPU["AVX-512 SIMD + VisionArena (0 B/op)"]
    V --> GPU["VisionGpuContext (CUDA / HIP / Vulkan / D3D12)"]
    GPU --> T["DeviceResidentTensor (Fused NCHW)"]
    CPU --> N["VisionOnnxSession (Depth / YOLO / RAFT)"]
    CPU --> G3D["StereoSGBM + SolvePnPRansac"]
```

---

## 1. Zero-Allocation AVX-512 Pipelines

Allocating a fresh `byte[]` per `1080p` frame gives the garbage collector plenty of cardio and your frame rate plenty of hiccups. Pre-allocate `ImageBuffer<T>` pairs outside your loop, pass `ReadOnlyImageView<T>` / `ImageView<T>`, and verify `0L` managed allocations after one warmup pass.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;

using var rgb = ProceduralPatterns.CreateSyntheticScene(640, 480);
using var gray = ImageBuffer.CreateGray8(640, 480);
using var blurred = ImageBuffer.CreateGray8(640, 480);
using var edges = ImageBuffer.CreateGray8(640, 480);

// Warm up JIT tiering before measuring heap bytes.
ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blurred.AsView(), sigma: 1.4f, radius: 2);
EdgeDetectors.Canny(blurred.AsReadOnlyView(), edges.AsView(), lowThreshold: 45f, highThreshold: 130f);

long before = GC.GetAllocatedBytesForCurrentThread();
ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blurred.AsView(), sigma: 1.4f, radius: 2);
EdgeDetectors.Canny(blurred.AsReadOnlyView(), edges.AsView(), lowThreshold: 45f, highThreshold: 130f);
long deltaBytes = GC.GetAllocatedBytesForCurrentThread() - before;
// deltaBytes == 0L in steady state.
```

---

## 2. Multi-Vendor GPU Compute (`Glacier.Vision.Gpu`)

`VisionGpuContext` keeps pixels in VRAM across multiple kernels and bridges straight into `DeviceResidentTensor<float>` via `FusedPreprocessToTensor`.

If you ask for `VisionGpuBackend.Cuda` or `VisionGpuBackend.Metal` on a host without that hardware, `VisionGpuContext.Create` throws `PlatformNotSupportedException` instead of pretending your CPU is a discrete GPU.

```csharp
using Glacier.Tensor.Core;
using Glacier.Vision.Core;
using Glacier.Vision.Gpu;

if (VisionGpuContext.IsBackendAvailable(VisionGpuBackend.Auto))
{
    using var ctx = VisionGpuContext.Create(VisionGpuBackend.Auto);
    using var hostRgb = ProceduralPatterns.CreateSyntheticScene(640, 480);
    using var gpuRgb = GpuImageBuffer<Rgb24>.FromHostImage(ctx, hostRgb);
    using var gpuGray = GpuImageBuffer<Gray8>.AllocateImage(ctx, 640, 480, PixelFormat.Gray8);
    using var gpuBlur = GpuImageBuffer<Gray8>.AllocateImage(ctx, 640, 480, PixelFormat.Gray8);

    GpuVisionOps.Rgb24ToGray8(gpuRgb, gpuGray);
    GpuVisionOps.GaussianBlur(gpuGray, gpuBlur, radius: 2, sigma: 1.2f);

    using var tensorBuf = GpuImageBuffer<float>.AllocateTensorBuffer(ctx, 640, 480, channels: 3);
    using DeviceResidentTensor<float> nchw = GpuVisionOps.FusedPreprocessToTensor(
        gpuRgb,
        tensorBuf,
        scale: 1f / 255f,
        meanR: 0.485f, meanG: 0.456f, meanB: 0.406f,
        stdR: 0.229f, stdG: 0.224f, stdB: 0.225f);
}
```

---

## 3. Neural Vision (`Glacier.Vision.Neural`)

`VisionOnnxSession` pairs `Glacier.Onnx.Runtime.GraphSession` with a pooled `ExecutionWorkspace` so repeated frames reuse preallocated tensor buffers.

```csharp
using Glacier.Onnx.Ir;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Neural;

// Load a real ONNX detector, or compile an in-memory GlacierGraph for deterministic tests:
var graph = new GlacierGraph { Name = "SmokeDepth" };
graph.Inputs.Add(new GlacierValueInfo { Name = "image", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
graph.Outputs.Add(new GlacierValueInfo { Name = "depth", DataType = GlacierDataType.Float32, Shape = [1, 1, 16, 16] });
float[] weights = Enumerable.Range(0, 256).Select(i => i / 255f).ToArray();
graph.Initializers["d"] = GlacierTensor.FromFloats("d", weights, 1, 1, 16, 16);
graph.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "d" }, Outputs = { "depth" } });

using var frame = ProceduralPatterns.CreateSyntheticScene(128, 96);
using var session = VisionOnnxSession.Compile(graph, VisionInferenceDevice.Cpu, enableConstantFolding: false);
using var depthEst = new MonocularDepthEstimator(session, inputWidth: 16, inputHeight: 16);
using ImageBuffer<Float32> depthMap = depthEst.EstimateDepth(frame.AsReadOnlyView());
using ImageBuffer<Rgb24> heatmap = MonocularDepthEstimator.Colorize(depthMap.AsReadOnlyView(), DepthColormap.Inferno);
```

For production models, swap `VisionOnnxSession.Compile` with `ObjectDetector.Load("yolov8n.onnx")`, `InstanceSegmenter`, `ImageEmbedder`, `RaftFlowEstimator`, or `PaddleOcrPipeline`.

---

## 4. 3D Geometry, PnP Pose, and Stereo SGBM

`StereoVision.StereoSGBM` computes a 4-path Semi-Global Block Matching disparity map using 5x5 Census Hamming costs inside `VisionArena.ThreadShared`, then `ReprojectDisparityToDepth` turns disparities into metric $Z = f \cdot B / d$ depth.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;

using var leftRgb = ProceduralPatterns.CreateSyntheticScene(160, 120);
using var leftGray = ImageBuffer.CreateGray8(160, 120);
using var rightGray = ImageBuffer.CreateGray8(160, 120);
ColorConverter.Rgb24ToGray8(leftRgb.AsReadOnlyView(), leftGray.AsView());
ImageGeometry.WarpAffine(
    leftGray.AsReadOnlyView(),
    rightGray.AsView(),
    new AffineMatrix(1f, 0f, -6f, 0f, 1f, 0f),
    InterpolationMode.Bilinear);

using var disparity = new ImageBuffer<Float32>(160, 120);
using var depthMeters = new ImageBuffer<Float32>(160, 120);
StereoVision.StereoSGBM(leftGray.AsReadOnlyView(), rightGray.AsReadOnlyView(), disparity.AsView(), minDisparity: 0, numDisparities: 24);
StereoVision.ReprojectDisparityToDepth(disparity.AsReadOnlyView(), depthMeters.AsView(), focalLengthPx: 400f, baselineMeters: 0.1f);
```

For camera pose recovery from 3D-to-2D correspondences, pass `Point3f[]` and `Point2f[]` to `PerspectiveNPoint.SolvePnPRansac(objPts, imgPts, intrinsics, distortion, inlierMask, out Pose3D pose)`.

---

## 5. Video Ingestion and Motion Flow

`IVideoFrameSource` writes decoded RGB24 frames directly into caller-owned `ImageBuffer<Rgb24>` instances. Pair `ProceduralFrameSource` (or `MediaFoundationVideoSource` / `FFmpegVideoSource`) with `OpticalFlow.DisDense` and `MjpegAviVideoRecorder` to process and archive real frame-to-frame motion without allocating per frame.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Motion;
using Glacier.Vision.Video;

using var source = new ProceduralFrameSource(width: 320, height: 240, frameRate: 30.0, totalFrames: 10);
using var frame = ImageBuffer.CreateRgb24(320, 240);
using var prevGray = ImageBuffer.CreateGray8(320, 240);
using var currGray = ImageBuffer.CreateGray8(320, 240);
using var flow = new ImageBuffer<Point2f>(320, 240);
using var flowWheel = ImageBuffer.CreateRgb24(320, 240);
using var outStream = new MemoryStream();
using var recorder = new MjpegAviVideoRecorder(outStream, leaveOpen: true, 320, 240, frameRate: 30.0);

bool hasPrev = false;
while (source.TryReadNextFrame(frame, out _))
{
    ColorConverter.Rgb24ToGray8(frame.AsReadOnlyView(), currGray.AsView());
    if (hasPrev)
    {
        OpticalFlow.DisDense(prevGray.AsReadOnlyView(), currGray.AsReadOnlyView(), flow.AsView(), patchRadius: 5);
        OpticalFlow.FlowToColorWheel(flow.AsReadOnlyView(), flowWheel.AsView());
        recorder.WriteFrame(flowWheel.AsReadOnlyView());
    }
    currGray.AsView().CopyTo(prevGray.AsView());
    hasPrev = true;
}
```
