# Tutorial: Getting Started with Glacier.Vision

This tutorial builds a working Computer Vision pipeline in pure C# `.NET 10` (`v2.0.1`, targeting `Glacier.Graphics 2.0.0`, `Glacier.Gpu 2.0.0`, `Glacier.Tensor 2.0.0`, and `Glacier.Onnx 2.0.0`) in under 10 minutes.

## Prerequisites

- Install the `.NET 10` SDK.
- Clone the repository containing `Glacier.Vision` (or add `Glacier.Vision`, `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, `Glacier.Vision.Video` NuGet packages).

## Step 1: Create a Procedural Test Frame

1. Create a `640x480` synthetic RGB scene with `ProceduralPatterns.CreateSyntheticScene`.
2. Wrap the buffer in a `using` statement to return pooled memory on disposal.

```csharp
using Glacier.Vision.Core;
using Glacier.Vision.Io;

using var sourceRgb = ProceduralPatterns.CreateSyntheticScene(640, 480);
```

## Step 2: Convert RGB to Grayscale

1. Create a pooled `Gray8` buffer matching the source dimensions.
2. Call `ColorConverter.Rgb24ToGray8` using `AsReadOnlyView()` and `AsView()`.

```csharp
using Glacier.Vision.Color;

using var gray = ImageBuffer.CreateGray8(640, 480);
ColorConverter.Rgb24ToGray8(sourceRgb.AsReadOnlyView(), gray.AsView());
```

## Step 3: Smooth and Detect Canny Edges

1. Create a destination `Gray8` buffer for the edge map.
2. Run `EdgeDetectors.Canny` on the grayscale view (`Vector512` sector-quantized hysteresis).

```csharp
using Glacier.Vision.Edges;

using var edges = ImageBuffer.CreateGray8(640, 480);
EdgeDetectors.Canny(gray.AsReadOnlyView(), edges.AsView(), lowThreshold: 45f, highThreshold: 130f, sigma: 1.4f);
```

## Step 4: Save the Output as PNG

1. Pass `edges.AsReadOnlyView()` to `ImageCodecBridge.EncodePng` (backed by `Glacier.Graphics 2.0.0`).
2. Write the returned byte array to `edges.png`.

```csharp
byte[] png = ImageCodecBridge.EncodePng(edges.AsReadOnlyView());
File.WriteAllBytes("edges.png", png);
```

## Next Steps

- Continue to [Tutorial: Glacier.Vision 2.0 Deep Dive](02_v2_deep_dive.md) for AVX-512 pipelines, `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, 3D stereo/PnP, and video streaming.
- Read the [User Manual](../manual.md) for buffer lifecycles, operators, and `Glacier Vision Studio` shortcuts.
- Read [How-To: Build Zero-Allocation Pipelines](../how-to/custom_pipeline_zero_alloc.md) for `VisionArena`, `PinnedImageBuffer<T>`, and `Glacier.Vision.Gpu` (`VisionGpuContext` / `GpuImageBuffer<T>`).
- Read [API Reference](../reference/api_surface.md) for `CameraCalibration3D`, `StereoVision`, `DisDense`, `VisionOnnxSession`, and `Glacier.Vision.Video`.
- Check [Benchmarks](../benchmarks.md) for `v2.0` CPU AVX-512, CUDA, AMD ROCm/HIP, Vulkan, Direct3D 12, and ONNX throughput numbers.
- Launch `Glacier.Vision.App` (`dotnet run --project src/Glacier.Vision.App/Glacier.Vision.App.csproj -c Release`) to explore filters, optical flow, depth maps, and video streams visually.
