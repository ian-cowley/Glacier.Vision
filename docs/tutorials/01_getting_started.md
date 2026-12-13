# Tutorial: Getting Started with Glacier.Vision

This tutorial builds a working Computer Vision pipeline in pure C# `.NET 10` in under 10 minutes.

## Prerequisites

- Install the `.NET 10` SDK.
- Clone the repository containing `Glacier.Vision`.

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
2. Run `EdgeDetectors.Canny` on the grayscale view.

```csharp
using Glacier.Vision.Edges;

using var edges = ImageBuffer.CreateGray8(640, 480);
EdgeDetectors.Canny(gray.AsReadOnlyView(), edges.AsView(), lowThreshold: 45f, highThreshold: 130f, sigma: 1.4f);
```

## Step 4: Save the Output as PNG

1. Pass `edges.AsReadOnlyView()` to `ImageCodecBridge.EncodePng`.
2. Write the returned byte array to `edges.png`.

```csharp
byte[] png = ImageCodecBridge.EncodePng(edges.AsReadOnlyView());
File.WriteAllBytes("edges.png", png);
```

## Next Steps

- Read [How-To: Build Zero-Allocation Pipelines](../how-to/custom_pipeline_zero_alloc.md) to remove per-frame GC allocations.
- Launch `Glacier.Vision.App` to explore interactive filters and overlays visually.
