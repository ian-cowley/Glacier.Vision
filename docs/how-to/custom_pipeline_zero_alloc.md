# How-To: Build Zero-Allocation CV Pipelines

This guide shows how to execute `Glacier.Vision` operators with `0 B` steady-state managed heap allocations.

## Prerequisites

- Use `.NET 10` Release builds (`-c Release`) so TieredPGO and SIMD intrinsics optimize hot loops.
- Pre-allocate `ImageBuffer<T>` instances outside the frame processing loop.

## Steps

1. Allocate one set of input, scratch, and output `ImageBuffer<T>` objects during startup.
2. Pass `AsReadOnlyView()` and `AsView()` structs to each operator inside your loop.
3. Run one warmup pass before measuring allocations so `ArrayPool<T>.Shared` populates thread-local buckets.
4. Measure thread allocations with `GC.GetAllocatedBytesForCurrentThread()` before and after each frame.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Morphology;

using var rgb = new ImageBuffer<Rgb24>(640, 480);
using var gray = new ImageBuffer<Gray8>(640, 480);
using var blur = new ImageBuffer<Gray8>(640, 480);
using var edges = new ImageBuffer<Gray8>(640, 480);
using var dilated = new ImageBuffer<Gray8>(640, 480);

// Warm up ArrayPool<T>.Shared buckets once.
ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blur.AsView(), 1.4f);
EdgeDetectors.Sobel(blur.AsReadOnlyView(), edges.AsView());
MorphologyOps.Dilate(edges.AsReadOnlyView(), dilated.AsView(), 1, MorphShape.Box);

long startBytes = GC.GetAllocatedBytesForCurrentThread();
ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blur.AsView(), 1.4f);
EdgeDetectors.Sobel(blur.AsReadOnlyView(), edges.AsView());
MorphologyOps.Dilate(edges.AsReadOnlyView(), dilated.AsView(), 1, MorphShape.Box);
long allocated = GC.GetAllocatedBytesForCurrentThread() - startBytes;
// allocated == 0
```

> [!NOTE]
> `FindContours`, `HarrisCorners`, `Fast9Corners`, and `ExtractOrbFeatures` return managed arrays for variable-length feature lists.
> Pixel-to-pixel SIMD operators (`ColorConverter`, `GaussianBlur`, `BoxBlur`, `Sobel`, `Binary`, `MorphologyOps`, `FrameDifferenceMotionMask`) allocate `0 B`.
