# How-To: Build Zero-Allocation CV Pipelines

This guide shows how to execute `Glacier.Vision` (`v2.1.0`) operators—including `VisionArena` feature extraction and `Glacier.Vision.Gpu` (`Glacier.Gpu 2.1.0`) device buffers—with `0 B` steady-state managed heap allocations.

## Prerequisites

- Use `.NET 10` Release builds (`-c Release`) so TieredPGO and SIMD intrinsics optimize hot loops.
- Pre-allocate `ImageBuffer<T>` (or `PinnedImageBuffer<T>` / `VisionArena`) instances outside the frame processing loop.

## Steps (CPU SIMD Pipeline)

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

## Zero-Alloc Feature & Neural Pipelines

- **Span-Based Features (`VisionArena`):** Use the `Span<T>` overloads of `FeatureDetectors.ConnectedComponents`, `Fast9Corners`, `ShiTomasiCorners`, `CornerSubPix`, `ExtractOrbFeatures`, and `OpticalFlow.DisDense` with pre-allocated destination spans (`0 B/op` verified across VGA and 1080p in `docs/benchmarks.md`).
- **Device-Resident GPU (`Glacier.Vision.Gpu`):** Reuse `VisionGpuContext` and `GpuImageBuffer<T>` across frames, calling `GpuVisionOps.FusedPreprocessToTensor` + `AsDeviceTensor()` (`Glacier.Tensor 2.1.0` `DeviceResidentTensor<T>`) to feed neural models in VRAM or Apple Silicon UMA without host round-trips.
- **Neural ONNX (`Glacier.Vision.Neural`):** `VisionOnnxSession` binds `ExecutionWorkspace` (`Glacier.Onnx 2.1.0`) so steady-state `GraphSession` execution avoids per-frame tensor array churn.

> [!NOTE]
> Array-returning convenience overloads (`FindContours`, `HarrisCorners`, `Fast9Corners`, `ExtractOrbFeatures`) allocate managed arrays for variable-length outputs; prefer `Span<T>` overloads inside tight frame loops.
