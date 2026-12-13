![Glacier.Vision Banner](assets/banner.jpg)

# Glacier.Vision

[![NuGet CI](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vision.svg)](https://www.nuget.org/packages/Glacier.Vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)

Pure C# .NET 10 classical Computer Vision engine and Photino.Blazor desktop workbench (`Glacier Vision Studio`).

## Overview

`Glacier.Vision` delivers SIMD-accelerated image processing, edge detection, morphology, feature matching, geometric warps, and optical flow in pure managed C#. Every hot-path operator processes contiguous `Span<T>` and `ArrayPool<T>`-backed `ImageBuffer<T>` memory with zero steady-state heap allocations.

- **Target Framework:** `.NET 10` (`net10.0`), Native AOT compatible (`IsAotCompatible = true`).
- **SIMD Vectorization:** Hardware intrinsics across `Vector512<T>`, `Vector256<T>`, and `Vector128<T>` with portable scalar tails.
- **Zero Third-Party Bloat:** Zero external NuGet dependencies in `Glacier.Vision`; optional PNG/JPEG interop bridges to `Glacier.Graphics`.
- **Desktop Workbench:** `Glacier.Vision.App` provides an interactive Photino.Blazor pipeline studio with live split/side-by-side/overlay inspection and real-time allocation telemetry.

## Quick Start

1. Reference `Glacier.Vision` in your `.NET 10` project.
2. Allocate reusable `ImageBuffer<Rgb24>` and `ImageBuffer<Gray8>` buffers.
3. Pass `ReadOnlyImageView<T>` and `ImageView<T>` spans to any SIMD operator.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Io;

using var rgb = ProceduralPatterns.CreateSyntheticScene(640, 480);
using var gray = ImageBuffer.CreateGray8(640, 480);
using var blurred = ImageBuffer.CreateGray8(640, 480);
using var edges = ImageBuffer.CreateGray8(640, 480);

ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), blurred.AsView(), sigma: 1.4f);
EdgeDetectors.Canny(blurred.AsReadOnlyView(), edges.AsView(), lowThreshold: 45f, highThreshold: 130f);

byte[] pngBytes = ImageCodecBridge.EncodePng(edges.AsReadOnlyView());
```

## Capabilities

| Module | Operators | Memory Behavior |
| :--- | :--- | :--- |
| **Core** | `ImageBuffer<T>`, `ImageView<T>`, `ReadOnlyImageView<T>`, ROI slicing | `ArrayPool<T>` pooled, 64-byte stride aligned |
| **Color** | BT.601 `Rgb24`/`Rgba32` to `Gray8`, `HsvF`, CIE `LabF` | `0 B` steady-state heap allocation |
| **Filters** | Separable `GaussianBlur`, `BoxBlur`, `MedianFilter`, `BilateralFilter`, `Convolve2D`, `UnsharpMask` | `0 B` steady-state (`GaussianBlur`, `BoxBlur`) |
| **Edges** | `Sobel`, `Scharr`, `Laplacian`, 4-stage `Canny` | `0 B` steady-state (`Sobel`) |
| **Threshold** | `Binary`, `Otsu`, `AdaptiveMean`, `AdaptiveGaussian` | `0 B` steady-state (`Binary`) |
| **Morphology** | `Erode`, `Dilate`, `Open`, `Close`, `MorphGradient`, `TopHat`, `BlackHat` | `0 B` steady-state (`Box` shape) |
| **Features** | `ConnectedComponents`, `FindContours`, `HarrisCorners`, `Fast9Corners`, `ExtractOrbFeatures`, `MatchDescriptorsHamming` | Stack/pooled Union-Find & 256-bit `PopCount` |
| **Geometry** | `Resize`, `Rotate`, `WarpAffine`, `WarpPerspective`, `FindHomography`, `MatchTemplate` | Zero-copy view resampling |
| **Motion** | `FrameDifferenceMotionMask`, pyramidal `LucasKanadeSparse` | `0 B` steady-state (`FrameDifferenceMotionMask`) |
| **Enhance** | `ComputeHistogram`, `EqualizeHistogram`, bilinear `Clahe` | Stack histogram & pooled tile LUTs |
| **I/O** | Built-in BMP/PPM/PGM, PNG/JPEG via `Glacier.Graphics`, 5 procedural test patterns | Unified `DecodeAuto` dispatch |

## Documentation Suite

- [Architecture Blueprint (`ARCHITECTURE.md`)](ARCHITECTURE.md)
- [Usage & Integration Recipes (`USAGE.md`)](USAGE.md)
- [Hardware Benchmarks (`BENCHMARKS.md`)](BENCHMARKS.md)
- [Tutorial: Getting Started](docs/tutorials/01_getting_started.md)
- [How-To: Zero-Allocation Pipelines](docs/how-to/custom_pipeline_zero_alloc.md)
- [API Reference](docs/reference/api_surface.md)
- [Explanation: Design Rationale](docs/explanation/architecture_rationale.md)
