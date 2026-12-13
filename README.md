![Glacier.Vision Banner](assets/banner.jpg)

# Glacier.Vision

[![NuGet CI](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vision.svg)](https://www.nuget.org/packages/Glacier.Vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Vision` is a pure C# classical Computer Vision library and Photino.Blazor desktop workbench (`Glacier Vision Studio`) for .NET 10+. It replaces native C++ OpenCV wrappers (`cv2` / `OpenCvSharp`) with managed SIMD image filters, edge detectors, morphology, feature matching, geometric warps, and optical flow.

Hot-path operators process contiguous `Span<T>` views (`ImageView<T>` / `ReadOnlyImageView<T>`) over 64-byte stride-aligned `ArrayPool<T>` buffers (`ImageBuffer<T>`), dispatching across `Vector512<T>`, `Vector256<T>`, and `Vector128<T>` with `0 B` steady-state heap allocations and Native AOT compatibility (`IsAotCompatible=true`).

![Glacier.Vision Overview](assets/overview.jpg)

## Quick Start

Install from NuGet:

```bash
dotnet add package Glacier.Vision
```

Convert a frame to grayscale, smooth with Gaussian blur, detect Canny edges, and encode PNG:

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

Or launch `Glacier Vision Studio` from a local clone:

```bash
dotnet run --project src/Glacier.Vision.App/Glacier.Vision.App.csproj -c Release
```

## Key Capabilities

| Module | Operators | Memory Behavior |
| :--- | :--- | :--- |
| **Core & I/O** | `ImageBuffer<T>`, `ImageView<T>`, ROI `Slice`, BMP/PPM/PGM, PNG/JPEG via `Glacier.Graphics` | `ArrayPool<T>` pooled, 64-byte stride aligned |
| **Color & Enhance** | BT.601 `Rgb24`/`Rgba32` to `Gray8`, `HsvF`, CIE `LabF`, histogram equalization, `Clahe` | `0 B` steady-state heap allocation |
| **Filters & Edges** | Separable `GaussianBlur`, `BoxBlur`, `MedianFilter`, `BilateralFilter`, `Sobel`, `Scharr`, 4-stage `Canny` | `0 B` steady-state (`GaussianBlur`, `BoxBlur`, `Sobel`) |
| **Threshold & Morphology** | `Binary`, `Otsu`, `AdaptiveMean`, `Erode`, `Dilate`, `Open`, `Close`, `TopHat`, `BlackHat` | `0 B` steady-state (`Binary`, `Box` morphology) |
| **Features, Geometry & Motion** | `ConnectedComponents`, `FindContours`, `Fast9Corners`, `ExtractOrbFeatures`, `FindHomography`, `LucasKanadeSparse` | Stack/pooled Union-Find & 256-bit `PopCount` |

## Benchmarks

Measured in `Release` on Windows 11 (`.NET 10.0.16`, `Vector512=True`, 24 logical processors):

| Operator | VGA (`640x480`) | Full HD (`1920x1080`) | Steady-State Alloc |
| :--- | ---: | ---: | ---: |
| `Rgb24ToGray8` (SIMD) | `0.096 ms` (`10,410 FPS`) | `0.609 ms` (`1,642 FPS`) | **`0 B/op`** |
| `GaussianBlur` ($\sigma=1.4$) | `0.606 ms` (`1,649 FPS`) | `3.742 ms` (`267 FPS`) | **`0 B/op`** |
| `Sobel` (SIMD) | `0.191 ms` (`5,241 FPS`) | `1.258 ms` (`795 FPS`) | **`0 B/op`** |
| `Canny` (4-stage) | `3.416 ms` (`293 FPS`) | `21.898 ms` (`46 FPS`) | **`0 B/op`** |
| `BinaryThreshold` (SIMD) | `0.006 ms` (`178,221 FPS`) | `0.047 ms` (`21,435 FPS`) | **`0 B/op`** |

Reproduce with `dotnet run --project benchmarks/Glacier.Vision.Benchmarks/Glacier.Vision.Benchmarks.csproj -c Release`, and see [BENCHMARKS.md](BENCHMARKS.md) for all 12 operators.

## Go Deeper

- [Tutorial: Getting Started](docs/tutorials/01_getting_started.md) — build a grayscale + Canny edge pipeline in pure C#
- [Usage & Integration Recipes](USAGE.md) — end-to-end recipes and `Glacier Vision Studio` guide
- [How-To: Zero-Allocation Pipelines](docs/how-to/custom_pipeline_zero_alloc.md) — remove per-frame GC allocations
- [Architecture Blueprint](ARCHITECTURE.md) — Arc42 specification (`DMC-GLACIER-VISION-040-001`)
- [API Reference](docs/reference/api_surface.md) and [Architecture Rationale](docs/explanation/architecture_rationale.md)

## Part of the Glacier Ecosystem

`Glacier.Vision` connects classical image processing into the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem) using shared managed buffers and zero-copy views:

- [Glacier.Graphics](https://github.com/ian-cowley/Glacier.Graphics) — pure managed PNG and JPEG codecs bridged by `ImageCodecBridge`
- [Glacier.Onnx](https://github.com/ian-cowley/Glacier.Onnx) — INT8/FP32 vision model inference (`MobileNet`, `SqueezeNet`)
- [Glacier.Media](https://github.com/ian-cowley/Glacier.Media) — generative audio, image, and video pipelines
- [Glacier.Plot](https://github.com/ian-cowley/Glacier.Plot) — high-FPS 2D plotting for histograms and feature telemetry

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
