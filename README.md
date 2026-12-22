![Glacier.Vision Banner](assets/banner.jpg)

# Glacier.Vision

[![NuGet CI](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Vision/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vision.svg)](https://www.nuget.org/packages/Glacier.Vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Vision` (`v2.1.0`) is a pure C# + multi-vendor GPU Computer Vision ecosystem and Photino.Blazor desktop workbench (`Glacier Vision Studio`) for .NET 10+. It replaces native C++ OpenCV wrappers (`cv2` / `OpenCvSharp`) and Python/ONNX glue with zero-allocation AVX-512 / ARM64 NEON SIMD image filters, bare-metal CUDA / ROCm HIP / Vulkan / Direct3D 12 / Apple Metal 4 (`Apple11`) compute kernels (`Glacier.Vision.Gpu`), Native AOT ONNX vision models (`Glacier.Vision.Neural`), 3D camera calibration/PnP/SGBM stereo, dense optical flow, and hardware-capable video ingestion (`Glacier.Vision.Video`).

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

| Module | Operators | Memory & Hardware Behavior |
| :--- | :--- | :--- |
| **Core & Codecs (`Glacier.Vision`)** | `ImageBuffer<T>`, `PinnedImageBuffer<T>`, `VisionArena`, BMP/PPM/PNG/WebP/baseline `JpegEncoder`, zero-copy `DecodeJpeg` | `ArrayPool<T>` / 64B aligned, Native AOT clean |
| **Color, Depth & Enhance** | `Vector512` BT.601 `Rgb24`/`Bgr24`/`Rgba32`/`Bgra32`/`Nv12`, `ToPlanarTensor` (NCHW), `ColorizeDepth` (Inferno/Viridis/Turbo), LUT `LabF`, `Clahe` | **`0 B`** steady-state heap allocation |
| **Filters, Edges & Morphology** | L2-tiled `GaussianBlur`, SIMD Batcher 3x3 `MedianFilter`, `Convolve2D`, `Vector512` `Sobel`/`Scharr`/`Laplacian`/sector `Canny`, sliding-min/max Morphology | **`0 B`** steady-state heap allocation |
| **Features, Flow & 3D Geometry** | Zero-alloc `Span<T>` `Fast9Corners`, `ShiTomasiCorners`, `CornerSubPix`, 4-octave `ORB`, `FindContoursWithHierarchy`, Hartley+RANSAC `FindHomography`, `CalibrateCamera`, `SolvePnPRansac`, `StereoSGBM`, `DisDense`, `FarnebackDense` | **`0 B`** steady-state (`VisionArena`) |
| **Multi-Vendor GPU (`Glacier.Vision.Gpu`)** | `VisionGpuContext` (CUDA PTX, AMD ROCm/HIP COv5 HSACO, Vulkan SPIR-V, D3D12 HLSL, Apple Metal 4 MSL), `GpuImageBuffer<T>`, `FusedPreprocessToTensor`, zero-copy `DeviceResidentTensor<T>` | Device-resident VRAM / Shared UMA, honest hardware checks |
| **Neural Vision (`Glacier.Vision.Neural`)** | `VisionOnnxSession` (`Glacier.Onnx` `v2.1.0`), `ObjectDetector` (YOLO/RT-DETR), `InstanceSegmenter` (YOLO-Seg/SAM2), `ImageEmbedder` (DINOv2/CLIP), `MonocularDepthEstimator` (Depth Anything V2), `RaftFlowEstimator`, `PaddleOcrPipeline` | Pooled `ExecutionWorkspace`, CPU + GPU subgraphs |
| **Video I/O (`Glacier.Vision.Video`)** | `MediaFoundationVideoSource` (`[LibraryImport]` + COM vtables), lazy `FFmpegVideoSource`, `ProceduralFrameSource`, `MjpegAviVideoRecorder` | Zero-reflection Native AOT `[LibraryImport]` |

## Benchmarks (`v2.1.0`)

Measured in `Release` on Windows 11 (`.NET 10.0.16`, `Vector512=True`, 24 logical processors, RTX 4060 CUDA + Radeon 890M ROCm/HIP `gfx1150`) and macOS 27.3 (`Apple M6` 12C ARM64, Metal 4 `Apple11`, `32 GiB` UMA):

| Operator | VGA (`640x480`) | Full HD (`1920x1080`) | Throughput / Steady-State Alloc |
| :--- | ---: | ---: | ---: |
| `Rgb24ToGray8` (CPU SIMD) | `0.106 ms` (`9,393 FPS`) | `0.678 ms` (`1,474 FPS`) | **`0 B/op`** |
| `GaussianBlur` (L2-tiled $\sigma=1.4$) | `0.396 ms` (`2,528 FPS`) | `2.543 ms` (`393 FPS`) | **`0 B/op`** |
| `MedianFilter` (`3x3` Batcher SIMD) | `0.125 ms` (`8,020 FPS`) | `0.333 ms` (`2,999 FPS`) | **`0 B/op`** |
| `Canny` (4-stage SIMD) | `0.790 ms` (`1,265 FPS`) | `5.232 ms` (`191 FPS`) | **`0 B/op`** |
| `BinaryThreshold` (SIMD) | `0.005 ms` (`187,208 FPS`) | `0.032 ms` (`30,773 FPS`) | **`0 B/op`** |
| `CLAHE` (`8x8`) | `1.048 ms` (`954 FPS`) | `6.926 ms` (`144 FPS`) | **`0 B/op`** |
| `CUDA Rgb24ToGray8` (RTX 4060) | — | **`0.044 ms` (`22,678 FPS`)** | device VRAM |
| `CUDA FusedNchw 640` (RTX 4060) | — | **`0.032 ms` (`30,979 FPS`)** | device VRAM |
| `Metal 4 rgb24_to_gray8` (Apple M6 `Apple11`) | — | **`0.138 ms`** | **`14,988.1 MP/s`** (UMA) |
| `Metal 4 resize_bilinear_u8` (Apple M6 `Apple11`) | — | **`0.145 ms`** | **`14,300.7 MP/s`** (UMA) |
| `Metal 4 sobel_u8` (Apple M6 `Apple11`) | — | **`0.148 ms`** | **`13,996.6 MP/s`** (UMA) |
| `Metal 4 fused_preprocess_nchw` (Apple M6 `Apple11`) | — | **`0.374 ms`** | **`5,552.55 MP/s`** (UMA) |
| `Metal 4 gaussian_blur_u8` (`r=2`, Apple M6 `Apple11`) | — | **`0.475 ms`** | **`4,365.47 MP/s`** (UMA) |
| `HIP Rgb24ToGray8` (Radeon 890M) | — | **`0.167 ms` (`5,997 FPS`)** | **`0 B/op`** |
| `Vulkan Rgb24ToGray8` (RTX 4060) | — | **`0.090 ms` (`11,152 FPS`)** | device VRAM |
| `D3D12 Rgb24ToGray8` (Radeon 890M) | — | **`0.321 ms` (`3,115 FPS`)** | device VRAM |
| `ONNX Embed` (`64x64`, `Glacier.Onnx 2.1.0`) | `0.253 ms` (`3,960 FPS`) | — | `392 B/op` |

Reproduce with `dotnet run --project benchmarks/Glacier.Vision.Benchmarks/Glacier.Vision.Benchmarks.csproj -c Release`, and see [BENCHMARKS.md](BENCHMARKS.md) and [docs/benchmarks.md](docs/benchmarks.md) for full tables.

## Go Deeper

- [Tutorial: Getting Started](docs/tutorials/01_getting_started.md) — build a grayscale + Canny edge pipeline in pure C#
- [Tutorial: Glacier.Vision 2.0 Deep Dive](docs/tutorials/02_v2_deep_dive.md) — AVX-512 pipelines, `Vision.Gpu`, `Vision.Neural`, 3D stereo, and video I/O
- [User Manual](docs/manual.md) — operator guide for `Glacier.Vision` and `Glacier Vision Studio`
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
