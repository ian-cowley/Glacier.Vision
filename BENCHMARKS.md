# Hardware Benchmarks: Glacier.Vision v2.1.0

All numbers below reflect direct Release measurements on physical hardware using `Glacier.Vision.Benchmarks` (with steady-state `GC.GetAllocatedBytesForCurrentThread()` tracking) and the Apple Silicon M6 hardware suite.

## Test Environments

- **Windows 11 Workstation:** `.NET 10.0.16` (Release x64, TieredPGO), Microsoft Windows NT `10.0.26300.0` (24 logical processors, `Vector512=True`), NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89` CUDA + Vulkan) & AMD Radeon 890M Graphics (`RDNA 3.5 gfx1150` HIP + Direct3D 12).
- **Apple Silicon M6 Mac Mini:** `.NET 10.0.16` (Release Arm64), `macOS 27.3.0`, 12-core Apple M6 ARM64 (`AdvSimd.Arm64=True`), 12-core Apple M6 GPU (`MTLGPUFamilyApple11`, `SupportsMetal4=True`, `32 GiB` `MTLResourceStorageModeShared` UMA).
- **Reproduction Command:**

```powershell
dotnet run --project benchmarks\Glacier.Vision.Benchmarks\Glacier.Vision.Benchmarks.csproj -c Release --no-build
```

For full BenchmarkDotNet statistical runs, pass `--bdn` after `--`:

```powershell
dotnet run --project benchmarks\Glacier.Vision.Benchmarks\Glacier.Vision.Benchmarks.csproj -c Release --no-build -- --bdn --filter *
```

## CPU SIMD — VGA (`640x480`, 60 iterations after warmup)

| Operator | Mean Latency | Throughput (FPS) | Pixel Rate | Steady-State Alloc |
| :--- | :---: | :---: | :---: | :---: |
| `Rgb24ToGray8` (SIMD) | `0.106 ms` | `9,392.6 FPS` | `2,885.4 MP/s` | `0 B/op` |
| `ToPlanarTensor` (NCHW) | `0.103 ms` | `9,713.6 FPS` | `2,984.0 MP/s` | `0 B/op` |
| `GaussianBlur` ($\sigma=1.4$) | `0.396 ms` | `2,528.2 FPS` | `776.7 MP/s` | `0 B/op` |
| `MedianFilter` (`3x3` Batcher) | `0.125 ms` | `8,019.5 FPS` | `2,463.6 MP/s` | `0 B/op` |
| `Sobel` (SIMD) | `0.176 ms` | `5,689.9 FPS` | `1,747.9 MP/s` | `0 B/op` |
| `Canny` (4-stage) | `0.790 ms` | `1,265.2 FPS` | `388.7 MP/s` | `0 B/op` |
| `BinaryThreshold` (SIMD) | `0.005 ms` | `187,207.5 FPS` | `57,510.1 MP/s` | `0 B/op` |
| `Morphology.Erode` (Box `r=1`) | `0.023 ms` | `44,352.5 FPS` | `13,625.1 MP/s` | `0 B/op` |
| `Morphology.Open` (Box `r=1`) | `0.047 ms` | `21,473.8 FPS` | `6,596.8 MP/s` | `0 B/op` |
| `CLAHE` (`8x8`) | `1.048 ms` | `953.9 FPS` | `293.1 MP/s` | `0 B/op` |
| `Fast9Corners` (`Span`) | `0.793 ms` | `1,261.2 FPS` | `387.4 MP/s` | `0 B/op` |
| `ORB` 4-Octave (`Span`) | `4.420 ms` | `226.2 FPS` | `69.5 MP/s` | `0 B/op` |
| `DIS` Dense OpticalFlow | `11.896 ms` | `84.1 FPS` | `25.8 MP/s` | `0 B/op` |
| `EncodeJpeg` (`q=90`) | `12.929 ms` | `77.3 FPS` | `23.8 MP/s` | `371,536 B/op` |

## CPU SIMD — Full HD (`1920x1080`, 25 iterations after warmup)

| Operator | Mean Latency | Throughput (FPS) | Pixel Rate | Steady-State Alloc |
| :--- | :---: | :---: | :---: | :---: |
| `Rgb24ToGray8` (SIMD) | `0.678 ms` | `1,473.9 FPS` | `3,056.3 MP/s` | `0 B/op` |
| `ToPlanarTensor` (NCHW) | `0.885 ms` | `1,130.0 FPS` | `2,343.1 MP/s` | `0 B/op` |
| `GaussianBlur` ($\sigma=1.4$) | `2.543 ms` | `393.2 FPS` | `815.4 MP/s` | `0 B/op` |
| `MedianFilter` (`3x3` Batcher) | `0.333 ms` | `2,998.6 FPS` | `6,217.8 MP/s` | `0 B/op` |
| `Sobel` (SIMD) | `1.045 ms` | `957.4 FPS` | `1,985.2 MP/s` | `0 B/op` |
| `Canny` (4-stage) | `5.232 ms` | `191.1 FPS` | `396.3 MP/s` | `0 B/op` |
| `BinaryThreshold` (SIMD) | `0.032 ms` | `30,773.0 FPS` | `63,810.9 MP/s` | `0 B/op` |
| `Morphology.Erode` (Box `r=1`) | `0.210 ms` | `4,763.9 FPS` | `9,878.4 MP/s` | `0 B/op` |
| `Morphology.Open` (Box `r=1`) | `0.309 ms` | `3,231.4 FPS` | `6,700.6 MP/s` | `0 B/op` |
| `CLAHE` (`8x8`) | `6.926 ms` | `144.4 FPS` | `299.4 MP/s` | `0 B/op` |
| `Fast9Corners` (`Span`) | `5.312 ms` | `188.3 FPS` | `390.4 MP/s` | `0 B/op` |
| `ORB` 4-Octave (`Span`) | `24.614 ms` | `40.6 FPS` | `84.2 MP/s` | `0 B/op` |
| `DIS` Dense OpticalFlow | `76.566 ms` | `13.1 FPS` | `27.1 MP/s` | `0 B/op` |
| `EncodeJpeg` (`q=90`) | `39.469 ms` | `25.3 FPS` | `52.5 MP/s` | `2,466,496 B/op` |

## Hardware GPU Compute (`1920x1080` -> `640x640` NCHW, device-resident)

| Backend | Device | `Rgb24ToGray8` | `GaussianBlur r=2` | `Sobel 3x3` | `FusedNchw 640` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CUDA** | NVIDIA GeForce RTX 4060 (`sm_89`) | `0.044 ms` (`22,677.5 FPS`) | `0.352 ms` (`2,837.2 FPS`) | `0.060 ms` (`16,742.0 FPS`) | `0.032 ms` (`30,978.9 FPS`) |
| **AMD HIP** | AMD Radeon 890M (`gfx1150`) | `0.167 ms` (`5,996.8 FPS`) | `1.065 ms` (`939.4 FPS`) | `0.232 ms` (`4,315.7 FPS`) | `0.201 ms` (`4,962.9 FPS`) |
| **Vulkan SPIR-V** | NVIDIA GeForce RTX 4060 | `0.090 ms` (`11,152.4 FPS`) | `0.379 ms` (`2,638.0 FPS`) | `0.131 ms` (`7,614.4 FPS`) | `0.091 ms` (`10,985.4 FPS`) |
| **Direct3D 12** | AMD Radeon 890M (`gfx1150`) | `0.321 ms` (`3,115.4 FPS`) | `0.851 ms` (`1,175.7 FPS`) | `0.247 ms` (`4,040.7 FPS`) | `0.320 ms` (`3,120.7 FPS`) |

## Apple Silicon M6 Metal 4 Compute (`1920x1080`, `VisionGpuBackend.Metal`, Zero-Copy UMA)

| Kernel | Shape | Warmup / Iters | Median Latency | Mean Latency | p95 Latency | Pixel Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `vision_rgb24_to_gray8` | `1920x1080` | 5 / 30 | **`0.138 ms`** (`0.1384 ms`) | `0.1587 ms` | `0.1670 ms` | **`14,988.1 MP/s`** |
| `vision_resize_bilinear_u8` | `1920x1080 -> 1920x1080` | 5 / 30 | **`0.145 ms`** (`0.1450 ms`) | `0.1495 ms` | `0.1748 ms` | **`14,300.7 MP/s`** |
| `vision_sobel_u8` | `1920x1080` | 5 / 30 | **`0.148 ms`** (`0.1482 ms`) | `0.1554 ms` | `0.2105 ms` | **`13,996.6 MP/s`** |
| `vision_fused_preprocess_nchw` | `1920x1080 -> NCHW float` | 5 / 30 | **`0.374 ms`** (`0.3735 ms`) | `0.4037 ms` | `0.5421 ms` | **`5,552.55 MP/s`** |
| `vision_gaussian_blur_u8` | `1920x1080` (`r=2`) | 5 / 30 | **`0.475 ms`** (`0.4750 ms`) | `0.5002 ms` | `0.5666 ms` | **`4,365.47 MP/s`** |

## Neural ONNX (`Glacier.Onnx` `v2.1.0` `VisionOnnxSession`)

| Pipeline | Mean Latency | Throughput (FPS) | Steady-State Alloc |
| :--- | :---: | :---: | :---: |
| `ONNX Embed (CPU)` (`64x64`) | `0.253 ms` | `3,959.8 FPS` | `392 B/op` |
