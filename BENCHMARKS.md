# Hardware Benchmarks: Glacier.Vision

All numbers below reflect direct Release measurements on this host using `Glacier.Vision.Benchmarks` with steady-state `GC.GetAllocatedBytesForCurrentThread()` tracking.

## Test Environment

- **Runtime:** `.NET 10.0.16` (Release, TieredPGO enabled)
- **Operating System:** Microsoft Windows NT 10.0.26300.0 (24 logical processors)
- **SIMD Capabilities:** `Vector512=True`, `Vector256=True`, `Vector128=True`
- **Reproduction Command:**

```powershell
dotnet run --project Glacier.Vision\benchmarks\Glacier.Vision.Benchmarks\Glacier.Vision.Benchmarks.csproj -c Release --no-build
```

For full BenchmarkDotNet statistical runs, pass `--bdn` after `--`:

```powershell
dotnet run --project Glacier.Vision\benchmarks\Glacier.Vision.Benchmarks\Glacier.Vision.Benchmarks.csproj -c Release --no-build -- --bdn --filter *
```

## VGA (`640x480`, 100 iterations after warmup)

| Operator | Mean Latency | Throughput (FPS) | Pixel Rate | Steady-State Alloc |
| :--- | :---: | :---: | :---: | :---: |
| `Rgb24ToGray8` (SIMD) | `0.096 ms` | `10,409.8 FPS` | `3,197.9 MP/s` | `0 B/op` |
| `GaussianBlur` ($\sigma=1.4$) | `0.606 ms` | `1,649.4 FPS` | `506.7 MP/s` | `0 B/op` |
| `BoxBlur` (`radius=2`) | `0.453 ms` | `2,207.6 FPS` | `678.2 MP/s` | `0 B/op` |
| `MedianFilter` (`3x3`) | `2.031 ms` | `492.3 FPS` | `151.2 MP/s` | `0 B/op` |
| `Sobel` (SIMD) | `0.191 ms` | `5,240.5 FPS` | `1,609.9 MP/s` | `0 B/op` |
| `Canny` (4-stage) | `3.416 ms` | `292.7 FPS` | `89.9 MP/s` | `0 B/op` |
| `BinaryThreshold` (SIMD) | `0.006 ms` | `178,221.4 FPS` | `54,749.6 MP/s` | `0 B/op` |
| `MorphologyOps.Erode` (Box `r=1`) | `0.029 ms` | `34,839.6 FPS` | `10,702.7 MP/s` | `0 B/op` |
| `MorphologyOps.Open` (Box `r=1`) | `0.067 ms` | `14,847.6 FPS` | `4,561.2 MP/s` | `0 B/op` |
| `HistogramOps.Clahe` (`8x8`) | `3.692 ms` | `270.8 FPS` | `83.2 MP/s` | `0 B/op` |
| `FrameDifferenceMotionMask` (SIMD) | `0.010 ms` | `104,134.1 FPS` | `31,990.0 MP/s` | `0 B/op` |
| `FeatureDetectors.Fast9Corners` | `1.153 ms` | `867.2 FPS` | `266.4 MP/s` | `1,792 B/op` |

## Full HD (`1920x1080`, 40 iterations after warmup)

| Operator | Mean Latency | Throughput (FPS) | Pixel Rate | Steady-State Alloc |
| :--- | :---: | :---: | :---: | :---: |
| `Rgb24ToGray8` (SIMD) | `0.609 ms` | `1,642.1 FPS` | `3,405.0 MP/s` | `0 B/op` |
| `GaussianBlur` ($\sigma=1.4$) | `3.742 ms` | `267.2 FPS` | `554.1 MP/s` | `0 B/op` |
| `BoxBlur` (`radius=2`) | `3.273 ms` | `305.5 FPS` | `633.5 MP/s` | `0 B/op` |
| `MedianFilter` (`3x3`) | `12.809 ms` | `78.1 FPS` | `161.9 MP/s` | `0 B/op` |
| `Sobel` (SIMD) | `1.258 ms` | `795.2 FPS` | `1,648.9 MP/s` | `0 B/op` |
| `Canny` (4-stage) | `21.898 ms` | `45.7 FPS` | `94.7 MP/s` | `0 B/op` |
| `BinaryThreshold` (SIMD) | `0.047 ms` | `21,435.1 FPS` | `44,447.8 MP/s` | `0 B/op` |
| `MorphologyOps.Erode` (Box `r=1`) | `0.154 ms` | `6,483.0 FPS` | `13,443.1 MP/s` | `0 B/op` |
| `MorphologyOps.Open` (Box `r=1`) | `0.282 ms` | `3,551.1 FPS` | `7,363.6 MP/s` | `0 B/op` |
| `HistogramOps.Clahe` (`8x8`) | `25.440 ms` | `39.3 FPS` | `81.5 MP/s` | `0 B/op` |
| `FrameDifferenceMotionMask` (SIMD) | `0.073 ms` | `13,778.8 FPS` | `28,571.8 MP/s` | `0 B/op` |
| `FeatureDetectors.Fast9Corners` | `7.378 ms` | `135.5 FPS` | `281.0 MP/s` | `6,624 B/op` |
