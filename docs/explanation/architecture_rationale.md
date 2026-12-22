# Explanation: Architecture Rationale

## Why Pure Managed C# Instead of Native OpenCV Wrappers

Native wrappers such as `OpenCvSharp` ship large platform-specific `.dll`, `.so`, and `.dylib` binaries and cross P/Invoke boundaries on every call. `Glacier.Vision` (`v2.1.0`) compiles to Native AOT-compatible managed assemblies (`IsAotCompatible`, `EnableTrimAnalyzer`, `EnableAotAnalyzer`) with zero unmanaged runtime wrappers, integrating `Glacier.Graphics 2.1.0`, `Glacier.Gpu 2.1.0`, `Glacier.Tensor 2.1.0`, and `Glacier.Onnx 2.1.0`.

Modern `.NET 10` JIT and Native AOT emit hardware `Vector512<T>`, `Vector256<T>`, and `Vector128<T>` instructions directly from portable C# intrinsics. This approach achieves high memory-bandwidth throughput (`0.333 ms` 1080p Batcher `MedianFilter`, `0.678 ms` 1080p `Rgb24ToGray8`) while retaining bounds-checked safety at API boundaries.

## Why Separate `ImageBuffer<T>` / `PinnedImageBuffer<T>` from `ImageView<T>`

Classical pipelines frequently crop regions of interest, flip buffers between ping-pong stages, and pass sub-windows to template matchers. Separating ownership (`ImageBuffer<T>` over `ArrayPool<T>.Shared`, or `PinnedImageBuffer<T>` over 64-byte aligned native memory via `MemoryManager<T>`) from `ref struct` views (`ImageView<T>`, `ReadOnlyImageView<T>`) makes slicing zero-copy and stack-only.

Because `ImageView<T>` is a `ref struct`, the compiler guarantees it never escapes to the managed heap or lingers across asynchronous awaits after its backing buffer returns to `ArrayPool<T>.Shared` or `VisionArena`.

## Why 64-Byte Stride Alignment & `VisionArena`

Unaligned vector loads across 64-byte CPU cache lines incur split-load penalties on x64 and ARM64 cores. Padding each row stride to 64-byte multiples keeps row starts aligned for `Vector512` and `Vector256` sweeps, while `VisionArena` lets multi-stage feature extraction (`Fast9Corners`, `ShiTomasiCorners`, `ORB`, `DIS`) reuse scratch memory with `0 B` steady-state heap allocations.

## Why Explicit Hardware GPU & Neural Offload (`Glacier.Vision.Gpu`, `Glacier.Vision.Neural`)

- `Glacier.Vision.Gpu` (`VisionGpuContext` + `GpuImageBuffer<T>`) compiles and executes real NVIDIA CUDA PTX (`sm_89`), AMD ROCm/HIP COv5 HSACO (`gfx1150`), Vulkan SPIR-V 1.0, Direct3D 12 HLSL, and Apple Silicon Metal 4 MSL kernels over `Glacier.Gpu 2.1.0`, exposing zero-copy `DeviceResidentTensor<T>` views (`AsDeviceTensor`, `Glacier.Tensor 2.1.0`) and throwing `PlatformNotSupportedException` if requested hardware is absent rather than spoofing on CPU.
- `Glacier.Vision.Neural` (`VisionOnnxSession`) runs on `Glacier.Onnx 2.1.0` (`GraphSession` + `ExecutionWorkspace` + `RuntimeTensorView`) for zero-allocation steady-state ONNX vision pipelines without native `onnxruntime` binaries.
- `Glacier.Vision.Video` isolates OS capture behind `IVideoFrameSource` (`MediaFoundationVideoSource` via `[LibraryImport]` + COM vtables, lazy `FFmpegVideoSource`, `ProceduralFrameSource`, and `MjpegAviVideoRecorder`).
