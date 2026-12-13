# Explanation: Architecture Rationale

## Why Pure Managed C# Instead of Native OpenCV Wrappers

Native wrappers such as `OpenCvSharp` ship large platform-specific `.dll`, `.so`, and `.dylib` binaries and cross P/Invoke boundaries on every call. `Glacier.Vision` compiles to one Native AOT-compatible managed assembly with zero native dependencies.

Modern `.NET 10` JIT and Native AOT emit hardware `Vector512<T>`, `Vector256<T>`, and `Vector128<T>` instructions directly from portable C# intrinsics. This approach achieves high memory-bandwidth throughput while retaining bounds-checked safety at API boundaries.

## Why Separate `ImageBuffer<T>` from `ImageView<T>`

Classical pipelines frequently crop regions of interest, flip buffers between ping-pong stages, and pass sub-windows to template matchers. Separating ownership (`ImageBuffer<T>`) from `ref struct` views (`ImageView<T>`, `ReadOnlyImageView<T>`) makes slicing zero-copy and stack-only.

Because `ImageView<T>` is a `ref struct`, the compiler guarantees it never escapes to the managed heap or lingers across asynchronous awaits after its backing buffer returns to `ArrayPool<T>.Shared`.

## Why 64-Byte Stride Alignment

Unaligned vector loads across 64-byte CPU cache lines incur split-load penalties on x64 and ARM64 cores. Padding each row stride to 64-byte multiples keeps row starts aligned for `Vector512` and `Vector256` sweeps.

## Why Separable Passes for Gaussian and Box Morphology

A 2D convolution of radius $R$ requires $(2R+1)^2$ multiply-adds per pixel. Factoring symmetric Gaussian, Box, and Box-Morphology kernels into horizontal and vertical 1D passes drops complexity to $2(2R+1)$ operations per pixel while keeping vertical sweeps contiguous in L1/L2 cache.
