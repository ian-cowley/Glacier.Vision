# Benchmarks — Glacier.Vision v2.0.0

See [`../BENCHMARKS.md`](../BENCHMARKS.md) for the canonical hardware benchmark report covering:
- **CPU AVX-512 SIMD (`640x480` & `1920x1080`)**: zero-allocation (`0 B/op`) `Rgb24ToGray8`, `ToPlanarTensor`, L2-tiled `GaussianBlur`, Batcher `MedianFilter` (`0.333 ms` at 1080p, `2,998.6 FPS`), `Sobel`, `Canny` (`5.232 ms` at 1080p), `CLAHE` (`6.926 ms` at 1080p), `Fast9Corners`, 4-octave `ORB`, and `DIS` dense optical flow.
- **Hardware GPU Compute (`1920x1080`)**: verified live across **CUDA** (RTX 4060 `sm_89`: `0.044 ms` `Rgb24ToGray8`, `0.032 ms` `FusedNchw 640`), **AMD ROCm/HIP** (Radeon 890M `gfx1150`: `0.167 ms` `Rgb24ToGray8`, `0 B/op`), **Vulkan SPIR-V** (`0.090 ms` `Rgb24ToGray8`), and **Direct3D 12** (`0.321 ms` `Rgb24ToGray8`).
- **Neural ONNX (`Glacier.Onnx` `v2.0.0`)**: `0.253 ms` (`3,959.8 FPS`) steady-state inference via `VisionOnnxSession`.
