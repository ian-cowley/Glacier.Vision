# Glacier.Vision User Manual

This manual covers core image buffers, zero-allocation CPU SIMD pipelines, multi-vendor GPU compute (`Glacier.Vision.Gpu`), ONNX neural inference (`Glacier.Vision.Neural`), 3D geometry and stereo, video I/O (`Glacier.Vision.Video`), and `Glacier Vision Studio`.

---

## 1. Buffers, Views, and Scratch Arenas

`ImageBuffer<T>` allocates 64-byte stride-aligned buffers from `ArrayPool<T>`. Always dispose buffers—leaving pooled `1080p` frames dangling until finalization turns your pool into a polite memory leak.

- `ImageBuffer<T>(width, height)` or factory helpers (`ImageBuffer.CreateGray8`, `ImageBuffer.CreateRgb24`) own pooled storage.
- `PinnedImageBuffer<T>` pins 64-byte aligned buffers for direct native interop.
- `ImageView<T>` and `ReadOnlyImageView<T>` are stack-only `ref struct` views supporting `GetRow(y)`, `Slice(x, y, w, h)`, `Fill(value)`, and `CopyTo(dst)`.
- `VisionArena.ThreadShared.EnterScope()` rents temporary scratch spans (`AllocateSpan<T>`) with `0 B` steady-state managed heap allocation.

---

## 2. Classical SIMD Operators

Every operator accepts `ReadOnlyImageView<T>` inputs and writes into caller-owned `ImageView<T>` outputs:

| Module | Key Methods | Notes |
| :--- | :--- | :--- |
| `ColorConverter` | `Rgb24ToGray8`, `Bgr24ToGray8`, `Nv12ToRgb24`, `ToPlanarTensor`, `Rgb24ToLab`, `ColorizeDepth` | `Vector512`/`Vector256`/`Vector128` kernels; `0 B/op` steady state |
| `ImageFilters` | `GaussianBlur`, `BoxBlur`, `MedianFilter`, `BilateralFilter`, `Convolve2D`, `UnsharpMask` | L2-tiled separable blur and SIMD Batcher `3x3` median |
| `EdgeDetectors` | `Sobel`, `SobelGradients`, `Scharr`, `Laplacian`, `Canny` | `Canny` runs sector-quantized hysteresis with zero `Atan2` calls |
| `Thresholding` | `Binary`, `Otsu`, `ComputeOtsuThreshold`, `AdaptiveMean`, `AdaptiveGaussian` | Vectorized thresholding masks |
| `MorphologyOps` | `Erode`, `Dilate`, `Open`, `Close`, `MorphGradient`, `TopHat`, `BlackHat` | Supports `MorphShape.Box`, `Cross`, and `Ellipse` |
| `FeatureDetectors` | `Fast9Corners`, `HarrisCorners`, `ShiTomasiCorners`, `ExtractOrbFeatures`, `FindContoursWithHierarchy` | Stack-friendly `Span<T>` overloads avoid per-frame arrays |
| `HistogramOps` | `ComputeHistogram`, `ComputeStats`, `EqualizeHistogram`, `Clahe` | Bilinear tile-blended CLAHE |

---

## 3. 3D Calibration, PnP, Stereo, and Optical Flow

- **Undistortion:** Call `CameraCalibration.InitUndistortRectifyMap` once per lens profile, then call `ImageGeometry.Remap` (or `CameraCalibration.Undistort`) per frame.
- **6-DoF Pose:** Call `PerspectiveNPoint.SolvePnP` or `SolvePnPRansac` with `CameraIntrinsics` and `DistortionCoefficients` to recover `Pose3D`.
- **Stereo Disparity & Depth:** Run `StereoVision.StereoSGBM(leftGray, rightGray, disparityOut)` followed by `StereoVision.ReprojectDisparityToDepth(disparity, depthOut, focalLengthPx, baselineMeters)`.
- **Optical Flow:** Use `OpticalFlow.LucasKanadeSparse` for tracked keypoints, or `OpticalFlow.DisDense` / `FarnebackDense` + `FlowToColorWheel` for dense motion fields.

---

## 4. Multi-Vendor GPU Compute (`Glacier.Vision.Gpu`)

`VisionGpuContext.Create(VisionGpuBackend)` initializes NVIDIA CUDA PTX, AMD ROCm/HIP COv5 HSACO, Vulkan SPIR-V, or Direct3D 12 HLSL. Explicit GPU targets throw `PlatformNotSupportedException` if hardware is missing rather than disguising a CPU run as GPU acceleration.

- Query availability upfront with `VisionGpuContext.IsBackendAvailable(backend)`.
- Allocate device buffers with `GpuImageBuffer<T>.FromHostImage(ctx, hostBuf)` or `AllocateImage(...)`.
- Execute device kernels via `GpuVisionOps` (`Rgb24ToGray8`, `GaussianBlur`, `Sobel`, `ResizeBilinear`, `BoxMorphology`, `BinaryThreshold`, `FusedPreprocessToTensor`).
- Bridge directly to `Glacier.Tensor` with `GpuImageBuffer<float>.AllocateTensorBuffer` and `GpuVisionOps.FusedPreprocessToTensor` returning a `DeviceResidentTensor<float>`.

---

## 5. Neural Inference (`Glacier.Vision.Neural`)

`VisionOnnxSession` compiles `GlacierGraph` or loads ONNX/TFLite/Safetensors models over `Glacier.Onnx 2.0` (`GraphSession` + pooled `ExecutionWorkspace`):

- `ObjectDetector` (`ObjectDetectorArchitecture.Yolo` and `RtDetr`) with aspect-preserving letterboxing and class-aware NMS.
- `InstanceSegmenter` (YOLO-Seg masks and SAM2 point/box prompt decoding).
- `ImageEmbedder` (DINOv2 / CLIP L2-normalized feature vectors + `CosineSimilarity`).
- `MonocularDepthEstimator` (Depth Anything V2 / MiDaS + `MonocularDepthEstimator.Colorize`).
- `RaftFlowEstimator` (two-frame RAFT dense optical flow).
- `PaddleOcrPipeline` (DBNet text detection + CRNN/SVTR CTC decoding).

---

## 6. Video Capture and Recording (`Glacier.Vision.Video`)

- `ProceduralFrameSource` generates deterministic moving test frames for offline verification.
- `MediaFoundationVideoSource` decodes hardware-backed Windows video files and cameras using `[LibraryImport]` COM vtables.
- `FFmpegVideoSource` loads FFmpeg lazily when installed (`FFmpegVideoSource.IsAvailable`).
- `MjpegAviVideoRecorder` writes cross-platform Motion-JPEG RIFF AVI streams from `ReadOnlyImageView<Rgb24>` frames.

---

## 7. Glacier Vision Studio Desktop Workbench

Launch the desktop application:

```powershell
dotnet run --project src/Glacier.Vision.App/Glacier.Vision.App.csproj -c Release
```

The Studio canvas blits raw RGBA bytes straight to HTML5 `<canvas>` elements with zero Base64 image encoding.

| Shortcut | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch between Split, Side-by-Side, and Overlay canvas views |
| `T` or `Ctrl+D` | Toggle Dark (`#0f1014`) and Light themes |
| `F1` or `?` | Open the searchable Help & Algorithm Reference drawer |
| `Escape` | Close the Help drawer |
