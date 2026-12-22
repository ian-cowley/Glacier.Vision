# API Reference: Glacier.Vision (`v2.1.0`)

## `Glacier.Vision.Core`

| Type | Kind | Description |
| :--- | :--- | :--- |
| `PixelFormat` | `enum` | `Gray8`, `Bgr24`, `Rgb24`, `Bgra32`, `Rgba32`, `Gray16`, `Float16`, `Float32`, `Int32`, `Nv12`. |
| `Gray8` / `Bgr24` / `Rgb24` / `Bgra32` / `Rgba32` / `Float32` | `readonly record struct` | Packed pixel primitives for 8-bit grayscale, BGR/RGB/BGRA/RGBA color, and 32-bit float images. |
| `HsvF` / `LabF` | `readonly record struct` | 12-byte floating-point HSV and CIE L\*a\*b\* pixels. |
| `ImageView<T>` | `readonly ref struct` | Mutable strided 2D view supporting `GetRow(y)`, `Slice(...)`, `Fill(...)`, `CopyTo(...)`. |
| `ReadOnlyImageView<T>` | `readonly ref struct` | Read-only strided 2D view supporting `GetRow(y)` and zero-copy `Slice(...)`. |
| `ImageBuffer<T>` | `sealed class` | `ArrayPool<T>`-backed buffer with 64-byte stride alignment and `IDisposable`. |
| `PinnedImageBuffer<T>` / `VisionArena` | `sealed class` | `MemoryManager<T>` 64-byte aligned native memory buffers and pooled scratch arena. |

## `Glacier.Vision.Color.ColorConverter`

- `Rgb24ToGray8` / `Bgr24ToGray8` / `Rgba32ToGray8` / `Bgra32ToGray8` / `Nv12ToRgb24` — `Vector512`/`Vector256`/`Vector128` color space conversions.
- `Gray8ToRgb24` / `Gray8ToRgba32` / `Rgb24ToRgba32` / `Rgba32ToRgb24` — Channel pack/unpack.
- `ToPlanarTensor(src, dstFloats, ...)` — SIMD NCHW planar float tensor preprocessing (`0 B/op`).
- `Rgb24ToHsv` / `HsvToRgb24`, `Rgb24ToLab` / `LabToRgb24` (LUT-accelerated), and `ColorizeDepth` (`Inferno`/`Viridis`/`Turbo`/`Grayscale`).

## `Glacier.Vision.Filters.ImageFilters`

- `GaussianBlur(src, dst, sigma = 1.4f, radius = 0)` — L2-tiled separable SIMD blur (`Gray8`, `Rgb24`, `Rgba32`, `Float32`).
- `BoxBlur(src, dst, radius = 1)` — $O(1)$-per-pixel sliding-window mean filter.
- `MedianFilter(src, dst, radius = 1)` — SIMD Batcher 3x3 rank-order filter (`0.333 ms` at 1080p).
- `BilateralFilter`, `Convolve2D` (SIMD), and `UnsharpMask`.

## `Glacier.Vision.Edges.EdgeDetectors`

- `Sobel(src, dst)` / `SobelGradients(src, gx, gy)` / `Scharr` / `Laplacian` — `Vector512` gradient and second-derivative operators.
- `Canny(src, dst, lowThreshold = 50f, highThreshold = 150f, sigma = 1.4f)` — `Vector512` sector-quantized hysteresis edge detector (zero `Atan2`).

## `Glacier.Vision.Threshold.Thresholding` & `Glacier.Vision.Morphology.MorphologyOps`

- `Binary`, `ComputeOtsuThreshold`, `Otsu`, `AdaptiveMean`, `AdaptiveGaussian`.
- `Erode`, `Dilate`, `Open`, `Close`, `MorphGradient`, `TopHat`, `BlackHat` (`MorphShape.Box`, `Cross`, `Ellipse`).

## `Glacier.Vision.Features.FeatureDetectors`

- `ConnectedComponents` (`Span` & array overloads), `FindContours` & `FindContoursWithHierarchy`.
- `HarrisCorners`, `Fast9Corners`, `ShiTomasiCorners`, `CornerSubPix` (including zero-alloc `Span<T>` overloads).
- `ExtractOrbFeatures` (4-octave oriented FAST-9 + 256-bit BRIEF), `MatchDescriptorsHamming`, and SIMD `MatchFloatDescriptorsL2`.

## `Glacier.Vision.Geometry` & `Glacier.Vision.Motion`

- `ImageGeometry`: `Resize` (`Nearest`/`Bilinear`/`Bicubic`/`Area`/`Lanczos3`), `Rotate`, `WarpAffine`, `WarpPerspective`, `Remap`, integral-image + SIMD `MatchTemplate`/`FindBestMatch`, Hartley-normalized `FindHomography`, and deterministic `FindHomographyRansac`.
- `CameraCalibration3D`: `CameraIntrinsics`, `DistortionCoefficients`, `CameraCalibration` (`InitUndistortRectifyMap`, `Undistort`, `CalibrateCamera`), `PerspectiveNPoint` (`SolvePnP`, `SolvePnPRansac`), and `StereoVision` (`StereoSGBM`, `ReprojectDisparityToDepth`).
- `OpticalFlow`: `FrameDifferenceMotionMask`, `LucasKanadeSparse`, `DisDense`, `FarnebackDense`, `FlowToColorWheel`.

## `Glacier.Vision.Enhance.HistogramOps` & `Glacier.Vision.Io`

- `ComputeHistogram`, `ComputeRgbHistogram`, `ComputeStats`, `EqualizeHistogram`, `Clahe`.
- `ImageCodecBridge` (`Glacier.Graphics 2.1.0`): `DecodeAuto`, BMP/PNM/PNG, `JpegEncoder`, zero-copy `DecodeJpeg(ReadOnlyMemory<byte>)`, `EncodeWebP`/`DecodeWebP`.
- `ProceduralPatterns`: `CreateCheckerboard`, `CreateGeometricShapes`, `CreateSyntheticScene`, `CreateNoisyGradient`, `CreateShiftedPair`.

## `Glacier.Vision.Gpu` (`Glacier.Gpu 2.1.0`, `Glacier.Tensor 2.1.0`)

- `VisionGpuContext`: Multi-vendor compute context supporting NVIDIA CUDA PTX, AMD ROCm/HIP COv5 HSACO, Vulkan SPIR-V 1.0, Direct3D 12 HLSL, and Apple Silicon Metal 4 MSL (throws `PlatformNotSupportedException` when requested hardware is absent).
- `GpuImageBuffer<T>` & `GpuVisionOps`: VRAM / Shared-UMA resident image buffers with zero-copy `AsDeviceTensor()` (`DeviceResidentTensor<T>`) and device kernels (`Rgb24ToGray8`, `FusedPreprocessToTensor`, `GaussianBlur`, `Sobel`, `ResizeBilinear`, `BoxMorphology`, `BinaryThreshold`).

## `Glacier.Vision.Neural` (`Glacier.Onnx 2.1.0`, `Glacier.Onnx.Gpu`)

- `VisionOnnxSession`: Pooled `GraphSession` + `ExecutionWorkspace` + `RuntimeTensorView` ONNX vision host.
- Prebuilt pipelines: `ObjectDetector` (YOLO / RT-DETR), `InstanceSegmenter` (YOLO-Seg / FastSAM / SAM2), `ImageEmbedder` (DINOv2 / CLIP), `MonocularDepthEstimator` (Depth Anything V2 / MiDaS), `RaftFlowEstimator`, and `PaddleOcrPipeline`.

## `Glacier.Vision.Video`

- `IVideoFrameSource`, `MediaFoundationVideoSource` (`[LibraryImport]` + COM vtables), lazy `FFmpegVideoSource`, `ProceduralFrameSource`, and cross-platform `MjpegAviVideoRecorder`.
