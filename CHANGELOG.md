# Changelog — Glacier.Vision

All notable changes to `Glacier.Vision` are documented in this file.

## [2.3.0] — 2026-12-31

### Performance (`PR #38`)
- Zero-alloc SIMD `ScreenDiffTileDetector` fast path (`93.5x` faster: `0.249 ms` / `0.224 ms` SIMD `tol=3` at `1080p`), `ScreenDiffTelemetry`, and 64-bit FNV-1a `ComputeRegionHashBgra32`.

## [2.2.0] — 2026-12-30

### Added (`PR #36`)
- SIMD-accelerated BGRA32 `ScreenDiffTileDetector` (dirty-tile bounding boxes, horizontal run merging, and skip ratio) for FlashCUA AI-driven UI screenshot deduplication.

## [2.1.0] — 2026-12-21

### Added
- Bare-metal Apple Silicon Metal 4 backend and MSL vision kernels (`MetalVisionShaders.cs`: `rgb24_to_gray8`, `resize_bilinear_u8`, `gaussian_blur_u8`, `sobel_u8`, `fused_preprocess_nchw`) wired into `VisionGpuContext.cs`, `GpuImageBuffer.cs`, and `GpuVisionOps.cs`, with `MetalVisionTests.cs`.

### Changed
- Bumped `Glacier.Vision`, `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, `Glacier.Vision.Video`, and `Glacier.Vision.App` to `2.1.0`, and aligned NuGet dependencies: `Glacier.Gpu` `2.0.0 -> 2.1.0`, `Glacier.Graphics` `2.0.0 -> 2.1.0`, `Glacier.Media` `1.2.0 -> 1.3.0`, `Glacier.Onnx` `2.0.0 -> 2.1.0`, `Glacier.Onnx.Gpu` `2.0.0 -> 2.1.0`, `Glacier.Tensor` `2.0.0 -> 2.1.0`.
- Hardening since `v2.0.1`: BMP/PNM/slice/FFmpeg validation fixes, HLSL threshold parity, and Vision Studio locking (`ImageCodecBridge.cs`, `FFmpegVideoSource.cs`, `ImageBuffer.cs`, `VisionValidation.cs`, `VisionWorkbenchService.cs`, `SecurityHardeningTests.cs`).

### Verified Apple M6 Benchmarks
Measured on `MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, `1920x1080` (`DOTNET_GCHeapHardLimit=0x200000000`):
- `vision_rgb24_to_gray8`: `14,300.7 MP/s` (median `0.1450 ms`).
- `vision_resize_bilinear_u8` (`1920x1080 -> 1920x1080`): `13,149.0 MP/s` (median `0.1577 ms`).
- `vision_gaussian_blur_u8` (`r=2`): `4,396.9 MP/s` (median `0.4716 ms`).
- `vision_sobel_u8`: `13,386.7 MP/s` (median `0.1549 ms`).
- `vision_fused_preprocess_nchw` (`-> NCHW float`): `5,322.4 MP/s` (median `0.3896 ms`).

## [2.0.1] — 2026-12-15

### Changed
- Updated upstream `Glacier.Gpu`, `Glacier.Graphics`, and `Glacier.Tensor` NuGet dependencies to `2.0.0` across `Glacier.Vision`, `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, `Glacier.Vision.Video`, and `Glacier.Vision.App`.
- Refreshed `docs/explanation/architecture_rationale.md`, `docs/how-to/custom_pipeline_zero_alloc.md`, `docs/reference/api_surface.md`, and `docs/tutorials/01_getting_started.md` for `v2.0` GPU compute, neural ONNX pipelines, video I/O, 3D calibration/stereo, and `2.0.0` dependencies.

## [2.0.0] — 2026-12-15

### Added
- **`Glacier.Vision.Gpu` (`2.0.0`)**: Multi-vendor hardware compute vision context (`VisionGpuContext`: NVIDIA CUDA PTX, AMD ROCm/HIP COv5 HSACO, Vulkan SPIR-V 1.0, and Direct3D 12 HLSL), `GpuImageBuffer<T>` VRAM buffers with zero-copy `Glacier.Tensor.Core.DeviceResidentTensor<T>` interop (`AsDeviceTensor`), and device-resident kernels (`Rgb24ToGray8`, `FusedPreprocessToTensor`, `GaussianBlur`, `Sobel`, `ResizeBilinear`, `BoxMorphology`, `BinaryThreshold`). Strictly throws `PlatformNotSupportedException` when requested GPU hardware is absent (e.g., Apple Metal on Windows/Linux) without CPU spoofing.
- **`Glacier.Vision.Neural` (`2.0.0`)**: Zero-allocation Native AOT ONNX vision pipelines built over `Glacier.Onnx` `v2.0.0` (`GraphSession` + `ExecutionWorkspace` + `RuntimeTensorView`) and `Glacier.Onnx.Gpu`:
  - `ObjectDetector`: anchor-free YOLO (v8/11/12) & RT-DETR with aspect-preserving letterboxing and class-aware IoU NMS.
  - `InstanceSegmenter`: YOLO-Seg / FastSAM prototype masks & SAM2 point-prompted mask decoder.
  - `ImageEmbedder`: DINOv2 / CLIP normalization, L2 normalization, and SIMD cosine similarity.
  - `MonocularDepthEstimator`: Depth Anything V2 / MiDaS depth inference and false-color visualization.
  - `RaftFlowEstimator`: two-frame dense optical flow estimator.
  - `PaddleOcrPipeline`: DBNet detection + CRNN/SVTR CTC greedy text recognition.
- **`Glacier.Vision.Video` (`2.0.0`)**: Native AOT video frame ingestion & recording (`IVideoFrameSource`, `MediaFoundationVideoSource` via `[LibraryImport]` + manual COM vtable dispatch, `FFmpegVideoSource` via lazy `NativeLibrary.TryLoad` + HW accelerator probing, `ProceduralFrameSource`, and cross-platform `MjpegAviVideoRecorder`).
- **3D Camera Calibration, PnP & Stereo Vision (`CameraCalibration3D.cs`)**: `CameraIntrinsics`, Brown-Conrady `DistortionCoefficients`, `CameraCalibration.InitUndistortRectifyMap`/`Undistort`/`CalibrateCamera`, `PerspectiveNPoint.SolvePnP`/`SolvePnPRansac`, and `StereoVision.StereoSGBM` (5x5 Census + 4-path DP) / `ReprojectDisparityToDepth`.
- **Core SIMD & Arena Upgrades (`Glacier.Vision` `2.0.0`)**:
  - `VisionArena`, `PinnedImageBuffer<T>` (`MemoryManager<T>`, 64B aligned native memory), `PixelFormat` additions (`Bgr24`, `Bgra32`, `Gray16`, `Float16`, `Int32`, `Nv12`).
  - `ColorConverter`: `Bgr24`/`Bgra32`/`Nv12ToRgb24`, SIMD `ToPlanarTensor` (NCHW), LUT `Rgb24ToLab`, `ColorizeDepth` (Inferno/Viridis/Turbo/Grayscale).
  - `ImageFilters`: `VisionArena`-backed L2-tiled `GaussianBlur`, SIMD Batcher 3x3 `MedianFilter`, SIMD `Convolve2D`.
  - `EdgeDetectors`: `Vector512` `Sobel`/`Scharr`/`Laplacian`/`Canny` (sector quantization, zero `Atan2`).
  - `FeatureDetectors`: zero-alloc `Span<T>` overloads (`ConnectedComponents`, `Fast9Corners`, `ShiTomasiCorners`, `CornerSubPix`, 4-octave `ExtractOrbFeatures`, `MatchDescriptorsHamming`, SIMD `MatchFloatDescriptorsL2`) and `FindContoursWithHierarchy`.
  - `ImageGeometry`: `Bicubic`/`Area`/`Lanczos3` `InterpolationMode`, `Remap`, integral-image + SIMD `MatchTemplate`, Hartley-normalized `FindHomography`, deterministic `FindHomographyRansac`.
  - `OpticalFlow`: `DisDense`, `FarnebackDense`, `FlowToColorWheel`.
  - `Io`: pure C# baseline `JpegEncoder`, zero-copy `DecodeJpeg(ReadOnlyMemory<byte>)`, and lossless `EncodeWebP`/`DecodeWebP`.
- **Samples**: Native AOT `samples/Glacier.Vision.Cli` smoke verification executable (`<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, `<EnableAotAnalyzer>true</EnableAotAnalyzer>`).

### Changed
- **Glacier Vision Studio (`Glacier.Vision.App` `2.0.0`)**: Removed `640x480` upload cap (now preserves up to 4K `3840`), replaced Base64 PNG encoding with binary `<canvas>` `ImageData` rendering (`renderRgbaFrame`), added async off-UI pipeline execution, removed synthetic `(3, -2)` optical flow shift in favor of real frame-to-frame motion + `DenseOpticalFlow`, `CameraUndistort`, `DepthColormap`, GPU backend selector, and live video stream stepping.
- Enabled `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>` across all library packages (`2.0.0`).
