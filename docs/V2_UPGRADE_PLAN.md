# Glacier.Vision — v2.0.0 Upgrade Blueprint (2026)

**Document ID:** `DMC-GLACIER-VISION-2026-001`  
**Owner:** `Glacier.Vision` Pillar Lead (`vision`)  
**Scope:** `Glacier.Vision`, `Glacier.Vision.App`, `Glacier.Vision.Tests`, `Glacier.Vision.Benchmarks`  
**Target Runtime & Invariants:** `.NET 10+` (`net10.0`), Native AOT (`IsAotCompatible=true`, zero reflection, `[LibraryImport]` P/Invoke), zero steady-state heap allocations on hot paths, honest hardware-gated GPU/NPU acceleration (CUDA, ROCm/HIP, Vulkan, D3D12, CPU AVX-512) with zero fake GPU stubs.

---

## 1. Executive Summary

`Glacier.Vision` today is a clean, pure-managed `.NET 10` **classical 2D CPU image-processing library** (`11` source files in `src/Glacier.Vision`, `7` test suites, `12` direct benchmarks, and a Photino.Blazor desktop workbench `Glacier.Vision.App`). Its foundational abstractions—separating `ArrayPool<T>`-backed `ImageBuffer<T>` ownership from stack-only `ImageView<T>` / `ReadOnlyImageView<T>` `ref struct` views—already deliver `0 B/op` steady-state allocations and strong throughput on simple row-wise SIMD operators (`BinaryThreshold` at `44.4 GP/s`, `FrameDifferenceMotionMask` at `28.6 GP/s`, `Rgb24ToGray8` at `3.4 GP/s` on 1080p).

However, compared to modern 2025–2026 computer vision platforms (**OpenCV 5**, **Kornia / `kornia-rs`**, **NVIDIA CV-CUDA**, **AMD rocCV**, and **ONNX-native neural vision pipelines**), `Glacier.Vision` has four structural gaps:

1. **Shallow SIMD & Scalar Bottlenecks:** Over 65% of operators—including `ImageGeometry` (`Resize`, `WarpAffine`, `WarpPerspective`, `MatchTemplate`), `HistogramOps` (`Clahe`, `EqualizeHistogram`), `ColorConverter` (`Hsv`, `Lab`, `Gray8ToRgb24`), `EdgeDetectors` (`Scharr`, `Laplacian`, `Canny` NMS/orientation/hysteresis), `ImageFilters` (`Convolve2D`, `BilateralFilter`, `MedianFilter`), and `FeatureDetectors` (`HarrisCorners`, `Fast9Corners`, `ExtractOrbFeatures`, `MatchDescriptorsHamming`)—run on single-threaded scalar loops. `FindHomography` lacks Hartley normalization and RANSAC, and `Fast9Corners` allocates `6,624 B/op` at 1080p.
2. **Zero GPU Compute Residency:** Despite the Glacier ecosystem already possessing bare-metal CUDA (`NvidiaSassEngine`), ROCm/HIP (`AmdRdnaEngine`), Vulkan (`VulkanEngine`), and D3D12 (`D3D12ComputeEngine`) backends in `Glacier.Gpu` plus device-resident `Tensor<T>` in `Glacier.Tensor`, `Glacier.Vision` has no `VisionGpuContext`, no device-resident `ImageBuffer<T>` / `GpuImageView`, and no fused GPU preprocessing kernels (e.g., `NV12 -> Resize -> Normalize -> NCHW FP16`).
3. **Zero Neural Vision & Spatial/3D Primitives:** `Glacier.Vision` has no bridge to `Glacier.Onnx` (`GraphSession`, `RuntimeTensor`) for modern neural CV (YOLO11/YOLO12/RT-DETR detection, SAM 2 / FastSAM segmentation, Depth Anything V2 monocular depth, DINOv2 embeddings, PP-OCRv4/v5 text spotting, CLIP zero-shot, RAFT dense optical flow), and no 3D/camera-geometry primitives (camera intrinsics, lens undistortion maps, PnP pose estimation, stereo rectification, SGBM disparity, or Farneback/DIS dense flow).
4. **No Video Ingestion & Base64 Workbench Bottleneck:** `ImageCodecBridge` handles only still images (and allocates `jpegData.ToArray()` on JPEG decode, lacks JPEG encode, WebP, YUV/NV12), with zero live RTSP/MP4/hardware-decode stream ingestion. `Glacier.Vision.App` caps uploads to `640x480`, blocks the UI thread, and re-encodes PNG + Base64 data URLs on every slider tick.

This blueprint defines a three-tier upgrade (**P0**, **P1**, **P2**) transforming `Glacier.Vision` into a **hybrid SIMD + GPU + Neural Spatial Vision engine** tightly integrated with `Glacier.Gpu`, `Glacier.Tensor`, `Glacier.Onnx`, and `Glacier.Graphics`.

---

## 2. Deep Current-State Audit

### 2.1 Repository Structure & Project Configuration

| File | Current Configuration / Findings | Line References |
| :--- | :--- | :--- |
| [Glacier.Vision.slnx](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/Glacier.Vision.slnx) | 4 projects: `Glacier.Vision`, `Glacier.Vision.App`, `Glacier.Vision.Tests`, `Glacier.Vision.Benchmarks`. | `L1-L6` |
| [Directory.Build.props](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/Directory.Build.props) | `Deterministic=true`, suppresses `CS1591;CS8981;CA2255;CS0105`. | `L1-L12` |
| [Directory.Packages.props](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/Directory.Packages.props) | Central package versions: `BenchmarkDotNet 0.15.8`, `Glacier.Graphics 1.3.0`, `Photino.Blazor 4.0.13`, `Microsoft.Playwright 1.66.0`, `xunit 2.9.3`, `bunit 1.40.0`. | `L11-L21` |
| [Glacier.Vision.csproj](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/src/Glacier.Vision/Glacier.Vision.csproj) | `net10.0`, `AllowUnsafeBlocks=true`, `TreatWarningsAsErrors=true`, `IsAotCompatible=true`, `TieredPGO=true`. Links `Glacier.Graphics` conditionally via local `ProjectReference` or `PackageReference`. Zero `Glacier.Gpu` / `Glacier.Onnx` / `Glacier.Tensor` references yet. | `L3-L38` |
| [Glacier.Vision.App.csproj](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/src/Glacier.Vision.App/Glacier.Vision.App.csproj) | `Microsoft.NET.Sdk.Razor`, `net10.0`, `WinExe`, `Photino.Blazor`. Does not enable `IsAotCompatible`. | `L1-L36` |
| [Glacier.Vision.Tests.csproj](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/tests/Glacier.Vision.Tests/Glacier.Vision.Tests.csproj) | `xUnit` + `bunit` + `Microsoft.Playwright` (`TreatWarningsAsErrors=true`). | `L1-L36` |
| [Glacier.Vision.Benchmarks.csproj](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/benchmarks/Glacier.Vision.Benchmarks/Glacier.Vision.Benchmarks.csproj) | `BenchmarkDotNet` + custom direct benchmark runner (`TieredPGO=true`, `ServerGarbageCollection=true`). | `L1-L22` |
| [README.md](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/README.md) & [ARCHITECTURE.md](file:///c:/Users/spuri/source/repos/PolarsPlus/Glacier.Vision/ARCHITECTURE.md) | Arc42 spec (`DMC-GLACIER-VISION-040-001`), documents pure CPU SIMD rationale, `0 B` steady-state targets, and known JPEG-encoding debt (`ARCHITECTURE.md` L213). | `README L1-L103`, `ARCH L1-L225` |

### 2.2 Core Engine (`src/Glacier.Vision/`) Module-by-Module Audit

1. **`Core/ImageBuffer.cs` (`L1-L394`) & `Core/VisionValidation.cs` (`L1-L81`)**
   - **Strengths:** Clean `ReadOnlyImageView<T>` (`L122-L186`) and `ImageView<T>` (`L191-L287`) `ref struct` views with zero-copy ROI `Slice()`, `GetRow()`, `GetRowBytes()`, `Fill()`, `CopyTo()`. `ImageBuffer<T>` (`L292-L383`) uses `ArrayPool<T>.Shared` with thread-safe idempotent `Dispose()` (`Interlocked.Exchange`) and `PooledScratch<T>` (`VisionValidation.cs` `L61-L81`).
   - **Gaps:**
     - `PixelFormat` (`L10-L16`) only covers `Gray8`, `Rgb24`, `Rgba32`, `Float32`; missing `Bgr24`, `Bgra32`, `Gray16`/`UInt16`, `Float16` (`Half`), `Int32`, `Nv12`/`I420` planar YUV, and planar `RgbPlanarF32` / `NchwF32`.
     - 64-byte alignment falls back to `alignElems = 16` for 3-byte `Rgb24` (`L315-L316`), breaking 64-byte cache-line alignment on RGB buffers.
     - No `NativeMemory.AlignedAlloc` pinned-memory mode (required for async GPU DMA transfers via `cuMemcpyHtoDAsync` / `hipMemcpyHtoDAsync`), no `Memory<T>` / `ReadOnlyMemory<T>` owner handle for async neural/video pipelines, and no `GpuImageBuffer<T>` device-resident wrapper.
     - No `ImageBufferPool` / `VisionArena` to prevent cross-stage `ArrayPool` churn when running multi-stage pipelines (`Canny`, `HarrisCorners`, `LucasKanadeSparse` each rent/return large `w*h` temporary buffers internally).

2. **`Color/ColorConverter.cs` (`L1-L483`)**
   - **SIMD Present:** `Rgb24ToGray8` (`L44-L118`) uses `Vector128` shuffles + `Vector256` widening (`16 px/iter`, `3.4 GP/s` at 1080p); `Rgba32ToGray8` (`L124-L213`) implements `Vector512`, `Vector256`, and `Vector128` tiers; `Gray8ToRgba32` (`L237-L272`) has a `Vector256` path.
   - **Gaps:** `Rgb24ToGray8` lacks a `Vector512` (AVX-512 VBMI2 / 48-byte-to-64-byte) path; `Gray8ToRgb24` (`L218-L231`), `Rgb24ToRgba32` (`L277-L287`), `Rgba32ToRgb24` (`L292-L302`), `Rgb24ToHsv` (`L307-L342`), `HsvToRgb24` (`L347-L382`), `Rgb24ToLab` (`L387-L419`), and `LabToRgb24` (`L424-L455`) are **100% scalar**. Missing `Bgr24` <-> `Rgb24`, `Nv12`/`Yuv420p` -> `Rgb24`/`Rgba32`, `ToPlanarTensor` (interleaved `HWC u8` -> planar `NCHW f32/f16` with mean/std normalization for `Glacier.Onnx`), and `BT.709` / linear-sRGB coefficients.

3. **`Filters/ImageFilters.cs` (`L1-L1043`)**
   - **SIMD Present:** `ConvolveHorizontalFloat` (`L236-L311`) and `ConvolveVerticalFloat` (`L314-L373`) implement `Vector512`, `Vector256`, and `Vector128` loops; `UpdateBoxColSum` (`L548-L579`) uses `Vector512`/`Vector256`; `AddScaledRow` (`L526-L546`) uses `Vector256`.
   - **Gaps:**
     - `GaussianBlur(Gray8)` (`L37-L78`) does scalar byte-to-float (`L61-L62`) and `ConvertFloatRowToBytes` (`L376-L383`), and allocates a full-frame `w*h` float buffer (`8.3 MB` at 1080p, `25 MB` for `Rgb24` at `L130`), thrashing L2/L3 cache instead of cache-blocked tiled streaming.
     - `GaussianBlur(Rgb24/Rgba32)` (`L116-L233`) unpacks/repacks AoS pixels scalarly (`L146-L169`, `L206-L231`).
     - `BoxBlur` (`L388-L524`) horizontal sliding sum and `Rgb24` path are scalar.
     - `MedianFilter` (`L584-L737`) uses $O(K^2)$ scalar insertion sort (`Median9`, `L723-L737`) for `r=1` (no SIMD Batcher sorting network) and a scalar 256-bin histogram for `r>1` (`2.03 ms` VGA, `12.81 ms` 1080p).
     - `BilateralFilter` (`L742-L872`) is $O(W \cdot H \cdot R^2)$ scalar (`L776-L871`); lacks $O(1)$ bilateral grid / permutohedral lattice or separable/SIMD approximation.
     - `Convolve2D` (`L877-L959`) is 100% scalar; `UnsharpMask` (`L964-L1033`) allocates a temporary `new ImageBuffer` (`L976`, `L1016`).

4. **`Edges/EdgeDetectors.cs` (`L1-L435`)**
   - **SIMD Present:** `ComputeSobelRow` (`L66-L147`) uses `Vector256` (`16 px/iter`, no `Vector512`), `CombineMagnitudeRow` (`L157-L203`) uses `Vector512` and `Vector256`.
   - **Gaps:** `Scharr` (`L208-L236`) and `Laplacian` (`L241-L267`) are **100% scalar**. `Canny` (`L272-L434`) runs scalar `MathF.Atan2` (`L318`) per pixel, scalar NMS (`L351-L395`), scalar hysteresis DFS (`L399-L422`), and scalar final pass (`L425-L433`), making `Canny` (`21.898 ms` at 1080p) **17.4x slower** than `Sobel` (`1.258 ms`).

5. **`Threshold/Thresholding.cs` (`L1-L249`)**
   - **SIMD Present:** `Binary` (`Binary`/`BinaryInv`) uses `Vector512` (`64 B/iter`), `Vector256`, and `Vector128` (`L56-L94`) — `0.006 ms` VGA / `0.047 ms` 1080p.
   - **Gaps:** `Trunc`/`ToZero`/`ToZeroInv` (`L101-L111`), `ComputeOtsuThreshold` histogram (`L126-L131`), and `ApplyAdaptiveCompare` (`L237-L247`) are scalar. Missing Sauvola/Niblack document thresholding and multi-Otsu.

6. **`Morphology/MorphologyOps.cs` (`L1-L371`)**
   - **SIMD Present:** `MorphBoxSeparable` (`L184-L299`) uses `Vector512`/`Vector256`/`Vector128` min/max sweeps (`0.154 ms` 1080p `Erode`); `SubtractClamped` (`L124-L166`) uses `Vector512`/`Vector256`.
   - **Gaps:** Horizontal box pass is $O(R)$ per vector rather than van Herk / Gil-Werman $O(1)$-per-pixel; `MorphNonSeparable` (`Cross`, `Ellipse`, `L340-L370`) is pure scalar; `Gray8` only (no `Rgb24` / `Float32` morphology, no geodesic dilation / distance transform / skeletonization).

7. **`Features/FeatureDetectors.cs` (`L1-L701`)**
   - **Gaps:**
     - `ConnectedComponents` (`L103-L240`): scalar 2-pass Union-Find, always allocates `ComponentStats[]` (`L231`).
     - `FindContours` (`L268-L365`): outer boundaries only (no Suzuki-Abe topological hierarchy for holes), allocates `List<ContourInfo>` and `List<PointI>` per contour.
     - `HarrisCorners` (`L370-L472`): allocates 6 `ImageBuffer<Float32>` instances (`L381-L390`) + scalar structure tensor/NMS.
     - `Fast9Corners` (`L477-L554`): scalar cardinal pre-test + ring walk; allocates `List<CornerFeature>` and `CornerFeature[]` (`1,792 B/op` VGA, `6,624 B/op` 1080p per `BENCHMARKS.md` `L37, L54`), violating zero-alloc steady-state targets; no `Span<CornerFeature>` output overload.
     - `ExtractOrbFeatures` (`L579-L655`): **single-scale only** (`Octave` at `L29` is hardcoded `0`, no Gaussian pyramid / scale invariance), scalar intensity centroid and bit sampling.
     - `MatchDescriptorsHamming` (`L660-L700`): scalar `O(Q * T)` loop with `BitOperations.PopCount` (no AVX-512 `VPOPCNTDQ` / batch GPU matching, no `Span<DescriptorMatch>` zero-alloc overload, no cross-check).
     - Missing: Shi-Tomasi (`goodFeaturesToTrack`), sub-pixel corner refinement (`CornerSubPix`), float L2 descriptor matcher (for neural/DINOv2/CLIP embeddings), and AprilTag/ArUco fiducial detection.

8. **`Geometry/ImageGeometry.cs` (`L1-L593`)**
   - **Gaps:**
     - **100% scalar** across `Resize` (`L129-L213`), `WarpAffine` (`L248-L299`), `WarpPerspective` (`L304-L355`), and `MatchTemplate` (`L440-L507`).
     - `InterpolationMode` (`L10-L14`) only supports `Nearest` and `Bilinear` (missing `Bicubic`, `Lanczos3`, and anti-aliased `Area` downsampling—critical for neural preprocessors like YOLO/SAM2/DINOv2).
     - `FindHomography` (`L360-L435`) uses unnormalized DLT normal equations (numerically ill-conditioned for large coordinates), allocates `double[,]`, `double[]` per point (`L378-L380`), and has **no RANSAC / USAC / MAGSAC++**.
     - `MatchTemplate` (`L440-L507`) is naive $O(W \cdot H \cdot tw \cdot th)$ nested loops (no integral images / SIMD dot product / FFT).
     - **Missing 3D & Camera Geometry:** No `Remap(mapX, mapY)`, no `CameraIntrinsics` / Brown-Conrady distortion model (`Undistort`, `InitUndistortRectifyMap`), no `CalibrateCamera`, no `SolvePnP` / `RansacPnP`, no `FindFundamentalMat` / `FindEssentialMat`, no `StereoRectify` / `StereoSGBM`.

9. **`Motion/OpticalFlow.cs` (`L1-L305`)**
   - **SIMD Present:** `FrameDifferenceMotionMask` (`L25-L82`) uses `Vector512` + `Vector256` (`0.073 ms` at 1080p).
   - **Gaps:** `LucasKanadeSparse` (`L87-L264`) allocates pyramid `ImageBuffer<Gray8>[]` (`L102-L125`) and `gxBuf`/`gyBuf` per level (`L156-L157`) on every call, uses scalar bilinear sampling (`L273-L304`), lacks forward-backward error filtering, and has **zero dense optical flow** (no Farneback, no DIS, no RAFT ONNX wrapper).

10. **`Enhance/HistogramOps.cs` (`L1-L292`)**
    - **Gaps:** `ComputeHistogram`, `ComputeRgbHistogram`, `EqualizeHistogram`, and `Clahe` are **100% scalar** (`25.44 ms` 1080p CLAHE). `Clahe(Rgb24)` (`L246-L291`) allocates two `ImageBuffer<Gray8>` instances.

11. **`Io/ImageCodecBridge.cs` (`L1-L479`)**
    - **Capabilities:** BMP (uncompressed 24/32-bit), PNM (`P5`/`P6`), PNG encode/decode & JPEG decode via `Glacier.Graphics`, plus `ProceduralPatterns` (`L293-L479`).
    - **Gaps:** `DecodeJpeg` allocates `jpegData.ToArray()` (`L84`); `FromFramebuffer` (`L88-L100`) and `EncodePng` (`L47-L77`) allocate an intermediate `LinearFramebuffer` and copy pixels scalarly; **no JPEG encoder** (`ARCHITECTURE.md` `L213`), no WebP/TIFF/RAW/EXR, no streaming video demuxer/decoder (`MP4`, `RTSP`, `H.264/HEVC/AV1`).

12. **`Glacier.Vision.App` (`VisionWorkbenchService.cs` `L1-L675`, `VisionStudioMain.razor` `L1-L447`)**
    - **Capabilities:** Clean dark/light theme, `Split`/`SideBySide`/`Overlay` views, SVG overlays (contours, boxes, corners, synthetic LK flow), 256-bin histogram, searchable `HelpDrawer.razor`, bUnit + Playwright WebView2 E2E test coverage.
    - **Gaps:** Caps uploaded images to `640x480` (`L250-L259`), runs synchronously on UI thread, encodes `origPng` + `procPng` to Base64 strings (`L411-L446`) on every slider tick (`OnStageParam` -> `ExecutePipeline`), synthesizes fake optical flow by shifting a single frame (`L460-L479`), exposes no GPU backend selector/telemetry, no `Glacier.Onnx` neural model stages (detection/segmentation/depth/OCR), and no webcam/RTSP/MP4 live frame playback.

13. **`Benchmarks` & `Tests`**
    - `VisionBenchmarks` (`benchmarks/Glacier.Vision.Benchmarks/Program.cs` `L1-L167`) measures 12 single-threaded CPU operators; no multi-threaded/GPU/neural/geometry benchmarks.
    - `ZeroAllocationSteadyStateTests.cs` (`L1-L135`) enforces `0 B` steady-state on `ColorConverter`, `GaussianBlur`, `Sobel`, `MorphologyOps`, `Binary`, and `FrameDifferenceMotionMask`, but omits `Canny`, `Clahe`, `Resize`, `WarpAffine`, `Fast9Corners`, `MatchDescriptorsHamming`, and `LucasKanadeSparse`.

---

## 3. 2026 Computer Vision SOTA Analysis

### 3.1 GPU-Accelerated Classical CV & Zero-Copy Preprocessing

| 2025–2026 Industry Reference | Architectural Breakthrough | Relevance to `Glacier.Vision` |
| :--- | :--- | :--- |
| **OpenCV 5.0** [[1]](https://phoronix.com) [[2]](https://github.com/opencv/opencv) [[3]](https://betterstack.com) | Rewrote DNN engine as a graph-based runtime jumping from `<23%` to `>80%` ONNX op coverage with built-in VLM/LLM tokenizers, alongside a **unified non-CPU HAL** that keeps preprocessing (`imgproc`) device-resident instead of ping-ponging `Mat`/`UMat`/`GpuMat` over PCIe. | `Glacier.Vision` must avoid `UMat`/`GpuMat` fragmentation by introducing a single device-aware `VisionTensor` / `GpuImageView` abstraction backed by `Glacier.Gpu` (`GpuBuffer<T>`) and `Glacier.Tensor` (`Tensor<T>.DevicePointer`). |
| **Kornia & `kornia-rs`** [[4]](https://kornia.org) [[5]](https://github.com/kornia/kornia-rs) | Single API with dual CPU/GPU residency; `kornia-rs` executes **single-kernel fused GPU preprocessing** (`NV12/YUYV -> Resize -> Normalize -> CHW FP16`) and passes zero-copy pointers via DLPack / CUDA Array Interface straight to PyTorch/TensorRT. | `Glacier.Vision` should expose a `FusedPreprocess` operator (both AVX-512 CPU and CUDA/HIP/Vulkan GPU) transforming `ImageView<Rgb24>` / `Nv12` directly into `Glacier.Onnx.RuntimeTensor` or device-resident `Glacier.Tensor.Tensor<float>` in one pass. |
| **NVIDIA CV-CUDA & AMD rocCV** [[6]](https://developer.nvidia.com/cv-cuda) [[7]](https://rocm.docs.amd.com) | 45+ batched variable-shape GPU CV operators (WarpPerspective, Resize, ColorConvert, Bilateral, Morphology, NMS) with zero-copy DLPack exchange on CUDA (`sm_89`+) and ROCm/HIP (`Wave32` RDNA / `Wave64` CDNA). | Directly maps to our dual hardware stack: **RTX 4060 (`sm_89` CUDA SASS/PTX)** and **Radeon 890M (`gfx1150` RDNA 3.5 ROCm/HIP + Vulkan + D3D12)** via `Glacier.Gpu`. |
| **Hardware Video Decode (NVDEC / D3D11VA / VAAPI)** [[8]](https://developer.nvidia.com/nvidia-video-codec-sdk) | Decodes H.264/HEVC/AV1 directly into VRAM surfaces (`ID3D11Texture2D`, `CUdeviceptr`, VAAPI surface), eliminating CPU decode + PCIe host-to-device copies at 4K60. | Essential for `Glacier.Vision.Video`: use `[LibraryImport]` P/Invoke to Windows Media Foundation (`D3D11VA`) / FFmpeg (`libavformat`/`libavcodec` with HW frames) feeding `NV12` GPU kernels directly. |

### 3.2 Neural Computer Vision via ONNX (2025–2026 Model Stack)

Modern vision stacks pair classical SIMD/GPU pre- and post-processing with standardized ONNX graphs [[9]](https://arxiv.org/abs/2502.12524) [[10]](https://ultralytics.com):

1. **Object Detection — YOLO11 / YOLO12 & RT-DETRv2:**
   - **YOLO11 / YOLO12** [[10]](https://ultralytics.com) [[9]](https://arxiv.org/abs/2502.12524): YOLO12 introduces Area Attention + R-ELAN while retaining real-time YOLO throughput; supports detection, instance seg (`-seg`), pose (`-pose`), and oriented bounding boxes (`-obb`). Requires letterbox resize, RGB `[0,1]` `NCHW`, and fast vectorized NMS (or NMS-free end-to-end heads).
   - **RT-DETRv2** [[10]](https://ultralytics.com): Transformer detector with multi-scale deformable attention and **NMS-free end-to-end decoding**, ideal when handling dense/occluded objects.
2. **Promptable & Real-Time Segmentation — SAM 2 & FastSAM:**
   - **SAM 2** [[11]](https://ai.meta.com/sam2/): Split ONNX topology (`image_encoder` + lightweight `mask_decoder` + memory attention) enabling sub-10ms interactive point/box mask refinement after a single encoder pass, plus streaming video mask propagation.
   - **FastSAM:** CNN-based all-instance segmentation for real-time edge throughput when full ViT encoders are too heavy.
3. **Dense Self-Supervised Features & Zero-Shot VLM — DINOv2 & CLIP:**
   - **DINOv2** [[12]](https://lightly.ai): Dense spatial patch tokens (`ViT-S/14` / `ViT-B/14`, `518x518` or `14x` multiples) powering semantic correspondence, k-NN image retrieval, and zero-shot anomaly/change detection.
   - **CLIP / SigLIP:** Dual vision + text ONNX encoders with BPE tokenizer for open-vocabulary classification and zero-shot region-crop labeling.
4. **Monocular Depth & Dense Optical Flow — Depth Anything V2 & RAFT:**
   - **Depth Anything V2** [[13]](https://github.com/DepthAnything/Depth-Anything-V2): DINOv2-backed DPT decoder producing crisp relative/metric depth maps (`518x518` input), exported cleanly to ONNX opset 14+.
   - **RAFT (Recurrent All-Pairs Field Transforms)** [[14]](https://huggingface.co): 4D all-pairs correlation volume + iterative GRU refinement exported to ONNX for high-accuracy dense optical flow on large displacements, complementing classical **Farneback** / **DIS** CPU/GPU flow.
5. **Scene Text Spotting — PP-OCRv4 / PP-OCRv5:**
   - **PP-OCRv5** [[15]](https://arxiv.org/abs/2507.05595): Lightweight DBNet++ text detection (`det` -> `ConnectedComponents`/`FindContours` polygon unclip + `WarpPerspective` crop) + CTC/SVTR text recognition (`rec`) exported from Paddle2ONNX, outperforming massive VLMs on latency and multilingual/handwritten accuracy.

### 3.3 Classical & Geometric SOTA Gaps Still Required in 2026

Neural models do not replace calibrated 3D geometry or sub-millisecond classical kernels:
- **Camera Calibration & Undistortion:** Zhang's planar calibration, Brown-Conrady 5/8-param radial/tangential + Kannala-Brandt fisheye distortion, precomputed `mapX`/`mapY` `Remap` LUTs.
- **Pose & Stereo:** `USAC` / `MAGSAC++` robust estimators for Homography/Fundamental/Essential matrices; `EPnP` / `SQPnP` + Levenberg-Marquardt refinement (`SolvePnP`); Bouguet `StereoRectify` and Census-transform `StereoSGBM` (SIMD `Vector512` Hamming cost volume!).
- **Multi-Scale & Sub-Pixel Features:** 4-octave ORB pyramid, Shi-Tomasi, `CornerSubPix`, and `DIS` (Dense Inverse Search) / `Farneback` optical flow.

---

## 4. Target Architecture

### 4.1 High-Level Ecosystem & Dual-Residency Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TB
    subgraph Ingestion["Ingestion & Codecs (Glacier.Vision.Io / Video)"]
        Cam["RTSP / MP4 / MJPEG\n(MediaFoundation D3D11VA / FFmpeg Libav)"]
        Still["PNG / JPEG / WebP / BMP / PNM\n(Glacier.Graphics + SIMD FastPath)"]
    end

    subgraph Memory["Unified Zero-Copy Memory Layer (Glacier.Vision.Core)"]
        HostBuf["ImageBuffer&lt;T&gt; / PinnedBuffer&lt;T&gt;\n(64B Aligned ArrayPool / NativeMemory)"]
        DevBuf["GpuImageBuffer&lt;T&gt;\n(Wraps Glacier.Gpu.GpuBuffer&lt;T&gt;)"]
        Arena["VisionArena\n(Liveness-Pooled Scratch Slots)"]
    end

    subgraph Compute["Hybrid Execution Backends"]
        CpuSimd["CPU SIMD Engine\n(AVX-512 / AVX2 / NEON + Parallel Row Tiling)"]
        GpuCompute["GPU Compute Engine\n(CUDA PTX / ROCm HSACO / Vulkan SPIR-V / D3D12 HLSL)"]
    end

    subgraph Capabilities["Vision Modules"]
        Classical["Classical 2D\n(Color, Filters, Canny, Morph, CLAHE, Remap)"]
        Geom3D["3D Geometry & Flow\n(Calibrate, PnP, SGBM, MAGSAC++, DIS/Farneback)"]
        Neural["Neural Pipelines (Glacier.Vision.Neural)\n(YOLO11/12, RT-DETR, SAM2, DepthV2, DINOv2, PP-OCRv5, RAFT, CLIP)"]
    end

    subgraph Consumers["Ecosystem Consumers"]
        Onnx["Glacier.Onnx\n(GraphSession + IGraphBackend)"]
        Tensor["Glacier.Tensor\n(DeviceResident Tensor&lt;T&gt;)"]
        Studio["Glacier.Vision.App\n(Zero-Copy WebView2 / Live Stream Studio)"]
    end

    Cam -->|HW Surface / NV12| DevBuf
    Cam -->|SW Frame| HostBuf
    Still -->|Zero-Alloc Decode| HostBuf
    HostBuf <-->|Async DMA / UnifiedMem| DevBuf
    Arena -->|Scratch Views| Classical
    HostBuf --> CpuSimd
    DevBuf --> GpuCompute
    CpuSimd --> Classical & Geom3D
    GpuCompute --> Classical & Geom3D & Neural
    Neural <-->|Zero-Copy RuntimeTensor / DevicePtr| Onnx
    DevBuf <-->|Zero-Copy DevicePointer| Tensor
    Classical & Geom3D & Neural --> Studio
```

### 4.2 Zero-Copy Hybrid GPU + Neural Inference Pipeline Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
sequenceDiagram
    participant Src as VideoStream / Camera
    participant GpuMem as GpuImageBuffer (VRAM)
    participant Kernel as FusedPreprocess Kernel (CUDA/HIP/Vulkan)
    participant Onnx as Glacier.Onnx.GraphSession
    participant Post as SIMD / GPU Postprocess

    Src->>GpuMem: Decode NV12 / Upload Pinned Frame (1x DMA)
    GpuMem->>Kernel: Letterbox + NV12->RGB + Normalize + HWC->NCHW (Single Fused Launch)
    Kernel-->>Onnx: Bind Device-Resident Tensor<float> / RuntimeTensor
    Onnx-->>Post: Raw Logits / Boxes / Masks / Depth / Flow
    Post->>Post: Top-K / NMS / Polygon Unclip / Colorize (0 B Steady-State)
```

### 4.3 Native AOT & Zero-Alloc Design Invariants

- **`IsAotCompatible=true` across all packages** (`Glacier.Vision`, future `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, `Glacier.Vision.Video`): zero `System.Reflection.Emit`, zero `Activator.CreateInstance(Type)`, zero `dynamic`, all native bindings via C# source-generated `[LibraryImport]`.
- **Two-Tier API Shape:**
  1. **Zero-Allocation Core:** Span/View-based static methods (`int Fast9Corners(ReadOnlyImageView<Gray8> src, Span<CornerFeature> dst, ...)`), reusable `VisionArena` scratch allocator, and pre-allocated output structs.
  2. **Ergonomic High-Level Sessions:** Disposable `IDisposable` pipeline/model objects (`YoloDetector`, `Sam2Segmenter`, `DepthEstimator`, `StereoSgbmMatcher`, `VideoCapture`) that pre-allocate all internal `ImageBuffer<T>` / `RuntimeTensor` / `GpuBuffer<T>` scratch once in their constructor, achieving **`0 B` steady-state per-frame heap allocation** inside `Detect(frame, resultsSpan)`.

---

## 5. Prioritized Workstreams (P0 / P1 / P2)

> **Package Modularization:** Keep `Glacier.Vision` core **zero-third-party-dependency** (linking only `Glacier.Graphics` as today) for users wanting pure-CPU classical CV, and introduce clean optional companion assemblies/projects inside `Glacier.Vision.slnx`:
> - `src/Glacier.Vision` (Core + Classical + Geometry + CPU SIMD — zero new external deps)
> - `src/Glacier.Vision.Gpu` (depends on `Glacier.Vision` + `Glacier.Gpu` + `Glacier.Tensor`)
> - `src/Glacier.Vision.Neural` (depends on `Glacier.Vision` + `Glacier.Onnx` + `Glacier.Tensor`)
> - `src/Glacier.Vision.Video` (depends on `Glacier.Vision` + optional `Glacier.Gpu`, `[LibraryImport]` MediaFoundation/FFmpeg)

### 5.1 P0 — Critical CPU SIMD Completion, Zero-Alloc Fixes, Geometry & GPU/ONNX Foundations

#### Workstream P0-1: Complete Core Memory & Zero-Alloc Classical Kernels (`src/Glacier.Vision`)
- **Files to Modify / Create:**
  - `src/Glacier.Vision/Core/ImageBuffer.cs` (add `PixelFormat` values: `Bgr24`, `Bgra32`, `Gray16`, `Float16`, `Int32`, `Nv12`; fix 64-byte row padding for 3-byte formats via `lcm` or byte-stride alignment; add `PinnedImageBuffer<T>` backed by `NativeMemory.AlignedAlloc(..., 64)` with `MemoryManager<T>` / `IntPtr Pointer`).
  - `src/Glacier.Vision/Core/VisionArena.cs` (**new**): reusable thread-local / instance scratch arena eliminating per-call `ArrayPool` churn and `new ImageBuffer` inside `Canny`, `HarrisCorners`, `UnsharpMask`, `LucasKanadeSparse`, `Clahe(Rgb24)`.
  - `src/Glacier.Vision/Color/ColorConverter.cs`:
    - Add `Vector512` (`AVX-512F/BW`) path to `Rgb24ToGray8`; vectorize `Gray8ToRgb24`, `Rgb24ToRgba32`, `Rgba32ToRgb24`, `Rgb24ToBgr24` (in-place & out-of-place `Vector512`/`Vector256`), `Nv12ToRgb24` / `Nv12ToRgba32`, and **fused `ToNormalizedTensor`** (`Rgb24`/`Rgba32` -> `Span<float>` NCHW with `mean`/`std` and optional letterbox padding).
    - Vectorize `Rgb24ToHsv` and `Rgb24ToLab` via `Vector256<float>` / `Vector512<float>` polynomial `Cbrt` / gamma LUTs.
  - `src/Glacier.Vision/Filters/ImageFilters.cs`:
    - Replace full-frame `tempPool` in `GaussianBlur` with **L2-cache-tiled strip streaming** (64-row tiles) + SIMD `byte <-> float` widen/narrow (`ConvertFloatRowToBytes`) + SIMD SoA/AoS RGB pack/unpack; add multi-threaded `Parallel.For` strip dispatch above `>= 512x512` (controllable via `VisionExecutionOptions`).
    - Optimize `MedianFilter(r=1)` with a 16-pixel `Vector256`/`Vector512` Batcher 9-element min/max sorting network (`8–12x` speedup).
    - Vectorize `Convolve2D` (`Vector512<float>`/`Vector256<float>`) and add `SeparableConvolve2D`.
  - `src/Glacier.Vision/Edges/EdgeDetectors.cs`:
    - Upgrade `ComputeSobelRow` to `Vector512`; vectorize `Scharr` and `Laplacian`.
    - Vectorize `Canny` Stage 1 & 2: replace `MathF.Atan2` (`L318`) with SIMD exact tangent-sector checks (`|gy| <= 0.41421356f * |gx|`, etc.), SIMD 3x3 NMS classification (`0`/`128`/`255`), and ring-buffer BFS/stack hysteresis with `VisionArena` (`0 B` alloc, targeting `< 4 ms` at 1080p vs current `21.9 ms`).
  - `src/Glacier.Vision/Enhance/HistogramOps.cs`:
    - 4-way unrolled bank-conflict-free histogram counting + SIMD LUT gather for `EqualizeHistogram` and `Clahe` tile interpolation.
  - `src/Glacier.Vision/Features/FeatureDetectors.cs`:
    - Add zero-alloc `Span<T>` overloads: `int Fast9Corners(ReadOnlyImageView<Gray8> src, Span<CornerFeature> dst, ...)`, `int ExtractOrbFeatures(..., Span<CornerFeature> kpsDst, Span<Descriptor256> descDst, ...)`, `int MatchDescriptorsHamming(..., Span<DescriptorMatch> dst, ...)`, `int ConnectedComponents(..., Span<ComponentStats> statsDst, ...)`.
    - Add **4-octave Gaussian pyramid** to `ExtractOrbFeatures` (actually using `CornerFeature.Octave`!) + **Shi-Tomasi** (`GoodFeaturesToTrack`) + **`CornerSubPix`** + **Suzuki-Abe** hierarchical `FindContours(..., ContourHierarchy[])`.
    - Add SIMD-accelerated `Vector512<ulong>` batch Hamming matching and `MatchFloatDescriptorsL2` (cosine/L2 SIMD for neural embeddings).
  - `src/Glacier.Vision/Geometry/ImageGeometry.cs`:
    - Add `InterpolationMode.Bicubic`, `InterpolationMode.Area`, `InterpolationMode.Lanczos3`.
    - Vectorize `Resize` (`Bilinear` + `Area` SIMD row weights), `WarpAffine`, `WarpPerspective` (block-based coordinate stepping + SIMD gather/bilinear), and `MatchTemplate` (integral-image variance normalization + `Vector512<float>` FMA dot products).
    - Add `Remap(src, dst, ReadOnlyImageView<Float32> mapX, ReadOnlyImageView<Float32> mapY, ...)`.
    - Upgrade `FindHomography` to **Hartley-normalized DLT** + add **`FindHomographyRansac`** (deterministic seeded RANSAC/USAC with inlier mask `Span<byte>`).

#### Workstream P0-2: Real Bare-Metal GPU Compute Backend (`src/Glacier.Vision.Gpu`)
- **New Project:** `src/Glacier.Vision.Gpu/Glacier.Vision.Gpu.csproj` (`IsAotCompatible=true`, references `Glacier.Vision`, `Glacier.Gpu`, `Glacier.Tensor`).
- **Public API Surface:**
  - `VisionGpuContext : IDisposable` — wraps `Glacier.Gpu.Factory.GpuEngineFactory.CreateOptimalEngine()` (or explicit `NvidiaSassEngine` / `AmdRdnaEngine` / `VulkanEngine` / `D3D12ComputeEngine`), exposing **honest** `GpuBackendKind` (`Cuda`, `RocmHip`, `Vulkan`, `D3D12`), `DeviceInfo`, and `IsGpuAccelerated` (throws `PlatformNotSupportedException` if no GPU driver exists—never silently fakes GPU on CPU).
  - `GpuImageBuffer<T> : IDisposable where T : unmanaged` — wraps `Glacier.Gpu.Common.GpuBuffer<T>` with 2D `Width`, `Height`, `PitchBytes`, `Upload(ReadOnlyImageView<T>)`, `Download(ImageView<T>)`, `AsTensorView()` (zero-copy `Tensor<T>` aliasing `DevicePointer`!).
  - `GpuVisionOps` (real compiled PTX for RTX 4060 `sm_89`, HSACO for Radeon 890M `gfx1150` `Wave32`, SPIR-V/HLSL compute shaders for Vulkan/D3D12):
    - `FusedPreprocessToTensor(VisionGpuContext ctx, GpuImageBuffer<Rgb24> / Nv12 src, Tensor<float> dstNchw, PreprocessSpec spec)` — single kernel launch: `ColorConvert + LetterboxResize + Normalize + HWC->NCHW`.
    - `RgbToGray`, `GaussianBlur`, `Sobel`, `Canny`, `Resize`, `WarpPerspective`, `Remap`, `BilateralFilter`, `Erode`/`Dilate`, `Clahe`.
    - `BatchMatchDescriptorsHamming` & `NmsBoxes` on GPU.

#### Workstream P0-3: Neural Vision Pipeline Integration via `Glacier.Onnx` (`src/Glacier.Vision.Neural`)
- **New Project:** `src/Glacier.Vision.Neural/Glacier.Vision.Neural.csproj` (`IsAotCompatible=true`, references `Glacier.Vision`, `Glacier.Onnx`, `Glacier.Tensor`, optional `Glacier.Vision.Gpu`).
- **Public API Surface (pre-allocated `IDisposable` sessions for `0 B` steady-state inference):**
  - `VisionOnnxSession : IDisposable` — wraps `Glacier.Onnx.Runtime.GraphSession`, supports pluggable `IGraphBackend` (`Glacier.Tensor` / `Glacier.Gpu` device execution or `Glacier.Onnx` SIMD/INT8 CPU execution) and zero-copy `RuntimeTensor` input/output buffer reuse.
  - `ObjectDetector` (supports **YOLO11 / YOLO12 / YOLOv8** anchor-free + **RT-DETR / RT-DETRv2** NMS-free architectures via `DetectorTopology` enum):
    - `int Detect(ReadOnlyImageView<Rgb24> frame, Span<DetectionBox> results, float confThreshold = 0.25f, float iouThreshold = 0.45f)`
    - `public readonly record struct DetectionBox(float X, float Y, float Width, float Height, float Confidence, int ClassId)`
  - `InstanceSegmenter` (supports **YOLO11-seg / FastSAM** prototype mask coefficient multiplication + **SAM 2** split `ImageEncoder` / `PromptMaskDecoder`):
    - `Sam2Session`: `EncodeImage(ReadOnlyImageView<Rgb24>)`, `PredictMask(ReadOnlySpan<Point2f> points, ReadOnlySpan<int> labels, RectI? boxPrompt, ImageView<Gray8> maskOut, float maskThreshold = 0f)`
  - `ImageEmbedder` (supports **DINOv2** & **CLIP** vision encoders + BPE `ClipTextTokenizer`):
    - `int ExtractPatchTokens(ReadOnlyImageView<Rgb24> frame, Span<float> embeddingsOut)` (DINOv2)
    - `float ComputeSimilarity(ReadOnlySpan<float> imgEmb, ReadOnlySpan<float> textEmb)` / `ClassifyZeroShot(...)` (CLIP)
  - `MonocularDepthEstimator` (supports **Depth Anything V2** ViT-S/B/L ONNX):
    - `void EstimateDepth(ReadOnlyImageView<Rgb24> frame, ImageView<Float32> depthOut, bool normalizeZeroToOne = true)`
    - `ColorizeDepth(ReadOnlyImageView<Float32> depth, ImageView<Rgb24> colorized, DepthColormap map = DepthColormap.Inferno)` (SIMD colormap LUT in `Glacier.Vision.Color`).

---

### 5.2 P1 — 3D Camera Geometry, Dense Flow, OCR, Video Ingestion & Studio Upgrade

#### Workstream P1-1: Camera Calibration, PnP & Stereo Disparity (`src/Glacier.Vision/Geometry/` & `Stereo/`)
- `CameraIntrinsics` (`Fx, Fy, Cx, Cy`), `DistortionCoefficients` (`K1, K2, P1, P2, K3, K4, K5, K6`), `Pose3D` (`Matrix3x3 R, Vector3 t`).
- `CameraCalibration`:
  - `FindChessboardCorners` (adaptive threshold + contour quad extraction + saddle-point `CornerSubPix`).
  - `CalibrateCamera(ReadOnlySpan<Point3f> objectPts, ReadOnlySpan<Point2f[]> imagePts, ...)` (Zhang's homography closed-form + Levenberg-Marquardt bundle adjustment).
  - `InitUndistortRectifyMap(intrinsics, dist, R, newIntrinsics, out mapX, out mapY)` + `Undistort(...)`.
- `PerspectiveNPoint`: `SolvePnP` (**EPnP** + iterative LM) and `SolvePnPRansac` (`0 B` steady-state solver).
- `StereoVision`: `StereoRectify`, `StereoSGBM` (Census/SAD matching cost + 4/8-direction Semi-Global aggregation vectorized with `Vector512<short>` / `Vector256<short>` + sub-pixel parabolic fit + Left-Right consistency check), `ReprojectImageTo3D`.

#### Workstream P1-2: Dense Optical Flow — Classical & Neural (`src/Glacier.Vision/Motion/` & `Glacier.Vision.Neural/`)
- `OpticalFlow.FarnebackDense(prev, curr, ImageView<Point2f> flowOut, ...)` (polynomial expansion + multi-scale SIMD accumulation).
- `OpticalFlow.DisDense(prev, curr, ImageView<Point2f> flowOut, DisPreset preset)` (Dense Inverse Search—ultra-fast CPU dense flow).
- `RaftFlowEstimator` (`Glacier.Vision.Neural`): runs **RAFT** ONNX model (`frame0`, `frame1` -> `flow [1, 2, H, W]`) + `FlowToColorWheel(ReadOnlyImageView<Point2f>, ImageView<Rgb24>)` (HSV wheel visualization).

#### Workstream P1-3: Scene Text Detection & Recognition (`Glacier.Vision.Neural/Ocr/`)
- `PaddleOcrPipeline` (**PP-OCRv4 / PP-OCRv5**):
  - Stage 1: DBNet++ text detection (`GraphSession`) -> probability map -> `Thresholding` + `FindContours` + polygon unclip -> `ImageGeometry.WarpPerspective` text-line rectification.
  - Stage 2: Angle classifier (optional 180° flip check) + CTC/SVTR recognition model + greedy CTC decoder -> `Span<OcrResult>` (`Text`, `Confidence`, `QuadPoints`).

#### Workstream P1-4: Video Stream Ingestion, Codecs & Hardware Decode (`src/Glacier.Vision.Video` & `Io/`)
- **In `Glacier.Vision/Io/ImageCodecBridge.cs`:**
  - Fix `DecodeJpeg` `ToArray()` allocation (`JpegDecoder.Decode(ReadOnlyMemory<byte>)` already exists in `Glacier.Graphics` `L44`!).
  - Add `EncodeJpeg` (once `Glacier.Graphics` exposes `JpegEncoder`, or pure-C# baseline DCT encoder), plus `WebP` (VP8L lossless) / `TIFF` uncompressed/deflate support.
- **In `src/Glacier.Vision.Video/` (`IsAotCompatible=true`):**
  - `IVideoFrameSource : IAsyncDisposable` yielding pooled `ImageBuffer<Rgb24>` / `GpuImageBuffer<Nv12>` frames with timestamps.
  - `MediaFoundationVideoSource` (Windows `[LibraryImport("mfplat.dll")]` / COM vtable interop without `Activator.CreateInstance(Type)` so it is 100% Native AOT compatible, supporting D3D11VA hardware decode for MP4/H.264/HEVC/cameras).
  - `FFmpegVideoSource` (cross-platform `[LibraryImport("avformat")]` / `[LibraryImport("avcodec")]` / `[LibraryImport("avutil")]` supporting RTSP, MP4, MKV, webcam, with `D3D11VA` / `VAAPI` / `CUDA` `AVHWFramesContext` zero-copy handle extraction).
  - `Mp4StreamWriter` bridging `Glacier.Media.Video.Mp4Muxer` / `MjpegEncoder` for recording annotated outputs.

#### Workstream P1-5: `Glacier.Vision.App` Studio Modernization
- Remove `640x480` upload cap (`VisionWorkbenchService.cs` `L250-L259`) via tile-cached viewport zoom/pan.
- Eliminate synchronous Base64 PNG encoding bottleneck (`L411-L446`) by serving raw RGBA/PNG over Photino custom scheme / `MemoryStream` binary JS interop (`ImageData` canvas transfer) and executing heavy pipelines off the UI thread (`CancellationToken` debounce).
- Add **Compute Backend Selector** (`CPU SIMD (AVX-512)` vs `CUDA` vs `ROCm/HIP` vs `Vulkan` vs `D3D12`), **Neural Pipeline Stages** (YOLO12/RT-DETR boxes, SAM2 click-to-segment prompt tool, Depth Anything V2 Inferno heatmap, PP-OCRv5 text overlays, RAFT dense flow), and **Live Video / RTSP / MP4 Scrubbing** (replacing the synthetic `(3, -2)` single-frame optical flow hack at `L460-L479`).

---

### 5.3 P2 — Differentiable Warps, Tracking, SLAM Front-End & Custom Kernel DSL
- **Multi-Object Tracking (MOT):** ByteTrack / OC-SORT Kalman filter + Hungarian assignment (`0 B` steady-state track pool) paired with `ObjectDetector`.
- **Visual Odometry / SLAM Front-End:** Stereo/RGB-D frame-to-frame ORB + `SolvePnPRansac` + `StereoSGBM` depth + pose graph keyframe selector.
- **AprilTag / ArUco Fiducial Detector:** Adaptive threshold -> quad contour extraction -> homography bit sampling -> 36h11 / 4x4 dictionary Hamming decode + `SolvePnP` 6-DoF tag pose.
- **Batch Tensor Augmentation Pipeline:** Kornia-style batched GPU spatial/color augmentations (`RandomAffine`, `ColorJitter`, `GaussianBlur`) operating directly on `[B, C, H, W]` `Glacier.Tensor.Tensor<float>` for training pipelines.

---

## 6. Cross-Repo Contracts

All cross-repo integrations strictly respect existing public APIs observed in sibling repositories without requiring breaking edits to external foundations:

| Peer Repository | Observed Existing APIs | `Glacier.Vision` Integration Contract |
| :--- | :--- | :--- |
| **`Glacier.Gpu`** | `GpuEngineFactory.CreateOptimalEngine()`, `IGpuEngine`, `GpuBuffer<T>` (`DevicePointer`, `GpuVirtualAddress`, `EnsureCudaContext()`), `NvidiaSassEngine`, `AmdRdnaEngine` (`HipModuleLoadData` / HSACO), `VulkanEngine`, `D3D12ComputeEngine`, `KernelCompiler.CompileOrPreparePtx()`. | `Glacier.Vision.Gpu` consumes `IGpuEngine` and `GpuBuffer<T>` directly. Vision-specific CUDA PTX (`sm_89`), HIP HSACO (`gfx1150`), and Vulkan SPIR-V / D3D12 HLSL kernels live inside `Glacier.Vision.Gpu` (avoiding bloat in `Glacier.Gpu`). If `GpuEngineFactory` detects no hardware driver, `VisionGpuContext` surfaces `PlatformNotSupportedException` honestly. |
| **`Glacier.Tensor`** | `Tensor<T>` (`Shape8`, `Strides8`, `DataPointer`, `DevicePointer`, `IsDeviceResident`, `NativeMemoryBlock<T>`). | `Glacier.Vision` / `Glacier.Vision.Gpu` provides zero-copy `AsTensorView(ImageBuffer<T>)` (host `NativeMemoryBlock<T>`) and `AsDeviceTensor(GpuImageBuffer<T>)` (aliasing `GpuBuffer<T>.DevicePointer` into `Tensor<T>` without CPU round-trips). |
| **`Glacier.Onnx`** | `GraphSession.Load(path, IGraphBackend?)`, `GraphSession.Run(IReadOnlyDictionary<string, RuntimeTensor>)`, `RuntimeTensor` (`FromFloats`, `FromUInt8s`, `FloatData`, `Shape`), `IGraphBackend` (`CanExecute`, `TryExecute`). | `Glacier.Vision.Neural` wraps `GraphSession` and passes preprocessed `RuntimeTensor` inputs (`[1, 3, H, W]` `Float32` or `UInt8` quantized). **Upstream Wave-1 Ask for `Glacier.Onnx`:** support pooled pre-allocated output `RuntimeTensor` reuse (`Run(inputs, preallocatedOutputs)`) and `DevicePointer`-backed `RuntimeTensor` / `IGraphBackend` execution so `Glacier.Vision.Neural` avoids per-frame `float[]` allocations and host-GPU copies. |
| **`Glacier.Graphics`** | `PngDecoder.Decode`, `PngEncoder.Encode(LinearFramebuffer)`, `JpegDecoder.Decode(ReadOnlyMemory<byte>)`, `LinearFramebuffer`. | `ImageCodecBridge` switches `DecodeJpeg` to `ReadOnlyMemory<byte>` zero-copy overload (`JpegDecoder.Decode` already accepts it at `L44`), eliminating `jpegData.ToArray()`. **Upstream Ask for `Glacier.Graphics`:** add `JpegEncoder` (resolving `ARCHITECTURE.md` `L213` debt) and SIMD `Rgb24` direct span overload on `PngEncoder`/`PngDecoder` to eliminate intermediate `LinearFramebuffer` copies. |
| **`Glacier.Media`** *(optional)* | `Glacier.Media.Video.Mp4Muxer`, `MjpegEncoder`, `AviWriter`, `Y4mWriter`. | `Glacier.Vision.Video` can optionally delegate MP4/MJPEG/AVI output muxing to `Glacier.Media.Video` instead of duplicating container writers. |

---

## 7. Verification & Benchmark Contracts

Every PR and release must satisfy **honest hardware-verified gates** (zero fake GPU fallbacks, zero fabricated timings):

1. **Zero-Allocation Steady-State Contract (`ZeroAllocationSteadyStateTests.cs`)**
   - Assert `GC.GetAllocatedBytesForCurrentThread() == 0L` over 10+ steady-state iterations for **all** core operators: `ColorConverter.*`, `GaussianBlur`, `BoxBlur`, `MedianFilter`, `Convolve2D`, `Sobel`, `Scharr`, `Laplacian`, `Canny`, `Binary`, `Otsu`, `MorphologyOps.*`, `Resize`, `WarpAffine`, `WarpPerspective`, `Remap`, `Fast9Corners(Span)`, `ExtractOrbFeatures(Span)`, `MatchDescriptorsHamming(Span)`, `SolvePnP`, `StereoSGBM`, `LucasKanadeSparse`, `DIS`, `Farneback`, and `ObjectDetector.Detect(Span)` (with `VisionArena` / pre-allocated session).
2. **Numerical & Classical Parity Contract**
   - Every AVX-512 / multi-threaded / GPU kernel must match scalar/FP64 reference outputs within strict tolerances: `0` byte delta on exact integer ops (`Rgb24ToGray8`, `Binary`, `MorphologyOps`), `<= 1` LSB on `Resize`/`Warp`/`GaussianBlur`, `IoU >= 0.99` on neural detection/segmentation parity vs ONNX Runtime reference outputs, and `< 0.1 px` reprojection error on `CalibrateCamera` / `SolvePnP` synthetic ground-truth benchmarks.
3. **Honest Hardware GPU Verification Matrix**
   - Benchmarks and GPU integration tests must execute against real hardware drivers and report the exact `GpuDeviceInfo` (`DeviceName`, `Architecture`, `DeviceType`):
     - **CPU Host:** AMD Zen 5 (`AVX-512` / `Vector512=True`)
     - **Discrete NVIDIA GPU:** RTX 4060 (`sm_89` CUDA SASS/PTX via `NvidiaSassEngine`)
     - **Integrated AMD APU:** Radeon 890M (`gfx1150` RDNA 3.5 ROCm/HIP via `AmdRdnaEngine`, plus Vulkan & D3D12 Compute)
   - If a target GPU driver (e.g., `amdhip64.dll` or `nvcuda.dll`) is absent on a CI runner, GPU-specific tests must explicitly skip (`[SkippableFact]` / runtime capability guard) or throw `PlatformNotSupportedException`—**never** silently execute CPU code under a GPU benchmark label.
4. **Native AOT & Security Verification Gates**
   - `dotnet publish src/Glacier.Vision/Glacier.Vision.csproj -c Release` (plus `Glacier.Vision.Gpu`, `Glacier.Vision.Neural`, `Glacier.Vision.Video` AOT publish tests with `<PublishAot>true</PublishAot>`) must produce **0 IL2xxx / IL3xxx trimming or AOT warnings**.
   - `dotnet test Glacier.Vision.slnx -c Release` must pass 100% of unit, steady-state, bUnit UI, and Playwright E2E tests.
   - `python scripts/security_check.py Glacier.Vision` must return exit code `0`.

---

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Native AOT breakage from reflection or COM/P/Invoke** | Build fails `IL3050` / `IL2026` or crashes under Native AOT. | Ban `Activator.CreateInstance(Type)` / `[ComImport]` runtime marshalling; use C# source-generated `[LibraryImport]` and manual COM vtable structs in `Glacier.Vision.Video`; enforce AOT publish CI gate. |
| **PCIe host-to-device thrashing negates GPU speedups** | GPU pipeline runs slower than Zen 5 AVX-512 on small (`<= 640x480`) images. | Keep single-frame small-image classical ops on CPU AVX-512 (`VisionExecutionPolicy` crossover thresholds calibrated via BenchmarkDotNet), and keep multi-stage / batched / video / neural pipelines **device-resident** in `GpuImageBuffer<T>` -> `Tensor<T>` with zero intermediate downloads. |
| **`Glacier.Onnx` missing ops or dynamic shapes for RT-DETR / SAM2 / RAFT** | Neural models fail to load or allocate per frame. | Coordinate Wave-1 contract with `Glacier.Onnx` team for required transformer ops (deformable/multi-head attention, `GridSample`, `Resize`, `ScatterND`, `LayerNorm`) and pre-allocated `RuntimeTensor` output buffers; export fixed-resolution ONNX profiles (`640x640`, `518x518`) alongside dynamic-shape validation tests. |
| **ROCm/HIP vs CUDA kernel divergence (Wave32 vs Wave64, `amdhip64.dll` on Windows)** | Subtle reduction bugs or driver failures on Radeon 890M. | Parameterize warp/wavefront size (`warpSize = 32` RDNA vs `64` CDNA), reuse `Glacier.Gpu`'s `hip_compat` patterns and `glacier-cuda-to-rocm` verification gates, and validate numerical parity between CUDA, HIP, Vulkan, and CPU reference. |
| **Native FFmpeg / MediaFoundation DLL absence in minimal environments** | `Glacier.Vision.Video` fails to load core `Glacier.Vision`. | Keep `Glacier.Vision.Video` as a separate package/project; probe native libraries lazily via `NativeLibrary.TryLoad` and report crisp actionable diagnostics without impacting `Glacier.Vision` pure-managed deployments. |

---

## References (2025–2026 Sources)

1. Phoronix / OpenCV 5.0 Release Coverage: *OpenCV 5.0 DNN Engine Rewrite & ONNX Coverage* — https://www.phoronix.com
2. OpenCV GitHub & Architecture Discussions: *OpenCV 5 Non-CPU Hardware Abstraction Layer (HAL) & Vulkan Strategy* — https://github.com/opencv/opencv
3. BetterStack / OpenCV 5 Technical Overview: *CPU-First Graph Engine & ONNX Runtime Execution Providers* — https://betterstack.com
4. Kornia Spatial AI Ecosystem: *Differentiable Computer Vision & Rust Edge Deployment* — https://kornia.org
5. `kornia-rs` GitHub Repository: *Zero-Copy CUDA Preprocessing, DLPack & PyO3 Interop* — https://github.com/kornia/kornia-rs
6. NVIDIA CV-CUDA Documentation: *GPU-Accelerated Pre/Post-Processing & Zero-Copy Tensor Exchange* — https://developer.nvidia.com/cv-cuda
7. AMD ROCm `rocCV` Documentation: *ROCm GPU Computer Vision & DLPack Interop* — https://rocm.docs.amd.com
8. NVIDIA Video Codec SDK (NVDEC): *Zero-Copy Hardware Video Decoding to Device Memory* — https://developer.nvidia.com/nvidia-video-codec-sdk
9. arXiv: *YOLOv12: Attention-Centric Real-Time Object Detectors* — https://arxiv.org/abs/2502.12524
10. Ultralytics Documentation: *YOLO11 & RT-DETRv2 ONNX Export and Inference Pipelines* — https://docs.ultralytics.com
11. Meta AI SAM 2: *Segment Anything in Images and Videos* — https://ai.meta.com/sam2/
12. Lightly AI Technical Guide: *DINOv2 Self-Supervised Vision Backbone* — https://www.lightly.ai
13. Depth Anything V2 & ONNX Export Reference — https://github.com/DepthAnything/Depth-Anything-V2
14. Hugging Face / OpenCV DNN: *RAFT Optical Flow ONNX Deployment* — https://huggingface.co
15. arXiv: *PP-OCRv5 Technical Report & Paddle2ONNX Deployment* — https://arxiv.org/abs/2507.05595
