# Architecture Specification: Glacier.Vision
**DMC:** DMC-GLACIER-VISION-040-001  
**Standard:** Arc42 Version 8.2  

---

## 1. Introduction and Goals

`Glacier.Vision` is a pure C# .NET 10 classical Computer Vision library and Photino.Blazor workbench (`Glacier Vision Studio`). It replaces native C++ wrapper libraries such as OpenCV (`cv2` / `OpenCvSharp`) with SIMD-vectorized, Native AOT-compatible managed kernels and pooled strided image buffers.

| Priority | Quality Goal | Architectural Mechanism | Verification Method |
| :--- | :--- | :--- | :--- |
| **Q1** | Zero Steady-State Allocation | `ref struct` views, `stackalloc`, `ArrayPool<T>.Shared` | `ZeroAllocationSteadyStateTests` via `GC.GetAllocatedBytesForCurrentThread()` |
| **Q2** | Hardware SIMD Throughput | `Vector512<T>`, `Vector256<T>`, `Vector128<T>` kernels | `VisionBenchmarks` throughput telemetry |
| **Q3** | Native AOT & Trimming Safety | `<IsAotCompatible>true</IsAotCompatible>`, zero reflection | Release build with `TreatWarningsAsErrors` |
| **Q4** | Interactive Inspection | Photino.Blazor Split/Side/Overlay UI + HelpDrawer | `VisionStudioUiTests` via `bunit` |

| Stakeholder | Concern | Deliverable |
| :--- | :--- | :--- |
| **Robotics & Edge Engineers** | Deterministic latency without GC pauses | `0 B` steady-state CV kernels |
| **Desktop App Developers** | Simple deployment with zero native DLLs | Single pure-managed `Glacier.Vision` assembly |
| **CV Researchers** | Interactive parameter tuning and telemetry | `Glacier Vision Studio` desktop app |

---

## 2. Architecture Constraints

- **Runtime & Language:** 100% pure C# targeting `.NET 10` (`net10.0`) with `<Nullable>enable</Nullable>`, `<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`, and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
- **Zero External Core Bloat:** `Glacier.Vision` depends on zero third-party NuGet packages; it optionally links `Glacier.Graphics` for PNG/JPEG codecs.
- **Cross-Platform Targets:** Windows 11 x64, Linux Ubuntu 24.04 x64, and macOS Apple Silicon ARM64.
- **UI Security Boundary:** `Glacier.Vision.App` prohibits `eval` and arbitrary CSS injection in WebView2.

---

## 3. Context and Scope

`Glacier.Vision` operates between raw pixel sources (BMP/PPM files, PNG/JPEG streams via `Glacier.Graphics`, or procedural patterns) and downstream consumers (robotics control loops, analytics pipelines, or `Glacier Vision Studio`).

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
flowchart TD
    User["Vision Engineer / Application"] -->|Passes Frames & Parameters| Vision["Glacier.Vision\n(SIMD Classical CV Engine)"]
    Studio["Glacier.Vision.App\n(Photino.Blazor Desktop UI)"] -->|Executes Interactive Pipelines| Vision
    Vision -->|Encodes / Decodes PNG & JPEG| Graphics["Glacier.Graphics\n(Pure C# Codecs)"]
    Vision -->|Executes Vector Kernels| CPU["Host CPU SIMD Units\n(AVX-512 / AVX2 / Neon)"]
```

---

## 4. Solution Strategy

- **Strided View Separation:** Separate memory ownership (`ImageBuffer<T>`) from view semantics (`ImageView<T>` and `ReadOnlyImageView<T>` `ref struct` types).
- **Cache-Line Stride Alignment:** Pad row strides in `ImageBuffer<T>` to 64-byte multiples so SIMD row loads avoid cache-line splits.
- **Hierarchical SIMD Dispatch:** Branch at runtime using `Vector512.IsHardwareAccelerated`, `Vector256.IsHardwareAccelerated`, and `Vector128.IsHardwareAccelerated`, followed by exact scalar tail loops.
- **Separable Pass Decomposition:** Factor 2D Gaussian, Box, and Box-Morphology filters into horizontal and vertical 1D passes over pooled scratch spans.

---

## 5. Building Block View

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
flowchart TD
    subgraph GV["Glacier.Vision Container (Level 2)"]
        Core["Core\n(ImageBuffer<T>, ImageView<T>)"]
        Color["Color & Enhance\n(ColorConverter, HistogramOps)"]
        Spatial["Filters, Edges, Threshold, Morphology\n(SIMD 2D & Separable Kernels)"]
        HighLevel["Features, Geometry, Motion\n(ORB, Contours, Homography, LK Flow)"]
        Io["Io\n(ImageCodecBridge, ProceduralPatterns)"]
    end

    Io -->|Produces Buffers| Core
    Core -->|Supplies Views| Color
    Core -->|Supplies Views| Spatial
    Spatial -->|Supplies Gradients & Masks| HighLevel
    Color -->|Supplies Gray8 Views| Spatial
```

Level 3 component decomposition maps each namespace to a static stateless kernel class operating purely on `ReadOnlyImageView<T>` and `ImageView<T>`:

- `Glacier.Vision.Core`: `ImageBuffer<T>`, `ImageView<T>`, `ReadOnlyImageView<T>`, `PooledScratch<T>`.
- `Glacier.Vision.Color`: `ColorConverter`.
- `Glacier.Vision.Filters`: `ImageFilters`.
- `Glacier.Vision.Edges`: `EdgeDetectors`.
- `Glacier.Vision.Threshold`: `Thresholding`.
- `Glacier.Vision.Morphology`: `MorphologyOps`.
- `Glacier.Vision.Features`: `FeatureDetectors`.
- `Glacier.Vision.Geometry`: `ImageGeometry`, `AffineMatrix`, `HomographyMatrix`.
- `Glacier.Vision.Motion`: `OpticalFlow`.
- `Glacier.Vision.Enhance`: `HistogramOps`.
- `Glacier.Vision.Io`: `ImageCodecBridge`, `ProceduralPatterns`.

Level 4 memory layout for `ImageBuffer<T>` and `Descriptor256`:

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
classDiagram
    direction TB
    class Descriptor256 {
        +ulong W0 : 8 Bytes (Offset 0)
        +ulong W1 : 8 Bytes (Offset 8)
        +ulong W2 : 8 Bytes (Offset 16)
        +ulong W3 : 8 Bytes (Offset 24)
        -- Total Size: 32 Bytes (Single YMM Register) --
    }
```

---

## 6. Runtime View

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
    participant UI as VisionWorkbenchService
    participant Pool as ArrayPool<T>.Shared
    participant Color as ColorConverter
    participant Filter as ImageFilters
    participant Edge as EdgeDetectors

    UI->>Pool: Rent source & scratch buffers
    UI->>Color: Rgb24ToGray8(srcView, grayView)
    Color-->>UI: 0 B steady-state alloc
    UI->>Filter: GaussianBlur(grayView, blurView, sigma)
    Filter->>Pool: Rent/Return temp float scratch
    Filter-->>UI: 0 B steady-state alloc
    UI->>Edge: Canny(blurView, edgeView, low, high)
    Edge-->>UI: Thin edge mask + timing telemetry
```

> **Visual Metaphor:** `ImageBuffer<T>` works like a reusable whiteboard with magnetic rails. Operators slide `ImageView<T>` rulers across rows to read and write pixels without buying a new whiteboard on each frame.
>
> **Scientific Citations:**
> 1. Canny, J. (1986). *A Computational Approach to Edge Detection.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6), 679-698. [https://doi.org/10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851)
> 2. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An efficient alternative to SIFT or SURF.* IEEE ICCV 2011, 2564-2571. [https://doi.org/10.1109/ICCV.2011.6126544](https://doi.org/10.1109/ICCV.2011.6126544)
> 3. Lucas, B. D., & Kanade, T. (1981). *An Iterative Image Registration Technique with an Application to Stereo Vision.* IJCAI 1981, 674-679.

---

## 7. Deployment View

- **Minimum Hardware:** Any 64-bit CPU supporting `.NET 10` (x64 SSE2 or ARM64 Neon).
- **Recommended Hardware:** x64 CPU with AVX2 or AVX-512F/BW (`Vector256` / `Vector512`) for 16-to-64-byte parallel row sweeps.
- **Desktop Host:** `Glacier.Vision.App` runs inside Photino WebView2 on Windows 11, WebKitGTK on Linux, or WKWebView on macOS.

---

## 8. Cross-Cutting Concepts

- **Zero-Allocation Hot Paths:** Operators accept pre-allocated `ImageView<T>` destinations and rent scratch arrays exclusively via `PooledScratch<T>` (`ArrayPool<T>.Shared`).
- **Border Handling:** Spatial kernels clamp out-of-bounds indices cleanly to boundary pixels (`VisionValidation.ClampEdge`).
- **Deterministic Randomness:** Procedural test scenes and BRIEF test patterns use explicit fixed seeds for reproducible testing.

---

## 9. Architecture Decisions (ADRs)

- **ADR-001: Separate `ImageBuffer<T>` Owner from `ImageView<T>` `ref struct`:** Prevents heap allocations during ROI slicing while preserving deterministic `ArrayPool<T>` return via `IDisposable`.
- **ADR-002: Portable `System.Runtime.Intrinsics` Vectors over Platform-Specific Assembly:** Enables one code path per vector width (`Vector512`, `Vector256`, `Vector128`) across x64 and ARM64.
- **ADR-003: Photino.Blazor + Inline SVG Overlays over Canvas JS Frameworks:** Keeps all pixel processing in pure C# and avoids JavaScript `eval` or external bundler toolchains.

---

## 10. Quality Requirements

| Quality Metric | Target | Verification Suite |
| :--- | :--- | :--- |
| Steady-State Allocations | `0 B` for Gray, Gaussian, Sobel, Binary, Box Morphology | `ZeroAllocationSteadyStateTests` |
| Color Conversion Parity | Exact byte-for-byte match vs scalar BT.601 | `ImageBufferAndColorTests` |
| Optical Flow Accuracy | `< 0.4 px` error on shifted textured frames | `FeaturesGeometryMotionHistogramCodecTests` |
| UI Accessibility & Theme | Dark & Light theme switching + Searchable HelpDrawer | `VisionStudioUiTests` |

---

## 11. Risks and Technical Debt

- **JPEG Encoding:** `Glacier.Graphics` currently provides `JpegDecoder` without a matching JPEG encoder; `ImageCodecBridge` exports lossless BMP, PPM, PGM, and PNG.
- **Large Bilateral Radii:** `BilateralFilter` executes in $O(W \cdot H \cdot R^2)$; keep radius $\le 6$ for real-time interactive previews.

---

## 12. Glossary

- **CLAHE:** Contrast Limited Adaptive Histogram Equalization across bilinear-blended tiles.
- **FAST-9:** Features from Accelerated Segment Test checking 9 contiguous arc pixels on a 16-pixel Bresenham circle.
- **NCC:** Normalized Cross-Correlation template similarity metric.
- **ORB:** Oriented FAST and Rotated BRIEF binary feature detector and descriptor.
- **ROI:** Region of Interest created via zero-copy `Slice()`.
- **SSD:** Sum of Squared Differences template error metric.
