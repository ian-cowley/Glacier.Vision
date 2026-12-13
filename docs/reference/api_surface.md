# API Reference: Glacier.Vision

## `Glacier.Vision.Core`

| Type | Kind | Description |
| :--- | :--- | :--- |
| `PixelFormat` | `enum` | `Gray8`, `Rgb24`, `Rgba32`, `Float32`. |
| `Gray8` | `readonly record struct` | 1-byte grayscale pixel with implicit `byte` conversions. |
| `Rgb24` | `readonly record struct` | 3-byte packed RGB pixel (`R`, `G`, `B`). |
| `Rgba32` | `readonly record struct` | 4-byte packed RGBA pixel (`R`, `G`, `B`, `A`). |
| `Float32` | `readonly record struct` | 4-byte scalar float pixel with implicit `float` conversions. |
| `HsvF` / `LabF` | `readonly record struct` | 12-byte floating-point HSV and CIE L\*a\*b\* pixels. |
| `ImageView<T>` | `readonly ref struct` | Mutable strided 2D view supporting `GetRow(y)`, `Slice(...)`, `Fill(...)`, `CopyTo(...)`. |
| `ReadOnlyImageView<T>` | `readonly ref struct` | Read-only strided 2D view supporting `GetRow(y)` and zero-copy `Slice(...)`. |
| `ImageBuffer<T>` | `sealed class` | `ArrayPool<T>`-backed buffer with 64-byte stride alignment and `IDisposable`. |

## `Glacier.Vision.Color.ColorConverter`

- `Rgb24ToGray8(src, dst)` — BT.601 fixed-point SIMD grayscale conversion.
- `Rgba32ToGray8(src, dst)` — `Vector512`/`Vector256`/`Vector128` RGBA luminance conversion.
- `Gray8ToRgb24(src, dst)` / `Gray8ToRgba32(src, dst, alpha)` — Grayscale channel expansion.
- `Rgb24ToRgba32(src, dst, alpha)` / `Rgba32ToRgb24(src, dst)` — Alpha pack and unpack.
- `Rgb24ToHsv(src, dst)` / `HsvToRgb24(src, dst)` — Floating-point HSV conversion.
- `Rgb24ToLab(src, dst)` / `LabToRgb24(src, dst)` — D65 CIE L\*a\*b\* conversion.

## `Glacier.Vision.Filters.ImageFilters`

- `GaussianBlur(src, dst, sigma = 1.4f, radius = 0)` — Separable SIMD blur (`Gray8`, `Rgb24`, `Rgba32`, `Float32`).
- `BoxBlur(src, dst, radius = 1)` — $O(1)$-per-pixel sliding-window mean filter (`Gray8`, `Rgb24`).
- `MedianFilter(src, dst, radius = 1)` — Rank-order impulse noise filter (`Gray8`, `Rgb24`).
- `BilateralFilter(src, dst, radius = 3, sigmaColor = 25f, sigmaSpace = 3f)` — Edge-preserving filter (`Gray8`, `Rgb24`).
- `Convolve2D(src, dst, kernel, kW, kH, bias = 0f)` — Arbitrary odd-sized 2D convolution (`Gray8`, `Float32`).
- `UnsharpMask(src, dst, sigma = 1.4f, amount = 1.0f, threshold = 0)` — High-frequency sharpening (`Gray8`, `Rgb24`).

## `Glacier.Vision.Edges.EdgeDetectors`

- `Sobel(src, dst)` / `SobelGradients(src, gx, gy)` — SIMD 3x3 gradient magnitude and signed components.
- `Scharr(src, dst)` — 3x3 `[3, 10, 3]` gradient magnitude.
- `Laplacian(src, dst, eightNeighbor = false)` — 4-neighbor or 8-neighbor second derivative.
- `Canny(src, dst, lowThreshold = 50f, highThreshold = 150f, sigma = 1.4f)` — 4-stage hysteresis edge detector.

## `Glacier.Vision.Threshold.Thresholding`

- `Binary(src, dst, threshold, maxValue = 255, mode = ThresholdMode.Binary)` — SIMD global thresholding.
- `ComputeOtsuThreshold(src)` / `Otsu(src, dst, maxValue = 255, invert = false)` — Variance-maximizing global threshold.
- `AdaptiveMean(src, dst, blockSize = 11, c = 2f, ...)` / `AdaptiveGaussian(...)` — Local neighborhood thresholding.

## `Glacier.Vision.Morphology.MorphologyOps`

- `Erode`, `Dilate`, `Open`, `Close`, `MorphGradient`, `TopHat`, `BlackHat` supporting `MorphShape.Box`, `Cross`, and `Ellipse`.

## `Glacier.Vision.Features.FeatureDetectors`

- `ConnectedComponents(mask, labels, eightConnected = true)` — Two-pass Union-Find returning `ComponentStats[]`.
- `FindContours(mask, minArea = 4)` — Moore-neighbor boundary tracer returning `ContourInfo[]`.
- `HarrisCorners(src, k = 0.04f, thresholdRatio = 0.01f, maxCorners = 500)` — Structure-tensor corner detector.
- `Fast9Corners(src, threshold = 20, nonMaxSuppression = true, maxCorners = 1000)` — 16-pixel circle detector.
- `ExtractOrbFeatures(src, maxFeatures = 500, fastThreshold = 20)` — Oriented FAST-9 + 256-bit rotated BRIEF.
- `MatchDescriptorsHamming(query, train, maxDistance = 64, ratioThreshold = 0.8f)` — `PopCount` Hamming matcher.

## `Glacier.Vision.Geometry.ImageGeometry`

- `Resize(src, dst, mode = InterpolationMode.Bilinear)` (`Gray8`, `Rgb24`).
- `Rotate(src, dst, angleDegrees, mode = InterpolationMode.Bilinear)` (`Gray8`, `Rgb24`).
- `WarpAffine(src, dst, forwardMatrix, mode, borderValue)` (`Gray8`, `Rgb24`).
- `WarpPerspective(src, dst, forwardHomography, mode, borderValue)` (`Gray8`, `Rgb24`).
- `FindHomography(srcPoints, dstPoints)` — Normalized DLT solver for 4+ point pairs.
- `MatchTemplate(image, template, result, mode = TemplateMatchMode.Ncc)` / `FindBestMatch(scoreMap, mode)`.

## `Glacier.Vision.Motion.OpticalFlow`

- `FrameDifferenceMotionMask(prev, curr, dstMask, threshold = 20)` — SIMD motion mask.
- `LucasKanadeSparse(prev, curr, points, flowOut, windowRadius = 7, maxIterations = 10, pyramidLevels = 2)`.

## `Glacier.Vision.Enhance.HistogramOps`

- `ComputeHistogram`, `ComputeRgbHistogram`, `ComputeStats`, `EqualizeHistogram`, `Clahe`.

## `Glacier.Vision.Io`

- `ImageCodecBridge`: `DecodeAuto`, `DecodeBmp`, `EncodeBmp`, `DecodePnm`, `EncodePgm`, `EncodePpm`, `DecodePng`, `EncodePng`, `DecodeJpeg`.
- `ProceduralPatterns`: `CreateCheckerboard`, `CreateGeometricShapes`, `CreateSyntheticScene`, `CreateNoisyGradient`, `CreateShiftedPair`.
