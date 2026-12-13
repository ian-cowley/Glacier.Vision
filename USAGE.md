# Usage & Integration Recipes

## Prerequisites

- Install the `.NET 10` SDK (`net10.0`).
- Reference `Glacier.Vision` from your application or test project.

## Recipe 1: Run a Zero-Allocation Edge Pipeline

1. Allocate reusable `ImageBuffer<T>` instances outside your frame loop.
2. Convert the input `Rgb24` frame to `Gray8` with `ColorConverter.Rgb24ToGray8`.
3. Smooth the grayscale frame with `ImageFilters.GaussianBlur`.
4. Compute gradient magnitude with `EdgeDetectors.Sobel`.

```csharp
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;

using var rgb = new ImageBuffer<Rgb24>(1280, 720);
using var gray = new ImageBuffer<Gray8>(1280, 720);
using var smooth = new ImageBuffer<Gray8>(1280, 720);
using var edges = new ImageBuffer<Gray8>(1280, 720);

// Warm up ArrayPool TLS once before measuring allocations.
ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
ImageFilters.GaussianBlur(gray.AsReadOnlyView(), smooth.AsView(), sigma: 1.4f);
EdgeDetectors.Sobel(smooth.AsReadOnlyView(), edges.AsView());
```

> [!CAUTION]
> Do not allocate new `ImageBuffer<T>` instances inside a tight per-frame loop.
> Creating and disposing buffers per frame increases contention on `ArrayPool<T>.Shared`.
> Reuse one pre-allocated set of buffers across frames.

## Recipe 2: Detect Contours and Bounding Boxes

1. Threshold the grayscale frame with `Thresholding.Otsu`.
2. Clean small speckles with `MorphologyOps.Open`.
3. Extract ordered boundary polygons with `FeatureDetectors.FindContours`.

```csharp
using Glacier.Vision.Core;
using Glacier.Vision.Features;
using Glacier.Vision.Morphology;
using Glacier.Vision.Threshold;

// Assuming grayView is ReadOnlyImageView<Gray8>
using var mask = ImageBuffer.CreateGray8(grayView.Width, grayView.Height);
using var clean = ImageBuffer.CreateGray8(grayView.Width, grayView.Height);

byte otsuThreshold = Thresholding.Otsu(grayView, mask.AsView());
MorphologyOps.Open(mask.AsReadOnlyView(), clean.AsView(), radius: 1, MorphShape.Ellipse);
ContourInfo[] contours = FeatureDetectors.FindContours(clean.AsReadOnlyView(), minArea: 25);
```

## Recipe 3: Match ORB Features and Compute a Homography

1. Extract oriented keypoints and 256-bit binary descriptors from both frames.
2. Match descriptors with `FeatureDetectors.MatchDescriptorsHamming`.
3. Select the top four correspondences and solve the perspective transform with `ImageGeometry.FindHomography`.
4. Warp the source image into the target coordinate frame with `ImageGeometry.WarpPerspective`.

```csharp
using Glacier.Vision.Core;
using Glacier.Vision.Features;
using Glacier.Vision.Geometry;

var (kpsA, descA) = FeatureDetectors.ExtractOrbFeatures(frameA, maxFeatures: 300);
var (kpsB, descB) = FeatureDetectors.ExtractOrbFeatures(frameB, maxFeatures: 300);
DescriptorMatch[] matches = FeatureDetectors.MatchDescriptorsHamming(descA, descB, maxDistance: 48);
```

## Recipe 4: Launch Glacier Vision Studio

Run the desktop workbench directly from the repository root:

```powershell
dotnet run --project Glacier.Vision\src\Glacier.Vision.App\Glacier.Vision.App.csproj -c Release
```
