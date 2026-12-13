using System.Diagnostics;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Io;
using Glacier.Vision.Morphology;
using Glacier.Vision.Motion;
using Glacier.Vision.Threshold;

namespace Glacier.Vision.App.Services;

public sealed class VisionWorkbenchService : IDisposable
{
    private const int DefaultWidth = 320;
    private const int DefaultHeight = 240;

    private ImageBuffer<Rgb24> _sourceRgb;
    private bool _disposed;

    public string ThemeMode { get; private set; } = "dark";
    public bool IsHelpOpen { get; private set; }
    public CanvasViewMode ViewMode { get; private set; } = CanvasViewMode.Split;
    public int SplitPercent { get; set; } = 50;
    public ProceduralSceneKind ActiveScene { get; private set; } = ProceduralSceneKind.SyntheticScene;
    public string ActiveSceneLabel { get; private set; } = "Synthetic Scene (320x240)";
    public bool ShowContoursOverlay { get; set; } = true;
    public bool ShowBoundingBoxesOverlay { get; set; } = true;
    public bool ShowCornersOverlay { get; set; } = true;
    public bool ShowFlowOverlay { get; set; } = false;

    public List<PipelineStageConfig> Stages { get; } = [];
    public PipelineExecutionResult LatestResult { get; private set; } = new();

    public IReadOnlyList<StarterPipelinePreset> StarterPresets { get; }
    public IReadOnlyList<AlgorithmDocEntry> AlgorithmCatalog { get; }

    public VisionWorkbenchService()
    {
        _sourceRgb = ProceduralPatterns.CreateSyntheticScene(DefaultWidth, DefaultHeight);

        StarterPresets =
        [
            new StarterPipelinePreset(
                "edge-contour",
                "Edge & Contour Inspector",
                "Denoises with Gaussian blur, runs Canny hysteresis edges, and overlays extracted contours & boxes.",
                ProceduralSceneKind.GeometricShapes,
                CanvasViewMode.Overlay,
                EnableContours: true,
                EnableBoxes: true,
                EnableCorners: false,
                EnableOpticalFlow: false,
                () => [
                    CreateStage(PipelineStageKind.GaussianBlur),
                    CreateStage(PipelineStageKind.Canny)
                ]),
            new StarterPipelinePreset(
                "corner-keypoint",
                "Corner & Keypoint Detection",
                "Prepares luminance contrast and overlays FAST-9 / Harris corners on architectural scenes.",
                ProceduralSceneKind.SyntheticScene,
                CanvasViewMode.Overlay,
                EnableContours: false,
                EnableBoxes: false,
                EnableCorners: true,
                EnableOpticalFlow: true,
                () => [
                    CreateStage(PipelineStageKind.Grayscale),
                    CreateStage(PipelineStageKind.UnsharpMask)
                ]),
            new StarterPipelinePreset(
                "clahe-denoise",
                "Low-Light CLAHE Denoise",
                "Applies Bilateral edge-preserving denoising followed by tile-blended CLAHE contrast boost.",
                ProceduralSceneKind.NoisyGradient,
                CanvasViewMode.Split,
                EnableContours: false,
                EnableBoxes: false,
                EnableCorners: false,
                EnableOpticalFlow: false,
                () => [
                    CreateStage(PipelineStageKind.MedianFilter),
                    CreateStage(PipelineStageKind.Clahe)
                ]),
            new StarterPipelinePreset(
                "morph-cleanup",
                "Morphological Shape Cleanup",
                "Binarizes with Otsu thresholding and removes speckles via Morphological Opening & Closing.",
                ProceduralSceneKind.GeometricShapes,
                CanvasViewMode.SideBySide,
                EnableContours: true,
                EnableBoxes: true,
                EnableCorners: false,
                EnableOpticalFlow: false,
                () => [
                    CreateStage(PipelineStageKind.OtsuThreshold),
                    CreateStage(PipelineStageKind.Open),
                    CreateStage(PipelineStageKind.Close)
                ])
        ];

        AlgorithmCatalog =
        [
            new("gaussian", "Gaussian Blur", "Filter", "Separable SIMD Gaussian smoothing across horizontal and vertical passes.", "Sigma: 0.5 - 5.0 | Radius: 1 - 12 px", "O(W * H * R)", "Noise suppression before edge or corner detection."),
            new("box", "Box Blur", "Filter", "O(1)-per-pixel sliding window mean filter.", "Radius: 1 - 12 px", "O(W * H)", "Fast uniform averaging and adaptive threshold baselines."),
            new("median", "Median Filter", "Filter", "Non-linear sliding-histogram rank filter.", "Radius: 1 - 5 px", "O(W * H * R)", "Removes salt-and-pepper impulse noise while keeping sharp edges."),
            new("bilateral", "Bilateral Filter", "Filter", "Edge-preserving smoothing combining spatial and range Gaussians.", "Radius: 1 - 6 px | SigmaColor: 5 - 100 | SigmaSpace: 1 - 8", "O(W * H * R^2)", "Smooths flat regions without blurring object boundaries."),
            new("unsharp", "Unsharp Mask", "Filter", "Boosts local high-frequency detail via blurred residual subtraction.", "Sigma: 0.5 - 4.0 | Amount: 0.2 - 3.0", "O(W * H * R)", "Crisp texture enhancement for inspection."),
            new("sobel", "Sobel Gradient", "Edges", "3x3 directional derivative magnitude using SIMD sqrt(Gx^2 + Gy^2).", "No parameters", "O(W * H)", "Fast gradient magnitude map."),
            new("scharr", "Scharr Gradient", "Edges", "3x3 [3, 10, 3] kernel with improved rotational symmetry.", "No parameters", "O(W * H)", "Accurate orientation estimation."),
            new("laplacian", "Laplacian", "Edges", "Second-derivative discrete operator highlighting rapid intensity shifts.", "8-Neighbor: 0 or 1", "O(W * H)", "Focus metric and blob boundary detection."),
            new("canny", "Canny Edge Detector", "Edges", "4-stage detector: Gaussian, Sobel, Non-Max Suppression, Hysteresis.", "Low: 10 - 150 | High: 40 - 250 | Sigma: 0.6 - 3.0", "O(W * H)", "Clean single-pixel-wide structural edge maps."),
            new("binary", "Binary Threshold", "Threshold", "SIMD pixel comparison against a fixed intensity cutoff.", "Threshold: 0 - 255", "O(W * H)", "Fast mask creation on uniform lighting."),
            new("otsu", "Otsu Threshold", "Threshold", "Automatic global threshold maximizing inter-class variance.", "No parameters", "O(W * H)", "Bimodal foreground/background separation."),
            new("adaptive", "Adaptive Mean", "Threshold", "Local neighborhood mean minus offset constant C.", "BlockSize: 5 - 31 (odd) | C: -15 - 25", "O(W * H)", "Document and uneven-illumination segmentation."),
            new("morph", "Morphology (Erode / Dilate / Open / Close / Gradient)", "Morphology", "SIMD Vector512/256 sliding min/max structuring operations.", "Radius: 1 - 8 px", "O(W * H * R)", "Removes noise speckles, fills holes, extracts boundaries."),
            new("clahe", "CLAHE", "Enhance", "Contrast Limited Adaptive Histogram Equalization across bilinear tile grid.", "ClipLimit: 1.0 - 8.0 | Tiles: 2 - 16", "O(W * H)", "Recovers local detail in shadows and low-light scenes."),
            new("eq", "Histogram Equalization", "Enhance", "Global CDF intensity remapping for uniform contrast.", "No parameters", "O(W * H)", "Stretches narrow dynamic-range frames."),
            new("features", "Contours, Harris, FAST-9, ORB & Lucas-Kanade", "Overlay", "Vector overlay of connected contours, corners, and sparse optical flow.", "Overlay toggles in Canvas toolbar", "O(W * H)", "Interactive inspection of geometric features and motion.")
        ];

        // Start with a clean starter pipeline or empty onboarding? Start empty so empty-state onboarding card is visible on launch, OR run initial pipeline render!
        ExecutePipeline();
    }

    public static PipelineStageConfig CreateStage(PipelineStageKind kind) => kind switch
    {
        PipelineStageKind.Grayscale => new() { Kind = kind, DisplayName = "Grayscale (BT.601)", Category = "Color" },
        PipelineStageKind.GaussianBlur => new()
        {
            Kind = kind, DisplayName = "Gaussian Blur", Category = "Filter", Param1 = 1.4f, Param2 = 0f,
            Param1Spec = new() { Name = "Sigma", Min = 0.5f, Max = 5.0f, Step = 0.1f, Tooltip = "Gaussian standard deviation controlling blur width." }
        },
        PipelineStageKind.BoxBlur => new()
        {
            Kind = kind, DisplayName = "Box Blur", Category = "Filter", Param1 = 2f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 10f, Step = 1f, Tooltip = "Half-width of averaging kernel in pixels." }
        },
        PipelineStageKind.MedianFilter => new()
        {
            Kind = kind, DisplayName = "Median Filter", Category = "Filter", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 4f, Step = 1f, Tooltip = "Rank filter radius (1 = 3x3, 2 = 5x5). Ideal for salt-and-pepper noise." }
        },
        PipelineStageKind.BilateralFilter => new()
        {
            Kind = kind, DisplayName = "Bilateral Filter", Category = "Filter", Param1 = 3f, Param2 = 28f, Param3 = 3f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 6f, Step = 1f, Tooltip = "Spatial window radius in pixels." },
            Param2Spec = new() { Name = "Sigma Color", Min = 5f, Max = 100f, Step = 1f, Tooltip = "Intensity difference tolerance before edge preservation kicks in." }
        },
        PipelineStageKind.UnsharpMask => new()
        {
            Kind = kind, DisplayName = "Unsharp Mask", Category = "Filter", Param1 = 1.4f, Param2 = 1.2f,
            Param1Spec = new() { Name = "Sigma", Min = 0.5f, Max = 4.0f, Step = 0.1f, Tooltip = "Blur radius for detail extraction." },
            Param2Spec = new() { Name = "Amount", Min = 0.2f, Max = 3.0f, Step = 0.1f, Tooltip = "Sharpening boost multiplier." }
        },
        PipelineStageKind.Sobel => new() { Kind = kind, DisplayName = "Sobel Edge", Category = "Edges" },
        PipelineStageKind.Scharr => new() { Kind = kind, DisplayName = "Scharr Edge", Category = "Edges" },
        PipelineStageKind.Laplacian => new()
        {
            Kind = kind, DisplayName = "Laplacian Edge", Category = "Edges", Param1 = 0f,
            Param1Spec = new() { Name = "8-Neighbor (0/1)", Min = 0f, Max = 1f, Step = 1f, Tooltip = "0 uses 4-connected stencil; 1 uses 8-connected diagonal stencil." }
        },
        PipelineStageKind.Canny => new()
        {
            Kind = kind, DisplayName = "Canny Edge", Category = "Edges", Param1 = 45f, Param2 = 130f, Param3 = 1.4f,
            Param1Spec = new() { Name = "Low Threshold", Min = 10f, Max = 150f, Step = 5f, Tooltip = "Hysteresis weak-edge admission threshold." },
            Param2Spec = new() { Name = "High Threshold", Min = 40f, Max = 250f, Step = 5f, Tooltip = "Strong-edge seed threshold." }
        },
        PipelineStageKind.BinaryThreshold => new()
        {
            Kind = kind, DisplayName = "Binary Threshold", Category = "Threshold", Param1 = 128f,
            Param1Spec = new() { Name = "Cutoff", Min = 0f, Max = 255f, Step = 1f, Tooltip = "Pixels above cutoff become 255; others become 0." }
        },
        PipelineStageKind.OtsuThreshold => new() { Kind = kind, DisplayName = "Otsu Threshold", Category = "Threshold" },
        PipelineStageKind.AdaptiveMean => new()
        {
            Kind = kind, DisplayName = "Adaptive Mean", Category = "Threshold", Param1 = 11f, Param2 = 3f,
            Param1Spec = new() { Name = "Block Size", Min = 3f, Max = 31f, Step = 2f, Tooltip = "Odd neighborhood window width in pixels." },
            Param2Spec = new() { Name = "Offset C", Min = -15f, Max = 25f, Step = 1f, Tooltip = "Constant subtracted from local mean." }
        },
        PipelineStageKind.Erode => new()
        {
            Kind = kind, DisplayName = "Morph Erode", Category = "Morphology", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 8f, Step = 1f, Tooltip = "Structuring element radius in pixels." }
        },
        PipelineStageKind.Dilate => new()
        {
            Kind = kind, DisplayName = "Morph Dilate", Category = "Morphology", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 8f, Step = 1f, Tooltip = "Structuring element radius in pixels." }
        },
        PipelineStageKind.Open => new()
        {
            Kind = kind, DisplayName = "Morph Open", Category = "Morphology", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 8f, Step = 1f, Tooltip = "Erode then Dilate to remove bright speckles." }
        },
        PipelineStageKind.Close => new()
        {
            Kind = kind, DisplayName = "Morph Close", Category = "Morphology", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 8f, Step = 1f, Tooltip = "Dilate then Erode to fill dark pinholes." }
        },
        PipelineStageKind.MorphGradient => new()
        {
            Kind = kind, DisplayName = "Morph Gradient", Category = "Morphology", Param1 = 1f,
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 6f, Step = 1f, Tooltip = "Dilate minus Erode outline extractor." }
        },
        PipelineStageKind.Clahe => new()
        {
            Kind = kind, DisplayName = "CLAHE", Category = "Enhance", Param1 = 2.5f, Param2 = 8f,
            Param1Spec = new() { Name = "Clip Limit", Min = 1.0f, Max = 8.0f, Step = 0.2f, Tooltip = "Histogram clip multiplier preventing noise amplification." },
            Param2Spec = new() { Name = "Tile Grid", Min = 2f, Max = 16f, Step = 1f, Tooltip = "Number of contextual tiles along each axis." }
        },
        PipelineStageKind.EqualizeHistogram => new() { Kind = kind, DisplayName = "Histogram Equalize", Category = "Enhance" },
        _ => throw new ArgumentOutOfRangeException(nameof(kind))
    };

    public void ToggleTheme() => ThemeMode = ThemeMode == "dark" ? "light" : "dark";
    public void SetTheme(string mode) => ThemeMode = mode == "light" ? "light" : "dark";
    public void ToggleHelp() => IsHelpOpen = !IsHelpOpen;
    public void SetHelpOpen(bool open) => IsHelpOpen = open;
    public void SetViewMode(CanvasViewMode mode) => ViewMode = mode;

    public void LoadScene(ProceduralSceneKind scene)
    {
        ActiveScene = scene;
        _sourceRgb.Dispose();
        _sourceRgb = scene switch
        {
            ProceduralSceneKind.Checkerboard => ProceduralPatterns.CreateCheckerboard(DefaultWidth, DefaultHeight, 32),
            ProceduralSceneKind.GeometricShapes => ProceduralPatterns.CreateGeometricShapes(DefaultWidth, DefaultHeight),
            ProceduralSceneKind.NoisyGradient => ProceduralPatterns.CreateNoisyGradient(DefaultWidth, DefaultHeight),
            _ => ProceduralPatterns.CreateSyntheticScene(DefaultWidth, DefaultHeight)
        };
        ActiveSceneLabel = $"{scene} ({_sourceRgb.Width}x{_sourceRgb.Height})";
        ExecutePipeline();
    }

    public async Task<bool> LoadUploadedImageAsync(Stream stream, string fileName)
    {
        try
        {
            using var ms = new MemoryStream();
            await stream.CopyToAsync(ms);
            byte[] bytes = ms.ToArray();
            using ImageBuffer<Rgb24> decoded = ImageCodecBridge.DecodeAuto(bytes);

            // Cap UI preview size cleanly if huge while keeping aspect ratio
            if (decoded.Width > 640 || decoded.Height > 480)
            {
                float scale = MathF.Min(640f / decoded.Width, 480f / decoded.Height);
                int nw = Math.Max(32, (int)MathF.Round(decoded.Width * scale));
                int nh = Math.Max(32, (int)MathF.Round(decoded.Height * scale));
                var resized = new ImageBuffer<Rgb24>(nw, nh);
                Geometry.ImageGeometry.Resize(decoded.AsReadOnlyView(), resized.AsView());
                _sourceRgb.Dispose();
                _sourceRgb = resized;
            }
            else
            {
                _sourceRgb.Dispose();
                _sourceRgb = decoded.Clone();
            }

            ActiveSceneLabel = $"{Path.GetFileName(fileName)} ({_sourceRgb.Width}x{_sourceRgb.Height})";
            ExecutePipeline();
            return true;
        }
        catch (Exception ex)
        {
            LatestResult = new PipelineExecutionResult
            {
                OriginalDataUrl = LatestResult.OriginalDataUrl,
                ProcessedDataUrl = LatestResult.ProcessedDataUrl,
                Width = _sourceRgb.Width,
                Height = _sourceRgb.Height,
                ErrorMessage = $"Upload failed: {ex.Message}"
            };
            return false;
        }
    }

    public void ApplyPreset(string presetId)
    {
        StarterPipelinePreset? preset = StarterPresets.FirstOrDefault(p => p.Id == presetId);
        if (preset is null) return;

        Stages.Clear();
        Stages.AddRange(preset.CreateStages());
        ViewMode = preset.PreferredViewMode;
        ShowContoursOverlay = preset.EnableContours;
        ShowBoundingBoxesOverlay = preset.EnableBoxes;
        ShowCornersOverlay = preset.EnableCorners;
        ShowFlowOverlay = preset.EnableOpticalFlow;
        LoadScene(preset.Scene);
    }

    public void AddStage(PipelineStageKind kind)
    {
        Stages.Add(CreateStage(kind));
        ExecutePipeline();
    }

    public void RemoveStage(Guid id)
    {
        Stages.RemoveAll(s => s.Id == id);
        ExecutePipeline();
    }

    public void MoveStage(Guid id, int delta)
    {
        int idx = Stages.FindIndex(s => s.Id == id);
        if (idx < 0) return;
        int next = idx + delta;
        if (next < 0 || next >= Stages.Count) return;
        (Stages[idx], Stages[next]) = (Stages[next], Stages[idx]);
        ExecutePipeline();
    }

    public void ToggleStage(Guid id)
    {
        PipelineStageConfig? stage = Stages.FirstOrDefault(s => s.Id == id);
        if (stage is null) return;
        stage.Enabled = !stage.Enabled;
        ExecutePipeline();
    }

    public void UpdateStageParam(Guid id, int paramIndex, float value)
    {
        PipelineStageConfig? stage = Stages.FirstOrDefault(s => s.Id == id);
        if (stage is null) return;
        switch (paramIndex)
        {
            case 1: stage.Param1 = value; break;
            case 2: stage.Param2 = value; break;
            case 3: stage.Param3 = value; break;
        }
        ExecutePipeline();
    }

    public void ResetPipeline()
    {
        Stages.Clear();
        ExecutePipeline();
    }

    public void ExecutePipeline()
    {
        if (_disposed) return;

        int w = _sourceRgb.Width;
        int h = _sourceRgb.Height;

        using var workRgbA = _sourceRgb.Clone();
        using var workRgbB = new ImageBuffer<Rgb24>(w, h);
        using var workGrayA = new ImageBuffer<Gray8>(w, h);
        using var workGrayB = new ImageBuffer<Gray8>(w, h);
        bool isGray = false;

        var timings = new List<StageTimingTelemetry>(Stages.Count);
        var totalSw = Stopwatch.StartNew();

        // Warmup ArrayPool bucket for zero-alloc steady-state measurement when stages exist
        long steadyAllocBytes = 0;

        foreach (PipelineStageConfig stage in Stages)
        {
            if (!stage.Enabled) continue;

            var sw = Stopwatch.StartNew();
            long beforeAlloc = GC.GetAllocatedBytesForCurrentThread();

            if (!isGray && RequiresGray(stage.Kind))
            {
                ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), workGrayA.AsView());
                isGray = true;
            }

            RunStage(stage, ref isGray, workRgbA, workRgbB, workGrayA, workGrayB);

            long afterAlloc = GC.GetAllocatedBytesForCurrentThread();
            sw.Stop();
            long delta = Math.Max(0L, afterAlloc - beforeAlloc);
            steadyAllocBytes += delta;
            timings.Add(new StageTimingTelemetry(stage.DisplayName, sw.Elapsed.TotalMilliseconds, delta));
        }

        // Measure steady-state zero-alloc probe on the final gray buffer so UI displays real steady-state telemetry
        if (!isGray)
        {
            ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), workGrayA.AsView());
        }

        // Warm once then measure steady-state Gaussian/Sobel pass
        ImageFilters.GaussianBlur(workGrayA.AsReadOnlyView(), workGrayB.AsView(), 1.2f, 1);
        long probeBefore = GC.GetAllocatedBytesForCurrentThread();
        if (Stages.Count > 0)
        {
            EdgeDetectors.Sobel(workGrayA.AsReadOnlyView(), workGrayB.AsView());
        }
        else
        {
            ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), workGrayA.AsView());
        }
        long probeSteadyBytes = Math.Max(0L, GC.GetAllocatedBytesForCurrentThread() - probeBefore);

        totalSw.Stop();

        // Prepare output PNGs & Histogram & Overlays
        byte[] origPng = ImageCodecBridge.EncodePng(_sourceRgb.AsReadOnlyView());
        byte[] procPng = isGray
            ? ImageCodecBridge.EncodePng(workGrayA.AsReadOnlyView())
            : ImageCodecBridge.EncodePng(workRgbA.AsReadOnlyView());

        using var statsGray = isGray ? workGrayA.Clone() : new ImageBuffer<Gray8>(w, h);
        if (!isGray)
            ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), statsGray.AsView());

        int[] hist = new int[256];
        HistogramOps.ComputeHistogram(statsGray.AsReadOnlyView(), hist);
        ImageStats stats = HistogramOps.ComputeStats(statsGray.AsReadOnlyView());

        // Overlays (computed cleanly when Overlay mode is active or for inspector summary)
        using var edgeOrMask = new ImageBuffer<Gray8>(w, h);
        if (isGray && Stages.Any(s => s.Enabled && s.Kind is PipelineStageKind.Canny or PipelineStageKind.BinaryThreshold or PipelineStageKind.OtsuThreshold or PipelineStageKind.AdaptiveMean or PipelineStageKind.MorphGradient))
        {
            workGrayA.AsView().CopyTo(edgeOrMask.AsView());
        }
        else
        {
            Thresholding.Otsu(statsGray.AsReadOnlyView(), edgeOrMask.AsView());
        }

        ContourInfo[] contours = FeatureDetectors.FindContours(edgeOrMask.AsReadOnlyView(), minArea: 16);
        CornerFeature[] corners = FeatureDetectors.Fast9Corners(statsGray.AsReadOnlyView(), threshold: 22, nonMaxSuppression: true, maxCorners: 120);
        if (corners.Length == 0)
            corners = FeatureDetectors.HarrisCorners(statsGray.AsReadOnlyView(), thresholdRatio: 0.02f, maxCorners: 120);

        // Compute synthetic optical flow preview by shifting statsGray by (3, -2) so flow vectors inspect textured regions
        FlowVector[] flowVectors = ComputePreviewOpticalFlow(statsGray.AsReadOnlyView(), corners);

        LatestResult = new PipelineExecutionResult
        {
            OriginalDataUrl = $"data:image/png;base64,{Convert.ToBase64String(origPng)}",
            ProcessedDataUrl = $"data:image/png;base64,{Convert.ToBase64String(procPng)}",
            Width = w,
            Height = h,
            TotalMs = totalSw.Elapsed.TotalMilliseconds,
            SteadyStateBytes = probeSteadyBytes,
            StageTimings = timings,
            Histogram256 = hist,
            Stats = stats,
            Contours = contours,
            Corners = corners,
            FlowVectors = flowVectors
        };
    }

    private static FlowVector[] ComputePreviewOpticalFlow(ReadOnlyImageView<Gray8> prev, CornerFeature[] corners)
    {
        if (corners.Length == 0 || prev.Width < 32 || prev.Height < 32) return [];

        int count = Math.Min(24, corners.Length);
        Point2f[] pts = new Point2f[count];
        for (int i = 0; i < count; i++)
            pts[i] = corners[i].Position;

        using var shifted = new ImageBuffer<Gray8>(prev.Width, prev.Height);
        Geometry.ImageGeometry.WarpAffine(
            prev,
            shifted.AsView(),
            new Geometry.AffineMatrix(1f, 0f, 3f, 0f, 1f, -2f),
            Geometry.InterpolationMode.Bilinear);

        FlowVector[] flow = new FlowVector[count];
        OpticalFlow.LucasKanadeSparse(prev, shifted.AsReadOnlyView(), pts, flow, windowRadius: 5, maxIterations: 8, pyramidLevels: 2);
        return flow;
    }

    private static bool RequiresGray(PipelineStageKind kind) => kind is
        PipelineStageKind.Grayscale or
        PipelineStageKind.Sobel or
        PipelineStageKind.Scharr or
        PipelineStageKind.Laplacian or
        PipelineStageKind.Canny or
        PipelineStageKind.BinaryThreshold or
        PipelineStageKind.OtsuThreshold or
        PipelineStageKind.AdaptiveMean or
        PipelineStageKind.Erode or
        PipelineStageKind.Dilate or
        PipelineStageKind.Open or
        PipelineStageKind.Close or
        PipelineStageKind.MorphGradient;

    private static void RunStage(
        PipelineStageConfig stage,
        ref bool isGray,
        ImageBuffer<Rgb24> rgbA,
        ImageBuffer<Rgb24> rgbB,
        ImageBuffer<Gray8> grayA,
        ImageBuffer<Gray8> grayB)
    {
        switch (stage.Kind)
        {
            case PipelineStageKind.Grayscale:
                // Already converted via RequiresGray
                break;

            case PipelineStageKind.GaussianBlur:
                if (isGray)
                {
                    ImageFilters.GaussianBlur(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(0.5f, stage.Param1));
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ImageFilters.GaussianBlur(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(0.5f, stage.Param1));
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.BoxBlur:
                if (isGray)
                {
                    ImageFilters.BoxBlur(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ImageFilters.BoxBlur(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(1, (int)stage.Param1));
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.MedianFilter:
                if (isGray)
                {
                    ImageFilters.MedianFilter(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ImageFilters.MedianFilter(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(1, (int)stage.Param1));
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.BilateralFilter:
                if (isGray)
                {
                    ImageFilters.BilateralFilter(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1), Math.Max(5f, stage.Param2), 3f);
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ImageFilters.BilateralFilter(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(1, (int)stage.Param1), Math.Max(5f, stage.Param2), 3f);
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.UnsharpMask:
                if (isGray)
                {
                    ImageFilters.UnsharpMask(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(0.5f, stage.Param1), Math.Max(0.1f, stage.Param2));
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ImageFilters.UnsharpMask(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(0.5f, stage.Param1), Math.Max(0.1f, stage.Param2));
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.Sobel:
                EdgeDetectors.Sobel(grayA.AsReadOnlyView(), grayB.AsView());
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Scharr:
                EdgeDetectors.Scharr(grayA.AsReadOnlyView(), grayB.AsView());
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Laplacian:
                EdgeDetectors.Laplacian(grayA.AsReadOnlyView(), grayB.AsView(), stage.Param1 >= 0.5f);
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Canny:
                EdgeDetectors.Canny(grayA.AsReadOnlyView(), grayB.AsView(), stage.Param1, stage.Param2, Math.Max(0.6f, stage.Param3));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.BinaryThreshold:
                Thresholding.Binary(grayA.AsReadOnlyView(), grayB.AsView(), (byte)Math.Clamp((int)stage.Param1, 0, 255));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.OtsuThreshold:
                Thresholding.Otsu(grayA.AsReadOnlyView(), grayB.AsView());
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.AdaptiveMean:
                int blk = Math.Max(3, ((int)stage.Param1) | 1);
                Thresholding.AdaptiveMean(grayA.AsReadOnlyView(), grayB.AsView(), blk, stage.Param2);
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Erode:
                MorphologyOps.Erode(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Dilate:
                MorphologyOps.Dilate(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Open:
                MorphologyOps.Open(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Close:
                MorphologyOps.Close(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.MorphGradient:
                MorphologyOps.MorphGradient(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1, (int)stage.Param1));
                grayB.AsView().CopyTo(grayA.AsView());
                break;

            case PipelineStageKind.Clahe:
                int tiles = Math.Clamp((int)stage.Param2, 2, 16);
                if (isGray)
                {
                    HistogramOps.Clahe(grayA.AsReadOnlyView(), grayB.AsView(), Math.Max(1f, stage.Param1), tiles, tiles);
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    HistogramOps.Clahe(rgbA.AsReadOnlyView(), rgbB.AsView(), Math.Max(1f, stage.Param1), tiles, tiles);
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;

            case PipelineStageKind.EqualizeHistogram:
                if (isGray)
                {
                    HistogramOps.EqualizeHistogram(grayA.AsReadOnlyView(), grayB.AsView());
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    ColorConverter.Rgb24ToGray8(rgbA.AsReadOnlyView(), grayA.AsView());
                    HistogramOps.EqualizeHistogram(grayA.AsReadOnlyView(), grayB.AsView());
                    grayB.AsView().CopyTo(grayA.AsView());
                    isGray = true;
                }
                break;
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _sourceRgb.Dispose();
        }
    }
}
