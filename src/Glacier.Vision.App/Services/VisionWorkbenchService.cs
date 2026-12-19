using System.Diagnostics;
using System.Runtime.InteropServices;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;
using Glacier.Vision.Gpu;
using Glacier.Vision.Io;
using Glacier.Vision.Morphology;
using Glacier.Vision.Motion;
using Glacier.Vision.Threshold;
using Glacier.Vision.Video;

namespace Glacier.Vision.App.Services;

public sealed class VisionWorkbenchService : IDisposable
{
    private const int DefaultWidth = 320;
    private const int DefaultHeight = 240;
    private const int MaxUploadDimension = 3840;

    private readonly Lock _execLock = new();
    private ImageBuffer<Rgb24> _sourceRgb;
    private ImageBuffer<Gray8>? _previousGrayFrame;
    private VisionGpuContext? _gpuContext;
    private IVideoFrameSource? _videoSource;
    private CancellationTokenSource? _pipelineCts;
    private long _frameSeq;
    private bool _disposed;

    public string ThemeMode { get; private set; } = "dark";
    public bool IsHelpOpen { get; private set; }
    public CanvasViewMode ViewMode { get; private set; } = CanvasViewMode.Split;
    public VisionExecutionBackend SelectedBackend { get; private set; } = VisionExecutionBackend.CpuSimd;
    public string BackendStatus { get; private set; } = "CPU (AVX-512 SIMD)";
    public int SplitPercent { get; set; } = 50;
    public ProceduralSceneKind ActiveScene { get; private set; } = ProceduralSceneKind.SyntheticScene;
    public string ActiveSceneLabel { get; private set; } = "Synthetic Scene (320x240)";
    public bool IsVideoMode { get; private set; }
    public bool IsVideoPlaying { get; private set; }
    public long VideoFrameNumber { get; private set; }
    public bool ShowContoursOverlay { get; set; } = true;
    public bool ShowBoundingBoxesOverlay { get; set; } = true;
    public bool ShowCornersOverlay { get; set; } = true;
    public bool ShowFlowOverlay { get; set; }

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
                "Applies median impulse denoising followed by tile-blended CLAHE contrast boost.",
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
            new("gaussian", "Gaussian Blur", "Filter", "Separable L2-tiled SIMD Gaussian smoothing (also runs natively on CUDA/HIP/Vulkan/D3D12).", "Sigma: 0.5 - 5.0 | Radius: 1 - 12 px", "O(W * H * R)", "Noise suppression before edge or corner detection."),
            new("box", "Box Blur", "Filter", "O(1)-per-pixel sliding window mean filter.", "Radius: 1 - 12 px", "O(W * H)", "Fast uniform averaging and adaptive threshold baselines."),
            new("median", "Median Filter", "Filter", "SIMD Batcher sorting network (3x3) and rank histogram filter.", "Radius: 1 - 5 px", "O(W * H * R)", "Removes salt-and-pepper impulse noise while keeping sharp edges."),
            new("bilateral", "Bilateral Filter", "Filter", "Edge-preserving smoothing combining spatial and range Gaussians.", "Radius: 1 - 6 px | SigmaColor: 5 - 100 | SigmaSpace: 1 - 8", "O(W * H * R^2)", "Smooths flat regions without blurring object boundaries."),
            new("unsharp", "Unsharp Mask", "Filter", "Boosts local high-frequency detail via blurred residual subtraction.", "Sigma: 0.5 - 4.0 | Amount: 0.2 - 3.0", "O(W * H * R)", "Crisp texture enhancement for inspection."),
            new("sobel", "Sobel Gradient", "Edges", "3x3 directional derivative magnitude using Vector512 / GPU compute.", "No parameters", "O(W * H)", "Fast gradient magnitude map."),
            new("scharr", "Scharr Gradient", "Edges", "3x3 [3, 10, 3] kernel with improved rotational symmetry.", "No parameters", "O(W * H)", "Accurate orientation estimation."),
            new("laplacian", "Laplacian", "Edges", "Second-derivative discrete operator highlighting rapid intensity shifts.", "8-Neighbor: 0 or 1", "O(W * H)", "Focus metric and blob boundary detection."),
            new("canny", "Canny Edge Detector", "Edges", "4-stage detector: Gaussian, sector gradient Sobel, NMS, Hysteresis.", "Low: 10 - 150 | High: 40 - 250 | Sigma: 0.6 - 3.0", "O(W * H)", "Clean single-pixel-wide structural edge maps."),
            new("binary", "Binary Threshold", "Threshold", "SIMD pixel comparison against a fixed intensity cutoff.", "Threshold: 0 - 255", "O(W * H)", "Fast mask creation on uniform lighting."),
            new("otsu", "Otsu Threshold", "Threshold", "Automatic global threshold maximizing inter-class variance.", "No parameters", "O(W * H)", "Bimodal foreground/background separation."),
            new("adaptive", "Adaptive Mean", "Threshold", "Local neighborhood mean minus offset constant C.", "BlockSize: 5 - 31 (odd) | C: -15 - 25", "O(W * H)", "Document and uneven-illumination segmentation."),
            new("morph", "Morphology (Erode / Dilate / Open / Close / Gradient)", "Morphology", "SIMD Vector512/256 & GPU sliding min/max structuring operations.", "Radius: 1 - 8 px", "O(W * H * R)", "Removes noise speckles, fills holes, extracts boundaries."),
            new("clahe", "CLAHE", "Enhance", "Contrast Limited Adaptive Histogram Equalization across bilinear tile grid.", "ClipLimit: 1.0 - 8.0 | Tiles: 2 - 16", "O(W * H)", "Recovers local detail in shadows and low-light scenes."),
            new("eq", "Histogram Equalization", "Enhance", "Global CDF intensity remapping for uniform contrast.", "No parameters", "O(W * H)", "Stretches narrow dynamic-range frames."),
            new("denseflow", "Dense Optical Flow (DIS)", "Motion", "Multi-scale Dense Inverse Search between consecutive frames mapped to HSV color wheel.", "WindowRadius: 2 - 12 px", "O(W * H)", "Pixel-level motion field visualization across video frames."),
            new("undistort", "Camera Lens Undistort", "Geometry", "Brown-Conrady radial distortion removal using precomputed SIMD remap tables.", "k1: -0.50 - 0.50 | k2: -0.25 - 0.25", "O(W * H)", "Correcting wide-angle barrel or pincushion camera distortion."),
            new("depthmap", "Depth Heatmap Colormap", "Enhance", "Applies perceptually uniform Inferno / Viridis / Turbo colormap to scalar depth/intensity.", "Colormap: 0=Inferno, 1=Viridis, 2=Turbo", "O(W * H)", "Visualizing monocular depth predictions or elevation fields."),
            new("features", "Contours, Harris, FAST-9, ORB & Lucas-Kanade", "Overlay", "Vector overlay of connected contours, corners, and multi-frame optical flow.", "Overlay toggles in Canvas toolbar", "O(W * H)", "Interactive inspection of geometric features and real frame-to-frame motion.")
        ];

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
            Param1Spec = new() { Name = "Radius", Min = 1f, Max = 4f, Step = 1f, Tooltip = "Rank filter radius (1 = 3x3 Batcher SIMD, 2 = 5x5)." }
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
        PipelineStageKind.DenseOpticalFlow => new()
        {
            Kind = kind, DisplayName = "Dense Flow (DIS Wheel)", Category = "Motion", Param1 = 6f,
            Param1Spec = new() { Name = "Patch Radius", Min = 2f, Max = 12f, Step = 1f, Tooltip = "DIS multi-scale patch search radius across frames." }
        },
        PipelineStageKind.CameraUndistort => new()
        {
            Kind = kind, DisplayName = "Camera Undistort", Category = "Geometry", Param1 = -0.18f, Param2 = 0.04f,
            Param1Spec = new() { Name = "Radial k1", Min = -0.5f, Max = 0.5f, Step = 0.02f, Tooltip = "Primary Brown-Conrady radial distortion coefficient." },
            Param2Spec = new() { Name = "Radial k2", Min = -0.25f, Max = 0.25f, Step = 0.01f, Tooltip = "Secondary Brown-Conrady radial distortion coefficient." }
        },
        PipelineStageKind.DepthColormap => new()
        {
            Kind = kind, DisplayName = "Depth Colormap", Category = "Enhance", Param1 = 0f,
            Param1Spec = new() { Name = "Palette (0-2)", Min = 0f, Max = 2f, Step = 1f, Tooltip = "0 = Inferno, 1 = Viridis, 2 = Turbo." }
        },
        _ => throw new ArgumentOutOfRangeException(nameof(kind))
    };

    public void ToggleTheme() => ThemeMode = ThemeMode == "dark" ? "light" : "dark";
    public void SetTheme(string mode) => ThemeMode = mode == "light" ? "light" : "dark";
    public void ToggleHelp() => IsHelpOpen = !IsHelpOpen;
    public void SetHelpOpen(bool open) => IsHelpOpen = open;
    public void SetViewMode(CanvasViewMode mode) => ViewMode = mode;

    /// <summary>
    /// Selects the active compute backend. Explicitly requested GPU backends initialize real hardware via
    /// <see cref="VisionGpuContext"/> and report hardware availability honestly without fake CPU spoofing.
    /// </summary>
    public bool SetBackend(VisionExecutionBackend backend)
    {
        lock (_execLock)
        {
            _gpuContext?.Dispose();
            _gpuContext = null;

            if (backend == VisionExecutionBackend.CpuSimd)
            {
                SelectedBackend = VisionExecutionBackend.CpuSimd;
                BackendStatus = "CPU (AVX-512 SIMD)";
                ExecutePipelineCore(CancellationToken.None);
                return true;
            }

            VisionGpuBackend pref = backend switch
            {
                VisionExecutionBackend.Cuda => VisionGpuBackend.Cuda,
                VisionExecutionBackend.Hip => VisionGpuBackend.Hip,
                VisionExecutionBackend.Vulkan => VisionGpuBackend.Vulkan,
                VisionExecutionBackend.Direct3D12 => VisionGpuBackend.Direct3D12,
                _ => VisionGpuBackend.Auto
            };

            try
            {
                _gpuContext = VisionGpuContext.Create(pref);
                SelectedBackend = backend;
                BackendStatus = $"{_gpuContext.Backend}: {_gpuContext.DeviceName}";
                ExecutePipelineCore(CancellationToken.None);
                return true;
            }
            catch (Exception ex)
            {
                SelectedBackend = VisionExecutionBackend.CpuSimd;
                BackendStatus = "CPU (AVX-512 SIMD)";
                LatestResult = new PipelineExecutionResult
                {
                    FrameSequenceId = LatestResult.FrameSequenceId,
                    OriginalRgbaBytes = LatestResult.OriginalRgbaBytes,
                    ProcessedRgbaBytes = LatestResult.ProcessedRgbaBytes,
                    Width = _sourceRgb.Width,
                    Height = _sourceRgb.Height,
                    ActiveBackendLabel = BackendStatus,
                    ErrorMessage = $"GPU backend '{backend}' unavailable: {ex.Message}"
                };
                return false;
            }
        }
    }

    public void ReportError(string message)
    {
        lock (_execLock)
        {
            LatestResult = new PipelineExecutionResult
            {
                FrameSequenceId = LatestResult.FrameSequenceId,
                OriginalRgbaBytes = LatestResult.OriginalRgbaBytes,
                ProcessedRgbaBytes = LatestResult.ProcessedRgbaBytes,
                Width = _sourceRgb.Width,
                Height = _sourceRgb.Height,
                ActiveBackendLabel = BackendStatus,
                ErrorMessage = message
            };
        }
    }

    public void LoadScene(ProceduralSceneKind scene)
    {
        StopVideoStreamInternal();
        lock (_execLock)
        {
            ActiveScene = scene;
            CapturePreviousGrayLocked();
            _sourceRgb.Dispose();
            _sourceRgb = scene switch
            {
                ProceduralSceneKind.Checkerboard => ProceduralPatterns.CreateCheckerboard(DefaultWidth, DefaultHeight, 32),
                ProceduralSceneKind.GeometricShapes => ProceduralPatterns.CreateGeometricShapes(DefaultWidth, DefaultHeight),
                ProceduralSceneKind.NoisyGradient => ProceduralPatterns.CreateNoisyGradient(DefaultWidth, DefaultHeight),
                _ => ProceduralPatterns.CreateSyntheticScene(DefaultWidth, DefaultHeight)
            };
            ActiveSceneLabel = $"{scene} ({_sourceRgb.Width}x{_sourceRgb.Height})";
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void StartProceduralVideoStream(int width = 480, int height = 360)
    {
        lock (_execLock)
        {
            _videoSource?.Dispose();
            _videoSource = new ProceduralFrameSource(width, height, 30.0, totalFrames: 600);
            IsVideoMode = true;
            IsVideoPlaying = true;
            VideoFrameNumber = 0;
            StepVideoFrameLocked();
        }
        ExecutePipeline();
    }

    public bool StepVideoFrame()
    {
        bool ok;
        lock (_execLock)
        {
            if (_videoSource is null)
            {
                _videoSource = new ProceduralFrameSource(DefaultWidth, DefaultHeight, 30.0, totalFrames: 600);
                IsVideoMode = true;
            }
            ok = StepVideoFrameLocked();
        }
        if (ok) ExecutePipeline();
        return ok;
    }

    public void StopVideoStream()
    {
        StopVideoStreamInternal();
    }

    private void StopVideoStreamInternal()
    {
        lock (_execLock)
        {
            IsVideoPlaying = false;
            IsVideoMode = false;
            _videoSource?.Dispose();
            _videoSource = null;
        }
    }

    private bool StepVideoFrameLocked()
    {
        if (_videoSource is null) return false;
        CapturePreviousGrayLocked();
        if (_sourceRgb.Width != _videoSource.Width || _sourceRgb.Height != _videoSource.Height)
        {
            _sourceRgb.Dispose();
            _sourceRgb = new ImageBuffer<Rgb24>(_videoSource.Width, _videoSource.Height);
        }

        if (!_videoSource.TryReadNextFrame(_sourceRgb, out TimeSpan ts))
        {
            _videoSource.Seek(TimeSpan.Zero);
            if (!_videoSource.TryReadNextFrame(_sourceRgb, out ts))
                return false;
            VideoFrameNumber = 0;
        }

        VideoFrameNumber++;
        ActiveSceneLabel = $"Video #{VideoFrameNumber} @ {ts.TotalSeconds:F2}s ({_sourceRgb.Width}x{_sourceRgb.Height})";
        return true;
    }

    public async Task<bool> LoadUploadedImageAsync(Stream stream, string fileName)
    {
        try
        {
            StopVideoStreamInternal();
            using var ms = new MemoryStream();
            await stream.CopyToAsync(ms);
            byte[] bytes = ms.ToArray();
            using ImageBuffer<Rgb24> decoded = ImageCodecBridge.DecodeAuto(bytes);

            lock (_execLock)
            {
                CapturePreviousGrayLocked();
                if (decoded.Width > MaxUploadDimension || decoded.Height > MaxUploadDimension)
                {
                    float scale = MathF.Min((float)MaxUploadDimension / decoded.Width, (float)MaxUploadDimension / decoded.Height);
                    int nw = Math.Max(32, (int)MathF.Round(decoded.Width * scale));
                    int nh = Math.Max(32, (int)MathF.Round(decoded.Height * scale));
                    var resized = new ImageBuffer<Rgb24>(nw, nh);
                    ImageGeometry.Resize(decoded.AsReadOnlyView(), resized.AsView());
                    _sourceRgb.Dispose();
                    _sourceRgb = resized;
                }
                else
                {
                    _sourceRgb.Dispose();
                    _sourceRgb = decoded.Clone();
                }

                ActiveSceneLabel = $"{Path.GetFileName(fileName)} ({_sourceRgb.Width}x{_sourceRgb.Height})";
            }

            await ExecutePipelineAsync();
            return true;
        }
        catch (Exception ex)
        {
            LatestResult = new PipelineExecutionResult
            {
                FrameSequenceId = LatestResult.FrameSequenceId,
                OriginalRgbaBytes = LatestResult.OriginalRgbaBytes,
                ProcessedRgbaBytes = LatestResult.ProcessedRgbaBytes,
                Width = _sourceRgb.Width,
                Height = _sourceRgb.Height,
                ActiveBackendLabel = BackendStatus,
                ErrorMessage = $"Upload failed: {ex.Message}"
            };
            return false;
        }
    }

    public void ApplyPreset(string presetId)
    {
        StarterPipelinePreset? preset = StarterPresets.FirstOrDefault(p => p.Id == presetId);
        if (preset is null) return;

        StopVideoStreamInternal();
        lock (_execLock)
        {
            Stages.Clear();
            Stages.AddRange(preset.CreateStages());
            ViewMode = preset.PreferredViewMode;
            ShowContoursOverlay = preset.EnableContours;
            ShowBoundingBoxesOverlay = preset.EnableBoxes;
            ShowCornersOverlay = preset.EnableCorners;
            ShowFlowOverlay = preset.EnableOpticalFlow;
            ActiveScene = preset.Scene;
            CapturePreviousGrayLocked();
            _sourceRgb.Dispose();
            _sourceRgb = preset.Scene switch
            {
                ProceduralSceneKind.Checkerboard => ProceduralPatterns.CreateCheckerboard(DefaultWidth, DefaultHeight, 32),
                ProceduralSceneKind.GeometricShapes => ProceduralPatterns.CreateGeometricShapes(DefaultWidth, DefaultHeight),
                ProceduralSceneKind.NoisyGradient => ProceduralPatterns.CreateNoisyGradient(DefaultWidth, DefaultHeight),
                _ => ProceduralPatterns.CreateSyntheticScene(DefaultWidth, DefaultHeight)
            };
            ActiveSceneLabel = $"{preset.Scene} ({_sourceRgb.Width}x{_sourceRgb.Height})";
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void AddStage(PipelineStageKind kind)
    {
        lock (_execLock)
        {
            Stages.Add(CreateStage(kind));
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void RemoveStage(Guid id)
    {
        lock (_execLock)
        {
            Stages.RemoveAll(s => s.Id == id);
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void MoveStage(Guid id, int delta)
    {
        lock (_execLock)
        {
            int idx = Stages.FindIndex(s => s.Id == id);
            if (idx < 0) return;
            int next = idx + delta;
            if (next < 0 || next >= Stages.Count) return;
            (Stages[idx], Stages[next]) = (Stages[next], Stages[idx]);
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void ToggleStage(Guid id)
    {
        lock (_execLock)
        {
            PipelineStageConfig? stage = Stages.FirstOrDefault(s => s.Id == id);
            if (stage is null) return;
            stage.Enabled = !stage.Enabled;
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void UpdateStageParam(Guid id, int paramIndex, float value)
    {
        lock (_execLock)
        {
            PipelineStageConfig? stage = Stages.FirstOrDefault(s => s.Id == id);
            if (stage is null) return;
            switch (paramIndex)
            {
                case 1: stage.Param1 = value; break;
                case 2: stage.Param2 = value; break;
                case 3: stage.Param3 = value; break;
            }
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public void ResetPipeline()
    {
        lock (_execLock)
        {
            Stages.Clear();
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    public Task ExecutePipelineAsync(CancellationToken cancellationToken = default)
    {
        CancellationTokenSource linked;
        CancellationToken ct;
        lock (_execLock)
        {
            _pipelineCts?.Cancel();
            _pipelineCts?.Dispose();
            linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            _pipelineCts = linked;
            ct = linked.Token;
        }

        return Task.Run(() =>
        {
            if (ct.IsCancellationRequested || _disposed) return;
            lock (_execLock)
            {
                if (!ct.IsCancellationRequested && !_disposed)
                    ExecutePipelineCore(ct);
            }
        }, ct);
    }

    public void ExecutePipeline()
    {
        if (_disposed) return;
        lock (_execLock)
        {
            ExecutePipelineCore(CancellationToken.None);
        }
    }

    private void ExecutePipelineCore(CancellationToken ct)
    {
        if (_disposed || ct.IsCancellationRequested) return;

        int w = _sourceRgb.Width;
        int h = _sourceRgb.Height;

        using var workRgbA = _sourceRgb.Clone();
        using var workRgbB = new ImageBuffer<Rgb24>(w, h);
        using var workGrayA = new ImageBuffer<Gray8>(w, h);
        using var workGrayB = new ImageBuffer<Gray8>(w, h);
        bool isGray = false;

        PipelineStageConfig[] stageSnapshot = Stages.ToArray();
        var timings = new List<StageTimingTelemetry>(stageSnapshot.Length);
        var totalSw = Stopwatch.StartNew();

        foreach (PipelineStageConfig stage in stageSnapshot)
        {
            if (ct.IsCancellationRequested) return;
            if (!stage.Enabled) continue;

            var sw = Stopwatch.StartNew();
            long beforeAlloc = GC.GetAllocatedBytesForCurrentThread();

            if (!isGray && RequiresGray(stage.Kind))
            {
                ConvertToGrayRespectingBackend(workRgbA, workGrayA);
                isGray = true;
            }

            RunStage(stage, ref isGray, workRgbA, workRgbB, workGrayA, workGrayB);

            long afterAlloc = GC.GetAllocatedBytesForCurrentThread();
            sw.Stop();
            long delta = Math.Max(0L, afterAlloc - beforeAlloc);
            timings.Add(new StageTimingTelemetry(stage.DisplayName, sw.Elapsed.TotalMilliseconds, delta));
        }

        if (!isGray)
        {
            ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), workGrayA.AsView());
        }

        // Measure steady-state zero-alloc probe on the final gray buffer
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

        byte[] origRgba = EncodeRawRgba(_sourceRgb.AsReadOnlyView());
        byte[] procRgba = isGray
            ? EncodeRawRgba(workGrayA.AsReadOnlyView())
            : EncodeRawRgba(workRgbA.AsReadOnlyView());

        using var statsGray = isGray ? workGrayA.Clone() : new ImageBuffer<Gray8>(w, h);
        if (!isGray)
            ColorConverter.Rgb24ToGray8(workRgbA.AsReadOnlyView(), statsGray.AsView());

        int[] hist = new int[256];
        HistogramOps.ComputeHistogram(statsGray.AsReadOnlyView(), hist);
        ImageStats stats = HistogramOps.ComputeStats(statsGray.AsReadOnlyView());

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

        FlowVector[] flowVectors = ComputeRealFrameFlow(statsGray.AsReadOnlyView(), corners);

        LatestResult = new PipelineExecutionResult
        {
            FrameSequenceId = Interlocked.Increment(ref _frameSeq),
            OriginalRgbaBytes = origRgba,
            ProcessedRgbaBytes = procRgba,
            Width = w,
            Height = h,
            ActiveBackendLabel = BackendStatus,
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

    private FlowVector[] ComputeRealFrameFlow(ReadOnlyImageView<Gray8> currentGray, CornerFeature[] corners)
    {
        if (_previousGrayFrame is null ||
            _previousGrayFrame.Width != currentGray.Width ||
            _previousGrayFrame.Height != currentGray.Height ||
            corners.Length == 0)
        {
            return [];
        }

        int count = Math.Min(32, corners.Length);
        Point2f[] pts = new Point2f[count];
        for (int i = 0; i < count; i++)
            pts[i] = corners[i].Position;

        FlowVector[] flow = new FlowVector[count];
        OpticalFlow.LucasKanadeSparse(_previousGrayFrame.AsReadOnlyView(), currentGray, pts, flow, windowRadius: 5, maxIterations: 8, pyramidLevels: 2);
        return flow;
    }

    private void CapturePreviousGrayLocked()
    {
        if (_previousGrayFrame is null || _previousGrayFrame.Width != _sourceRgb.Width || _previousGrayFrame.Height != _sourceRgb.Height)
        {
            _previousGrayFrame?.Dispose();
            _previousGrayFrame = new ImageBuffer<Gray8>(_sourceRgb.Width, _sourceRgb.Height);
        }
        ColorConverter.Rgb24ToGray8(_sourceRgb.AsReadOnlyView(), _previousGrayFrame.AsView());
    }

    private static byte[] EncodeRawRgba(ReadOnlyImageView<Rgb24> rgb)
    {
        byte[] rgba = new byte[rgb.Width * rgb.Height * 4];
        using var dstBuf = new ImageBuffer<Rgba32>(rgb.Width, rgb.Height);
        ColorConverter.Rgb24ToRgba32(rgb, dstBuf.AsView());
        var view = dstBuf.AsReadOnlyView();
        int rowBytes = rgb.Width * 4;
        for (int y = 0; y < rgb.Height; y++)
            MemoryMarshal.AsBytes(view.GetRow(y)).CopyTo(rgba.AsSpan(y * rowBytes, rowBytes));
        return rgba;
    }

    private static byte[] EncodeRawRgba(ReadOnlyImageView<Gray8> gray)
    {
        byte[] rgba = new byte[gray.Width * gray.Height * 4];
        int w = gray.Width;
        int h = gray.Height;
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Gray8> row = gray.GetRow(y);
            int dstRowOff = y * w * 4;
            for (int x = 0; x < w; x++)
            {
                byte v = row[x].Value;
                int p = dstRowOff + x * 4;
                rgba[p] = v;
                rgba[p + 1] = v;
                rgba[p + 2] = v;
                rgba[p + 3] = 255;
            }
        }
        return rgba;
    }

    private void ConvertToGrayRespectingBackend(ImageBuffer<Rgb24> rgb, ImageBuffer<Gray8> gray)
    {
        if (_gpuContext is not null && !_gpuContext.IsDisposed)
        {
            using var gpuRgb = GpuImageBuffer<Rgb24>.FromHostImage(_gpuContext, rgb);
            using var gpuGray = GpuImageBuffer<Gray8>.AllocateImage(_gpuContext, rgb.Width, rgb.Height, PixelFormat.Gray8);
            GpuVisionOps.Rgb24ToGray8(gpuRgb, gpuGray);
            gpuGray.DownloadTo(gray);
            return;
        }
        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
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

    private void RunStage(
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
                break;

            case PipelineStageKind.GaussianBlur:
                if (isGray && _gpuContext is not null && !_gpuContext.IsDisposed)
                {
                    using var gSrc = GpuImageBuffer<Gray8>.FromHostImage(_gpuContext, grayA);
                    using var gDst = GpuImageBuffer<Gray8>.AllocateImage(_gpuContext, grayA.Width, grayA.Height, PixelFormat.Gray8);
                    float sigma = Math.Max(0.5f, stage.Param1);
                    int radius = Math.Max(1, (int)MathF.Ceiling(sigma * 2.5f));
                    GpuVisionOps.GaussianBlur(gSrc, gDst, radius, sigma);
                    gDst.DownloadTo(grayA);
                }
                else if (isGray)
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
                if (_gpuContext is not null && !_gpuContext.IsDisposed)
                {
                    using var gSrc = GpuImageBuffer<Gray8>.FromHostImage(_gpuContext, grayA);
                    using var gDst = GpuImageBuffer<Gray8>.AllocateImage(_gpuContext, grayA.Width, grayA.Height, PixelFormat.Gray8);
                    GpuVisionOps.Sobel(gSrc, gDst);
                    gDst.DownloadTo(grayA);
                }
                else
                {
                    EdgeDetectors.Sobel(grayA.AsReadOnlyView(), grayB.AsView());
                    grayB.AsView().CopyTo(grayA.AsView());
                }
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
                if (_gpuContext is not null && !_gpuContext.IsDisposed && _gpuContext.Backend != VisionGpuBackend.Vulkan)
                {
                    using var gSrc = GpuImageBuffer<Gray8>.FromHostImage(_gpuContext, grayA);
                    using var gDst = GpuImageBuffer<Gray8>.AllocateImage(_gpuContext, grayA.Width, grayA.Height, PixelFormat.Gray8);
                    GpuVisionOps.BinaryThreshold(gSrc, gDst, (byte)Math.Clamp((int)stage.Param1, 0, 255));
                    gDst.DownloadTo(grayA);
                }
                else
                {
                    Thresholding.Binary(grayA.AsReadOnlyView(), grayB.AsView(), (byte)Math.Clamp((int)stage.Param1, 0, 255));
                    grayB.AsView().CopyTo(grayA.AsView());
                }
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

            case PipelineStageKind.DenseOpticalFlow:
            {
                if (!isGray)
                    ColorConverter.Rgb24ToGray8(rgbA.AsReadOnlyView(), grayA.AsView());
                if (_previousGrayFrame is not null &&
                    _previousGrayFrame.Width == grayA.Width &&
                    _previousGrayFrame.Height == grayA.Height)
                {
                    using var flow = new ImageBuffer<Point2f>(grayA.Width, grayA.Height);
                    OpticalFlow.DisDense(_previousGrayFrame.AsReadOnlyView(), grayA.AsReadOnlyView(), flow.AsView(), patchRadius: Math.Clamp((int)stage.Param1, 2, 12));
                    OpticalFlow.FlowToColorWheel(flow.AsReadOnlyView(), rgbB.AsView());
                    rgbB.AsView().CopyTo(rgbA.AsView());
                    isGray = false;
                }
                break;
            }

            case PipelineStageKind.CameraUndistort:
            {
                var k = new CameraIntrinsics(rgbA.Width * 0.9f, rgbA.Width * 0.9f, rgbA.Width * 0.5f, rgbA.Height * 0.5f);
                var d = new DistortionCoefficients(stage.Param1, stage.Param2, 0f, 0f);
                if (isGray)
                {
                    CameraCalibration.Undistort(grayA.AsReadOnlyView(), grayB.AsView(), k, d);
                    grayB.AsView().CopyTo(grayA.AsView());
                }
                else
                {
                    CameraCalibration.Undistort(rgbA.AsReadOnlyView(), rgbB.AsView(), k, d);
                    rgbB.AsView().CopyTo(rgbA.AsView());
                }
                break;
            }

            case PipelineStageKind.DepthColormap:
            {
                if (!isGray)
                    ColorConverter.Rgb24ToGray8(rgbA.AsReadOnlyView(), grayA.AsView());
                using var scalar = new ImageBuffer<Float32>(grayA.Width, grayA.Height);
                var gView = grayA.AsReadOnlyView();
                var sView = scalar.AsView();
                for (int y = 0; y < grayA.Height; y++)
                {
                    var gRow = gView.GetRow(y);
                    var sRow = sView.GetRow(y);
                    for (int x = 0; x < grayA.Width; x++)
                        sRow[x] = new Float32(gRow[x].Value / 255f);
                }
                DepthColormap palette = ((int)stage.Param1) switch
                {
                    1 => DepthColormap.Viridis,
                    2 => DepthColormap.Turbo,
                    _ => DepthColormap.Inferno
                };
                ColorConverter.ColorizeDepth(scalar.AsReadOnlyView(), rgbB.AsView(), palette);
                rgbB.AsView().CopyTo(rgbA.AsView());
                isGray = false;
                break;
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _pipelineCts?.Cancel();
            _pipelineCts?.Dispose();
            _videoSource?.Dispose();
            _gpuContext?.Dispose();
            _previousGrayFrame?.Dispose();
            _sourceRgb.Dispose();
        }
    }
}
