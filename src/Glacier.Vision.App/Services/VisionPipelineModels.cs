using Glacier.Vision.Core;
using Glacier.Vision.Enhance;
using Glacier.Vision.Features;
using Glacier.Vision.Motion;

namespace Glacier.Vision.App.Services;

public enum VisionExecutionBackend
{
    CpuSimd,
    GpuAuto,
    Cuda,
    Hip,
    Vulkan,
    Direct3D12
}

public enum PipelineStageKind
{
    Grayscale,
    GaussianBlur,
    BoxBlur,
    MedianFilter,
    BilateralFilter,
    UnsharpMask,
    Sobel,
    Scharr,
    Laplacian,
    Canny,
    BinaryThreshold,
    OtsuThreshold,
    AdaptiveMean,
    Erode,
    Dilate,
    Open,
    Close,
    MorphGradient,
    Clahe,
    EqualizeHistogram,
    DenseOpticalFlow,
    CameraUndistort,
    DepthColormap
}

public enum CanvasViewMode
{
    Split,
    SideBySide,
    Overlay
}

public enum ProceduralSceneKind
{
    SyntheticScene,
    GeometricShapes,
    Checkerboard,
    NoisyGradient
}

public sealed class StageParameterSpec
{
    public required string Name { get; init; }
    public required float Min { get; init; }
    public required float Max { get; init; }
    public required float Step { get; init; }
    public required string Tooltip { get; init; }
}

public sealed class PipelineStageConfig
{
    public Guid Id { get; init; } = Guid.NewGuid();
    public required PipelineStageKind Kind { get; init; }
    public required string DisplayName { get; init; }
    public required string Category { get; init; }
    public bool Enabled { get; set; } = true;
    public float Param1 { get; set; }
    public float Param2 { get; set; }
    public float Param3 { get; set; }
    public StageParameterSpec? Param1Spec { get; init; }
    public StageParameterSpec? Param2Spec { get; init; }
    public StageParameterSpec? Param3Spec { get; init; }
}

public sealed record StageTimingTelemetry(string StageName, double ElapsedMs, long AllocatedBytes);

public sealed record StarterPipelinePreset(
    string Id,
    string Name,
    string Description,
    ProceduralSceneKind Scene,
    CanvasViewMode PreferredViewMode,
    bool EnableContours,
    bool EnableBoxes,
    bool EnableCorners,
    bool EnableOpticalFlow,
    Func<List<PipelineStageConfig>> CreateStages);

public sealed record AlgorithmDocEntry(
    string Id,
    string Name,
    string Category,
    string Summary,
    string ParameterRanges,
    string Complexity,
    string RecommendedUseCase);

public sealed class PipelineExecutionResult
{
    public long FrameSequenceId { get; init; }
    public byte[] OriginalRgbaBytes { get; init; } = [];
    public byte[] ProcessedRgbaBytes { get; init; } = [];
    public int Width { get; init; }
    public int Height { get; init; }
    public string ActiveBackendLabel { get; init; } = "CPU (AVX-512 SIMD)";
    public double TotalMs { get; init; }
    public long SteadyStateBytes { get; init; }
    public IReadOnlyList<StageTimingTelemetry> StageTimings { get; init; } = [];
    public int[] Histogram256 { get; init; } = new int[256];
    public ImageStats Stats { get; init; }
    public ContourInfo[] Contours { get; init; } = [];
    public CornerFeature[] Corners { get; init; } = [];
    public FlowVector[] FlowVectors { get; init; } = [];
    public string? ErrorMessage { get; init; }
}
