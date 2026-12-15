using System.Buffers;
using System.Runtime.CompilerServices;
using Glacier.Onnx.Gpu;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;
using Glacier.Vision.Gpu;

namespace Glacier.Vision.Neural;

/// <summary>
/// Execution target for <see cref="VisionOnnxSession"/> inference.
/// Explicitly selected GPU targets throw <see cref="PlatformNotSupportedException"/> if hardware is absent.
/// </summary>
public enum VisionInferenceDevice
{
    Cpu = 0,
    AutoGpu = 1,
    Cuda = 2,
    Hip = 3,
    Vulkan = 4,
    DirectMl = 5,
    Metal = 6
}

/// <summary>
/// Thread-safe, Native AOT-safe wrapper around <see cref="GraphSession"/> and <see cref="ExecutionWorkspace"/>
/// providing zero-allocation steady-state vision preprocessing, GPU backend binding, and pooled inference.
/// </summary>
public sealed class VisionOnnxSession : IDisposable
{
    private readonly GraphSession _session;
    private readonly ExecutionWorkspace _workspace;
    private readonly GlacierGpuGraphBackend? _gpuBackend;
    private readonly VisionGpuContext? _gpuPreprocessContext;
    private readonly bool _ownsGpuContext;
    private readonly string[] _inputNames;
    private readonly string[] _outputNames;
    private readonly Lock _runLock = new();

    private ImageBuffer<Rgb24>? _resizeScratch;
    private GpuImageBuffer<Rgb24>? _gpuSrcRgb;
    private GpuImageBuffer<float>? _gpuDstNchw;
    private float[]? _nchwScratch;
    private int _disposed;

    /// <summary>Underlying <see cref="GraphSession"/>.</summary>
    public GraphSession Session => _session;

    /// <summary>Reusable zero-allocation execution workspace.</summary>
    public ExecutionWorkspace Workspace => _workspace;

    /// <summary>Graph input tensor names in positional order.</summary>
    public IReadOnlyList<string> InputNames => _inputNames;

    /// <summary>Graph output tensor names in positional order.</summary>
    public IReadOnlyList<string> OutputNames => _outputNames;

    /// <summary>Whether an active hardware GPU backend is attached.</summary>
    public bool IsGpuAccelerated => _gpuBackend is not null;

    /// <summary>Human-readable backend identifier.</summary>
    public string BackendName => _gpuBackend?.Name ?? "CPU (Glacier.Onnx SIMD)";

    /// <summary>Compiled subgraph count dispatched to GPU hardware.</summary>
    public int CompiledGpuSubgraphCount => _session.CompiledSubgraphCount;

    private VisionOnnxSession(
        GraphSession session,
        GlacierGpuGraphBackend? gpuBackend,
        VisionGpuContext? gpuPreprocessContext,
        bool ownsGpuContext)
    {
        _session = session;
        _workspace = session.CreateWorkspace();
        _gpuBackend = gpuBackend;
        _gpuPreprocessContext = gpuPreprocessContext;
        _ownsGpuContext = ownsGpuContext;

        _inputNames = new string[session.Graph.Inputs.Count];
        for (int i = 0; i < _inputNames.Length; i++)
            _inputNames[i] = session.Graph.Inputs[i].Name;

        _outputNames = new string[session.Graph.Outputs.Count];
        for (int i = 0; i < _outputNames.Length; i++)
            _outputNames[i] = session.Graph.Outputs[i].Name;
    }

    /// <summary>
    /// Loads an ONNX/TFLite/Safetensors vision model from <paramref name="modelPath"/>.
    /// </summary>
    public static VisionOnnxSession Load(
        string modelPath,
        VisionInferenceDevice device = VisionInferenceDevice.Cpu,
        bool enableConstantFolding = true,
        VisionGpuContext? gpuPreprocessContext = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        (GlacierGpuGraphBackend? gpuBackend, VisionGpuContext? preprocessCtx, bool ownsCtx) = CreateDeviceBackends(device, gpuPreprocessContext);
        try
        {
            GlacierGraph graph = ModelConverter.LoadAuto(modelPath);
            var session = GraphSession.Compile(graph, gpuBackend, enableConstantFolding);
            return new VisionOnnxSession(session, gpuBackend, preprocessCtx, ownsCtx);
        }
        catch
        {
            if (ownsCtx) preprocessCtx?.Dispose();
            gpuBackend?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Compiles an in-memory <see cref="GlacierGraph"/> vision model into a zero-allocation session.
    /// </summary>
    public static VisionOnnxSession Compile(
        GlacierGraph graph,
        VisionInferenceDevice device = VisionInferenceDevice.Cpu,
        bool enableConstantFolding = true,
        VisionGpuContext? gpuPreprocessContext = null)
    {
        ArgumentNullException.ThrowIfNull(graph);
        (GlacierGpuGraphBackend? gpuBackend, VisionGpuContext? preprocessCtx, bool ownsCtx) = CreateDeviceBackends(device, gpuPreprocessContext);
        try
        {
            var session = GraphSession.Compile(graph, gpuBackend, enableConstantFolding);
            return new VisionOnnxSession(session, gpuBackend, preprocessCtx, ownsCtx);
        }
        catch
        {
            if (ownsCtx) preprocessCtx?.Dispose();
            gpuBackend?.Dispose();
            throw;
        }
    }

    private static (GlacierGpuGraphBackend? OnnxBackend, VisionGpuContext? PreprocessCtx, bool OwnsCtx) CreateDeviceBackends(
        VisionInferenceDevice device,
        VisionGpuContext? externalPreprocess)
    {
        if (device == VisionInferenceDevice.Cpu)
            return (null, externalPreprocess, false);

        GpuBackendPreference onnxPref = device switch
        {
            VisionInferenceDevice.AutoGpu => GpuBackendPreference.Auto,
            VisionInferenceDevice.Cuda => GpuBackendPreference.Cuda,
            VisionInferenceDevice.Hip => GpuBackendPreference.Hip,
            VisionInferenceDevice.Vulkan => GpuBackendPreference.Vulkan,
            VisionInferenceDevice.DirectMl => GpuBackendPreference.DirectMl,
            VisionInferenceDevice.Metal => GpuBackendPreference.Metal,
            _ => throw new ArgumentOutOfRangeException(nameof(device))
        };

        var onnxBackend = new GlacierGpuGraphBackend(onnxPref);
        VisionGpuContext? preprocess = externalPreprocess;
        bool owns = false;
        if (preprocess is null)
        {
            VisionGpuBackend visionPref = device switch
            {
                VisionInferenceDevice.AutoGpu => VisionGpuBackend.Auto,
                VisionInferenceDevice.Cuda => VisionGpuBackend.Cuda,
                VisionInferenceDevice.Hip => VisionGpuBackend.Hip,
                VisionInferenceDevice.Vulkan => VisionGpuBackend.Vulkan,
                VisionInferenceDevice.DirectMl => VisionGpuBackend.Direct3D12,
                VisionInferenceDevice.Metal => VisionGpuBackend.Metal,
                _ => VisionGpuBackend.Auto
            };
            preprocess = VisionGpuContext.Create(visionPref);
            owns = true;
        }
        return (onnxBackend, preprocess, owns);
    }

    /// <summary>
    /// Preprocesses <paramref name="image"/> into NCHW <c>[1, 3, dstHeight, dstWidth]</c>, executes the model,
    /// and passes zero-copy output tensor views to <paramref name="onOutputs"/>.
    /// Must not escape the callback as workspace buffers are reused on the next call.
    /// </summary>
    public void RunImage(
        ReadOnlyImageView<Rgb24> image,
        int dstWidth,
        int dstHeight,
        float scale,
        (float R, float G, float B) mean,
        (float R, float G, float B) std,
        bool swapRB,
        Action<NamedTensorView[]> onOutputs,
        int inputIndex = 0)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(onOutputs);
        if ((uint)inputIndex >= (uint)_inputNames.Length)
            throw new ArgumentOutOfRangeException(nameof(inputIndex));

        lock (_runLock)
        {
            float[] nchw = PrepareNchwBuffer(image, dstWidth, dstHeight, scale, mean, std, swapRB);
            long[] shape = [1, 3, dstHeight, dstWidth];
            var inputView = new NamedTensorView(
                _inputNames[inputIndex],
                RuntimeTensorView.FromPlanarSpan(nchw, 3 * dstWidth * dstHeight, shape));

            var outputs = new NamedTensorView[_outputNames.Length];
            for (int i = 0; i < outputs.Length; i++)
                outputs[i] = new NamedTensorView(_outputNames[i], default);

            _session.Run([inputView], outputs, _workspace);
            onOutputs(outputs);
        }
    }

    /// <summary>Executes pre-assembled zero-allocation tensor views directly under the session lock.</summary>
    public void RunViews(ReadOnlySpan<NamedTensorView> inputs, Span<NamedTensorView> outputs)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        lock (_runLock)
        {
            _session.Run(inputs, outputs, _workspace);
        }
    }

    internal float[] PrepareNchwBuffer(
        ReadOnlyImageView<Rgb24> image,
        int dstWidth,
        int dstHeight,
        float scale,
        (float R, float G, float B) mean,
        (float R, float G, float B) std,
        bool swapRB)
    {
        int totalFloats = checked(3 * dstWidth * dstHeight);
        if (_nchwScratch is null || _nchwScratch.Length < totalFloats)
            _nchwScratch = new float[totalFloats];

        if (_gpuPreprocessContext is not null && !_gpuPreprocessContext.IsDisposed)
        {
            EnsureGpuBuffers(image.Width, image.Height, dstWidth, dstHeight);
            UploadViewToGpu(_gpuSrcRgb!, image);
            GpuVisionOps.FusedPreprocessToTensor(
                _gpuSrcRgb!,
                _gpuDstNchw!,
                scale,
                mean.R, mean.G, mean.B,
                std.R, std.G, std.B,
                swapRB);
            _gpuDstNchw!.DownloadElements(_nchwScratch.AsSpan(0, totalFloats));
            return _nchwScratch;
        }

        ReadOnlyImageView<Rgb24> srcForPlanar;
        if (image.Width == dstWidth && image.Height == dstHeight)
        {
            srcForPlanar = image;
        }
        else
        {
            if (_resizeScratch is null || _resizeScratch.Width != dstWidth || _resizeScratch.Height != dstHeight)
            {
                _resizeScratch?.Dispose();
                _resizeScratch = new ImageBuffer<Rgb24>(dstWidth, dstHeight);
            }
            ImageGeometry.Resize(image, _resizeScratch.AsView(), InterpolationMode.Bilinear);
            srcForPlanar = _resizeScratch.AsReadOnlyView();
        }

        float invStdR = 1f / (std.R == 0f ? 1f : std.R);
        float invStdG = 1f / (std.G == 0f ? 1f : std.G);
        float invStdB = 1f / (std.B == 0f ? 1f : std.B);
        ColorConverter.ToPlanarTensor(
            srcForPlanar,
            _nchwScratch.AsSpan(0, totalFloats),
            scale,
            mean.R,
            mean.G,
            mean.B,
            invStdR,
            invStdG,
            invStdB,
            swapRB);

        return _nchwScratch;
    }

    private void EnsureGpuBuffers(int srcW, int srcH, int dstW, int dstH)
    {
        if (_gpuSrcRgb is null || _gpuSrcRgb.Width != srcW || _gpuSrcRgb.Height != srcH)
        {
            _gpuSrcRgb?.Dispose();
            _gpuSrcRgb = GpuImageBuffer<Rgb24>.AllocateImage(_gpuPreprocessContext!, srcW, srcH, PixelFormat.Rgb24);
        }

        if (_gpuDstNchw is null || _gpuDstNchw.Width != dstW || _gpuDstNchw.Height != dstH)
        {
            _gpuDstNchw?.Dispose();
            _gpuDstNchw = GpuImageBuffer<float>.AllocateTensorBuffer(_gpuPreprocessContext!, dstW, dstH, 3, PixelFormat.Float32);
        }
    }

    private static void UploadViewToGpu(GpuImageBuffer<Rgb24> gpu, ReadOnlyImageView<Rgb24> view)
    {
        using var tmp = new ImageBuffer<Rgb24>(view.Width, view.Height);
        var dstView = tmp.AsView();
        for (int y = 0; y < view.Height; y++)
            view.GetRow(y).CopyTo(dstView.GetRow(y));
        gpu.Upload(tmp);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _resizeScratch?.Dispose();
        _gpuSrcRgb?.Dispose();
        _gpuDstNchw?.Dispose();
        _session.Dispose();
        _gpuBackend?.Dispose();
        if (_ownsGpuContext)
            _gpuPreprocessContext?.Dispose();
    }
}
