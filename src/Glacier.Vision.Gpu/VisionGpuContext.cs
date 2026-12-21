using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Vortice.D3DCompiler;
using Vortice.Direct3D12;

namespace Glacier.Vision.Gpu;

/// <summary>
/// Target GPU compute backend for <see cref="VisionGpuContext"/>.
/// Never falls back silently to CPU when a hardware backend is requested or unavailable.
/// </summary>
public enum VisionGpuBackend
{
    Auto = 0,
    Cuda = 1,
    Hip = 2,
    Vulkan = 3,
    Direct3D12 = 4,
    Metal = 5
}

/// <summary>
/// Honest hardware GPU compute context for <c>Glacier.Vision</c>, managing native device engines
/// (CUDA SASS/PTX, AMD ROCm/HIP COv5 HSACO, cross-platform Vulkan SPIR-V, Windows D3D12 HLSL, and Apple Silicon Metal 4 MSL),
/// compiled compute pipelines, and device memory lifecycle.
/// </summary>
public sealed unsafe class VisionGpuContext : IDisposable
{
    private const string ResourcePrefix = "Glacier.Vision.Gpu.Kernels.";

    private readonly VisionGpuBackend _backend;
    private readonly GpuDeviceInfo _deviceInfo;

    private NvidiaSassEngine? _cudaEngine;
    private IntPtr _cudaModule;
    private IntPtr _cuFnRgb2Gray;
    private IntPtr _cuFnPreprocess;
    private IntPtr _cuFnBlur;
    private IntPtr _cuFnSobel;
    private IntPtr _cuFnResize;
    private IntPtr _cuFnMorph;
    private IntPtr _cuFnThreshold;

    private AmdRdnaEngine? _hipEngine;
    private IntPtr _hipModule;
    private IntPtr _hipFnRgb2Gray;
    private IntPtr _hipFnPreprocess;
    private IntPtr _hipFnBlur;
    private IntPtr _hipFnSobel;
    private IntPtr _hipFnResize;
    private IntPtr _hipFnMorph;
    private IntPtr _hipFnThreshold;

    private VulkanEngine? _vulkanEngine;
    private VulkanComputePipeline? _vkRgb2Gray;
    private VulkanComputePipeline? _vkPreprocess;
    private VulkanComputePipeline? _vkSobel;
    private VulkanComputePipeline? _vkBlur;
    private VulkanComputePipeline? _vkResize;

    private D3D12ComputeEngine? _d3dEngine;
    private byte[]? _d3dRgb2Gray;
    private byte[]? _d3dPreprocess;
    private byte[]? _d3dSobel;
    private byte[]? _d3dBlur;
    private byte[]? _d3dResize;
    private byte[]? _d3dMorph;
    private byte[]? _d3dThreshold;

    private IMetalRuntime? _metalRuntime;
    private IntPtr _metalDevice;
    private IntPtr _metalCommandQueue;
    private IntPtr _metalLibrary;
    private IntPtr _mtlPsoRgb2Gray;
    private IntPtr _mtlPsoPreprocess;
    private IntPtr _mtlPsoBlur;
    private IntPtr _mtlPsoSobel;
    private IntPtr _mtlPsoResize;
    private nuint _mtlMaxThreadsRgb2Gray;
    private nuint _mtlMaxThreadsPreprocess;
    private nuint _mtlMaxThreadsBlur;
    private nuint _mtlMaxThreadsSobel;
    private nuint _mtlMaxThreadsResize;
    private int _mtlThreadExecutionWidth = 32;

    private int _disposed;

    /// <summary>Active GPU backend.</summary>
    public VisionGpuBackend Backend => _backend;

    /// <summary>Active hardware device metadata.</summary>
    public GpuDeviceInfo DeviceInfo => _deviceInfo;

    /// <summary>Human-readable hardware device name.</summary>
    public string DeviceName => _deviceInfo.DeviceName;

    /// <summary>Device architecture string (e.g., <c>sm_89</c>, <c>RDNA 3.5 (gfx1150)</c>).</summary>
    public string Architecture => _deviceInfo.Architecture;

    /// <summary>Indicates whether this context has been disposed.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    internal NvidiaSassEngine? CudaEngine => _cudaEngine;
    internal AmdRdnaEngine? HipEngine => _hipEngine;
    internal VulkanEngine? VulkanEngine => _vulkanEngine;
    internal D3D12ComputeEngine? D3D12Engine => _d3dEngine;
    internal IMetalRuntime? MetalRuntime => _metalRuntime;
    internal IntPtr MetalDevice => _metalDevice;
    internal IntPtr MetalCommandQueue => _metalCommandQueue;
    internal int MetalThreadExecutionWidth => _mtlThreadExecutionWidth;

    private VisionGpuContext(
        VisionGpuBackend backend,
        GpuDeviceInfo deviceInfo,
        NvidiaSassEngine? cudaEngine = null,
        AmdRdnaEngine? hipEngine = null,
        VulkanEngine? vulkanEngine = null,
        D3D12ComputeEngine? d3dEngine = null,
        IMetalRuntime? metalRuntime = null,
        IntPtr metalDevice = default,
        IntPtr metalCommandQueue = default)
    {
        _backend = backend;
        _deviceInfo = deviceInfo;
        _cudaEngine = cudaEngine;
        _hipEngine = hipEngine;
        _vulkanEngine = vulkanEngine;
        _d3dEngine = d3dEngine;
        _metalRuntime = metalRuntime;
        _metalDevice = metalDevice;
        _metalCommandQueue = metalCommandQueue;
    }

    /// <summary>
    /// Checks whether a given hardware backend driver and device are present on the current host.
    /// </summary>
    public static bool IsBackendAvailable(VisionGpuBackend backend)
    {
        return backend switch
        {
            VisionGpuBackend.Cuda => CuDriver.IsAvailable(),
            VisionGpuBackend.Hip => HipDriver.IsAvailable(),
            VisionGpuBackend.Vulkan => VulkanContext.IsSupported,
            VisionGpuBackend.Direct3D12 => OperatingSystem.IsWindows() && DirectMlDriver.HasHardwareAdapter,
            VisionGpuBackend.Metal => OperatingSystem.IsMacOS() && MetalDriver.IsAvailable(),
            VisionGpuBackend.Auto => CuDriver.IsAvailable()
                                     || HipDriver.IsAvailable()
                                     || (OperatingSystem.IsMacOS() && MetalDriver.IsAvailable())
                                     || VulkanContext.IsSupported
                                     || (OperatingSystem.IsWindows() && DirectMlDriver.HasHardwareAdapter),
            _ => false
        };
    }

    /// <summary>
    /// Creates an honest hardware <see cref="VisionGpuContext"/> for the requested <paramref name="preferred"/> backend.
    /// Throws <see cref="PlatformNotSupportedException"/> if the requested GPU backend or driver is unavailable.
    /// </summary>
    public static VisionGpuContext Create(VisionGpuBackend preferred = VisionGpuBackend.Auto)
    {
        return preferred switch
        {
            VisionGpuBackend.Cuda => CreateCuda(),
            VisionGpuBackend.Hip => CreateHip(),
            VisionGpuBackend.Vulkan => CreateVulkan(),
            VisionGpuBackend.Direct3D12 => CreateDirect3D12(),
            VisionGpuBackend.Metal => CreateMetal(),
            VisionGpuBackend.Auto => CreateAuto(),
            _ => throw new ArgumentOutOfRangeException(nameof(preferred), preferred, "Unknown GPU backend.")
        };
    }

    private static VisionGpuContext CreateAuto()
    {
        List<string> failures = [];

        if (CuDriver.IsAvailable())
        {
            try { return CreateCuda(); }
            catch (Exception ex) { failures.Add($"CUDA: {ex.Message}"); }
        }

        if (HipDriver.IsAvailable())
        {
            try { return CreateHip(); }
            catch (Exception ex) { failures.Add($"HIP: {ex.Message}"); }
        }

        if (OperatingSystem.IsMacOS() && MetalDriver.IsAvailable())
        {
            try { return CreateMetal(); }
            catch (Exception ex) { failures.Add($"Metal: {ex.Message}"); }
        }

        if (VulkanContext.IsSupported)
        {
            try { return CreateVulkan(); }
            catch (Exception ex) { failures.Add($"Vulkan: {ex.Message}"); }
        }

        if (OperatingSystem.IsWindows() && DirectMlDriver.HasHardwareAdapter)
        {
            try { return CreateDirect3D12(); }
            catch (Exception ex) { failures.Add($"Direct3D12: {ex.Message}"); }
        }

        string details = failures.Count == 0
            ? "No supported hardware GPU runtime (CUDA, AMD HIP, Apple Metal, Vulkan, or hardware D3D12) detected."
            : string.Join("; ", failures);
        throw new PlatformNotSupportedException($"Unable to initialize any hardware Vision GPU backend. {details}");
    }

    private static VisionGpuContext CreateCuda()
    {
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) is unavailable.");

        NvidiaSassEngine? engine = null;
        VisionGpuContext? ctx = null;
        try
        {
            engine = new NvidiaSassEngine();
            engine.Initialize();
            ctx = new VisionGpuContext(VisionGpuBackend.Cuda, engine.DeviceInfo, cudaEngine: engine);
            ctx.LoadCudaKernels();
            return ctx;
        }
        catch (PlatformNotSupportedException)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw;
        }
        catch (Exception ex)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw new PlatformNotSupportedException($"Failed to initialize CUDA Vision GPU context: {ex.Message}", ex);
        }
    }

    private static VisionGpuContext CreateHip()
    {
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD ROCm/HIP driver (amdhip64*.dll / libamdhip64.so) is unavailable.");

        AmdRdnaEngine? engine = null;
        VisionGpuContext? ctx = null;
        try
        {
            engine = new AmdRdnaEngine();
            engine.Initialize();
            ctx = new VisionGpuContext(VisionGpuBackend.Hip, engine.DeviceInfo, hipEngine: engine);
            ctx.LoadHipKernels();
            return ctx;
        }
        catch (PlatformNotSupportedException)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw;
        }
        catch (Exception ex)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw new PlatformNotSupportedException($"Failed to initialize AMD HIP Vision GPU context: {ex.Message}", ex);
        }
    }

    private static VisionGpuContext CreateVulkan()
    {
        if (!VulkanContext.IsSupported)
            throw new PlatformNotSupportedException("Vulkan loader or hardware Vulkan physical device is unavailable.");

        VulkanEngine? engine = null;
        VisionGpuContext? ctx = null;
        try
        {
            engine = new VulkanEngine();
            engine.Initialize();
            ctx = new VisionGpuContext(VisionGpuBackend.Vulkan, engine.DeviceInfo, vulkanEngine: engine);
            ctx.LoadVulkanPipelines();
            return ctx;
        }
        catch (PlatformNotSupportedException)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw;
        }
        catch (Exception ex)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw new PlatformNotSupportedException($"Failed to initialize Vulkan Vision GPU context: {ex.Message}", ex);
        }
    }

    private static VisionGpuContext CreateDirect3D12()
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Direct3D 12 Compute is only supported on Windows.");

        return CreateDirect3D12Windows();
    }

    private static VisionGpuContext CreateMetal()
    {
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal GPU backend is only supported on macOS / Apple Silicon hardware.");

        return CreateMetalMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static VisionGpuContext CreateMetalMacOS()
    {
        IMetalRuntime runtime = MetalDriver.NativeRuntime;
        if (!runtime.IsAvailable)
            throw new PlatformNotSupportedException("Apple Metal runtime (Metal.framework) is unavailable.");

        IntPtr device = IntPtr.Zero;
        IntPtr commandQueue = IntPtr.Zero;
        VisionGpuContext? ctx = null;
        try
        {
            device = runtime.CreateDevice(0);
            if (device == IntPtr.Zero)
                throw new PlatformNotSupportedException("Metal failed to create default GPU device.");

            MetalDeviceProperties props = runtime.GetDeviceProperties(device);
            AppleSiliconFamilyInfo familyInfo = MetalDriver.ResolveAppleGpuFamily(
                props.Name,
                fam => runtime.SupportsFamily(device, fam));

            // Probe numeric MTLGPUFamily values (Apple11=1011, Metal3=5001, Metal4=5002)
            // without referencing post-2.0.0 enum member names so published NuGet builds pass.
            bool supportsApple11 = runtime.SupportsFamily(device, (MTLGPUFamily)1011);
            bool supportsMetal4 = runtime.SupportsFamily(device, (MTLGPUFamily)5002);
            bool supportsMetal3 = runtime.SupportsFamily(device, (MTLGPUFamily)5001);
            string metalTier = supportsMetal4 ? "Metal 4" : (supportsMetal3 ? "Metal 3" : "Metal");
            string archLabel = supportsApple11 && !familyInfo.Architecture.Contains("Apple11", StringComparison.Ordinal)
                ? $"{familyInfo.Generation} (Apple11, {metalTier})"
                : $"{familyInfo.Architecture} ({metalTier})";

            commandQueue = runtime.CreateCommandQueue(device);
            if (commandQueue == IntPtr.Zero)
                throw new PlatformNotSupportedException("Metal failed to create MTLCommandQueue.");

            var deviceInfo = new GpuDeviceInfo(
                DeviceName: string.IsNullOrWhiteSpace(props.Name) ? familyInfo.Generation : props.Name,
                DeviceType: GpuDeviceType.AppleSiliconMetal,
                Architecture: archLabel,
                ComputeUnitsOrSms: familyInfo.EstimatedGpuCores,
                TotalMemoryBytes: (long)props.RecommendedMaxWorkingSetSize,
                IsUnifiedMemory: props.HasUnifiedMemory,
                SupportsPersistentRingBuffer: false,
                SupportsIntegerDotProduct: false,
                PreferDeviceLocalStaging: false,
                WarpSize: 32);

            ctx = new VisionGpuContext(
                VisionGpuBackend.Metal,
                deviceInfo,
                metalRuntime: runtime,
                metalDevice: device,
                metalCommandQueue: commandQueue);
            device = IntPtr.Zero;
            commandQueue = IntPtr.Zero;

            ctx.CompileMetalKernelsMacOS();
            return ctx;
        }
        catch (PlatformNotSupportedException)
        {
            ctx?.Dispose();
            if (commandQueue != IntPtr.Zero) runtime.ReleaseObject(commandQueue);
            if (device != IntPtr.Zero) runtime.ReleaseObject(device);
            throw;
        }
        catch (Exception ex)
        {
            ctx?.Dispose();
            if (commandQueue != IntPtr.Zero) runtime.ReleaseObject(commandQueue);
            if (device != IntPtr.Zero) runtime.ReleaseObject(device);
            throw new PlatformNotSupportedException($"Failed to initialize Apple Metal Vision GPU context: {ex.Message}", ex);
        }
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static VisionGpuContext CreateDirect3D12Windows()
    {
        if (!DirectMlDriver.HasHardwareAdapter)
            throw new PlatformNotSupportedException("No hardware Direct3D 12 compute adapter found (software WARP is disallowed).");

        D3D12ComputeEngine? engine = null;
        VisionGpuContext? ctx = null;
        try
        {
            engine = new D3D12ComputeEngine();
            engine.Initialize();
            ctx = new VisionGpuContext(VisionGpuBackend.Direct3D12, engine.DeviceInfo, d3dEngine: engine);
            ctx.CompileD3D12ShadersWindows();
            return ctx;
        }
        catch (PlatformNotSupportedException)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw;
        }
        catch (Exception ex)
        {
            ctx?.Dispose();
            if (ctx is null) engine?.Dispose();
            throw new PlatformNotSupportedException($"Failed to initialize Direct3D 12 Vision GPU context: {ex.Message}", ex);
        }
    }

    private static byte[] LoadResourceBytes(string fileName)
    {
        using Stream? stream = typeof(VisionGpuContext).Assembly.GetManifestResourceStream(ResourcePrefix + fileName);
        if (stream is not null)
        {
            using var ms = new MemoryStream((int)stream.Length);
            stream.CopyTo(ms);
            return ms.ToArray();
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", fileName);
        if (File.Exists(diskPath))
            return File.ReadAllBytes(diskPath);

        throw new FileNotFoundException($"Missing GPU kernel resource '{fileName}'.", diskPath);
    }

    private void LoadCudaKernels()
    {
        CuDriver.Check(CuDriver.CtxSetCurrent(_cudaEngine!.ContextHandle), "cuCtxSetCurrent");
        byte[] rawPtx = LoadResourceBytes("glacier_vision_kernels.ptx");
        byte[] nullTerminatedPtx = new byte[rawPtx.Length + 1];
        rawPtx.CopyTo(nullTerminatedPtx, 0);

        fixed (byte* pPtx = nullTerminatedPtx)
        {
            CuDriver.Check(CuDriver.ModuleLoadData(out _cudaModule, pPtx), "cuModuleLoadData(vision_ptx)");
        }

        _cuFnRgb2Gray = GetCudaFunc("vision_rgb24_to_gray8");
        _cuFnPreprocess = GetCudaFunc("vision_fused_preprocess_nchw");
        _cuFnBlur = GetCudaFunc("vision_gaussian_blur_u8");
        _cuFnSobel = GetCudaFunc("vision_sobel_u8");
        _cuFnResize = GetCudaFunc("vision_resize_bilinear_u8");
        _cuFnMorph = GetCudaFunc("vision_box_morph_u8");
        _cuFnThreshold = GetCudaFunc("vision_binary_threshold_u8");
    }

    private IntPtr GetCudaFunc(string name)
    {
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fn, _cudaModule, name), $"cuModuleGetFunction({name})");
        return fn;
    }

    private void LoadHipKernels()
    {
        EnsureHipCurrent();
        byte[] hsaco = LoadResourceBytes("glacier_vision_kernels.hsaco");
        _hipModule = _hipEngine!.LoadModule(hsaco);

        _hipFnRgb2Gray = _hipEngine.GetFunction(_hipModule, "vision_rgb24_to_gray8");
        _hipFnPreprocess = _hipEngine.GetFunction(_hipModule, "vision_fused_preprocess_nchw");
        _hipFnBlur = _hipEngine.GetFunction(_hipModule, "vision_gaussian_blur_u8");
        _hipFnSobel = _hipEngine.GetFunction(_hipModule, "vision_sobel_u8");
        _hipFnResize = _hipEngine.GetFunction(_hipModule, "vision_resize_bilinear_u8");
        _hipFnMorph = _hipEngine.GetFunction(_hipModule, "vision_box_morph_u8");
        _hipFnThreshold = _hipEngine.GetFunction(_hipModule, "vision_binary_threshold_u8");
    }

    private void LoadVulkanPipelines()
    {
        VulkanEngine vk = _vulkanEngine!;
        _vkRgb2Gray = vk.CreateComputePipeline(LoadResourceBytes("vision_rgb24_to_gray8.spv"), 2, 16);
        _vkPreprocess = vk.CreateComputePipeline(LoadResourceBytes("vision_fused_preprocess_nchw.spv"), 2, 52);
        _vkSobel = vk.CreateComputePipeline(LoadResourceBytes("vision_sobel_u8.spv"), 2, 16);
        _vkBlur = vk.CreateComputePipeline(LoadResourceBytes("vision_gaussian_blur_u8.spv"), 2, 24);
        _vkResize = vk.CreateComputePipeline(LoadResourceBytes("vision_resize_bilinear_u8.spv"), 2, 24);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CompileD3D12ShadersWindows()
    {
        _d3dRgb2Gray = Compiler.Compile(HlslVisionShaders.Rgb24ToGray8, "CSMain", "vision_rgb2gray.hlsl", "cs_5_0").ToArray();
        _d3dPreprocess = Compiler.Compile(HlslVisionShaders.FusedPreprocessNchw, "CSMain", "vision_preprocess.hlsl", "cs_5_0").ToArray();
        _d3dSobel = Compiler.Compile(HlslVisionShaders.SobelU8, "CSMain", "vision_sobel.hlsl", "cs_5_0").ToArray();
        _d3dBlur = Compiler.Compile(HlslVisionShaders.GaussianBlurU8, "CSMain", "vision_blur.hlsl", "cs_5_0").ToArray();
        _d3dResize = Compiler.Compile(HlslVisionShaders.ResizeBilinearU8, "CSMain", "vision_resize.hlsl", "cs_5_0").ToArray();
        _d3dMorph = Compiler.Compile(HlslVisionShaders.BoxMorphU8, "CSMain", "vision_morph.hlsl", "cs_5_0").ToArray();
        _d3dThreshold = Compiler.Compile(HlslVisionShaders.BinaryThresholdU8, "CSMain", "vision_thresh.hlsl", "cs_5_0").ToArray();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CompileMetalKernelsMacOS()
    {
        IMetalRuntime runtime = _metalRuntime!;
        _metalLibrary = runtime.CompileLibrary(_metalDevice, MetalVisionShaders.CombinedLibrary, out string? libErr);
        if (_metalLibrary == IntPtr.Zero)
            throw new InvalidOperationException($"Metal MSL library compilation failed: {libErr ?? "unknown error"}");

        (_mtlPsoRgb2Gray, _mtlMaxThreadsRgb2Gray) = CreateMetalPipelineMacOS("vision_rgb24_to_gray8");
        (_mtlPsoResize, _mtlMaxThreadsResize) = CreateMetalPipelineMacOS("vision_resize_bilinear_u8");
        (_mtlPsoBlur, _mtlMaxThreadsBlur) = CreateMetalPipelineMacOS("vision_gaussian_blur_u8");
        (_mtlPsoSobel, _mtlMaxThreadsSobel) = CreateMetalPipelineMacOS("vision_sobel_u8");
        (_mtlPsoPreprocess, _mtlMaxThreadsPreprocess) = CreateMetalPipelineMacOS("vision_fused_preprocess_nchw");
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private (IntPtr Pso, nuint MaxThreads) CreateMetalPipelineMacOS(string functionName)
    {
        IMetalRuntime runtime = _metalRuntime!;
        IntPtr fn = runtime.GetFunction(_metalLibrary, functionName);
        if (fn == IntPtr.Zero)
            throw new InvalidOperationException($"Metal MSL kernel function '{functionName}' not found.");

        try
        {
            IntPtr pso = runtime.CreateComputePipelineState(_metalDevice, fn, out string? err);
            if (pso == IntPtr.Zero)
                throw new InvalidOperationException($"Metal pipeline state creation failed for '{functionName}': {err ?? "unknown error"}");

            nuint maxThreads = runtime.GetMaxTotalThreadsPerThreadgroup(pso);
            nuint execWidth = runtime.GetThreadExecutionWidth(pso);
            if (execWidth > 0)
                _mtlThreadExecutionWidth = (int)execWidth;

            return (pso, maxThreads);
        }
        finally
        {
            runtime.ReleaseObject(fn);
        }
    }

    internal void EnsureCudaCurrent()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        CuDriver.Check(CuDriver.CtxSetCurrent(_cudaEngine!.ContextHandle), "cuCtxSetCurrent");
    }

    internal void EnsureHipCurrent()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        HipDriver.Check(HipDriver.CtxSetCurrent(_hipEngine!.ContextHandle), "hipCtxSetCurrent");
    }

    internal IntPtr GetCudaKernel(VisionKernelId id) => id switch
    {
        VisionKernelId.Rgb24ToGray8 => _cuFnRgb2Gray,
        VisionKernelId.FusedPreprocessNchw => _cuFnPreprocess,
        VisionKernelId.GaussianBlurU8 => _cuFnBlur,
        VisionKernelId.SobelU8 => _cuFnSobel,
        VisionKernelId.ResizeBilinearU8 => _cuFnResize,
        VisionKernelId.BoxMorphU8 => _cuFnMorph,
        VisionKernelId.BinaryThresholdU8 => _cuFnThreshold,
        _ => throw new ArgumentOutOfRangeException(nameof(id))
    };

    internal IntPtr GetHipKernel(VisionKernelId id) => id switch
    {
        VisionKernelId.Rgb24ToGray8 => _hipFnRgb2Gray,
        VisionKernelId.FusedPreprocessNchw => _hipFnPreprocess,
        VisionKernelId.GaussianBlurU8 => _hipFnBlur,
        VisionKernelId.SobelU8 => _hipFnSobel,
        VisionKernelId.ResizeBilinearU8 => _hipFnResize,
        VisionKernelId.BoxMorphU8 => _hipFnMorph,
        VisionKernelId.BinaryThresholdU8 => _hipFnThreshold,
        _ => throw new ArgumentOutOfRangeException(nameof(id))
    };

    internal VulkanComputePipeline GetVulkanPipeline(VisionKernelId id) => id switch
    {
        VisionKernelId.Rgb24ToGray8 => _vkRgb2Gray!,
        VisionKernelId.FusedPreprocessNchw => _vkPreprocess!,
        VisionKernelId.GaussianBlurU8 => _vkBlur!,
        VisionKernelId.SobelU8 => _vkSobel!,
        VisionKernelId.ResizeBilinearU8 => _vkResize!,
        VisionKernelId.BoxMorphU8 or VisionKernelId.BinaryThresholdU8 => throw new NotSupportedException(
            $"Kernel '{id}' is supported on CUDA, AMD HIP, and Direct3D 12 backends, not yet in the Vulkan SPIR-V bundle."),
        _ => throw new ArgumentOutOfRangeException(nameof(id))
    };

    [SupportedOSPlatform("windows")]
    internal ReadOnlySpan<byte> GetD3D12ShaderBytecode(VisionKernelId id) => id switch
    {
        VisionKernelId.Rgb24ToGray8 => _d3dRgb2Gray,
        VisionKernelId.FusedPreprocessNchw => _d3dPreprocess,
        VisionKernelId.GaussianBlurU8 => _d3dBlur,
        VisionKernelId.SobelU8 => _d3dSobel,
        VisionKernelId.ResizeBilinearU8 => _d3dResize,
        VisionKernelId.BoxMorphU8 => _d3dMorph,
        VisionKernelId.BinaryThresholdU8 => _d3dThreshold,
        _ => throw new ArgumentOutOfRangeException(nameof(id))
    };

    internal IntPtr GetMetalPipeline(VisionKernelId id, out nuint maxThreads)
    {
        switch (id)
        {
            case VisionKernelId.Rgb24ToGray8:
                maxThreads = _mtlMaxThreadsRgb2Gray;
                return _mtlPsoRgb2Gray;
            case VisionKernelId.ResizeBilinearU8:
                maxThreads = _mtlMaxThreadsResize;
                return _mtlPsoResize;
            case VisionKernelId.GaussianBlurU8:
                maxThreads = _mtlMaxThreadsBlur;
                return _mtlPsoBlur;
            case VisionKernelId.SobelU8:
                maxThreads = _mtlMaxThreadsSobel;
                return _mtlPsoSobel;
            case VisionKernelId.FusedPreprocessNchw:
                maxThreads = _mtlMaxThreadsPreprocess;
                return _mtlPsoPreprocess;
            case VisionKernelId.BoxMorphU8:
            case VisionKernelId.BinaryThresholdU8:
                throw new NotSupportedException(
                    $"Kernel '{id}' is supported on CUDA, AMD HIP, and Direct3D 12 backends, not yet in the Apple Metal MSL bundle.");
            default:
                throw new ArgumentOutOfRangeException(nameof(id));
        }
    }

    /// <summary>Blocks until all queued GPU work on the active device completes.</summary>
    public void Synchronize()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        switch (_backend)
        {
            case VisionGpuBackend.Cuda:
                EnsureCudaCurrent();
                CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "cuStreamSynchronize");
                break;
            case VisionGpuBackend.Hip:
                _hipEngine!.Synchronize();
                break;
            case VisionGpuBackend.Vulkan:
                _vulkanEngine!.Synchronize();
                break;
            case VisionGpuBackend.Direct3D12:
                _d3dEngine!.Synchronize();
                break;
            case VisionGpuBackend.Metal:
                // Metal vision dispatches wait until command buffer completion before returning.
                break;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try
        {
            if (_cudaEngine is not null)
            {
                if (_cudaModule != IntPtr.Zero)
                {
                    CuDriver.CtxSetCurrent(_cudaEngine.ContextHandle);
                    CuDriver.ModuleUnload(_cudaModule);
                    _cudaModule = IntPtr.Zero;
                }
                _cudaEngine.Dispose();
                _cudaEngine = null;
            }

            if (_hipEngine is not null)
            {
                if (_hipModule != IntPtr.Zero)
                {
                    _hipEngine.UnloadModule(_hipModule);
                    _hipModule = IntPtr.Zero;
                }
                _hipEngine.Dispose();
                _hipEngine = null;
            }

            if (_vulkanEngine is not null)
            {
                _vkRgb2Gray?.Dispose();
                _vkPreprocess?.Dispose();
                _vkSobel?.Dispose();
                _vkBlur?.Dispose();
                _vkResize?.Dispose();
                _vulkanEngine.Dispose();
                _vulkanEngine = null;
            }

            if (_d3dEngine is not null)
            {
                _d3dEngine.Dispose();
                _d3dEngine = null;
            }

            if (_metalRuntime is not null && OperatingSystem.IsMacOS())
            {
                DisposeMetalMacOS();
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"[VisionGpuContext] Dispose warning: {ex.Message}");
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeMetalMacOS()
    {
        IMetalRuntime runtime = _metalRuntime!;
        ReleaseIfNonZero(runtime, ref _mtlPsoRgb2Gray);
        ReleaseIfNonZero(runtime, ref _mtlPsoResize);
        ReleaseIfNonZero(runtime, ref _mtlPsoBlur);
        ReleaseIfNonZero(runtime, ref _mtlPsoSobel);
        ReleaseIfNonZero(runtime, ref _mtlPsoPreprocess);
        ReleaseIfNonZero(runtime, ref _metalLibrary);
        ReleaseIfNonZero(runtime, ref _metalCommandQueue);
        ReleaseIfNonZero(runtime, ref _metalDevice);
        _metalRuntime = null;
    }

    private static void ReleaseIfNonZero(IMetalRuntime runtime, ref IntPtr handle)
    {
        if (handle != IntPtr.Zero)
        {
            runtime.ReleaseObject(handle);
            handle = IntPtr.Zero;
        }
    }
}

internal enum VisionKernelId
{
    Rgb24ToGray8,
    FusedPreprocessNchw,
    GaussianBlurU8,
    SobelU8,
    ResizeBilinearU8,
    BoxMorphU8,
    BinaryThresholdU8
}

internal static class HlslVisionShaders
{
    public const string Rgb24ToGray8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int width; int height; int srcStrideBytes; int dstStrideBytes; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0 = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0 >= width || y >= height) return;
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0 + k;
                if (x < width) {
                    uint off = uint(y) * uint(srcStrideBytes) + uint(x) * 3u;
                    uint r = ReadByte(off);
                    uint g = ReadByte(off + 1u);
                    uint b = ReadByte(off + 2u);
                    uint lum = (77u * r + 150u * g + 29u * b + 128u) >> 8u;
                    packed |= (lum << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0), packed);
        }
        """;

    public const string FusedPreprocessNchw = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) {
            int srcW; int srcH; int srcStrideBytes; int dstW;
            int dstH; float scale; float meanR; float meanG;
            float meanB; float invStdR; float invStdG; float invStdB;
            int swapRB;
        };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }
        int ClampEdge(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x = int(dtid.x);
            int y = int(dtid.y);
            if (x >= dstW || y >= dstH) return;

            float fx = (float(x) + 0.5f) * (float(srcW) / float(dstW)) - 0.5f;
            float fy = (float(y) + 0.5f) * (float(srcH) / float(dstH)) - 0.5f;
            int x0 = ClampEdge(int(floor(fx)), srcW);
            int y0 = ClampEdge(int(floor(fy)), srcH);
            int x1 = x0 + 1 < srcW ? x0 + 1 : x0;
            int y1 = y0 + 1 < srcH ? y0 + 1 : y0;
            float wx = saturate(fx - float(x0));
            float wy = saturate(fy - float(y0));
            float w00 = (1.0f - wx) * (1.0f - wy);
            float w10 = wx * (1.0f - wy);
            float w01 = (1.0f - wx) * wy;
            float w11 = wx * wy;

            uint o00 = uint(y0) * uint(srcStrideBytes) + uint(x0) * 3u;
            uint o10 = uint(y0) * uint(srcStrideBytes) + uint(x1) * 3u;
            uint o01 = uint(y1) * uint(srcStrideBytes) + uint(x0) * 3u;
            uint o11 = uint(y1) * uint(srcStrideBytes) + uint(x1) * 3u;

            float r = (w00 * float(ReadByte(o00)) + w10 * float(ReadByte(o10)) + w01 * float(ReadByte(o01)) + w11 * float(ReadByte(o11))) * scale;
            float g = (w00 * float(ReadByte(o00 + 1u)) + w10 * float(ReadByte(o10 + 1u)) + w01 * float(ReadByte(o01 + 1u)) + w11 * float(ReadByte(o11 + 1u))) * scale;
            float b = (w00 * float(ReadByte(o00 + 2u)) + w10 * float(ReadByte(o10 + 2u)) + w01 * float(ReadByte(o01 + 2u)) + w11 * float(ReadByte(o11 + 2u))) * scale;

            float c0 = swapRB != 0 ? b : r;
            float c1 = g;
            float c2 = swapRB != 0 ? r : b;
            uint plane = uint(dstW) * uint(dstH);
            uint idx = uint(y) * uint(dstW) + uint(x);
            DstBuf.Store(idx * 4u, asuint((c0 - meanR) * invStdR));
            DstBuf.Store((plane + idx) * 4u, asuint((c1 - meanG) * invStdG));
            DstBuf.Store((2u * plane + idx) * 4u, asuint((c2 - meanB) * invStdB));
        }
        """;

    public const string SobelU8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int width; int height; int srcStrideBytes; int dstStrideBytes; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }
        int ClampEdge(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0 = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0 >= width || y >= height) return;
            int ym = ClampEdge(y - 1, height);
            int yp = ClampEdge(y + 1, height);
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0 + k;
                if (x < width) {
                    int xm = ClampEdge(x - 1, width);
                    int xp = ClampEdge(x + 1, width);
                    float r0m = float(ReadByte(uint(ym) * uint(srcStrideBytes) + uint(xm)));
                    float r0c = float(ReadByte(uint(ym) * uint(srcStrideBytes) + uint(x)));
                    float r0p = float(ReadByte(uint(ym) * uint(srcStrideBytes) + uint(xp)));
                    float r1m = float(ReadByte(uint(y) * uint(srcStrideBytes) + uint(xm)));
                    float r1p = float(ReadByte(uint(y) * uint(srcStrideBytes) + uint(xp)));
                    float r2m = float(ReadByte(uint(yp) * uint(srcStrideBytes) + uint(xm)));
                    float r2c = float(ReadByte(uint(yp) * uint(srcStrideBytes) + uint(x)));
                    float r2p = float(ReadByte(uint(yp) * uint(srcStrideBytes) + uint(xp)));
                    float gx = -r0m + r0p - 2.0f * r1m + 2.0f * r1p - r2m + r2p;
                    float gy = -r0m - 2.0f * r0c - r0p + r2m + 2.0f * r2c + r2p;
                    uint mag = min(255u, uint(sqrt(gx * gx + gy * gy) + 0.5f));
                    packed |= (mag << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0), packed);
        }
        """;

    public const string GaussianBlurU8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int width; int height; int srcStrideBytes; int dstStrideBytes; int radius; float invTwoSigmaSq; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }
        int ClampEdge(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0 = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0 >= width || y >= height) return;
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0 + k;
                if (x < width) {
                    float wSum = 0.0f;
                    float vSum = 0.0f;
                    for (int dy = -radius; dy <= radius; dy++) {
                        int sy = ClampEdge(y + dy, height);
                        float wy = exp(-float(dy * dy) * invTwoSigmaSq);
                        for (int dx = -radius; dx <= radius; dx++) {
                            int sx = ClampEdge(x + dx, width);
                            float w = wy * exp(-float(dx * dx) * invTwoSigmaSq);
                            wSum += w;
                            vSum += w * float(ReadByte(uint(sy) * uint(srcStrideBytes) + uint(sx)));
                        }
                    }
                    uint v = min(255u, uint(vSum / max(wSum, 1e-6f) + 0.5f));
                    packed |= (v << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0), packed);
        }
        """;

    public const string ResizeBilinearU8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int srcW; int srcH; int srcStrideBytes; int dstW; int dstH; int dstStrideBytes; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }
        int ClampEdge(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0Base = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0Base >= dstW || y >= dstH) return;
            float fy = (float(y) + 0.5f) * (float(srcH) / float(dstH)) - 0.5f;
            int y0 = ClampEdge(int(floor(fy)), srcH);
            int y1 = y0 + 1 < srcH ? y0 + 1 : y0;
            float wy = saturate(fy - float(y0));
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0Base + k;
                if (x < dstW) {
                    float fx = (float(x) + 0.5f) * (float(srcW) / float(dstW)) - 0.5f;
                    int x0 = ClampEdge(int(floor(fx)), srcW);
                    int x1 = x0 + 1 < srcW ? x0 + 1 : x0;
                    float wx = saturate(fx - float(x0));
                    float p00 = float(ReadByte(uint(y0) * uint(srcStrideBytes) + uint(x0)));
                    float p10 = float(ReadByte(uint(y0) * uint(srcStrideBytes) + uint(x1)));
                    float p01 = float(ReadByte(uint(y1) * uint(srcStrideBytes) + uint(x0)));
                    float p11 = float(ReadByte(uint(y1) * uint(srcStrideBytes) + uint(x1)));
                    float val = (1.0f - wx) * (1.0f - wy) * p00 + wx * (1.0f - wy) * p10 + (1.0f - wx) * wy * p01 + wx * wy * p11;
                    uint q = min(255u, uint(val + 0.5f));
                    packed |= (q << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0Base), packed);
        }
        """;

    public const string BoxMorphU8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int width; int height; int srcStrideBytes; int dstStrideBytes; int radius; int isDilate; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }
        int ClampEdge(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0 = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0 >= width || y >= height) return;
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0 + k;
                if (x < width) {
                    uint best = isDilate != 0 ? 0u : 255u;
                    for (int dy = -radius; dy <= radius; dy++) {
                        int sy = ClampEdge(y + dy, height);
                        for (int dx = -radius; dx <= radius; dx++) {
                            int sx = ClampEdge(x + dx, width);
                            uint v = ReadByte(uint(sy) * uint(srcStrideBytes) + uint(sx));
                            best = isDilate != 0 ? max(best, v) : min(best, v);
                        }
                    }
                    packed |= (best << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0), packed);
        }
        """;

    public const string BinaryThresholdU8 = """
        RWByteAddressBuffer SrcBuf : register(u0);
        RWByteAddressBuffer DstBuf : register(u1);
        cbuffer Params : register(b0) { int width; int height; int srcStrideBytes; int dstStrideBytes; uint threshold; uint hiVal; uint loVal; };

        uint ReadByte(uint byteIdx) {
            return (SrcBuf.Load(byteIdx & ~3u) >> ((byteIdx & 3u) * 8u)) & 0xFFu;
        }

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            int x0 = int(dtid.x * 4u);
            int y = int(dtid.y);
            if (x0 >= width || y >= height) return;
            uint packed = 0u;
            for (int k = 0; k < 4; k++) {
                int x = x0 + k;
                if (x < width) {
                    uint v = ReadByte(uint(y) * uint(srcStrideBytes) + uint(x));
                    uint outV = v > threshold ? hiVal : loVal;
                    packed |= ((outV & 0xFFu) << (uint(k) * 8u));
                }
            }
            DstBuf.Store(uint(y) * uint(dstStrideBytes) + uint(x0), packed);
        }
        """;
}
