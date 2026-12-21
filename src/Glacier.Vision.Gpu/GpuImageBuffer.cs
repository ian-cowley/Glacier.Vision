using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;
using Glacier.Vision.Core;
using Vortice.Direct3D12;

namespace Glacier.Vision.Gpu;

/// <summary>
/// Device-resident 2D image or planar tensor buffer allocated directly in hardware GPU VRAM or Apple Silicon UMA
/// (CUDA <c>CUdeviceptr</c>, AMD HIP <c>hipDeviceptr_t</c>, Vulkan <c>VkBuffer</c>, D3D12 <c>ID3D12Resource</c>, or Metal <c>MTLBuffer</c>)
/// with zero-copy <see cref="DeviceResidentTensor{T}"/> interop.
/// </summary>
public sealed unsafe class GpuImageBuffer<T> : IDisposable where T : unmanaged
{
    private readonly VisionGpuContext _context;
    private IntPtr _devicePtr;
    private VulkanDeviceBuffer? _vulkanBuffer;
    private ID3D12Resource? _d3dResource;
    private IntPtr _metalBuffer;
    private int _disposed;

    /// <summary>Owning GPU compute context.</summary>
    public VisionGpuContext Context => _context;

    /// <summary>Image width in pixels (or tensor inner width).</summary>
    public int Width { get; }

    /// <summary>Image height in pixels (or tensor height).</summary>
    public int Height { get; }

    /// <summary>Row stride in <typeparamref name="T"/> elements (64-byte aligned for 2D images).</summary>
    public int Stride { get; }

    /// <summary>Row stride in bytes.</summary>
    public int StrideBytes { get; }

    /// <summary>Total allocated elements.</summary>
    public int ElementCount { get; }

    /// <summary>Total allocated VRAM size in bytes.</summary>
    public nuint SizeInBytes { get; }

    /// <summary>Logical pixel format.</summary>
    public PixelFormat PixelFormat { get; }

    /// <summary>Indicates whether this GPU buffer has been disposed.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    internal IntPtr NativeDevicePointer => _devicePtr;
    internal VulkanDeviceBuffer? VulkanBuffer => _vulkanBuffer;
    internal ID3D12Resource? D3D12Resource => _d3dResource;
    internal IntPtr MetalBufferHandle => _metalBuffer;

    private GpuImageBuffer(
        VisionGpuContext context,
        int width,
        int height,
        int stride,
        int elementCount,
        PixelFormat pixelFormat)
    {
        ArgumentNullException.ThrowIfNull(context);
        ObjectDisposedException.ThrowIf(context.IsDisposed, context);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(elementCount);

        _context = context;
        Width = width;
        Height = height;
        Stride = stride;
        int elemSize = Unsafe.SizeOf<T>();
        StrideBytes = checked(stride * elemSize);
        ElementCount = elementCount;
        // Pad allocation to a multiple of 64 bytes so dword-packed Vulkan/D3D12 shaders never overrun.
        nuint rawBytes = checked((nuint)elementCount * (nuint)elemSize);
        SizeInBytes = (rawBytes + 63) & ~(nuint)63;
        PixelFormat = pixelFormat;

        AllocateBackingMemory();
    }

    /// <summary>
    /// Allocates a 64-byte row-aligned 2D image buffer in GPU VRAM matching <see cref="ImageBuffer{T}"/> layout.
    /// </summary>
    public static GpuImageBuffer<T> AllocateImage(
        VisionGpuContext context,
        int width,
        int height,
        PixelFormat? pixelFormat = null)
    {
        int stride = ComputeAlignedStride(width, Unsafe.SizeOf<T>(), 64);
        int elements = checked(stride * height);
        PixelFormat fmt = pixelFormat ?? InferPixelFormat();
        return new GpuImageBuffer<T>(context, width, height, stride, elements, fmt);
    }

    /// <summary>
    /// Allocates a contiguous flat tensor buffer in GPU VRAM (e.g., NCHW <c>[1, 3, H, W]</c>).
    /// </summary>
    public static GpuImageBuffer<T> AllocateTensorBuffer(
        VisionGpuContext context,
        int width,
        int height,
        int channels,
        PixelFormat pixelFormat = PixelFormat.Float32)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        int elements = checked(width * height * channels);
        return new GpuImageBuffer<T>(context, width, height, width, elements, pixelFormat);
    }

    /// <summary>
    /// Allocates a GPU buffer and immediately uploads a host <see cref="ImageBuffer{T}"/> into VRAM.
    /// </summary>
    public static GpuImageBuffer<T> FromHostImage(VisionGpuContext context, ImageBuffer<T> source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var gpuBuf = AllocateImage(context, source.Width, source.Height);
        try
        {
            gpuBuf.Upload(source);
            return gpuBuf;
        }
        catch
        {
            gpuBuf.Dispose();
            throw;
        }
    }

    private void AllocateBackingMemory()
    {
        ulong allocBytes = Math.Max(64UL, (ulong)SizeInBytes);
        switch (_context.Backend)
        {
            case VisionGpuBackend.Cuda:
                _context.EnsureCudaCurrent();
                CuDriver.Check(CuDriver.MemAlloc(out _devicePtr, (nuint)allocBytes), "cuMemAlloc");
                break;

            case VisionGpuBackend.Hip:
                _context.EnsureHipCurrent();
                HipDriver.Check(HipDriver.Malloc(out _devicePtr, (nuint)allocBytes), "hipMalloc");
                break;

            case VisionGpuBackend.Vulkan:
                _vulkanBuffer = _context.VulkanEngine!.AllocateDeviceBuffer(allocBytes);
                _devicePtr = _vulkanBuffer.BufferHandle;
                break;

            case VisionGpuBackend.Direct3D12:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 is only supported on Windows.");
                AllocateD3D12Windows(allocBytes);
                break;

            case VisionGpuBackend.Metal:
                if (!OperatingSystem.IsMacOS())
                    throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
                AllocateMetalMacOS(allocBytes);
                break;

            default:
                throw new PlatformNotSupportedException($"Unsupported GPU backend '{_context.Backend}'.");
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void AllocateMetalMacOS(ulong allocBytes)
    {
        IMetalRuntime runtime = _context.MetalRuntime!;
        _metalBuffer = runtime.CreateSharedBuffer(_context.MetalDevice, (nuint)allocBytes);
        if (_metalBuffer == IntPtr.Zero)
            throw new OutOfMemoryException($"Metal newBufferWithLength:{allocBytes} failed.");
        _devicePtr = runtime.GetBufferContents(_metalBuffer);
        if (_devicePtr == IntPtr.Zero)
        {
            runtime.ReleaseObject(_metalBuffer);
            _metalBuffer = IntPtr.Zero;
            throw new InvalidOperationException("Metal MTLBuffer.contents returned null for StorageModeShared buffer.");
        }
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void AllocateD3D12Windows(ulong allocBytes)
    {
        _d3dResource = _context.D3D12Engine!.AllocateDeviceBuffer(allocBytes);
        _devicePtr = _d3dResource.NativePointer;
    }

    /// <summary>Uploads a host <see cref="ImageBuffer{T}"/> to this GPU buffer.</summary>
    public void Upload(ImageBuffer<T> source)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentNullException.ThrowIfNull(source);
        if (source.Width != Width || source.Height != Height)
            throw new ArgumentException($"Host image ({source.Width}x{source.Height}) does not match GPU buffer ({Width}x{Height}).", nameof(source));

        if (source.Stride == Stride)
        {
            UploadRawBytes(source.AsByteSpan());
            return;
        }

        // Pack into matching stride if caller used non-default alignment.
        byte[]? rented = ArrayPool<byte>.Shared.Rent((int)SizeInBytes);
        try
        {
            Span<byte> staging = rented.AsSpan(0, (int)SizeInBytes);
            staging.Clear();
            var srcView = source.AsReadOnlyView();
            int elemSize = Unsafe.SizeOf<T>();
            int rowBytes = Width * elemSize;
            for (int y = 0; y < Height; y++)
            {
                MemoryMarshal.AsBytes(srcView.GetRow(y)).CopyTo(staging.Slice(y * StrideBytes, rowBytes));
            }
            UploadRawBytes(staging);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    /// <summary>Uploads raw unmanaged elements to the beginning of this GPU buffer.</summary>
    public void UploadRawBytes(ReadOnlySpan<byte> bytes)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((nuint)bytes.Length > SizeInBytes)
            throw new ArgumentException("Upload payload exceeds allocated GPU buffer size.", nameof(bytes));
        if (bytes.IsEmpty)
            return;

        switch (_context.Backend)
        {
            case VisionGpuBackend.Cuda:
                _context.EnsureCudaCurrent();
                fixed (byte* p = bytes)
                    CuDriver.Check(CuDriver.MemcpyHtoD(_devicePtr, (IntPtr)p, (nuint)bytes.Length), "cuMemcpyHtoD");
                break;

            case VisionGpuBackend.Hip:
                _context.EnsureHipCurrent();
                fixed (byte* p = bytes)
                    HipDriver.Check(HipDriver.MemcpyHtoD(_devicePtr, (IntPtr)p, (nuint)bytes.Length), "hipMemcpyHtoD");
                break;

            case VisionGpuBackend.Vulkan:
                _vulkanBuffer!.Upload(bytes);
                break;

            case VisionGpuBackend.Direct3D12:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 is only supported on Windows.");
                UploadD3D12Windows(bytes);
                break;

            case VisionGpuBackend.Metal:
                // Zero-copy Apple Silicon UMA (MTLResourceStorageModeShared).
                fixed (byte* p = bytes)
                    Buffer.MemoryCopy(p, (void*)_devicePtr, (long)SizeInBytes, bytes.Length);
                break;
        }
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void UploadD3D12Windows(ReadOnlySpan<byte> bytes)
    {
        if ((bytes.Length & 3) == 0)
        {
            _context.D3D12Engine!.UploadBuffer(_d3dResource!, MemoryMarshal.Cast<byte, uint>(bytes));
            return;
        }

        int dwords = (bytes.Length + 3) >> 2;
        uint[] tmp = ArrayPool<uint>.Shared.Rent(dwords);
        try
        {
            tmp.AsSpan(0, dwords).Clear();
            bytes.CopyTo(MemoryMarshal.AsBytes(tmp.AsSpan(0, dwords)));
            _context.D3D12Engine!.UploadBuffer<uint>(_d3dResource!, tmp.AsSpan(0, dwords));
        }
        finally
        {
            ArrayPool<uint>.Shared.Return(tmp);
        }
    }

    /// <summary>Downloads VRAM contents into an existing host <see cref="ImageBuffer{T}"/>.</summary>
    public void DownloadTo(ImageBuffer<T> destination)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        if (destination.Width != Width || destination.Height != Height)
            throw new ArgumentException($"Destination image ({destination.Width}x{destination.Height}) does not match GPU buffer ({Width}x{Height}).", nameof(destination));

        if (destination.Stride == Stride)
        {
            DownloadRawBytes(destination.AsByteSpan());
            return;
        }

        byte[]? rented = ArrayPool<byte>.Shared.Rent((int)SizeInBytes);
        try
        {
            Span<byte> staging = rented.AsSpan(0, (int)SizeInBytes);
            DownloadRawBytes(staging);
            var dstView = destination.AsView();
            int rowBytes = Width * Unsafe.SizeOf<T>();
            for (int y = 0; y < Height; y++)
            {
                MemoryMarshal.Cast<byte, T>(staging.Slice(y * StrideBytes, rowBytes)).CopyTo(dstView.GetRow(y));
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    /// <summary>Downloads VRAM contents into a newly allocated host <see cref="ImageBuffer{T}"/>.</summary>
    public ImageBuffer<T> ToHostImage()
    {
        var host = new ImageBuffer<T>(Width, Height);
        DownloadTo(host);
        return host;
    }

    /// <summary>Downloads raw bytes from VRAM into <paramref name="destination"/>.</summary>
    public void DownloadRawBytes(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((nuint)destination.Length > SizeInBytes)
            throw new ArgumentException("Download span exceeds allocated GPU buffer size.", nameof(destination));
        if (destination.IsEmpty)
            return;

        switch (_context.Backend)
        {
            case VisionGpuBackend.Cuda:
                _context.EnsureCudaCurrent();
                fixed (byte* p = destination)
                    CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)p, _devicePtr, (nuint)destination.Length), "cuMemcpyDtoH");
                break;

            case VisionGpuBackend.Hip:
                _context.EnsureHipCurrent();
                fixed (byte* p = destination)
                    HipDriver.Check(HipDriver.MemcpyDtoH((IntPtr)p, _devicePtr, (nuint)destination.Length), "hipMemcpyDtoH");
                break;

            case VisionGpuBackend.Vulkan:
                _vulkanBuffer!.Download(destination);
                break;

            case VisionGpuBackend.Direct3D12:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 is only supported on Windows.");
                DownloadD3D12Windows(destination);
                break;

            case VisionGpuBackend.Metal:
                // Zero-copy Apple Silicon UMA (MTLResourceStorageModeShared).
                fixed (byte* p = destination)
                    Buffer.MemoryCopy((void*)_devicePtr, p, destination.Length, destination.Length);
                break;
        }
    }

    /// <summary>Downloads elements from VRAM into a typed host span.</summary>
    public void DownloadElements(Span<T> destination)
    {
        DownloadRawBytes(MemoryMarshal.AsBytes(destination));
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DownloadD3D12Windows(Span<byte> destination)
    {
        if ((destination.Length & 3) == 0)
        {
            _context.D3D12Engine!.DownloadBuffer(_d3dResource!, MemoryMarshal.Cast<byte, uint>(destination));
            return;
        }

        int dwords = (destination.Length + 3) >> 2;
        uint[] tmp = ArrayPool<uint>.Shared.Rent(dwords);
        try
        {
            _context.D3D12Engine!.DownloadBuffer(_d3dResource!, tmp.AsSpan(0, dwords));
            MemoryMarshal.AsBytes(tmp.AsSpan(0, dwords)).Slice(0, destination.Length).CopyTo(destination);
        }
        finally
        {
            ArrayPool<uint>.Shared.Return(tmp);
        }
    }

    /// <summary>
    /// Creates a non-owning zero-copy <see cref="DeviceResidentTensor{T}"/> view over this GPU VRAM buffer
    /// for seamless interop with <c>Glacier.Tensor</c> without PCIe staging copies.
    /// The underlying VRAM remains owned by this <see cref="GpuImageBuffer{T}"/>.
    /// </summary>
    public DeviceResidentTensor<T> AsDeviceTensor(params ReadOnlySpan<int> shape)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        Shape8 sh = shape.IsEmpty
            ? new Shape8([1, Height, Stride])
            : new Shape8(shape);

        if (sh.ElementCount > ElementCount)
            throw new ArgumentException($"Requested tensor shape ({sh.ElementCount} elements) exceeds GPU buffer capacity ({ElementCount}).", nameof(shape));

        ulong gva = _context.Backend switch
        {
            VisionGpuBackend.Cuda or VisionGpuBackend.Hip or VisionGpuBackend.Metal => (ulong)_devicePtr,
            VisionGpuBackend.Direct3D12 => OperatingSystem.IsWindows() ? GetD3D12GvaWindows() : 0UL,
            _ => 0UL
        };

        var gpuBuf = new GpuBuffer<T>(
            _devicePtr,
            gva,
            ElementCount,
            _context.DeviceInfo.DeviceType,
            freeAction: null,
            underlyingResource: null);

        return new DeviceResidentTensor<T>(gpuBuf, in sh);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private ulong GetD3D12GvaWindows() => _d3dResource?.GPUVirtualAddress ?? 0UL;

    private static int ComputeAlignedStride(int width, int elemSize, int alignmentBytes)
    {
        int a = alignmentBytes;
        int b = elemSize;
        while (b != 0)
        {
            int t = a % b;
            a = b;
            b = t;
        }
        int alignElems = Math.Max(1, alignmentBytes / Math.Max(1, a));
        return ((width + alignElems - 1) / alignElems) * alignElems;
    }

    private static PixelFormat InferPixelFormat()
    {
        if (typeof(T) == typeof(Gray8)) return PixelFormat.Gray8;
        if (typeof(T) == typeof(Rgb24)) return PixelFormat.Rgb24;
        if (typeof(T) == typeof(Rgba32)) return PixelFormat.Rgba32;
        if (typeof(T) == typeof(Bgr24)) return PixelFormat.Bgr24;
        if (typeof(T) == typeof(Bgra32)) return PixelFormat.Bgra32;
        if (typeof(T) == typeof(Gray16)) return PixelFormat.Gray16;
        if (typeof(T) == typeof(Float32) || typeof(T) == typeof(float)) return PixelFormat.Float32;
        return PixelFormat.Gray8;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try
        {
            if (_context.IsDisposed)
                return;

            switch (_context.Backend)
            {
                case VisionGpuBackend.Cuda:
                    if (_devicePtr != IntPtr.Zero)
                    {
                        CuDriver.CtxSetCurrent(_context.CudaEngine!.ContextHandle);
                        CuDriver.MemFree(_devicePtr);
                        _devicePtr = IntPtr.Zero;
                    }
                    break;

                case VisionGpuBackend.Hip:
                    if (_devicePtr != IntPtr.Zero)
                    {
                        HipDriver.CtxSetCurrent(_context.HipEngine!.ContextHandle);
                        HipDriver.Free(_devicePtr);
                        _devicePtr = IntPtr.Zero;
                    }
                    break;

                case VisionGpuBackend.Vulkan:
                    _vulkanBuffer?.Dispose();
                    _vulkanBuffer = null;
                    _devicePtr = IntPtr.Zero;
                    break;

                case VisionGpuBackend.Direct3D12:
                    if (OperatingSystem.IsWindows())
                        DisposeD3D12Windows();
                    break;

                case VisionGpuBackend.Metal:
                    if (OperatingSystem.IsMacOS())
                        DisposeMetalMacOS();
                    break;
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"[GpuImageBuffer] Dispose warning: {ex.Message}");
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeMetalMacOS()
    {
        if (_metalBuffer != IntPtr.Zero)
        {
            _context.MetalRuntime!.ReleaseObject(_metalBuffer);
            _metalBuffer = IntPtr.Zero;
        }
        _devicePtr = IntPtr.Zero;
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeD3D12Windows()
    {
        _d3dResource?.Dispose();
        _d3dResource = null;
        _devicePtr = IntPtr.Zero;
    }
}
