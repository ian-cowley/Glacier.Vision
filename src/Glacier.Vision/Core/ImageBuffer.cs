using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Vision.Core;

/// <summary>
/// Supported pixel storage formats in <see cref="ImageBuffer{T}"/>.
/// </summary>
public enum PixelFormat : byte
{
    Gray8 = 0,
    Rgb24 = 1,
    Rgba32 = 2,
    Float32 = 3,
    Bgr24 = 4,
    Bgra32 = 5,
    Gray16 = 6,
    Float16 = 7,
    Int32 = 8,
    Nv12 = 9
}

/// <summary>
/// 8-bit unsigned grayscale pixel.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 1)]
public readonly record struct Gray8(byte Value)
{
    public static readonly Gray8 Black = new(0);
    public static readonly Gray8 White = new(255);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator byte(Gray8 pixel) => pixel.Value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator Gray8(byte value) => new(value);
}

/// <summary>
/// 16-bit unsigned grayscale/depth pixel.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 2)]
public readonly record struct Gray16(ushort Value)
{
    public static readonly Gray16 Zero = new(0);
    public static readonly Gray16 Max = new(ushort.MaxValue);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator ushort(Gray16 pixel) => pixel.Value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator Gray16(ushort value) => new(value);
}

/// <summary>
/// 24-bit RGB pixel (3 bytes: Red, Green, Blue).
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1, Size = 3)]
public readonly record struct Rgb24(byte R, byte G, byte B)
{
    public static readonly Rgb24 Black = new(0, 0, 0);
    public static readonly Rgb24 White = new(255, 255, 255);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Rgba32 ToRgba32(byte alpha = 255) => new(R, G, B, alpha);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Bgr24 ToBgr24() => new(B, G, R);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Gray8 ToGray8() => new((byte)((77 * R + 150 * G + 29 * B + 128) >> 8));
}

/// <summary>
/// 24-bit BGR pixel (3 bytes: Blue, Green, Red — native OpenCV/FFmpeg/DirectShow layout).
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1, Size = 3)]
public readonly record struct Bgr24(byte B, byte G, byte R)
{
    public static readonly Bgr24 Black = new(0, 0, 0);
    public static readonly Bgr24 White = new(255, 255, 255);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Rgb24 ToRgb24() => new(R, G, B);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Bgra32 ToBgra32(byte alpha = 255) => new(B, G, R, alpha);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Gray8 ToGray8() => new((byte)((77 * R + 150 * G + 29 * B + 128) >> 8));
}

/// <summary>
/// 32-bit RGBA pixel (4 bytes: Red, Green, Blue, Alpha).
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 4)]
public readonly record struct Rgba32(byte R, byte G, byte B, byte A = 255)
{
    public static readonly Rgba32 Transparent = new(0, 0, 0, 0);
    public static readonly Rgba32 Black = new(0, 0, 0, 255);
    public static readonly Rgba32 White = new(255, 255, 255, 255);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Rgb24 ToRgb24() => new(R, G, B);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Bgra32 ToBgra32() => new(B, G, R, A);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Gray8 ToGray8() => new((byte)((77 * R + 150 * G + 29 * B + 128) >> 8));
}

/// <summary>
/// 32-bit BGRA pixel (4 bytes: Blue, Green, Red, Alpha — native DXGI/D3D12/Windows imaging layout).
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 4)]
public readonly record struct Bgra32(byte B, byte G, byte R, byte A = 255)
{
    public static readonly Bgra32 Transparent = new(0, 0, 0, 0);
    public static readonly Bgra32 Black = new(0, 0, 0, 255);
    public static readonly Bgra32 White = new(255, 255, 255, 255);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Rgba32 ToRgba32() => new(R, G, B, A);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Rgb24 ToRgb24() => new(R, G, B);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Gray8 ToGray8() => new((byte)((77 * R + 150 * G + 29 * B + 128) >> 8));
}

/// <summary>
/// 32-bit IEEE 754 floating-point scalar pixel.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 4)]
public readonly record struct Float32(float Value)
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator float(Float32 pixel) => pixel.Value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator Float32(float value) => new(value);
}

/// <summary>
/// 16-bit IEEE 754 half-precision floating-point pixel.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 2)]
public readonly record struct Float16(Half Value)
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator Half(Float16 pixel) => pixel.Value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator Float16(Half value) => new(value);
}

/// <summary>
/// Floating-point HSV pixel with Hue in [0, 360), Saturation in [0, 1], Value in [0, 1].
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 12)]
public readonly record struct HsvF(float H, float S, float V);

/// <summary>
/// Floating-point CIE L*a*b* pixel (D65 illuminant, L in [0, 100], a and b nominally [-128, 127]).
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 12)]
public readonly record struct LabF(float L, float A, float B);

/// <summary>
/// 2D integer point.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct PointI(int X, int Y);

/// <summary>
/// 2D single-precision floating-point coordinate.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Point2f(float X, float Y);

/// <summary>
/// 3D single-precision floating-point coordinate.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Point3f(float X, float Y, float Z);

/// <summary>
/// Axis-aligned integer bounding rectangle.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct RectI(int X, int Y, int Width, int Height)
{
    public static readonly RectI Empty = new(0, 0, 0, 0);
    public int Right => X + Width;
    public int Bottom => Y + Height;
    public int Area => Width > 0 && Height > 0 ? Width * Height : 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Contains(int px, int py) => px >= X && px < Right && py >= Y && py < Bottom;
}

/// <summary>
/// Non-allocating read-only 2D view over strided pixel memory.
/// </summary>
public readonly ref struct ReadOnlyImageView<T> where T : unmanaged
{
    private readonly ReadOnlySpan<T> _data;

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public bool IsEmpty => Width == 0 || Height == 0;
    public bool IsContiguous => Stride == Width;

    public ReadOnlyImageView(ReadOnlySpan<T> data, int width, int height, int stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (stride < width)
            throw new ArgumentOutOfRangeException(nameof(stride), "Stride must be at least Width.");
        long required = height == 0 ? 0 : (long)(height - 1) * stride + width;
        if (data.Length < required)
            throw new ArgumentException("Data span is smaller than required image dimensions.", nameof(data));

        _data = data;
        Width = width;
        Height = height;
        Stride = stride;
    }

    public ReadOnlySpan<T> Data => _data;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<T> GetRow(int y)
    {
        if ((uint)y >= (uint)Height)
            throw new ArgumentOutOfRangeException(nameof(y));
        return _data.Slice(y * Stride, Width);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<byte> GetRowBytes(int y) => MemoryMarshal.AsBytes(GetRow(y));

    public ref readonly T this[int x, int y]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            if ((uint)x >= (uint)Width || (uint)y >= (uint)Height)
                throw new ArgumentOutOfRangeException(x < 0 || x >= Width ? nameof(x) : nameof(y));
            return ref _data[y * Stride + x];
        }
    }

    public ReadOnlyImageView<T> Slice(int x, int y, int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(x);
        ArgumentOutOfRangeException.ThrowIfNegative(y);
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (x > Width || width > Width - x || y > Height || height > Height - y)
            throw new ArgumentOutOfRangeException(nameof(width), "ROI exceeds image bounds.");
        if (width == 0 || height == 0)
            return new ReadOnlyImageView<T>(ReadOnlySpan<T>.Empty, 0, 0, 0);
        int offset = checked(y * Stride + x);
        int len = checked((height - 1) * Stride + width);
        return new ReadOnlyImageView<T>(_data.Slice(offset, len), width, height, Stride);
    }
}

/// <summary>
/// Non-allocating mutable 2D view over strided pixel memory.
/// </summary>
public readonly ref struct ImageView<T> where T : unmanaged
{
    private readonly Span<T> _data;

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public bool IsEmpty => Width == 0 || Height == 0;
    public bool IsContiguous => Stride == Width;

    public ImageView(Span<T> data, int width, int height, int stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (stride < width)
            throw new ArgumentOutOfRangeException(nameof(stride), "Stride must be at least Width.");
        long required = height == 0 ? 0 : (long)(height - 1) * stride + width;
        if (data.Length < required)
            throw new ArgumentException("Data span is smaller than required image dimensions.", nameof(data));

        _data = data;
        Width = width;
        Height = height;
        Stride = stride;
    }

    public Span<T> Data => _data;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> GetRow(int y)
    {
        if ((uint)y >= (uint)Height)
            throw new ArgumentOutOfRangeException(nameof(y));
        return _data.Slice(y * Stride, Width);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<byte> GetRowBytes(int y) => MemoryMarshal.AsBytes(GetRow(y));

    public ref T this[int x, int y]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            if ((uint)x >= (uint)Width || (uint)y >= (uint)Height)
                throw new ArgumentOutOfRangeException(x < 0 || x >= Width ? nameof(x) : nameof(y));
            return ref _data[y * Stride + x];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyImageView<T> AsReadOnly()
        => new(_data, Width, Height, Stride);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator ReadOnlyImageView<T>(ImageView<T> view)
        => view.AsReadOnly();

    public ImageView<T> Slice(int x, int y, int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(x);
        ArgumentOutOfRangeException.ThrowIfNegative(y);
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (x > Width || width > Width - x || y > Height || height > Height - y)
            throw new ArgumentOutOfRangeException(nameof(width), "ROI exceeds image bounds.");
        if (width == 0 || height == 0)
            return new ImageView<T>(Span<T>.Empty, 0, 0, 0);
        int offset = checked(y * Stride + x);
        int len = checked((height - 1) * Stride + width);
        return new ImageView<T>(_data.Slice(offset, len), width, height, Stride);
    }

    public void Fill(T value)
    {
        if (IsContiguous)
        {
            _data.Slice(0, Width * Height).Fill(value);
            return;
        }
        for (int y = 0; y < Height; y++)
            GetRow(y).Fill(value);
    }

    public void CopyTo(ImageView<T> destination)
    {
        if (destination.Width != Width || destination.Height != Height)
            throw new ArgumentException("Destination dimensions must match source dimensions.", nameof(destination));
        if (IsContiguous && destination.IsContiguous)
        {
            _data.Slice(0, Width * Height).CopyTo(destination._data.Slice(0, Width * Height));
            return;
        }
        for (int y = 0; y < Height; y++)
            GetRow(y).CopyTo(destination.GetRow(y));
    }
}

/// <summary>
/// <see cref="ArrayPool{T}"/>-backed 2D image buffer with 64-byte cache-line stride alignment and zero-copy views.
/// </summary>
public sealed class ImageBuffer<T> : IDisposable where T : unmanaged
{
    private T[]? _buffer;
    private int _disposed;

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public int ElementCount => Stride * Height;
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public ImageBuffer(int width, int height, int strideAlignmentBytes = 64)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideAlignmentBytes);

        Width = width;
        Height = height;

        int elemSize = Unsafe.SizeOf<T>();
        int gcd = ComputeGcd(strideAlignmentBytes, elemSize);
        int alignElems = Math.Max(1, strideAlignmentBytes / Math.Max(1, gcd));

        Stride = ((width + alignElems - 1) / alignElems) * alignElems;
        int totalElements = checked(Stride * height);
        _buffer = ArrayPool<T>.Shared.Rent(totalElements);
        _buffer.AsSpan(0, totalElements).Clear();
    }

    public ImageBuffer(int width, int height, ReadOnlySpan<T> initialData, int sourceStride = 0)
        : this(width, height)
    {
        int srcStride = sourceStride <= 0 ? width : sourceStride;
        var srcView = new ReadOnlyImageView<T>(initialData, width, height, srcStride);
        var dstView = AsView();
        for (int y = 0; y < height; y++)
            srcView.GetRow(y).CopyTo(dstView.GetRow(y));
    }

    private static int ComputeGcd(int a, int b)
    {
        while (b != 0)
        {
            int t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private T[] GetAliveBuffer()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _buffer ?? throw new ObjectDisposedException(nameof(ImageBuffer<T>));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ImageView<T> AsView()
    {
        T[] buf = GetAliveBuffer();
        return new ImageView<T>(buf.AsSpan(0, ElementCount), Width, Height, Stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyImageView<T> AsReadOnlyView()
    {
        T[] buf = GetAliveBuffer();
        return new ReadOnlyImageView<T>(buf.AsSpan(0, ElementCount), Width, Height, Stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Memory<T> AsMemory() => GetAliveBuffer().AsMemory(0, ElementCount);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<T> AsReadOnlyMemory() => GetAliveBuffer().AsMemory(0, ElementCount);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> GetRowSpan(int y) => AsView().GetRow(y);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<byte> AsByteSpan() => MemoryMarshal.AsBytes(GetAliveBuffer().AsSpan(0, ElementCount));

    public void Clear()
    {
        T[] buf = GetAliveBuffer();
        buf.AsSpan(0, ElementCount).Clear();
    }

    public ImageBuffer<T> Clone()
    {
        var copy = new ImageBuffer<T>(Width, Height);
        AsView().CopyTo(copy.AsView());
        return copy;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            T[]? buf = Interlocked.Exchange(ref _buffer, null);
            if (buf is not null)
                ArrayPool<T>.Shared.Return(buf);
        }
    }
}

/// <summary>
/// 64-byte aligned unmanaged native image buffer for zero-copy GPU DMA uploads,
/// FFmpeg/MediaFoundation interop, and deterministic <see cref="MemoryManager{T}"/> pinning.
/// </summary>
public sealed unsafe class PinnedImageBuffer<T> : MemoryManager<T> where T : unmanaged
{
    private T* _ptr;
    private int _disposed;

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public int ElementCount => Stride * Height;
    public nuint ByteLength => (nuint)ElementCount * (nuint)Unsafe.SizeOf<T>();
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public IntPtr Pointer
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return (IntPtr)_ptr;
        }
    }

    public PinnedImageBuffer(int width, int height, int strideAlignmentBytes = 64)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideAlignmentBytes);

        Width = width;
        Height = height;

        int elemSize = Unsafe.SizeOf<T>();
        int a = strideAlignmentBytes;
        int b = elemSize;
        while (b != 0) { int t = a % b; a = b; b = t; }
        int alignElems = Math.Max(1, strideAlignmentBytes / Math.Max(1, a));

        Stride = ((width + alignElems - 1) / alignElems) * alignElems;
        nuint totalBytes = checked((nuint)Stride * (nuint)height * (nuint)elemSize);
        nuint allocBytes = Math.Max((nuint)64, totalBytes);
        _ptr = (T*)NativeMemory.AlignedAlloc(allocBytes, 64);
        NativeMemory.Clear(_ptr, totalBytes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public override Span<T> GetSpan()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return new Span<T>(_ptr, ElementCount);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ImageView<T> AsView() => new(GetSpan(), Width, Height, Stride);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyImageView<T> AsReadOnlyView() => new(GetSpan(), Width, Height, Stride);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<byte> AsByteSpan() => MemoryMarshal.AsBytes(GetSpan());

    public override MemoryHandle Pin(int elementIndex = 0)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if ((uint)elementIndex > (uint)ElementCount)
            throw new ArgumentOutOfRangeException(nameof(elementIndex));
        return new MemoryHandle(_ptr + elementIndex);
    }

    public override void Unpin()
    {
    }

    protected override void Dispose(bool disposing)
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            T* ptr = _ptr;
            _ptr = null;
            if (ptr != null)
                NativeMemory.AlignedFree(ptr);
        }
    }
}

/// <summary>
/// Convenience factory methods for creating pooled <see cref="ImageBuffer{T}"/> instances.
/// </summary>
public static class ImageBuffer
{
    public static ImageBuffer<Gray8> CreateGray8(int width, int height) => new(width, height);
    public static ImageBuffer<Gray16> CreateGray16(int width, int height) => new(width, height);
    public static ImageBuffer<Rgb24> CreateRgb24(int width, int height) => new(width, height);
    public static ImageBuffer<Bgr24> CreateBgr24(int width, int height) => new(width, height);
    public static ImageBuffer<Rgba32> CreateRgba32(int width, int height) => new(width, height);
    public static ImageBuffer<Bgra32> CreateBgra32(int width, int height) => new(width, height);
    public static ImageBuffer<Float32> CreateFloat32(int width, int height) => new(width, height);
    public static ImageBuffer<Float16> CreateFloat16(int width, int height) => new(width, height);
    public static ImageBuffer<int> CreateInt32(int width, int height) => new(width, height);
}
