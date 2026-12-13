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
    Float32 = 3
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
        if (x + width > Width || y + height > Height)
            throw new ArgumentOutOfRangeException(nameof(width), "ROI exceeds image bounds.");
        if (width == 0 || height == 0)
            return new ReadOnlyImageView<T>(ReadOnlySpan<T>.Empty, 0, 0, 0);
        int offset = y * Stride + x;
        int len = (height - 1) * Stride + width;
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
        if (x + width > Width || y + height > Height)
            throw new ArgumentOutOfRangeException(nameof(width), "ROI exceeds image bounds.");
        if (width == 0 || height == 0)
            return new ImageView<T>(Span<T>.Empty, 0, 0, 0);
        int offset = y * Stride + x;
        int len = (height - 1) * Stride + width;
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
/// <see cref="ArrayPool{T}"/>-backed 2D image buffer with cache-line stride alignment and zero-copy views.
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
        int alignElems = Math.Max(1, strideAlignmentBytes / Math.Max(1, elemSize));
        // Only align nicely when alignment is divisible cleanly; fallback to 1-element alignment for 3-byte structs
        if (strideAlignmentBytes % elemSize != 0)
            alignElems = 16;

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
/// Convenience factory methods for creating pooled <see cref="ImageBuffer{T}"/> instances.
/// </summary>
public static class ImageBuffer
{
    public static ImageBuffer<Gray8> CreateGray8(int width, int height) => new(width, height);
    public static ImageBuffer<Rgb24> CreateRgb24(int width, int height) => new(width, height);
    public static ImageBuffer<Rgba32> CreateRgba32(int width, int height) => new(width, height);
    public static ImageBuffer<Float32> CreateFloat32(int width, int height) => new(width, height);
}
