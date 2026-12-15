using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Vision.Core;

/// <summary>
/// Reusable bump-allocated unmanaged scratch arena enabling zero-allocation nested multi-stage pipelines.
/// Eliminates per-call <see cref="System.Buffers.ArrayPool{T}"/> bucket churn across operators such as Canny, Harris, and LK Optical Flow.
/// </summary>
public sealed unsafe class VisionArena : IDisposable
{
    [ThreadStatic]
    private static VisionArena? t_shared;

    private readonly List<IntPtr> _retiredSlabs = [];
    private byte* _slab;
    private nuint _capacity;
    private nuint _offset;
    private int _disposed;

    /// <summary>
    /// Gets the thread-local reusable scratch arena for internal zero-allocation operator execution.
    /// </summary>
    public static VisionArena ThreadShared => t_shared ??= new VisionArena(256 * 1024);

    public nuint CapacityBytes => _capacity;
    public nuint UsedBytes => _offset;

    public VisionArena(int initialCapacityBytes = 256 * 1024)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(initialCapacityBytes);
        _capacity = Align64((nuint)initialCapacityBytes);
        _slab = (byte*)NativeMemory.AlignedAlloc(_capacity, 64);
        _offset = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static nuint Align64(nuint value) => (value + 63u) & ~(nuint)63u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ArenaScope EnterScope()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return new ArenaScope(this, _offset);
    }

    public Span<T> AllocateSpan<T>(int count, bool clear = false) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (count == 0) return Span<T>.Empty;

        nuint bytes = checked((nuint)count * (nuint)Unsafe.SizeOf<T>());
        nuint start = Align64(_offset);
        nuint end = checked(start + bytes);

        if (end > _capacity)
        {
            Grow(end);
            start = Align64(_offset);
            end = checked(start + bytes);
        }

        _offset = end;
        byte* ptr = _slab + start;
        if (clear)
            NativeMemory.Clear(ptr, bytes);

        return new Span<T>(ptr, count);
    }

    public ImageView<T> AllocateView<T>(int width, int height, bool clear = false) where T : unmanaged
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);

        int elemSize = Unsafe.SizeOf<T>();
        int a = 64, b = elemSize;
        while (b != 0) { int t = a % b; a = b; b = t; }
        int alignElems = Math.Max(1, 64 / Math.Max(1, a));
        int stride = ((width + alignElems - 1) / alignElems) * alignElems;

        Span<T> span = AllocateSpan<T>(checked(stride * height), clear);
        return new ImageView<T>(span, width, height, stride);
    }

    private void Grow(nuint requiredEnd)
    {
        nuint nextCap = Math.Max(Align64(requiredEnd), _capacity * 2u);
        byte* newSlab = (byte*)NativeMemory.AlignedAlloc(nextCap, 64);
        if (_offset > 0 && _slab != null)
            Buffer.MemoryCopy(_slab, newSlab, nextCap, _offset);
        if (_slab != null)
        {
            // Keep retired slabs alive until scope/arena reset because active Spans from outer scopes may still point into _slab!
            _retiredSlabs.Add((IntPtr)_slab);
        }
        _slab = newSlab;
        _capacity = nextCap;
    }

    internal void PopTo(nuint mark)
    {
        if (mark <= _offset)
            _offset = mark;
        if (_offset == 0 && _retiredSlabs.Count > 0)
        {
            for (int i = 0; i < _retiredSlabs.Count; i++)
                NativeMemory.AlignedFree((void*)_retiredSlabs[i]);
            _retiredSlabs.Clear();
        }
    }

    public void Reset() => PopTo(0);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            for (int i = 0; i < _retiredSlabs.Count; i++)
                NativeMemory.AlignedFree((void*)_retiredSlabs[i]);
            _retiredSlabs.Clear();

            byte* slab = _slab;
            _slab = null;
            _capacity = 0;
            _offset = 0;
            if (slab != null)
                NativeMemory.AlignedFree(slab);
        }
    }

    public readonly ref struct ArenaScope
    {
        private readonly VisionArena _arena;
        private readonly nuint _mark;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal ArenaScope(VisionArena arena, nuint mark)
        {
            _arena = arena;
            _mark = mark;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Dispose() => _arena.PopTo(_mark);
    }
}
