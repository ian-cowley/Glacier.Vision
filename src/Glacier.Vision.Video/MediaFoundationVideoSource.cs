using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Vision.Core;

namespace Glacier.Vision.Video;

/// <summary>
/// Windows Media Foundation (<c>mfplat.dll</c> / <c>mfreadwrite.dll</c>) hardware-capable video frame reader
/// implemented strictly via Native AOT <see cref="LibraryImportAttribute"/> and manual COM vtable dispatch
/// (zero <c>ComImport</c> or reflection). Throws <see cref="PlatformNotSupportedException"/> on non-Windows OSes.
/// </summary>
public sealed unsafe partial class MediaFoundationVideoSource : IVideoFrameSource
{
    private const uint MfVersion = 0x00020070;
    private const uint MfStartupFull = 0;
    private const uint MfSourceReaderFirstVideoStream = 0xFFFFFFFCu;
    private const uint MfSourceReaderMediaSource = 0xFFFFFFFFu;
    private const uint MfSourceReaderStreamFlagEndOfStream = 0x00000002u;

    private static readonly Guid GuidEmpty = Guid.Empty;
    private static readonly Guid MfMtMajorType = new(0x48eba18e, 0xf8c9, 0x4687, 0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f);
    private static readonly Guid MfMtSubtype = new(0xf7e34c9a, 0x42e8, 0x4714, 0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5);
    private static readonly Guid MfMtFrameSize = new(0x1652c33d, 0xd6b2, 0x4012, 0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d);
    private static readonly Guid MfMtFrameRate = new(0xc459a2e8, 0x3d2c, 0x4e44, 0xb1, 0x32, 0xfe, 0xe5, 0x15, 0x6c, 0x7b, 0xb0);
    private static readonly Guid MfMediaTypeVideo = new(0x73646976, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71);
    private static readonly Guid MfVideoFormatRgb32 = new(0x00000016, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71);
    private static readonly Guid MfSourceReaderEnableVideoProcessing = new(0xfb394f3d, 0xccf1, 0x42ee, 0xbb, 0xb3, 0xf9, 0xb8, 0x45, 0xd5, 0x68, 0x1d);
    private static readonly Guid MfReadwriteEnableHardwareTransforms = new(0xa634a91c, 0x822b, 0x41b9, 0xa4, 0x94, 0x4d, 0xe4, 0x64, 0x36, 0x12, 0xb0);
    private static readonly Guid MfPdDuration = new(0x6c990d33, 0xbb8e, 0x477a, 0x85, 0x98, 0x0d, 0x5d, 0x96, 0xfc, 0xd8, 0x8a);

    private IntPtr _sourceReader;
    private bool _mfStarted;
    private int _disposed;

    public int Width { get; }
    public int Height { get; }
    public double FrameRate { get; }
    public TimeSpan Duration { get; }
    public string BackendName { get; }
    public bool HardwareAccelerated { get; }

    /// <summary>True on Windows where Media Foundation DLLs (<c>mfplat.dll</c> / <c>mfreadwrite.dll</c>) are present.</summary>
    public static bool IsSupported => OperatingSystem.IsWindows();

    private MediaFoundationVideoSource(
        IntPtr sourceReader,
        int width,
        int height,
        double fps,
        TimeSpan duration,
        bool hardwareAccelerated)
    {
        _sourceReader = sourceReader;
        _mfStarted = true;
        Width = width;
        Height = height;
        FrameRate = fps;
        Duration = duration;
        HardwareAccelerated = hardwareAccelerated;
        BackendName = hardwareAccelerated
            ? "Windows Media Foundation (Hardware Transforms / DXVA)"
            : "Windows Media Foundation";
    }

    /// <summary>Opens a video file or media URL using Windows Media Foundation <c>IMFSourceReader</c>.</summary>
    public static MediaFoundationVideoSource OpenFile(string pathOrUrl, bool enableHardwareTransforms = true)
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Windows Media Foundation video ingestion is only supported on Windows.");
        ArgumentException.ThrowIfNullOrWhiteSpace(pathOrUrl);
        return OpenFileWindows(pathOrUrl, enableHardwareTransforms);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static MediaFoundationVideoSource OpenFileWindows(string pathOrUrl, bool enableHardwareTransforms)
    {
        int hr = NativeMethods.MFStartup(MfVersion, MfStartupFull);
        if (hr < 0)
            Marshal.ThrowExceptionForHR(hr);

        IntPtr attrs = IntPtr.Zero;
        IntPtr reader = IntPtr.Zero;
        IntPtr reqType = IntPtr.Zero;
        IntPtr curType = IntPtr.Zero;

        try
        {
            hr = NativeMethods.MFCreateAttributes(out attrs, 2);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);

            Guid enableVid = MfSourceReaderEnableVideoProcessing;
            ComAttributesSetUInt32(attrs, in enableVid, 1);

            if (enableHardwareTransforms)
            {
                Guid enableHw = MfReadwriteEnableHardwareTransforms;
                ComAttributesSetUInt32(attrs, in enableHw, 1);
            }

            hr = NativeMethods.MFCreateSourceReaderFromURL(pathOrUrl, attrs, out reader);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);

            hr = NativeMethods.MFCreateMediaType(out reqType);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);

            Guid majorKey = MfMtMajorType;
            Guid majorVid = MfMediaTypeVideo;
            ComAttributesSetGuid(reqType, in majorKey, in majorVid);

            Guid subKey = MfMtSubtype;
            Guid subRgb32 = MfVideoFormatRgb32;
            ComAttributesSetGuid(reqType, in subKey, in subRgb32);

            hr = ComReaderSetCurrentMediaType(reader, MfSourceReaderFirstVideoStream, reqType);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);

            hr = ComReaderGetCurrentMediaType(reader, MfSourceReaderFirstVideoStream, out curType);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);

            Guid sizeKey = MfMtFrameSize;
            ComAttributesGetUInt64(curType, in sizeKey, out ulong packedSize);
            int width = (int)(packedSize >> 32);
            int height = (int)(packedSize & 0xFFFFFFFFu);

            Guid fpsKey = MfMtFrameRate;
            double fps = 30.0;
            if (ComAttributesTryGetUInt64(curType, in fpsKey, out ulong packedFps))
            {
                uint num = (uint)(packedFps >> 32);
                uint den = (uint)(packedFps & 0xFFFFFFFFu);
                if (den > 0 && num > 0)
                    fps = (double)num / den;
            }

            TimeSpan duration = TryGetDuration(reader);
            return new MediaFoundationVideoSource(reader, Math.Max(1, width), Math.Max(1, height), fps, duration, enableHardwareTransforms);
        }
        catch
        {
            ReleaseCom(curType);
            ReleaseCom(reqType);
            ReleaseCom(reader);
            NativeMethods.MFShutdown();
            throw;
        }
        finally
        {
            ReleaseCom(curType);
            ReleaseCom(reqType);
            ReleaseCom(attrs);
        }
    }

    public bool TryReadNextFrame(ImageBuffer<Rgb24> destination, out TimeSpan timestamp)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(destination);
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Windows Media Foundation video ingestion is only supported on Windows.");
        if (destination.Width != Width || destination.Height != Height)
            throw new ArgumentException($"Destination ({destination.Width}x{destination.Height}) must match source ({Width}x{Height}).", nameof(destination));

        return TryReadNextFrameWindows(destination, out timestamp);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private bool TryReadNextFrameWindows(ImageBuffer<Rgb24> destination, out TimeSpan timestamp)
    {
        timestamp = TimeSpan.Zero;
        while (true)
        {
            int hr = ComReaderReadSample(
                _sourceReader,
                MfSourceReaderFirstVideoStream,
                out uint streamFlags,
                out long ts100Ns,
                out IntPtr sample);

            if (hr < 0) Marshal.ThrowExceptionForHR(hr);
            if ((streamFlags & MfSourceReaderStreamFlagEndOfStream) != 0)
            {
                ReleaseCom(sample);
                return false;
            }

            if (sample == IntPtr.Zero)
                continue;

            IntPtr mediaBuffer = IntPtr.Zero;
            bool locked = false;
            try
            {
                timestamp = TimeSpan.FromTicks(Math.Max(0, ts100Ns));
                hr = ComSampleConvertToContiguousBuffer(sample, out mediaBuffer);
                if (hr < 0) Marshal.ThrowExceptionForHR(hr);

                hr = ComBufferLock(mediaBuffer, out byte* pBytes, out uint maxLen, out uint curLen);
                if (hr < 0) Marshal.ThrowExceptionForHR(hr);
                locked = true;
                _ = maxLen;

                int expectedBytes = Width * Height * 4;
                if (curLen >= (uint)expectedBytes && pBytes != null)
                {
                    var dstView = destination.AsView();
                    int rowBytes = Width * 4;
                    for (int y = 0; y < Height; y++)
                    {
                        byte* rowPtr = pBytes + y * rowBytes;
                        Span<Rgb24> dstRow = dstView.GetRow(y);
                        for (int x = 0; x < Width; x++)
                        {
                            int off = x * 4;
                            dstRow[x] = new Rgb24(rowPtr[off + 2], rowPtr[off + 1], rowPtr[off]);
                        }
                    }
                    return true;
                }
            }
            finally
            {
                if (locked && mediaBuffer != IntPtr.Zero)
                    ComBufferUnlock(mediaBuffer);
                ReleaseCom(mediaBuffer);
                ReleaseCom(sample);
            }
        }
    }

    public bool Seek(TimeSpan position)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Windows Media Foundation is only supported on Windows.");
        return SeekWindows(position);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private bool SeekWindows(TimeSpan position)
    {
        var prop = new PropVariant { vt = 20 /* VT_I8 */, i8Val = Math.Max(0, position.Ticks) };
        Guid empty = GuidEmpty;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, PropVariant*, int>)(*(void***)_sourceReader)[8])(_sourceReader, &empty, &prop);
        return hr >= 0;
    }

    [SupportedOSPlatform("windows")]
    private static TimeSpan TryGetDuration(IntPtr reader)
    {
        Guid durGuid = MfPdDuration;
        PropVariant pv = default;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, uint, Guid*, PropVariant*, int>)(*(void***)reader)[12])(
            reader, MfSourceReaderMediaSource, &durGuid, &pv);
        if (hr >= 0 && (pv.vt == 21 /* VT_UI8 */ || pv.vt == 20 /* VT_I8 */))
            return TimeSpan.FromTicks(Math.Max(0, pv.i8Val));
        return TimeSpan.Zero;
    }

    private static void ComAttributesSetUInt32(IntPtr attrs, in Guid key, uint value)
    {
        fixed (Guid* pKey = &key)
        {
            int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, uint, int>)(*(void***)attrs)[21])(attrs, pKey, value);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);
        }
    }

    private static void ComAttributesSetGuid(IntPtr attrs, in Guid key, in Guid value)
    {
        fixed (Guid* pKey = &key, pVal = &value)
        {
            int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, Guid*, int>)(*(void***)attrs)[24])(attrs, pKey, pVal);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);
        }
    }

    private static void ComAttributesGetUInt64(IntPtr attrs, in Guid key, out ulong value)
    {
        ulong v = 0;
        fixed (Guid* pKey = &key)
        {
            int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, ulong*, int>)(*(void***)attrs)[8])(attrs, pKey, &v);
            if (hr < 0) Marshal.ThrowExceptionForHR(hr);
        }
        value = v;
    }

    private static bool ComAttributesTryGetUInt64(IntPtr attrs, in Guid key, out ulong value)
    {
        ulong v = 0;
        fixed (Guid* pKey = &key)
        {
            int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, ulong*, int>)(*(void***)attrs)[8])(attrs, pKey, &v);
            value = v;
            return hr >= 0;
        }
    }

    private static int ComReaderSetCurrentMediaType(IntPtr reader, uint streamIdx, IntPtr mediaType)
        => ((delegate* unmanaged[Stdcall]<IntPtr, uint, uint*, IntPtr, int>)(*(void***)reader)[7])(reader, streamIdx, null, mediaType);

    private static int ComReaderGetCurrentMediaType(IntPtr reader, uint streamIdx, out IntPtr mediaType)
    {
        IntPtr mt = IntPtr.Zero;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, uint, IntPtr*, int>)(*(void***)reader)[6])(reader, streamIdx, &mt);
        mediaType = mt;
        return hr;
    }

    private static int ComReaderReadSample(IntPtr reader, uint streamIdx, out uint flags, out long timestamp, out IntPtr sample)
    {
        uint actualIdx = 0;
        uint f = 0;
        long ts = 0;
        IntPtr s = IntPtr.Zero;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, uint, uint, uint*, uint*, long*, IntPtr*, int>)(*(void***)reader)[9])(
            reader, streamIdx, 0, &actualIdx, &f, &ts, &s);
        flags = f;
        timestamp = ts;
        sample = s;
        return hr;
    }

    private static int ComSampleConvertToContiguousBuffer(IntPtr sample, out IntPtr buffer)
    {
        IntPtr b = IntPtr.Zero;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, IntPtr*, int>)(*(void***)sample)[41])(sample, &b);
        buffer = b;
        return hr;
    }

    private static int ComBufferLock(IntPtr buffer, out byte* data, out uint maxLen, out uint curLen)
    {
        byte* p = null;
        uint m = 0;
        uint c = 0;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, byte**, uint*, uint*, int>)(*(void***)buffer)[3])(buffer, &p, &m, &c);
        data = p;
        maxLen = m;
        curLen = c;
        return hr;
    }

    private static void ComBufferUnlock(IntPtr buffer)
        => ((delegate* unmanaged[Stdcall]<IntPtr, int>)(*(void***)buffer)[4])(buffer);

    private static void ReleaseCom(IntPtr comPtr)
    {
        if (comPtr != IntPtr.Zero)
            ((delegate* unmanaged[Stdcall]<IntPtr, uint>)(*(void***)comPtr)[2])(comPtr);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        if (_sourceReader != IntPtr.Zero)
        {
            ReleaseCom(_sourceReader);
            _sourceReader = IntPtr.Zero;
        }
        if (_mfStarted && OperatingSystem.IsWindows())
        {
            _mfStarted = false;
            NativeMethods.MFShutdown();
        }
    }

    [StructLayout(LayoutKind.Explicit, Size = 24)]
    private struct PropVariant
    {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public long i8Val;
    }

    [SupportedOSPlatform("windows")]
    private static partial class NativeMethods
    {
        [LibraryImport("mfplat.dll")]
        internal static partial int MFStartup(uint version, uint dwFlags);

        [LibraryImport("mfplat.dll")]
        internal static partial int MFShutdown();

        [LibraryImport("mfplat.dll")]
        internal static partial int MFCreateAttributes(out IntPtr ppMFAttributes, uint cInitialSize);

        [LibraryImport("mfplat.dll")]
        internal static partial int MFCreateMediaType(out IntPtr ppMFType);

        [LibraryImport("mfreadwrite.dll", StringMarshalling = StringMarshalling.Utf16)]
        internal static partial int MFCreateSourceReaderFromURL(string pwszURL, IntPtr pAttributes, out IntPtr ppSourceReader);
    }
}
