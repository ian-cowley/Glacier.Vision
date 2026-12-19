using System.Runtime.InteropServices;
using Glacier.Vision.Core;

namespace Glacier.Vision.Video;

/// <summary>
/// Lazy Native AOT FFmpeg (<c>avformat</c>/<c>avcodec</c>/<c>avutil</c>/<c>swscale</c>) video demuxer &amp; decoder.
/// Uses <see cref="NativeLibrary.TryLoad(string, out IntPtr)"/> with versioned SONAME probing so the library initializes cleanly
/// even on hosts without FFmpeg installed, and throws <see cref="DllNotFoundException"/> honestly if invoked without native libraries.
/// </summary>
public sealed unsafe class FFmpegVideoSource : IVideoFrameSource
{
    private const int AvMediaTypeVideo = 0;
    private const int AvPixFmtRgb24 = 2;
    private const int SwsBilinear = 2;
    private const int AvErrorEagain = -11;
    private const long AvNoPtsValue = unchecked((long)0x8000000000000000);

    private static readonly Lazy<FFmpegNative?> Native = new(TryLoadNative);

    private IntPtr _fmtCtx;
    private IntPtr _codecCtx;
    private IntPtr _frame;
    private IntPtr _pkt;
    private IntPtr _swsCtx;
    private int _videoStreamIndex;
    private int _timeBaseNum = 1;
    private int _timeBaseDen = 1000;
    private int _lastSrcW;
    private int _lastSrcH;
    private int _lastSrcFmt = -1;
    private int _disposed;

    public int Width { get; }
    public int Height { get; }
    public double FrameRate { get; }
    public TimeSpan Duration { get; }
    public string BackendName { get; }
    public bool HardwareAccelerated { get; }

    /// <summary>Indicates whether native FFmpeg shared libraries are discoverable on this machine.</summary>
    public static bool IsAvailable => Native.Value is not null;

    /// <summary>Probes FFmpeg for supported hardware decode device types (CUDA, D3D11VA, Vulkan, VAAPI, etc.).</summary>
    public static string[] GetAvailableHardwareAccelerators()
    {
        FFmpegNative? api = Native.Value;
        if (api is null || api.AvHwDeviceFindTypeByName is null)
            return [];

        string[] candidates = ["cuda", "d3d11va", "vulkan", "vaapi", "dxva2", "videotoolbox", "qsv"];
        var found = new List<string>();
        foreach (string name in candidates)
        {
            byte[] ascii = System.Text.Encoding.ASCII.GetBytes(name + "\0");
            fixed (byte* pName = ascii)
            {
                if (api.AvHwDeviceFindTypeByName(pName) != 0)
                    found.Add(name);
            }
        }
        return found.ToArray();
    }

    private FFmpegVideoSource(
        IntPtr fmtCtx,
        IntPtr codecCtx,
        IntPtr frame,
        IntPtr pkt,
        int streamIndex,
        int timeBaseNum,
        int timeBaseDen,
        int width,
        int height,
        double fps,
        TimeSpan duration)
    {
        _fmtCtx = fmtCtx;
        _codecCtx = codecCtx;
        _frame = frame;
        _pkt = pkt;
        _videoStreamIndex = streamIndex;
        _timeBaseNum = timeBaseNum > 0 ? timeBaseNum : 1;
        _timeBaseDen = timeBaseDen > 0 ? timeBaseDen : 1000;
        Width = width;
        Height = height;
        FrameRate = fps > 0 ? fps : 30.0;
        Duration = duration;
        HardwareAccelerated = false;
        BackendName = "FFmpeg (CPU swscale)";
    }

    /// <summary>Opens a video file or RTSP/HTTP stream via native FFmpeg libraries.</summary>
    public static FFmpegVideoSource Open(string mediaUrlOrPath, string? preferredHwAccelerator = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mediaUrlOrPath);
        if (!string.IsNullOrWhiteSpace(preferredHwAccelerator))
            throw new NotSupportedException($"Hardware accelerator '{preferredHwAccelerator}' is not supported by FFmpegVideoSource.");

        FFmpegNative? api = Native.Value;
        if (api is null)
            throw new DllNotFoundException("FFmpeg native libraries (avformat/avcodec/avutil/swscale) were not found on this host.");

        int codecMajor = (int)(api.AvCodecVersion() >> 16);
        if (codecMajor is not (59 or 60 or 61))
            throw new PlatformNotSupportedException($"Unsupported FFmpeg libavcodec major ABI version {codecMajor}; supported versions are 59, 60, and 61.");

        IntPtr fmtCtx = IntPtr.Zero;
        IntPtr codecCtx = IntPtr.Zero;
        IntPtr frame = IntPtr.Zero;
        IntPtr pkt = IntPtr.Zero;

        try
        {
            byte[] urlUtf8 = System.Text.Encoding.UTF8.GetBytes(mediaUrlOrPath + "\0");
            int err;
            fixed (byte* pUrl = urlUtf8)
            {
                err = api.AvFormatOpenInput(&fmtCtx, pUrl, IntPtr.Zero, IntPtr.Zero);
            }
            if (err < 0 || fmtCtx == IntPtr.Zero)
                throw new IOException($"avformat_open_input failed for '{mediaUrlOrPath}' (error {err}).");

            err = api.AvFormatFindStreamInfo(fmtCtx, IntPtr.Zero);
            if (err < 0)
                throw new InvalidDataException($"avformat_find_stream_info failed (error {err}).");

            IntPtr decoder = IntPtr.Zero;
            int streamIdx = api.AvFindBestStream(fmtCtx, AvMediaTypeVideo, -1, -1, &decoder, 0);
            if (streamIdx < 0 || decoder == IntPtr.Zero)
                throw new InvalidDataException($"No decodable video stream found in '{mediaUrlOrPath}'.");

            codecCtx = api.AvCodecAllocContext3(decoder);
            if (codecCtx == IntPtr.Zero)
                throw new OutOfMemoryException("avcodec_alloc_context3 returned null.");

            // On LP64/LLP64 64-bit ABI (libavcodec 59/60/61): AVFormatContext->streams is at +48; AVStream->codecpar is at +8; AVStream->time_base is at +24.
            IntPtr streamsPtr = *(IntPtr*)((byte*)fmtCtx + 48);
            if (streamsPtr == IntPtr.Zero)
                throw new InvalidDataException("AVFormatContext->streams pointer is null.");
            IntPtr avStream = ((IntPtr*)streamsPtr)[streamIdx];
            if (avStream == IntPtr.Zero)
                throw new InvalidDataException($"AVStream[{streamIdx}] pointer is null.");

            IntPtr codecpar = *(IntPtr*)((byte*)avStream + 8);
            if (codecpar == IntPtr.Zero)
                throw new InvalidDataException("AVStream->codecpar pointer is null.");

            int tbNum = *(int*)((byte*)avStream + 24);
            int tbDen = *(int*)((byte*)avStream + 28);
            if (tbNum <= 0 || tbDen <= 0)
            {
                tbNum = 1;
                tbDen = 1000;
            }

            err = api.AvCodecParametersToContext(codecCtx, codecpar);
            if (err < 0)
                throw new InvalidDataException($"avcodec_parameters_to_context failed (error {err}).");

            err = api.AvCodecOpen2(codecCtx, decoder, IntPtr.Zero);
            if (err < 0)
                throw new InvalidOperationException($"avcodec_open2 failed (error {err}).");

            frame = api.AvFrameAlloc();
            pkt = api.AvPacketAlloc();
            if (frame == IntPtr.Zero || pkt == IntPtr.Zero)
                throw new OutOfMemoryException("Failed to allocate AVFrame/AVPacket.");

            return new FFmpegVideoSource(fmtCtx, codecCtx, frame, pkt, streamIdx, tbNum, tbDen, 1, 1, 30.0, TimeSpan.Zero);
        }
        catch
        {
            if (pkt != IntPtr.Zero) api.AvPacketFree(&pkt);
            if (frame != IntPtr.Zero) api.AvFrameFree(&frame);
            if (codecCtx != IntPtr.Zero) api.AvCodecFreeContext(&codecCtx);
            if (fmtCtx != IntPtr.Zero) api.AvFormatCloseInput(&fmtCtx);
            throw;
        }
    }

    public bool TryReadNextFrame(ImageBuffer<Rgb24> destination, out TimeSpan timestamp)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(destination);
        timestamp = TimeSpan.Zero;

        FFmpegNative api = Native.Value!;
        while (true)
        {
            int recv = api.AvCodecReceiveFrame(_codecCtx, _frame);
            if (recv == 0)
            {
                return ConvertFrameToRgb24(api, destination, out timestamp);
            }

            if (recv != AvErrorEagain)
                return false;

            int read = api.AvReadFrame(_fmtCtx, _pkt);
            if (read < 0)
                return false;

            int pktStream = *(int*)((byte*)_pkt + 36);
            if (pktStream == _videoStreamIndex)
                api.AvCodecSendPacket(_codecCtx, _pkt);

            api.AvPacketUnref(_pkt);
        }
    }

    public bool Seek(TimeSpan position)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        FFmpegNative api = Native.Value!;
        long tsUs = (long)(position.TotalSeconds * 1_000_000.0);
        int res = api.AvSeekFrame(_fmtCtx, -1, tsUs, 1);
        if (res >= 0)
            api.AvCodecFlushBuffers(_codecCtx);
        return res >= 0;
    }

    private bool ConvertFrameToRgb24(FFmpegNative api, ImageBuffer<Rgb24> dst, out TimeSpan timestamp)
    {
        // AVFrame ABI (FFmpeg 5/6/7 64-bit): data[8] at 0, linesize[8] at 64, width at 104, height at 108, format at 116, pts at 136.
        byte** srcData = (byte**)_frame;
        int* srcLinesize = (int*)((byte*)_frame + 64);
        int srcW = *(int*)((byte*)_frame + 104);
        int srcH = *(int*)((byte*)_frame + 108);
        int srcFmt = *(int*)((byte*)_frame + 116);
        long pts = *(long*)((byte*)_frame + 136);
        timestamp = (pts == AvNoPtsValue || pts < 0)
            ? TimeSpan.Zero
            : TimeSpan.FromSeconds(pts * ((double)_timeBaseNum / _timeBaseDen));

        if (srcW <= 0 || srcH <= 0 || srcFmt < 0)
            return false;

        if (_swsCtx == IntPtr.Zero || _lastSrcW != srcW || _lastSrcH != srcH || _lastSrcFmt != srcFmt)
        {
            if (_swsCtx != IntPtr.Zero) api.SwsFreeContext(_swsCtx);
            _swsCtx = api.SwsGetContext(
                srcW, srcH, srcFmt,
                dst.Width, dst.Height, AvPixFmtRgb24,
                SwsBilinear, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
            _lastSrcW = srcW;
            _lastSrcH = srcH;
            _lastSrcFmt = srcFmt;
        }

        if (_swsCtx == IntPtr.Zero) return false;

        int scaledRows;
        fixed (byte* pDst = dst.AsByteSpan())
        {
            byte** dstSlice = stackalloc byte*[4];
            int* dstStride = stackalloc int[4];
            dstSlice[0] = pDst;
            dstSlice[1] = null;
            dstSlice[2] = null;
            dstSlice[3] = null;
            dstStride[0] = dst.Stride * 3;
            dstStride[1] = 0;
            dstStride[2] = 0;
            dstStride[3] = 0;

            scaledRows = api.SwsScale(_swsCtx, srcData, srcLinesize, 0, srcH, dstSlice, dstStride);
        }
        return scaledRows > 0;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        FFmpegNative? api = Native.Value;
        if (api is null) return;

        if (_swsCtx != IntPtr.Zero)
        {
            api.SwsFreeContext(_swsCtx);
            _swsCtx = IntPtr.Zero;
        }
        if (_pkt != IntPtr.Zero)
        {
            IntPtr p = _pkt;
            _pkt = IntPtr.Zero;
            api.AvPacketFree(&p);
        }
        if (_frame != IntPtr.Zero)
        {
            IntPtr f = _frame;
            _frame = IntPtr.Zero;
            api.AvFrameFree(&f);
        }
        if (_codecCtx != IntPtr.Zero)
        {
            IntPtr c = _codecCtx;
            _codecCtx = IntPtr.Zero;
            api.AvCodecFreeContext(&c);
        }
        if (_fmtCtx != IntPtr.Zero)
        {
            IntPtr fmt = _fmtCtx;
            _fmtCtx = IntPtr.Zero;
            api.AvFormatCloseInput(&fmt);
        }
    }

    private static FFmpegNative? TryLoadNative()
    {
        IntPtr avformat = IntPtr.Zero, avcodec = IntPtr.Zero, avutil = IntPtr.Zero, swscale = IntPtr.Zero;
        if (!TryLoadAny(["avformat-61.dll", "avformat-60.dll", "avformat-59.dll", "libavformat.so.61", "libavformat.so.60", "libavformat.so"], out avformat)
            || !TryLoadAny(["avcodec-61.dll", "avcodec-60.dll", "avcodec-59.dll", "libavcodec.so.61", "libavcodec.so.60", "libavcodec.so"], out avcodec)
            || !TryLoadAny(["avutil-59.dll", "avutil-58.dll", "avutil-57.dll", "libavutil.so.59", "libavutil.so.58", "libavutil.so"], out avutil)
            || !TryLoadAny(["swscale-8.dll", "swscale-7.dll", "swscale-6.dll", "libswscale.so.8", "libswscale.so.7", "libswscale.so"], out swscale))
        {
            if (swscale != IntPtr.Zero) NativeLibrary.Free(swscale);
            if (avutil != IntPtr.Zero) NativeLibrary.Free(avutil);
            if (avcodec != IntPtr.Zero) NativeLibrary.Free(avcodec);
            if (avformat != IntPtr.Zero) NativeLibrary.Free(avformat);
            return null;
        }

        if (!NativeLibrary.TryGetExport(avformat, "avformat_open_input", out IntPtr openInput)
            || !NativeLibrary.TryGetExport(avformat, "avformat_close_input", out IntPtr closeInput)
            || !NativeLibrary.TryGetExport(avformat, "avformat_find_stream_info", out IntPtr findStreamInfo)
            || !NativeLibrary.TryGetExport(avformat, "av_find_best_stream", out IntPtr findBestStream)
            || !NativeLibrary.TryGetExport(avformat, "av_read_frame", out IntPtr readFrame)
            || !NativeLibrary.TryGetExport(avformat, "av_seek_frame", out IntPtr seekFrame)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_version", out IntPtr codecVersion)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_parameters_to_context", out IntPtr paramsToCtx)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_alloc_context3", out IntPtr allocCtx)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_free_context", out IntPtr freeCtx)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_open2", out IntPtr open2)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_send_packet", out IntPtr sendPkt)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_receive_frame", out IntPtr recvFrame)
            || !NativeLibrary.TryGetExport(avcodec, "avcodec_flush_buffers", out IntPtr flushBuf)
            || !NativeLibrary.TryGetExport(avcodec, "av_packet_alloc", out IntPtr pktAlloc)
            || !NativeLibrary.TryGetExport(avcodec, "av_packet_free", out IntPtr pktFree)
            || !NativeLibrary.TryGetExport(avcodec, "av_packet_unref", out IntPtr pktUnref)
            || !NativeLibrary.TryGetExport(avutil, "av_frame_alloc", out IntPtr frameAlloc)
            || !NativeLibrary.TryGetExport(avutil, "av_frame_free", out IntPtr frameFree)
            || !NativeLibrary.TryGetExport(swscale, "sws_getContext", out IntPtr swsGet)
            || !NativeLibrary.TryGetExport(swscale, "sws_freeContext", out IntPtr swsFree)
            || !NativeLibrary.TryGetExport(swscale, "sws_scale", out IntPtr swsScale))
        {
            NativeLibrary.Free(swscale);
            NativeLibrary.Free(avutil);
            NativeLibrary.Free(avcodec);
            NativeLibrary.Free(avformat);
            return null;
        }

        NativeLibrary.TryGetExport(avutil, "av_hwdevice_find_type_by_name", out IntPtr hwFind);

        return new FFmpegNative
        {
            AvFormatOpenInput = (delegate* unmanaged[Cdecl]<IntPtr*, byte*, IntPtr, IntPtr, int>)openInput,
            AvFormatCloseInput = (delegate* unmanaged[Cdecl]<IntPtr*, void>)closeInput,
            AvFormatFindStreamInfo = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)findStreamInfo,
            AvFindBestStream = (delegate* unmanaged[Cdecl]<IntPtr, int, int, int, IntPtr*, int, int>)findBestStream,
            AvReadFrame = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)readFrame,
            AvSeekFrame = (delegate* unmanaged[Cdecl]<IntPtr, int, long, int, int>)seekFrame,
            AvCodecVersion = (delegate* unmanaged[Cdecl]<uint>)codecVersion,
            AvCodecParametersToContext = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)paramsToCtx,
            AvCodecAllocContext3 = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr>)allocCtx,
            AvCodecFreeContext = (delegate* unmanaged[Cdecl]<IntPtr*, void>)freeCtx,
            AvCodecOpen2 = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, int>)open2,
            AvCodecSendPacket = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)sendPkt,
            AvCodecReceiveFrame = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)recvFrame,
            AvCodecFlushBuffers = (delegate* unmanaged[Cdecl]<IntPtr, void>)flushBuf,
            AvPacketAlloc = (delegate* unmanaged[Cdecl]<IntPtr>)pktAlloc,
            AvPacketFree = (delegate* unmanaged[Cdecl]<IntPtr*, void>)pktFree,
            AvPacketUnref = (delegate* unmanaged[Cdecl]<IntPtr, void>)pktUnref,
            AvFrameAlloc = (delegate* unmanaged[Cdecl]<IntPtr>)frameAlloc,
            AvFrameFree = (delegate* unmanaged[Cdecl]<IntPtr*, void>)frameFree,
            AvHwDeviceFindTypeByName = hwFind == IntPtr.Zero ? null : (delegate* unmanaged[Cdecl]<byte*, int>)hwFind,
            SwsGetContext = (delegate* unmanaged[Cdecl]<int, int, int, int, int, int, int, IntPtr, IntPtr, IntPtr, IntPtr>)swsGet,
            SwsFreeContext = (delegate* unmanaged[Cdecl]<IntPtr, void>)swsFree,
            SwsScale = (delegate* unmanaged[Cdecl]<IntPtr, byte**, int*, int, int, byte**, int*, int>)swsScale
        };
    }

    private static bool TryLoadAny(string[] names, out IntPtr handle)
    {
        foreach (string n in names)
        {
            if (NativeLibrary.TryLoad(n, out handle))
                return true;
        }
        handle = IntPtr.Zero;
        return false;
    }

    private sealed class FFmpegNative
    {
        public delegate* unmanaged[Cdecl]<IntPtr*, byte*, IntPtr, IntPtr, int> AvFormatOpenInput;
        public delegate* unmanaged[Cdecl]<IntPtr*, void> AvFormatCloseInput;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> AvFormatFindStreamInfo;
        public delegate* unmanaged[Cdecl]<IntPtr, int, int, int, IntPtr*, int, int> AvFindBestStream;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> AvReadFrame;
        public delegate* unmanaged[Cdecl]<IntPtr, int, long, int, int> AvSeekFrame;
        public delegate* unmanaged[Cdecl]<uint> AvCodecVersion;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> AvCodecParametersToContext;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr> AvCodecAllocContext3;
        public delegate* unmanaged[Cdecl]<IntPtr*, void> AvCodecFreeContext;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, int> AvCodecOpen2;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> AvCodecSendPacket;
        public delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> AvCodecReceiveFrame;
        public delegate* unmanaged[Cdecl]<IntPtr, void> AvCodecFlushBuffers;
        public delegate* unmanaged[Cdecl]<IntPtr> AvPacketAlloc;
        public delegate* unmanaged[Cdecl]<IntPtr*, void> AvPacketFree;
        public delegate* unmanaged[Cdecl]<IntPtr, void> AvPacketUnref;
        public delegate* unmanaged[Cdecl]<IntPtr> AvFrameAlloc;
        public delegate* unmanaged[Cdecl]<IntPtr*, void> AvFrameFree;
        public delegate* unmanaged[Cdecl]<byte*, int> AvHwDeviceFindTypeByName;
        public delegate* unmanaged[Cdecl]<int, int, int, int, int, int, int, IntPtr, IntPtr, IntPtr, IntPtr> SwsGetContext;
        public delegate* unmanaged[Cdecl]<IntPtr, void> SwsFreeContext;
        public delegate* unmanaged[Cdecl]<IntPtr, byte**, int*, int, int, byte**, int*, int> SwsScale;
    }
}
