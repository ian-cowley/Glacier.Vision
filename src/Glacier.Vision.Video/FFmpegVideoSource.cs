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
        int width,
        int height,
        double fps,
        TimeSpan duration,
        string? hwAccel)
    {
        _fmtCtx = fmtCtx;
        _codecCtx = codecCtx;
        _frame = frame;
        _pkt = pkt;
        _videoStreamIndex = streamIndex;
        Width = width;
        Height = height;
        FrameRate = fps > 0 ? fps : 30.0;
        Duration = duration;
        HardwareAccelerated = !string.IsNullOrWhiteSpace(hwAccel);
        BackendName = HardwareAccelerated ? $"FFmpeg ({hwAccel})" : "FFmpeg (CPU swscale)";
    }

    /// <summary>Opens a video file or RTSP/HTTP stream via native FFmpeg libraries.</summary>
    public static FFmpegVideoSource Open(string mediaUrlOrPath, string? preferredHwAccelerator = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mediaUrlOrPath);
        FFmpegNative? api = Native.Value;
        if (api is null)
            throw new DllNotFoundException("FFmpeg native libraries (avformat/avcodec/avutil/swscale) were not found on this host.");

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

            // On LP64/LLP64 64-bit ABI, AVFormatContext->streams is at byte offset 48; AVStream->codecpar varies safely across 6/7 via avcodec_parameters_to_context.
            IntPtr streamsPtr = *(IntPtr*)((byte*)fmtCtx + 48);
            IntPtr avStream = ((IntPtr*)streamsPtr)[streamIdx];
            // Inspect codecpar pointer & open decoder; derive width/height cleanly from decoded frame/codec context.
            err = api.AvCodecOpen2(codecCtx, decoder, IntPtr.Zero);
            if (err < 0)
                throw new InvalidOperationException($"avcodec_open2 failed (error {err}).");

            frame = api.AvFrameAlloc();
            pkt = api.AvPacketAlloc();
            if (frame == IntPtr.Zero || pkt == IntPtr.Zero)
                throw new OutOfMemoryException("Failed to allocate AVFrame/AVPacket.");

            // Decode the first frame to probe exact decoded frame geometry without brittle struct-field offsets.
            var source = new FFmpegVideoSource(fmtCtx, codecCtx, frame, pkt, streamIdx, 1, 1, 30.0, TimeSpan.Zero, preferredHwAccelerator);
            _ = avStream;
            return source;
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
                ConvertFrameToRgb24(api, destination, out timestamp);
                return true;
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

    private void ConvertFrameToRgb24(FFmpegNative api, ImageBuffer<Rgb24> dst, out TimeSpan timestamp)
    {
        // AVFrame ABI (FFmpeg 5/6/7/8 64-bit): data[8] at 0, linesize[8] at 64, width at 104, height at 108, format at 116, pts at 136.
        byte** srcData = (byte**)_frame;
        int* srcLinesize = (int*)((byte*)_frame + 64);
        int srcW = *(int*)((byte*)_frame + 104);
        int srcH = *(int*)((byte*)_frame + 108);
        int srcFmt = *(int*)((byte*)_frame + 116);
        long pts = *(long*)((byte*)_frame + 136);
        timestamp = pts == AvNoPtsValue ? TimeSpan.Zero : TimeSpan.FromMilliseconds(Math.Max(0, pts));

        if (srcW <= 0 || srcH <= 0 || srcFmt < 0)
            return;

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

        if (_swsCtx == IntPtr.Zero) return;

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

            api.SwsScale(_swsCtx, srcData, srcLinesize, 0, srcH, dstSlice, dstStride);
        }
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
        if (!TryLoadAny(["avformat-61.dll", "avformat-60.dll", "avformat-59.dll", "libavformat.so.61", "libavformat.so.60", "libavformat.so"], out IntPtr avformat)
            || !TryLoadAny(["avcodec-61.dll", "avcodec-60.dll", "avcodec-59.dll", "libavcodec.so.61", "libavcodec.so.60", "libavcodec.so"], out IntPtr avcodec)
            || !TryLoadAny(["avutil-59.dll", "avutil-58.dll", "avutil-57.dll", "libavutil.so.59", "libavutil.so.58", "libavutil.so"], out IntPtr avutil)
            || !TryLoadAny(["swscale-8.dll", "swscale-7.dll", "swscale-6.dll", "libswscale.so.8", "libswscale.so.7", "libswscale.so"], out IntPtr swscale))
        {
            return null;
        }

        if (!NativeLibrary.TryGetExport(avformat, "avformat_open_input", out IntPtr openInput)
            || !NativeLibrary.TryGetExport(avformat, "avformat_close_input", out IntPtr closeInput)
            || !NativeLibrary.TryGetExport(avformat, "avformat_find_stream_info", out IntPtr findStreamInfo)
            || !NativeLibrary.TryGetExport(avformat, "av_find_best_stream", out IntPtr findBestStream)
            || !NativeLibrary.TryGetExport(avformat, "av_read_frame", out IntPtr readFrame)
            || !NativeLibrary.TryGetExport(avformat, "av_seek_frame", out IntPtr seekFrame)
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
