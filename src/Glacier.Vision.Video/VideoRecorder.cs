using System.Buffers.Binary;
using System.Text;
using Glacier.Vision.Core;
using Glacier.Vision.Io;

namespace Glacier.Vision.Video;

/// <summary>
/// Cross-platform zero-dependency MJPEG-in-AVI (<c>.avi</c>) video recorder backed by
/// <see cref="ImageCodecBridge.EncodeJpeg"/> so encoded video clips require no external binaries.
/// </summary>
public sealed class MjpegAviVideoRecorder : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly int _width;
    private readonly int _height;
    private readonly double _fps;
    private readonly int _quality;
    private readonly List<(uint OffsetFromMovi, uint Size)> _indexEntries = [];
    private long _riffSizePos;
    private long _avihTotalFramesPos;
    private long _strhLengthPos;
    private long _moviListStart;
    private long _moviSizePos;
    private int _frameCount;
    private bool _finalized;
    private bool _disposed;

    public int Width => _width;
    public int Height => _height;
    public int FrameCount => _frameCount;

    public MjpegAviVideoRecorder(
        string outputPath,
        int width,
        int height,
        double fps = 30.0,
        int jpegQuality = 88)
        : this(File.Create(outputPath), leaveOpen: false, width, height, fps, jpegQuality)
    {
    }

    public MjpegAviVideoRecorder(
        Stream stream,
        bool leaveOpen,
        int width,
        int height,
        double fps = 30.0,
        int jpegQuality = 88)
    {
        _stream = stream ?? throw new ArgumentNullException(nameof(stream));
        if (!stream.CanSeek)
            throw new ArgumentException("AVI recorder requires a seekable output stream.", nameof(stream));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fps);

        _leaveOpen = leaveOpen;
        _width = width;
        _height = height;
        _fps = fps;
        _quality = Math.Clamp(jpegQuality, 1, 100);

        WriteHeaders();
    }

    private void WriteHeaders()
    {
        WriteAscii("RIFF");
        _riffSizePos = _stream.Position;
        WriteUInt32(0);
        WriteAscii("AVI ");

        // hdrl LIST
        WriteAscii("LIST");
        long hdrlSizePos = _stream.Position;
        WriteUInt32(0);
        long hdrlStart = _stream.Position;
        WriteAscii("hdrl");

        // avih (56 bytes)
        WriteAscii("avih");
        WriteUInt32(56);
        uint usPerFrame = (uint)Math.Max(1, Math.Round(1_000_000.0 / _fps));
        WriteUInt32(usPerFrame);              // dwMicroSecPerFrame
        WriteUInt32(10_000_000);            // dwMaxBytesPerSec
        WriteUInt32(0);                     // dwPaddingGranularity
        WriteUInt32(0x10);                  // AVIF_HASINDEX
        _avihTotalFramesPos = _stream.Position;
        WriteUInt32(0);                     // dwTotalFrames (patched on finalize)
        WriteUInt32(0);                     // dwInitialFrames
        WriteUInt32(1);                     // dwStreams
        WriteUInt32(0);                     // dwSuggestedBufferSize
        WriteUInt32((uint)_width);          // dwWidth
        WriteUInt32((uint)_height);         // dwHeight
        WriteUInt32(0); WriteUInt32(0); WriteUInt32(0); WriteUInt32(0);

        // strl LIST
        WriteAscii("LIST");
        long strlSizePos = _stream.Position;
        WriteUInt32(0);
        long strlStart = _stream.Position;
        WriteAscii("strl");

        // strh (56 bytes)
        WriteAscii("strh");
        WriteUInt32(56);
        WriteAscii("vids");                 // fccType
        WriteAscii("MJPG");                 // fccHandler
        WriteUInt32(0);                     // dwFlags
        WriteUInt32(0);                     // wPriority + wLanguage
        WriteUInt32(0);                     // dwInitialFrames
        uint scale = 1000;
        uint rate = (uint)Math.Max(1, Math.Round(_fps * scale));
        WriteUInt32(scale);                 // dwScale
        WriteUInt32(rate);                  // dwRate
        WriteUInt32(0);                     // dwStart
        _strhLengthPos = _stream.Position;
        WriteUInt32(0);                     // dwLength (patched on finalize)
        WriteUInt32(0);                     // dwSuggestedBufferSize
        WriteUInt32(0xFFFFFFFFu);           // dwQuality
        WriteUInt32(0);                     // dwSampleSize
        WriteUInt32(0);                     // rcFrame.left/top
        WriteUInt16((ushort)_width);
        WriteUInt16((ushort)_height);

        // strf BITMAPINFOHEADER (40 bytes)
        WriteAscii("strf");
        WriteUInt32(40);
        WriteUInt32(40);                    // biSize
        WriteInt32(_width);
        WriteInt32(_height);
        WriteUInt16(1);                     // biPlanes
        WriteUInt16(24);                    // biBitCount
        WriteAscii("MJPG");                 // biCompression
        WriteUInt32((uint)(_width * _height * 3));
        WriteInt32(0); WriteInt32(0); WriteUInt32(0); WriteUInt32(0);

        PatchSize(strlSizePos, strlStart);
        PatchSize(hdrlSizePos, hdrlStart);

        // movi LIST
        WriteAscii("LIST");
        _moviSizePos = _stream.Position;
        WriteUInt32(0);
        _moviListStart = _stream.Position;
        WriteAscii("movi");
    }

    /// <summary>Encodes and appends an RGB24 frame as an MJPEG chunk.</summary>
    public void WriteFrame(ReadOnlyImageView<Rgb24> frame)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finalized)
            throw new InvalidOperationException("Cannot write frames after Finalize() has been called.");
        if (frame.Width != _width || frame.Height != _height)
            throw new ArgumentException($"Frame ({frame.Width}x{frame.Height}) must match recorder ({_width}x{_height}).", nameof(frame));

        byte[] jpeg = ImageCodecBridge.EncodeJpeg(frame, _quality);
        uint relOffset = (uint)(_stream.Position - _moviListStart);

        WriteAscii("00dc");
        WriteUInt32((uint)jpeg.Length);
        _stream.Write(jpeg, 0, jpeg.Length);
        if ((jpeg.Length & 1) != 0)
            _stream.WriteByte(0);

        _indexEntries.Add((relOffset, (uint)jpeg.Length));
        _frameCount++;
    }

    /// <summary>Writes the AVI <c>idx1</c> index and patches RIFF/header chunk lengths.</summary>
    public void FinalizeRecording()
    {
        if (_finalized) return;
        _finalized = true;

        PatchSize(_moviSizePos, _moviListStart);

        WriteAscii("idx1");
        WriteUInt32((uint)(_indexEntries.Count * 16));
        foreach ((uint offset, uint size) in _indexEntries)
        {
            WriteAscii("00dc");
            WriteUInt32(0x10); // AVIIF_KEYFRAME
            WriteUInt32(offset);
            WriteUInt32(size);
        }

        long endPos = _stream.Position;
        PatchValue(_riffSizePos, (uint)(endPos - 8));
        PatchValue(_avihTotalFramesPos, (uint)_frameCount);
        PatchValue(_strhLengthPos, (uint)_frameCount);
        _stream.Position = endPos;
        _stream.Flush();
    }

    private void PatchSize(long sizeFieldPos, long contentStart)
    {
        long cur = _stream.Position;
        _stream.Position = sizeFieldPos;
        WriteUInt32((uint)(cur - contentStart));
        _stream.Position = cur;
    }

    private void PatchValue(long pos, uint value)
    {
        long cur = _stream.Position;
        _stream.Position = pos;
        WriteUInt32(value);
        _stream.Position = cur;
    }

    private void WriteAscii(string s)
    {
        Span<byte> b = stackalloc byte[4];
        Encoding.ASCII.GetBytes(s.AsSpan(0, 4), b);
        _stream.Write(b);
    }

    private void WriteUInt32(uint v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(b, v);
        _stream.Write(b);
    }

    private void WriteInt32(int v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(b, v);
        _stream.Write(b);
    }

    private void WriteUInt16(ushort v)
    {
        Span<byte> b = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(b, v);
        _stream.Write(b);
    }

    public void Dispose()
    {
        if (_disposed) return;
        try
        {
            FinalizeRecording();
        }
        finally
        {
            _disposed = true;
            if (!_leaveOpen)
                _stream.Dispose();
        }
    }
}
