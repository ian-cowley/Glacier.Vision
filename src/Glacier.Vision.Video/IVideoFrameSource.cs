using Glacier.Vision.Core;

namespace Glacier.Vision.Video;

/// <summary>Metadata describing a video stream or capture source.</summary>
public readonly record struct VideoStreamMetadata(
    int Width,
    int Height,
    double FrameRate,
    TimeSpan Duration,
    string BackendName,
    bool IsLiveStream = false,
    bool HardwareAccelerated = false);

/// <summary>
/// Frame-by-frame video / camera stream reader writing decoded RGB24 pixels directly
/// into caller-owned <see cref="ImageBuffer{Rgb24}"/> instances for 0 B steady-state decoding.
/// </summary>
public interface IVideoFrameSource : IDisposable
{
    int Width { get; }
    int Height { get; }
    double FrameRate { get; }
    TimeSpan Duration { get; }
    string BackendName { get; }
    bool HardwareAccelerated { get; }

    /// <summary>
    /// Decodes the next video frame into <paramref name="destination"/> (whose dimensions must match <see cref="Width"/>x<see cref="Height"/>).
    /// Returns <c>false</c> when end-of-stream is reached.
    /// </summary>
    bool TryReadNextFrame(ImageBuffer<Rgb24> destination, out TimeSpan timestamp);

    /// <summary>Seeks to <paramref name="position"/> if the underlying stream supports seeking.</summary>
    bool Seek(TimeSpan position);
}

/// <summary>
/// Deterministic procedural moving-scene frame generator for offline verification,
/// optical-flow testing, and headless workbench streaming without camera hardware.
/// </summary>
public sealed class ProceduralFrameSource : IVideoFrameSource
{
    private readonly int _totalFrames;
    private long _frameIndex;
    private int _disposed;

    public int Width { get; }
    public int Height { get; }
    public double FrameRate { get; }
    public TimeSpan Duration { get; }
    public string BackendName => "ProceduralFrameSource (Deterministic Synthetic)";
    public bool HardwareAccelerated => false;

    public ProceduralFrameSource(int width = 640, int height = 360, double frameRate = 30.0, int totalFrames = 120)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frameRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalFrames);

        Width = width;
        Height = height;
        FrameRate = frameRate;
        _totalFrames = totalFrames;
        Duration = TimeSpan.FromSeconds(totalFrames / frameRate);
    }

    public bool TryReadNextFrame(ImageBuffer<Rgb24> destination, out TimeSpan timestamp)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(destination);
        if (destination.Width != Width || destination.Height != Height)
            throw new ArgumentException($"Destination ({destination.Width}x{destination.Height}) must match source ({Width}x{Height}).", nameof(destination));

        if (_frameIndex >= _totalFrames)
        {
            timestamp = TimeSpan.Zero;
            return false;
        }

        timestamp = TimeSpan.FromSeconds(_frameIndex / FrameRate);
        RenderFrame(destination.AsView(), (int)_frameIndex);
        _frameIndex++;
        return true;
    }

    public bool Seek(TimeSpan position)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        long target = (long)Math.Round(position.TotalSeconds * FrameRate);
        _frameIndex = Math.Clamp(target, 0, Math.Max(0, _totalFrames - 1));
        return true;
    }

    private void RenderFrame(ImageView<Rgb24> view, int idx)
    {
        int shiftX = (idx * 3) % Math.Max(1, Width);
        int shiftY = (idx * 2) % Math.Max(1, Height);
        int boxSize = Math.Max(16, Math.Min(Width, Height) / 6);
        int bx = (idx * 4) % Math.Max(1, Width - boxSize);
        int by = (idx * 2 + Height / 4) % Math.Max(1, Height - boxSize);

        for (int y = 0; y < Height; y++)
        {
            Span<Rgb24> row = view.GetRow(y);
            byte bgB = (byte)(24 + (y * 64) / Math.Max(1, Height));
            for (int x = 0; x < Width; x++)
            {
                bool inBox = x >= bx && x < bx + boxSize && y >= by && y < by + boxSize;
                if (inBox)
                {
                    row[x] = new Rgb24(240, 185, 45);
                    continue;
                }

                int gx = (x + shiftX) & 31;
                int gy = (y + shiftY) & 31;
                byte checker = ((gx < 16) ^ (gy < 16)) ? (byte)36 : (byte)20;
                row[x] = new Rgb24(
                    (byte)(checker + ((x + shiftX) & 63)),
                    (byte)(checker + 18),
                    bgB);
            }
        }
    }

    public void Dispose() => Interlocked.Exchange(ref _disposed, 1);
}
