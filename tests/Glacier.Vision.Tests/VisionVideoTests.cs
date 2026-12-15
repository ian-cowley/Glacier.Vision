using System.Runtime.InteropServices;
using System.Text;
using Glacier.Vision.App.Services;
using Glacier.Vision.Core;
using Glacier.Vision.Video;
using Xunit;

namespace Glacier.Vision.Tests;

public class VisionVideoTests
{
    [Fact]
    public void ProceduralFrameSource_AndMjpegAviRecorder_ProduceValidAviStream()
    {
        using var source = new ProceduralFrameSource(160, 120, 24.0, totalFrames: 6);
        using var frame = new ImageBuffer<Rgb24>(160, 120);
        using var ms = new MemoryStream();

        using (var recorder = new MjpegAviVideoRecorder(ms, leaveOpen: true, 160, 120, 24.0, jpegQuality: 85))
        {
            int read = 0;
            while (source.TryReadNextFrame(frame, out TimeSpan ts))
            {
                Assert.Equal(TimeSpan.FromSeconds(read / 24.0), ts);
                recorder.WriteFrame(frame.AsReadOnlyView());
                read++;
            }
            Assert.Equal(6, read);
            Assert.Equal(6, recorder.FrameCount);
        }

        byte[] avi = ms.ToArray();
        Assert.True(avi.Length > 2048);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(avi, 0, 4));
        Assert.Equal("AVI ", Encoding.ASCII.GetString(avi, 8, 4));
        Assert.Contains("MJPG", Encoding.ASCII.GetString(avi, 0, Math.Min(avi.Length, 256)));
        Assert.True(source.Seek(TimeSpan.FromSeconds(2.0 / 24.0)));
        Assert.True(source.TryReadNextFrame(frame, out TimeSpan seekTs));
        Assert.Equal(TimeSpan.FromSeconds(2.0 / 24.0), seekTs);
    }

    [Fact]
    public void MediaFoundationAndFFmpeg_ReportHardwareHonestly_AndRejectInvalidPaths()
    {
        Assert.Equal(OperatingSystem.IsWindows(), MediaFoundationVideoSource.IsSupported);

        string missingPath = Path.Combine(Path.GetTempPath(), $"missing_{Guid.NewGuid():N}.mp4");
        if (OperatingSystem.IsWindows())
            Assert.ThrowsAny<Exception>(() => MediaFoundationVideoSource.OpenFile(missingPath));
        else
            Assert.Throws<PlatformNotSupportedException>(() => MediaFoundationVideoSource.OpenFile(missingPath));

        string[] hwAccels = FFmpegVideoSource.GetAvailableHardwareAccelerators();
        if (!FFmpegVideoSource.IsAvailable)
        {
            Assert.Empty(hwAccels);
            Assert.Throws<DllNotFoundException>(() => FFmpegVideoSource.Open(missingPath));
        }
        else
        {
            Assert.ThrowsAny<IOException>(() => FFmpegVideoSource.Open(missingPath));
        }
    }

    [Fact]
    public void WorkbenchService_VideoSteppingProducesRealOpticalFlow_StaticFrameProducesNone()
    {
        using var svc = new VisionWorkbenchService();
        // Single static frame with no history must NOT synthesize fake (3, -2) optical flow
        Assert.Empty(svc.LatestResult.FlowVectors);
        Assert.NotEmpty(svc.LatestResult.OriginalRgbaBytes);
        Assert.NotEmpty(svc.LatestResult.ProcessedRgbaBytes);
        Assert.Equal(svc.LatestResult.Width * svc.LatestResult.Height * 4, svc.LatestResult.ProcessedRgbaBytes.Length);

        // Start live procedural video and step forward: frame-to-frame difference produces real Lucas-Kanade vectors
        svc.StartProceduralVideoStream(240, 180);
        Assert.True(svc.StepVideoFrame());
        Assert.NotEmpty(svc.LatestResult.FlowVectors);
        Assert.Contains(svc.LatestResult.FlowVectors, v => v.Valid && (MathF.Abs(v.Dx) > 0.25f || MathF.Abs(v.Dy) > 0.25f));
    }
}
