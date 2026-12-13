using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Xunit;

namespace Glacier.Vision.Tests;

public class ImageBufferAndColorTests
{
    [Fact]
    public void ImageBuffer_FactoriesViewsSlicingCopyAndGuards_Work()
    {
        using var gBuf = ImageBuffer.CreateGray8(17, 13);
        using var rBuf = ImageBuffer.CreateRgb24(17, 13);
        using var aBuf = ImageBuffer.CreateRgba32(17, 13);
        using var fBuf = ImageBuffer.CreateFloat32(17, 13);

        Assert.Equal(17, gBuf.Width);
        Assert.Equal(13, gBuf.Height);
        Assert.True(gBuf.AsByteSpan().Length >= gBuf.ElementCount);

        gBuf.AsView().Fill(new Gray8(42));
        Assert.Equal((byte)42, gBuf.GetRowSpan(0)[0].Value);
        gBuf.Clear();
        Assert.Equal((byte)0, gBuf.GetRowSpan(0)[0].Value);

        // Pixel struct helpers
        var rgb = new Rgb24(10, 20, 30);
        Assert.Equal((byte)18, rgb.ToGray8().Value);
        Assert.Equal(new Rgba32(10, 20, 30, 128), rgb.ToRgba32(128));
        Assert.Equal(rgb, new Rgba32(10, 20, 30, 255).ToRgb24());
        Assert.Equal((byte)18, new Rgba32(10, 20, 30, 255).ToGray8().Value);
        Float32 f32 = 3.5f;
        float fv = f32;
        Assert.Equal(3.5f, fv);

        // RectI helpers
        var rect = new RectI(5, 6, 10, 8);
        Assert.Equal(80, rect.Area);
        Assert.True(rect.Contains(5, 6));
        Assert.False(rect.Contains(15, 6));
        Assert.False(rect.Contains(5, 14));
        Assert.Equal(0, new RectI(0, 0, -1, 5).Area);

        // Contiguous initialData constructor + CopyTo + ROI slice (non-contiguous)
        Gray8[] raw = new Gray8[17 * 13];
        for (int i = 0; i < raw.Length; i++) raw[i] = (byte)(i & 255);
        using var initBuf = new ImageBuffer<Gray8>(17, 13, raw);
        using var cloned = initBuf.Clone();
        Assert.Equal(initBuf.GetRowSpan(7)[9], cloned.GetRowSpan(7)[9]);

        ImageView<Gray8> roiDst = gBuf.AsView().Slice(2, 2, 5, 4);
        ImageView<Gray8> roiSrc = cloned.AsView().Slice(2, 2, 5, 4);
        roiSrc.CopyTo(roiDst);
        Assert.Equal(cloned.GetRowSpan(2)[2], gBuf.GetRowSpan(2)[2]);

        roiDst.Fill(new Gray8(99));
        Assert.Equal((byte)99, gBuf.GetRowSpan(3)[4].Value);

        var emptyRoi = gBuf.AsView().Slice(0, 0, 0, 0);
        Assert.True(emptyRoi.IsEmpty);
        var roEmptyRoi = gBuf.AsReadOnlyView().Slice(0, 0, 0, 0);
        Assert.True(roEmptyRoi.IsEmpty);

        // Bounds and argument guards
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = new ImageBuffer<Gray8>(0, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = new ImageBuffer<Gray8>(5, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.GetRowSpan(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.AsReadOnlyView().GetRow(99));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.AsView()[-1, 0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.AsReadOnlyView()[0, 99]);
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.AsView().Slice(15, 0, 5, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = gBuf.AsReadOnlyView().Slice(0, 10, 5, 5));
        Assert.Throws<ArgumentException>(() => gBuf.AsView().CopyTo(gBuf.AsView().Slice(2, 2, 5, 4)));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = new ImageView<Gray8>(Span<Gray8>.Empty, 4, 4, 2));
        Assert.Throws<ArgumentException>(() => _ = new ImageView<Gray8>(new Gray8[4], 4, 4, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => _ = new ReadOnlyImageView<Gray8>(ReadOnlySpan<Gray8>.Empty, 4, 4, 2));
        Assert.Throws<ArgumentException>(() => _ = new ReadOnlyImageView<Gray8>(new Gray8[4], 4, 4, 4));

        // ClampMirror + Validation guards
        Assert.Equal(0, VisionValidation.ClampMirror(-2, 1));
        Assert.Equal(2, VisionValidation.ClampMirror(-2, 5));
        Assert.Equal(2, VisionValidation.ClampMirror(6, 5));
        Assert.Throws<ArgumentException>(() => VisionValidation.EnsureNonEmpty(gBuf.AsReadOnlyView().Slice(0, 0, 0, 0)));
        Assert.Throws<ArgumentException>(() => VisionValidation.EnsureNonEmpty(gBuf.AsView().Slice(0, 0, 0, 0)));

        gBuf.Dispose();
        gBuf.Dispose(); // idempotent dispose
        Assert.True(gBuf.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => gBuf.AsView());
        Assert.Throws<ObjectDisposedException>(() => gBuf.AsReadOnlyView());
        Assert.Throws<ObjectDisposedException>(() => gBuf.Clear());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(129)]
    public void Rgb24AndRgba32ToGray8_AndBack_MatchExact(int width)
    {
        const int height = 5;
        using var rgb = new ImageBuffer<Rgb24>(width, height);
        using var rgba = new ImageBuffer<Rgba32>(width, height);
        using var gray = new ImageBuffer<Gray8>(width, height);
        using var rgbOut = new ImageBuffer<Rgb24>(width, height);
        using var rgbaOut = new ImageBuffer<Rgba32>(width, height);

        ImageView<Rgb24> rv = rgb.AsView();
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                rv[x, y] = new Rgb24((byte)((x * 37 + y * 13) & 255), (byte)((x * 59 + y * 71) & 255), (byte)((x * 97 + y * 19) & 255));

        ColorConverter.Rgb24ToRgba32(rgb.AsReadOnlyView(), rgba.AsView(), alpha: 210);
        ColorConverter.Rgba32ToRgb24(rgba.AsReadOnlyView(), rgbOut.AsView());
        Assert.Equal(rv[width - 1, height - 1], rgbOut.AsReadOnlyView()[width - 1, height - 1]);

        ColorConverter.Rgb24ToGray8(rgb.AsReadOnlyView(), gray.AsView());
        ReadOnlyImageView<Gray8> gv = gray.AsReadOnlyView();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                Rgb24 p = rv[x, y];
                byte expected = (byte)((77 * p.R + 150 * p.G + 29 * p.B + 128) >> 8);
                Assert.Equal(expected, gv[x, y].Value);
            }
        }

        ColorConverter.Rgba32ToGray8(rgba.AsReadOnlyView(), gray.AsView());
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                Rgb24 p = rv[x, y];
                byte expected = (byte)((77 * p.R + 150 * p.G + 29 * p.B + 128) >> 8);
                Assert.Equal(expected, gv[x, y].Value);
            }
        }

        ColorConverter.Gray8ToRgb24(gv, rgbOut.AsView());
        ColorConverter.Gray8ToRgba32(gv, rgbaOut.AsView(), alpha: 200);
        Assert.Equal(gv[0, 0].Value, rgbOut.AsReadOnlyView()[0, 0].R);
        Assert.Equal((byte)200, rgbaOut.AsReadOnlyView()[width - 1, 0].A);
    }

    [Fact]
    public void HsvAndLab_AllHueSectorsAndNegativeHueWrap_RoundTripAccurately()
    {
        // Covers all 6 HSV hue sectors (<60, <120, <180, <240, <300, >=300) + gray + low-sRGB Lab linear segment
        Rgb24[] samples =
        [
            new(0, 0, 0),
            new(2, 3, 4),          // sRGB linear <= 0.04045 path
            new(255, 255, 255),
            new(255, 40, 10),      // < 60
            new(200, 240, 20),     // < 120
            new(20, 240, 140),     // < 180
            new(6, 182, 212),      // < 240
            new(140, 30, 230),     // < 300
            new(240, 20, 110),     // >= 300 (hits negative g-b before +360)
            new(128, 128, 128)
        ];

        using var src = new ImageBuffer<Rgb24>(samples.Length, 1);
        using var hsv = new ImageBuffer<HsvF>(samples.Length, 1);
        using var lab = new ImageBuffer<LabF>(samples.Length, 1);
        using var outHsv = new ImageBuffer<Rgb24>(samples.Length, 1);
        using var outLab = new ImageBuffer<Rgb24>(samples.Length, 1);

        samples.CopyTo(src.GetRowSpan(0));

        ColorConverter.Rgb24ToHsv(src.AsReadOnlyView(), hsv.AsView());
        // Inject negative hue to cover negative wrap in HsvToRgb24
        hsv.GetRowSpan(0)[0] = new HsvF(-30f, 0.5f, 0.5f);
        ColorConverter.HsvToRgb24(hsv.AsReadOnlyView(), outHsv.AsView());
        // Restore index 0 for clean test
        ColorConverter.Rgb24ToHsv(src.AsReadOnlyView(), hsv.AsView());
        ColorConverter.HsvToRgb24(hsv.AsReadOnlyView(), outHsv.AsView());

        ColorConverter.Rgb24ToLab(src.AsReadOnlyView(), lab.AsView());
        ColorConverter.LabToRgb24(lab.AsReadOnlyView(), outLab.AsView());

        ReadOnlySpan<Rgb24> hRow = outHsv.GetRowSpan(0);
        ReadOnlySpan<Rgb24> lRow = outLab.GetRowSpan(0);
        for (int i = 0; i < samples.Length; i++)
        {
            Assert.InRange(Math.Abs(samples[i].R - hRow[i].R), 0, 1);
            Assert.InRange(Math.Abs(samples[i].G - hRow[i].G), 0, 1);
            Assert.InRange(Math.Abs(samples[i].B - hRow[i].B), 0, 1);

            Assert.InRange(Math.Abs(samples[i].R - lRow[i].R), 0, 2);
            Assert.InRange(Math.Abs(samples[i].G - lRow[i].G), 0, 2);
            Assert.InRange(Math.Abs(samples[i].B - lRow[i].B), 0, 2);
        }

        Assert.InRange(lab.GetRowSpan(0)[2].L, 99.5f, 100.5f);

        // Dimension mismatch guard
        using var wrong = ImageBuffer.CreateGray8(3, 1);
        Assert.Throws<ArgumentException>(() => ColorConverter.Rgb24ToGray8(src.AsReadOnlyView(), wrong.AsView()));
    }
}
