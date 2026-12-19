using System.Buffers.Binary;
using System.Text;
using Glacier.Vision.Core;
using Glacier.Vision.Io;
using Xunit;

namespace Glacier.Vision.Tests;

public class SecurityHardeningTests
{
    [Theory]
    [InlineData(-2_000_000_000, 4, 4, 24)]
    [InlineData(10, 4, 4, 24)]
    [InlineData(54, 4, int.MinValue, 24)]
    public void DecodeBmp_MalformedHeader_ThrowsFormatExceptionWithoutOom(int dataOffset, int width, int height, short bpp)
    {
        byte[] bmp = new byte[64];
        bmp[0] = (byte)'B';
        bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), dataOffset);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), width);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), height);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(28, 2), bpp);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(30, 4), 0);

        Assert.Throws<FormatException>(() => ImageCodecBridge.DecodeBmp(bmp));
    }

    [Fact]
    public void DecodeBmp_RowStrideOverflowWidth_ThrowsInvalidDataExceptionWithoutOom()
    {
        byte[] bmp = new byte[64];
        bmp[0] = (byte)'B';
        bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), 0x55555556);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), 1);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(28, 2), 24);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(30, 4), 0);

        Assert.Throws<InvalidDataException>(() => ImageCodecBridge.DecodeBmp(bmp));
    }

    [Fact]
    public void DecodeBmp_ExcessivePixelCount_ThrowsInvalidDataException()
    {
        byte[] bmp = new byte[64];
        bmp[0] = (byte)'B';
        bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), 10_000);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), 10_000);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(28, 2), 24);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(30, 4), 0);

        Assert.Throws<InvalidDataException>(() => ImageCodecBridge.DecodeBmp(bmp));
    }

    [Fact]
    public void DecodePnm_ExcessiveDimensions_ThrowsInvalidDataException()
    {
        byte[] pnm = Encoding.ASCII.GetBytes("P6\n10000 10000\n255\n");
        Assert.Throws<InvalidDataException>(() => ImageCodecBridge.DecodePnm(pnm));
    }

    [Fact]
    public void ImageViewSlice_IntegerOverflow_ThrowsArgumentOutOfRangeException()
    {
        using var buf = new ImageBuffer<Gray8>(16, 16);
        Assert.Throws<ArgumentOutOfRangeException>(() => buf.AsView().Slice(int.MaxValue, 0, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => buf.AsReadOnlyView().Slice(0, int.MaxValue, 1, 1));
    }

    [Fact]
    public void ClampMirror_IntMinValue_TerminatesInBounds()
    {
        int result = VisionValidation.ClampMirror(int.MinValue, 5);
        Assert.InRange(result, 0, 4);
    }

    [Fact]
    public void JpegEncoder_DimensionExceedsUInt16_ThrowsArgumentOutOfRange()
    {
        Rgb24[] wideRow = new Rgb24[65536];
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var view = new ReadOnlyImageView<Rgb24>(wideRow, 65536, 1, 65536);
            JpegEncoder.Encode(view);
        });
    }
}
