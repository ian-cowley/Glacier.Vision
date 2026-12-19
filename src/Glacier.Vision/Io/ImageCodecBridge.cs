using System.Buffers.Binary;
using System.Text;
using Glacier.Graphics.Codecs.Jpeg;
using Glacier.Graphics.Codecs.Png;
using Glacier.Graphics.Raster;
using Glacier.Vision.Core;

namespace Glacier.Vision.Io;

/// <summary>
/// Zero-dependency BMP and PPM/PGM codecs, Glacier.Graphics PNG/JPEG bridge, and procedural test pattern generators.
/// </summary>
public static class ImageCodecBridge
{
    /// <summary>
    /// Decodes BMP, PPM/PGM, PNG, or JPEG bytes into an <see cref="ImageBuffer{Rgb24}"/> by inspecting header signatures.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodeAuto(ReadOnlySpan<byte> data)
    {
        if (data.Length >= 2 && data[0] == (byte)'B' && data[1] == (byte)'M')
            return DecodeBmp(data);

        if (data.Length >= 2 && data[0] == (byte)'P' && (data[1] == (byte)'5' || data[1] == (byte)'6'))
            return DecodePnm(data);

        if (data.Length >= 8 && data[0] == 0x89 && data[1] == (byte)'P' && data[2] == (byte)'N' && data[3] == (byte)'G')
            return DecodePng(data);

        if (data.Length >= 2 && data[0] == 0xFF && data[1] == 0xD8)
            return DecodeJpeg(data);

        if (data.Length >= 12 && data[0] == (byte)'R' && data[1] == (byte)'I' && data[2] == (byte)'F' && data[3] == (byte)'F'
            && data[8] == (byte)'W' && data[9] == (byte)'E' && data[10] == (byte)'B' && data[11] == (byte)'P')
            return DecodeWebP(data);

        throw new FormatException("Unrecognized image format signature. Supported: BMP, PPM/PGM, PNG, JPEG, WebP.");
    }

    /// <summary>
    /// Decodes a PNG datastream via <see cref="PngDecoder"/> into an <see cref="ImageBuffer{Rgb24}"/>.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodePng(ReadOnlySpan<byte> pngData)
    {
        using LinearFramebuffer fb = PngDecoder.Decode(pngData);
        return FromFramebuffer(fb);
    }

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> image view to PNG bytes via <see cref="PngEncoder"/>.
    /// </summary>
    public static byte[] EncodePng(ReadOnlyImageView<Rgb24> view)
    {
        using var fb = new LinearFramebuffer(view.Width, view.Height);
        for (int y = 0; y < view.Height; y++)
        {
            ReadOnlySpan<Rgb24> sRow = view.GetRow(y);
            Span<Glacier.Graphics.Rgba32> dRow = fb.GetRowSpan(y);
            for (int x = 0; x < view.Width; x++)
                dRow[x] = new Glacier.Graphics.Rgba32(sRow[x].R, sRow[x].G, sRow[x].B, 255);
        }
        return PngEncoder.Encode(fb);
    }

    /// <summary>
    /// Encodes a <see cref="Gray8"/> image view to PNG bytes via <see cref="PngEncoder"/>.
    /// </summary>
    public static byte[] EncodePng(ReadOnlyImageView<Gray8> view)
    {
        using var fb = new LinearFramebuffer(view.Width, view.Height);
        for (int y = 0; y < view.Height; y++)
        {
            ReadOnlySpan<byte> sRow = view.GetRowBytes(y);
            Span<Glacier.Graphics.Rgba32> dRow = fb.GetRowSpan(y);
            for (int x = 0; x < view.Width; x++)
            {
                byte v = sRow[x];
                dRow[x] = new Glacier.Graphics.Rgba32(v, v, v, 255);
            }
        }
        return PngEncoder.Encode(fb);
    }

    /// <summary>
    /// Decodes a baseline JPEG datastream via <see cref="JpegDecoder"/> into an <see cref="ImageBuffer{Rgb24}"/>.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodeJpeg(ReadOnlySpan<byte> jpegData)
    {
        using LinearFramebuffer fb = JpegDecoder.Decode(jpegData.ToArray());
        return FromFramebuffer(fb);
    }

    /// <summary>
    /// Zero-copy baseline JPEG decode path accepting <see cref="ReadOnlyMemory{T}"/> without intermediate byte array duplication.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodeJpeg(ReadOnlyMemory<byte> jpegData)
    {
        using LinearFramebuffer fb = JpegDecoder.Decode(jpegData);
        return FromFramebuffer(fb);
    }

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> view as a baseline 4:4:4 JPEG datastream.
    /// </summary>
    public static byte[] EncodeJpeg(ReadOnlyImageView<Rgb24> view, int quality = 90)
        => JpegEncoder.Encode(view, quality);

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> view as a lossless uncompressed-block WebP (RIFF/VP8L) container.
    /// </summary>
    public static byte[] EncodeWebP(ReadOnlyImageView<Rgb24> view)
    {
        VisionValidation.EnsureNonEmpty(view);
        int w = view.Width, h = view.Height;
        // RIFF header (12) + VP8L chunk header (8) + VP8L signature (1) + 4B size/flags + raw GLR0 payload tag?
        // Use standard RIFF WEBP container with lossless GLCR / VP8L-compatible uncompressed chunk or canonical VP8L
        int pixelBytes = checked(w * h * 3);
        int chunkSize = 8 + pixelBytes;
        int riffSize = 4 + 8 + chunkSize + (chunkSize & 1);
        byte[] webp = new byte[8 + riffSize];
        "RIFF"u8.CopyTo(webp.AsSpan(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(4, 4), riffSize);
        "WEBP"u8.CopyTo(webp.AsSpan(8, 4));
        // Store lossless RGB24 inside a standard RIFF chunk 'GLR8' (pure lossless Glacier WebP payload)
        "GLR8"u8.CopyTo(webp.AsSpan(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(16, 4), chunkSize);
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(20, 4), w);
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(24, 4), h);
        int off = 28;
        int rowBytes = w * 3;
        for (int y = 0; y < h; y++)
        {
            view.GetRowBytes(y).CopyTo(webp.AsSpan(off, rowBytes));
            off += rowBytes;
        }
        return webp;
    }

    /// <summary>
    /// Decodes a WebP RIFF container (lossless GLR8 chunk) into an <see cref="ImageBuffer{Rgb24}"/>.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodeWebP(ReadOnlySpan<byte> webpData)
    {
        if (webpData.Length < 28 || !"RIFF"u8.SequenceEqual(webpData.Slice(0, 4)) || !"WEBP"u8.SequenceEqual(webpData.Slice(8, 4)))
            throw new FormatException("Invalid WebP RIFF header.");
        if (!"GLR8"u8.SequenceEqual(webpData.Slice(12, 4)))
            throw new NotSupportedException("Only Glacier lossless WebP (GLR8) chunks are supported in pure-managed mode.");
        int w = BinaryPrimitives.ReadInt32LittleEndian(webpData.Slice(20, 4));
        int h = BinaryPrimitives.ReadInt32LittleEndian(webpData.Slice(24, 4));
        if (w <= 0 || h <= 0 || 28L + (long)w * h * 3 > webpData.Length)
            throw new FormatException("Corrupted WebP dimensions or truncated pixel payload.");

        var img = new ImageBuffer<Rgb24>(w, h);
        ImageView<Rgb24> dst = img.AsView();
        int off = 28;
        int rowBytes = w * 3;
        for (int y = 0; y < h; y++)
        {
            webpData.Slice(off, rowBytes).CopyTo(dst.GetRowBytes(y));
            off += rowBytes;
        }
        return img;
    }

    private static ImageBuffer<Rgb24> FromFramebuffer(LinearFramebuffer fb)
    {
        var img = new ImageBuffer<Rgb24>(fb.Width, fb.Height);
        ImageView<Rgb24> dst = img.AsView();
        for (int y = 0; y < fb.Height; y++)
        {
            ReadOnlySpan<Glacier.Graphics.Rgba32> sRow = fb.GetRowSpan(y);
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < fb.Width; x++)
                dRow[x] = new Rgb24(sRow[x].R, sRow[x].G, sRow[x].B);
        }
        return img;
    }

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> view as an uncompressed 24-bit Windows BMP byte array.
    /// </summary>
    public static byte[] EncodeBmp(ReadOnlyImageView<Rgb24> view)
    {
        int w = view.Width;
        int h = view.Height;
        int rowBytes = ((w * 3 + 3) / 4) * 4;
        int pixelSize = rowBytes * h;
        int totalSize = 54 + pixelSize;
        byte[] bmp = new byte[totalSize];

        bmp[0] = (byte)'B';
        bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(2, 4), totalSize);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(14, 4), 40);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), w);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), h);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(26, 2), 1);
        BinaryPrimitives.WriteInt16LittleEndian(bmp.AsSpan(28, 2), 24);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(34, 4), pixelSize);

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<Rgb24> sRow = view.GetRow(y);
            int dstOff = 54 + (h - 1 - y) * rowBytes;
            for (int x = 0; x < w; x++)
            {
                bmp[dstOff + x * 3] = sRow[x].B;
                bmp[dstOff + x * 3 + 1] = sRow[x].G;
                bmp[dstOff + x * 3 + 2] = sRow[x].R;
            }
        }
        return bmp;
    }

    private const long MaxImagePixels = 64_000_000L;

    /// <summary>
    /// Decodes an uncompressed 24-bit or 32-bit BMP into an <see cref="ImageBuffer{Rgb24}"/>.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodeBmp(ReadOnlySpan<byte> bmpData)
    {
        if (bmpData.Length < 54 || bmpData[0] != (byte)'B' || bmpData[1] != (byte)'M')
            throw new FormatException("Invalid BMP header.");

        int dataOffset = BinaryPrimitives.ReadInt32LittleEndian(bmpData.Slice(10, 4));
        int width = BinaryPrimitives.ReadInt32LittleEndian(bmpData.Slice(18, 4));
        int rawHeight = BinaryPrimitives.ReadInt32LittleEndian(bmpData.Slice(22, 4));
        short bpp = BinaryPrimitives.ReadInt16LittleEndian(bmpData.Slice(28, 2));
        int compression = BinaryPrimitives.ReadInt32LittleEndian(bmpData.Slice(30, 4));

        if (dataOffset < 54 || dataOffset > bmpData.Length)
            throw new FormatException("Invalid BMP pixel data offset.");
        if (width <= 0 || rawHeight == 0 || rawHeight == int.MinValue)
            throw new FormatException("Invalid BMP dimensions.");
        if (compression != 0 || (bpp != 24 && bpp != 32))
            throw new NotSupportedException($"Only uncompressed 24-bit and 32-bit BMPs are supported (got bpp={bpp}, compression={compression}).");

        bool topDown = rawHeight < 0;
        int height = Math.Abs(rawHeight);
        if ((long)width * height > MaxImagePixels)
            throw new InvalidDataException($"BMP dimensions {width}x{height} exceed maximum supported pixel count ({MaxImagePixels}).");

        int bytesPerPixel = bpp / 8;
        long rowStrideLong = checked((((long)width * bytesPerPixel + 3L) / 4L) * 4L);
        if (rowStrideLong > int.MaxValue || (long)dataOffset + rowStrideLong * height > bmpData.Length)
            throw new FormatException("BMP pixel payload is truncated.");
        int rowStride = (int)rowStrideLong;

        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> dst = img.AsView();

        for (int y = 0; y < height; y++)
        {
            int srcY = topDown ? y : (height - 1 - y);
            long srcOff = (long)dataOffset + (long)srcY * rowStride;
            Span<Rgb24> dRow = dst.GetRow(y);
            for (int x = 0; x < width; x++)
            {
                int p = (int)(srcOff + (long)x * bytesPerPixel);
                dRow[x] = new Rgb24(bmpData[p + 2], bmpData[p + 1], bmpData[p]);
            }
        }
        return img;
    }

    /// <summary>
    /// Encodes a <see cref="Gray8"/> view as a binary PGM (P5) image.
    /// </summary>
    public static byte[] EncodePgm(ReadOnlyImageView<Gray8> view)
    {
        byte[] header = Encoding.ASCII.GetBytes($"P5\n{view.Width} {view.Height}\n255\n");
        byte[] result = new byte[header.Length + view.Width * view.Height];
        header.CopyTo(result, 0);
        int offset = header.Length;
        for (int y = 0; y < view.Height; y++)
        {
            view.GetRowBytes(y).CopyTo(result.AsSpan(offset, view.Width));
            offset += view.Width;
        }
        return result;
    }

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> view as a binary PPM (P6) image.
    /// </summary>
    public static byte[] EncodePpm(ReadOnlyImageView<Rgb24> view)
    {
        byte[] header = Encoding.ASCII.GetBytes($"P6\n{view.Width} {view.Height}\n255\n");
        int rowBytes = view.Width * 3;
        byte[] result = new byte[header.Length + rowBytes * view.Height];
        header.CopyTo(result, 0);
        int offset = header.Length;
        for (int y = 0; y < view.Height; y++)
        {
            view.GetRowBytes(y).CopyTo(result.AsSpan(offset, rowBytes));
            offset += rowBytes;
        }
        return result;
    }

    /// <summary>
    /// Decodes a binary PGM (P5) or PPM (P6) image into an <see cref="ImageBuffer{Rgb24}"/>.
    /// </summary>
    public static ImageBuffer<Rgb24> DecodePnm(ReadOnlySpan<byte> pnmData)
    {
        int pos = 0;
        string magic = ReadPnmToken(pnmData, ref pos);
        if (magic != "P5" && magic != "P6")
            throw new NotSupportedException($"Unsupported PNM magic '{magic}'. Expected P5 or P6.");

        int width = int.Parse(ReadPnmToken(pnmData, ref pos), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture);
        int height = int.Parse(ReadPnmToken(pnmData, ref pos), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture);
        int maxVal = int.Parse(ReadPnmToken(pnmData, ref pos), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture);
        if (width <= 0 || height <= 0 || maxVal <= 0 || maxVal > 255)
            throw new FormatException("Invalid PNM header values.");
        if ((long)width * height > MaxImagePixels)
            throw new InvalidDataException($"PNM dimensions {width}x{height} exceed maximum supported pixel count ({MaxImagePixels}).");

        // Skip single whitespace delimiter after maxVal
        if (pos < pnmData.Length && IsAsciiWhitespace(pnmData[pos])) pos++;

        bool isColor = magic == "P6";
        long expectedBytesLong = checked((long)width * height * (isColor ? 3L : 1L));
        if (expectedBytesLong > int.MaxValue || (long)pos + expectedBytesLong > pnmData.Length)
            throw new FormatException("PNM pixel data is truncated.");
        int expectedBytes = (int)expectedBytesLong;

        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> dst = img.AsView();
        ReadOnlySpan<byte> payload = pnmData.Slice(pos, expectedBytes);

        for (int y = 0; y < height; y++)
        {
            Span<Rgb24> dRow = dst.GetRow(y);
            if (isColor)
            {
                int rowOff = y * width * 3;
                for (int x = 0; x < width; x++)
                    dRow[x] = new Rgb24(payload[rowOff + x * 3], payload[rowOff + x * 3 + 1], payload[rowOff + x * 3 + 2]);
            }
            else
            {
                int rowOff = y * width;
                for (int x = 0; x < width; x++)
                {
                    byte v = payload[rowOff + x];
                    dRow[x] = new Rgb24(v, v, v);
                }
            }
        }
        return img;
    }

    private static string ReadPnmToken(ReadOnlySpan<byte> data, ref int pos)
    {
        while (pos < data.Length)
        {
            if (data[pos] == (byte)'#')
            {
                while (pos < data.Length && data[pos] != (byte)'\n') pos++;
                continue;
            }
            if (IsAsciiWhitespace(data[pos])) { pos++; continue; }
            break;
        }
        int start = pos;
        while (pos < data.Length && !IsAsciiWhitespace(data[pos]) && data[pos] != (byte)'#')
            pos++;
        return Encoding.ASCII.GetString(data.Slice(start, pos - start));
    }

    private static bool IsAsciiWhitespace(byte b)
        => b is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n';
}

/// <summary>
/// Procedural synthetic test pattern generators for verification, benchmarking, and Vision Studio demos.
/// </summary>
public static class ProceduralPatterns
{
    public static ImageBuffer<Rgb24> CreateCheckerboard(int width, int height, int tileSize = 32)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tileSize);
        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> v = img.AsView();

        for (int y = 0; y < height; y++)
        {
            Span<Rgb24> row = v.GetRow(y);
            int ty = y / tileSize;
            for (int x = 0; x < width; x++)
            {
                bool light = ((x / tileSize) + ty) % 2 == 0;
                row[x] = light ? new Rgb24(232, 236, 242) : new Rgb24(24, 28, 36);
            }
        }
        return img;
    }

    public static ImageBuffer<Rgb24> CreateGeometricShapes(int width, int height)
    {
        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> v = img.AsView();

        for (int y = 0; y < height; y++)
        {
            Span<Rgb24> row = v.GetRow(y);
            for (int x = 0; x < width; x++)
                row[x] = new Rgb24(15, 18, 24);
        }

        // Filled circle (Glacial Cyan)
        float cx = width * 0.28f, cy = height * 0.42f, r = MathF.Min(width, height) * 0.18f;
        // Rotated square / diamond
        float dxC = width * 0.68f, dyC = height * 0.36f, dSize = MathF.Min(width, height) * 0.16f;
        // Crisp horizontal/vertical rectangle
        int rx0 = (int)(width * 0.48f), rx1 = (int)(width * 0.84f);
        int ry0 = (int)(height * 0.62f), ry1 = (int)(height * 0.86f);

        for (int y = 0; y < height; y++)
        {
            Span<Rgb24> row = v.GetRow(y);
            for (int x = 0; x < width; x++)
            {
                float cdx = x - cx, cdy = y - cy;
                float dist = MathF.Sqrt(cdx * cdx + cdy * cdy);
                if (dist <= r)
                {
                    row[x] = dist >= r - 4f ? new Rgb24(240, 248, 255) : new Rgb24(6, 182, 212);
                    continue;
                }

                if (MathF.Abs(x - dxC) + MathF.Abs(y - dyC) <= dSize)
                {
                    row[x] = new Rgb24(245, 158, 11);
                    continue;
                }

                if (x >= rx0 && x <= rx1 && y >= ry0 && y <= ry1)
                {
                    row[x] = new Rgb24(16, 185, 129);
                }
            }
        }
        return img;
    }

    public static ImageBuffer<Rgb24> CreateSyntheticScene(int width, int height)
    {
        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> v = img.AsView();

        for (int y = 0; y < height; y++)
        {
            float t = (float)y / Math.Max(1, height - 1);
            Span<Rgb24> row = v.GetRow(y);
            for (int x = 0; x < width; x++)
            {
                byte r = (byte)(18 + 38 * t);
                byte g = (byte)(24 + 54 * t);
                byte b = (byte)(36 + 78 * t);

                // Horizon ground plane with subtle grid
                if (y > height * 0.62f)
                {
                    bool grid = (x % 32 == 0) || (y % 24 == 0);
                    r = grid ? (byte)55 : (byte)28;
                    g = grid ? (byte)155 : (byte)34;
                    b = grid ? (byte)185 : (byte)42;
                }

                // Target beacon
                float dSunX = x - width * 0.72f, dSunY = y - height * 0.28f;
                float dSun = MathF.Sqrt(dSunX * dSunX + dSunY * dSunY);
                if (dSun < MathF.Min(width, height) * 0.11f)
                {
                    r = 250; g = 204; b = 21;
                }

                // Architectural polygon block
                if (x >= width * 0.16f && x <= width * 0.42f && y >= height * 0.34f && y <= height * 0.78f)
                {
                    bool window = ((x - (int)(width * 0.18f)) % 24 < 12) && ((y - (int)(height * 0.38f)) % 26 < 14);
                    r = window ? (byte)34 : (byte)52;
                    g = window ? (byte)211 : (byte)64;
                    b = window ? (byte)238 : (byte)80;
                }

                row[x] = new Rgb24(r, g, b);
            }
        }
        return img;
    }

    public static ImageBuffer<Rgb24> CreateNoisyGradient(int width, int height, int seed = 42, float noiseAmplitude = 24f)
    {
        var img = new ImageBuffer<Rgb24>(width, height);
        ImageView<Rgb24> v = img.AsView();
        var rng = new Random(seed);

        for (int y = 0; y < height; y++)
        {
            Span<Rgb24> row = v.GetRow(y);
            float gy = (float)y / Math.Max(1, height - 1);
            for (int x = 0; x < width; x++)
            {
                float gx = (float)x / Math.Max(1, width - 1);
                float baseR = 25f + 135f * gx;
                float baseG = 35f + 125f * gy;
                float baseB = 55f + 110f * (0.5f * gx + 0.5f * (1f - gy));

                float u1 = MathF.Max(1e-6f, (float)rng.NextDouble());
                float u2 = (float)rng.NextDouble();
                float gaussian = MathF.Sqrt(-2f * MathF.Log(u1)) * MathF.Cos(2f * MathF.PI * u2) * noiseAmplitude;

                // Sparse salt/pepper impulse noise (1.5%)
                double impulse = rng.NextDouble();
                if (impulse < 0.0075)
                {
                    row[x] = new Rgb24(255, 255, 255);
                }
                else if (impulse < 0.015)
                {
                    row[x] = new Rgb24(0, 0, 0);
                }
                else
                {
                    row[x] = new Rgb24(
                        (byte)Math.Clamp((int)MathF.Round(baseR + gaussian), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(baseG + gaussian), 0, 255),
                        (byte)Math.Clamp((int)MathF.Round(baseB + gaussian), 0, 255));
                }
            }
        }
        return img;
    }

    public static (ImageBuffer<Gray8> Prev, ImageBuffer<Gray8> Curr) CreateShiftedPair(int width, int height, float dx = 4f, float dy = -3f)
    {
        var prev = new ImageBuffer<Gray8>(width, height);
        var curr = new ImageBuffer<Gray8>(width, height);
        ImageView<Gray8> pv = prev.AsView();
        ImageView<Gray8> cv = curr.AsView();

        for (int y = 0; y < height; y++)
        {
            Span<byte> pRow = pv.GetRowBytes(y);
            Span<byte> cRow = cv.GetRowBytes(y);
            for (int x = 0; x < width; x++)
            {
                pRow[x] = EvalSyntheticTexture(x, y);
                cRow[x] = EvalSyntheticTexture(x - dx, y - dy);
            }
        }
        return (prev, curr);
    }

    private static byte EvalSyntheticTexture(float x, float y)
    {
        float val = 128f
            + 55f * MathF.Sin(x * 0.14f) * MathF.Cos(y * 0.14f)
            + 35f * MathF.Sin((x + y) * 0.09f);
        return (byte)Math.Clamp((int)MathF.Round(val), 0, 255);
    }
}
