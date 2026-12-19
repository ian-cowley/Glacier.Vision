using System.Buffers.Binary;
using Glacier.Vision.Core;

namespace Glacier.Vision.Io;

/// <summary>
/// Pure C# baseline 4:4:4 JPEG encoder using standard ITU-T.81 FDCT, Annex K quantization/Huffman tables, and 0xFF byte stuffing.
/// Native AOT compatible with zero external dependencies.
/// </summary>
public static class JpegEncoder
{
    private static readonly byte[] ZigZag =
    [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ];

    private static readonly byte[] StdLumQuant =
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68,109,103, 77,
        24, 35, 55, 64, 81,104,113, 92,
        49, 64, 78, 87,103,121,120,101,
        72, 92, 95, 98,112,100,103, 99
    ];

    private static readonly byte[] StdChrQuant =
    [
        17, 18, 24, 47, 99, 99, 99, 99,
        18, 21, 26, 66, 99, 99, 99, 99,
        24, 26, 56, 99, 99, 99, 99, 99,
        47, 66, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99
    ];

    // Standard ITU-T.81 Annex K Huffman tables
    private static readonly byte[] DcLumBits = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    private static readonly byte[] DcLumVals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    private static readonly byte[] DcChrBits = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    private static readonly byte[] DcChrVals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    private static readonly byte[] AcLumBits = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
    private static readonly byte[] AcLumVals =
    [
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    ];

    private static readonly byte[] AcChrBits = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
    private static readonly byte[] AcChrVals =
    [
        0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
        0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
        0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
        0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
        0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
        0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
        0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
        0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
        0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
        0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    ];

    private static readonly (ushort Code, byte Len)[] DcLumEnc = BuildHuffmanEncTable(DcLumBits, DcLumVals);
    private static readonly (ushort Code, byte Len)[] DcChrEnc = BuildHuffmanEncTable(DcChrBits, DcChrVals);
    private static readonly (ushort Code, byte Len)[] AcLumEnc = BuildHuffmanEncTable(AcLumBits, AcLumVals);
    private static readonly (ushort Code, byte Len)[] AcChrEnc = BuildHuffmanEncTable(AcChrBits, AcChrVals);
    private static readonly float[] CosTable = BuildCosTable();

    private static float[] BuildCosTable()
    {
        var t = new float[64];
        for (int u = 0; u < 8; u++)
        {
            float cu = u == 0 ? 1f / MathF.Sqrt(2f) : 1f;
            for (int x = 0; x < 8; x++)
                t[u * 8 + x] = 0.5f * cu * MathF.Cos((2 * x + 1) * u * MathF.PI / 16f);
        }
        return t;
    }

    private static (ushort Code, byte Len)[] BuildHuffmanEncTable(byte[] bits, byte[] vals)
    {
        var table = new (ushort Code, byte Len)[256];
        int code = 0;
        int valIdx = 0;
        for (int len = 1; len <= 16; len++)
        {
            int count = bits[len - 1];
            for (int i = 0; i < count; i++)
            {
                table[vals[valIdx++]] = ((ushort)code, (byte)len);
                code++;
            }
            code <<= 1;
        }
        return table;
    }

    /// <summary>
    /// Encodes an <see cref="Rgb24"/> image view as a baseline 4:4:4 JPEG datastream.
    /// </summary>
    public static byte[] Encode(ReadOnlyImageView<Rgb24> view, int quality = 90)
    {
        VisionValidation.EnsureNonEmpty(view);
        if (view.Width > ushort.MaxValue || view.Height > ushort.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(view), $"JPEG dimensions ({view.Width}x{view.Height}) exceed maximum SOF0 size ({ushort.MaxValue}).");
        int q = Math.Clamp(quality, 1, 100);
        int scale = q < 50 ? 5000 / q : 200 - q * 2;

        Span<byte> qLum = stackalloc byte[64];
        Span<byte> qChr = stackalloc byte[64];
        for (int i = 0; i < 64; i++)
        {
            qLum[i] = (byte)Math.Clamp((StdLumQuant[i] * scale + 50) / 100, 1, 255);
            qChr[i] = (byte)Math.Clamp((StdChrQuant[i] * scale + 50) / 100, 1, 255);
        }

        using var ms = new MemoryStream(Math.Max(1024, view.Width * view.Height));

        // SOI
        ms.WriteByte(0xFF); ms.WriteByte(0xD8);

        // DQT (table 0 = lum, table 1 = chr)
        WriteDqt(ms, 0, qLum);
        WriteDqt(ms, 1, qChr);

        // SOF0 (Baseline DCT, 3 components 4:4:4)
        WriteSof0(ms, view.Width, view.Height);

        // DHT (DC 0, AC 0, DC 1, AC 1)
        WriteDht(ms, 0x00, DcLumBits, DcLumVals);
        WriteDht(ms, 0x10, AcLumBits, AcLumVals);
        WriteDht(ms, 0x01, DcChrBits, DcChrVals);
        WriteDht(ms, 0x11, AcChrBits, AcChrVals);

        // SOS
        WriteSos(ms);

        // Scan data
        var bw = new JpegBitWriter(ms);
        Span<float> yBlk = stackalloc float[64];
        Span<float> cbBlk = stackalloc float[64];
        Span<float> crBlk = stackalloc float[64];
        Span<float> dct = stackalloc float[64];
        Span<int> zz = stackalloc int[64];

        int prevY = 0, prevCb = 0, prevCr = 0;
        int w = view.Width, h = view.Height;

        for (int my = 0; my < h; my += 8)
        {
            for (int mx = 0; mx < w; mx += 8)
            {
                for (int by = 0; by < 8; by++)
                {
                    int sy = Math.Min(my + by, h - 1);
                    ReadOnlySpan<Rgb24> row = view.GetRow(sy);
                    for (int bx = 0; bx < 8; bx++)
                    {
                        Rgb24 px = row[Math.Min(mx + bx, w - 1)];
                        int idx = by * 8 + bx;
                        yBlk[idx] = (0.299f * px.R + 0.587f * px.G + 0.114f * px.B) - 128f;
                        cbBlk[idx] = (-0.168736f * px.R - 0.331264f * px.G + 0.5f * px.B);
                        crBlk[idx] = (0.5f * px.R - 0.418688f * px.G - 0.081312f * px.B);
                    }
                }

                prevY = EncodeComponentBlock(bw, yBlk, dct, zz, qLum, DcLumEnc, AcLumEnc, prevY);
                prevCb = EncodeComponentBlock(bw, cbBlk, dct, zz, qChr, DcChrEnc, AcChrEnc, prevCb);
                prevCr = EncodeComponentBlock(bw, crBlk, dct, zz, qChr, DcChrEnc, AcChrEnc, prevCr);
            }
        }

        bw.Flush();

        // EOI
        ms.WriteByte(0xFF); ms.WriteByte(0xD9);
        return ms.ToArray();
    }

    private static int EncodeComponentBlock(
        JpegBitWriter bw,
        ReadOnlySpan<float> spatial,
        Span<float> dct,
        Span<int> zz,
        ReadOnlySpan<byte> quant,
        (ushort Code, byte Len)[] dcHuff,
        (ushort Code, byte Len)[] acHuff,
        int prevDc)
    {
        ForwardDct8x8(spatial, dct);
        for (int k = 0; k < 64; k++)
        {
            int nat = ZigZag[k];
            zz[k] = (int)MathF.Round(dct[nat] / quant[nat]);
        }

        // DC
        int dc = zz[0];
        int diff = dc - prevDc;
        int cat = BitCategory(diff);
        bw.WriteBits(dcHuff[cat].Code, dcHuff[cat].Len);
        if (cat > 0)
        {
            int bits = diff < 0 ? diff + ((1 << cat) - 1) : diff;
            bw.WriteBits((uint)bits, cat);
        }

        // AC
        int zeroRun = 0;
        for (int k = 1; k < 64; k++)
        {
            int val = zz[k];
            if (val == 0)
            {
                zeroRun++;
            }
            else
            {
                while (zeroRun >= 16)
                {
                    bw.WriteBits(acHuff[0xF0].Code, acHuff[0xF0].Len);
                    zeroRun -= 16;
                }
                int acCat = BitCategory(val);
                int sym = (zeroRun << 4) | acCat;
                bw.WriteBits(acHuff[sym].Code, acHuff[sym].Len);
                int acBits = val < 0 ? val + ((1 << acCat) - 1) : val;
                bw.WriteBits((uint)acBits, acCat);
                zeroRun = 0;
            }
        }
        if (zeroRun > 0)
            bw.WriteBits(acHuff[0x00].Code, acHuff[0x00].Len);

        return dc;
    }

    private static void ForwardDct8x8(ReadOnlySpan<float> src, Span<float> dst)
    {
        Span<float> tmp = stackalloc float[64];
        ReadOnlySpan<float> cos = CosTable;

        for (int r = 0; r < 8; r++)
        {
            int rowOff = r * 8;
            for (int u = 0; u < 8; u++)
            {
                int uOff = u * 8;
                float sum = 0f;
                for (int x = 0; x < 8; x++)
                    sum += src[rowOff + x] * cos[uOff + x];
                tmp[rowOff + u] = sum;
            }
        }

        for (int u = 0; u < 8; u++)
        {
            for (int v = 0; v < 8; v++)
            {
                int vOff = v * 8;
                float sum = 0f;
                for (int y = 0; y < 8; y++)
                    sum += tmp[y * 8 + u] * cos[vOff + y];
                dst[v * 8 + u] = sum;
            }
        }
    }

    private static int BitCategory(int v)
    {
        int abs = v < 0 ? -v : v;
        int cat = 0;
        while (abs > 0) { abs >>= 1; cat++; }
        return cat;
    }

    private static void WriteDqt(Stream s, byte id, ReadOnlySpan<byte> table)
    {
        s.WriteByte(0xFF); s.WriteByte(0xDB);
        WriteU16BE(s, 67);
        s.WriteByte(id);
        for (int k = 0; k < 64; k++)
            s.WriteByte(table[ZigZag[k]]);
    }

    private static void WriteSof0(Stream s, int width, int height)
    {
        s.WriteByte(0xFF); s.WriteByte(0xC0);
        WriteU16BE(s, 17);
        s.WriteByte(8);
        WriteU16BE(s, (ushort)height);
        WriteU16BE(s, (ushort)width);
        s.WriteByte(3);
        s.WriteByte(1); s.WriteByte(0x11); s.WriteByte(0);
        s.WriteByte(2); s.WriteByte(0x11); s.WriteByte(1);
        s.WriteByte(3); s.WriteByte(0x11); s.WriteByte(1);
    }

    private static void WriteDht(Stream s, byte info, byte[] bits, byte[] vals)
    {
        s.WriteByte(0xFF); s.WriteByte(0xC4);
        WriteU16BE(s, (ushort)(2 + 1 + 16 + vals.Length));
        s.WriteByte(info);
        s.Write(bits, 0, 16);
        s.Write(vals, 0, vals.Length);
    }

    private static void WriteSos(Stream s)
    {
        s.WriteByte(0xFF); s.WriteByte(0xDA);
        WriteU16BE(s, 12);
        s.WriteByte(3);
        s.WriteByte(1); s.WriteByte(0x00);
        s.WriteByte(2); s.WriteByte(0x11);
        s.WriteByte(3); s.WriteByte(0x11);
        s.WriteByte(0); s.WriteByte(63); s.WriteByte(0);
    }

    private static void WriteU16BE(Stream s, ushort v)
    {
        s.WriteByte((byte)(v >> 8));
        s.WriteByte((byte)(v & 0xFF));
    }

    private sealed class JpegBitWriter(Stream stream)
    {
        private ulong _bitBuffer;
        private int _bitCount;

        public void WriteBits(uint bits, int len)
        {
            _bitBuffer = (_bitBuffer << len) | (bits & ((1u << len) - 1u));
            _bitCount += len;
            while (_bitCount >= 8)
            {
                _bitCount -= 8;
                byte b = (byte)((_bitBuffer >> _bitCount) & 0xFF);
                stream.WriteByte(b);
                if (b == 0xFF)
                    stream.WriteByte(0x00);
            }
        }

        public void Flush()
        {
            if (_bitCount > 0)
            {
                int pad = 8 - _bitCount;
                WriteBits((1u << pad) - 1u, pad);
            }
        }
    }
}
