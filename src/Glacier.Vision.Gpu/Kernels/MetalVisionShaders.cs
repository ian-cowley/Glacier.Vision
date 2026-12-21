using System.Runtime.InteropServices;

namespace Glacier.Vision.Gpu;

[StructLayout(LayoutKind.Sequential)]
internal struct MetalRgb2GrayParams
{
    public int Width;
    public int Height;
    public int SrcStrideBytes;
    public int DstStrideBytes;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MetalResizeBilinearParams
{
    public int SrcW;
    public int SrcH;
    public int SrcStrideBytes;
    public int DstW;
    public int DstH;
    public int DstStrideBytes;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MetalGaussianBlurParams
{
    public int Width;
    public int Height;
    public int SrcStrideBytes;
    public int DstStrideBytes;
    public int Radius;
    public float InvTwoSigmaSq;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MetalSobelParams
{
    public int Width;
    public int Height;
    public int SrcStrideBytes;
    public int DstStrideBytes;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MetalFusedPreprocessParams
{
    public int SrcW;
    public int SrcH;
    public int SrcStrideBytes;
    public int DstW;
    public int DstH;
    public float Scale;
    public float MeanR;
    public float MeanG;
    public float MeanB;
    public float InvStdR;
    public float InvStdG;
    public float InvStdB;
    public int SwapRB;
}

/// <summary>
/// Metal Shading Language (MSL) ports of the core Glacier.Vision GPU kernels.
/// Strictly FP32/integer math (no double) with 2D grid coordinates and zero-copy UMA shared buffers.
/// </summary>
internal static class MetalVisionShaders
{
    public const string CombinedLibrary = """
        #include <metal_stdlib>
        using namespace metal;

        static inline int clamp_edge(int idx, int maxExclusive)
        {
            return idx < 0 ? 0 : (idx >= maxExclusive ? maxExclusive - 1 : idx);
        }

        static inline uchar clamp_u8_float(float v)
        {
            int iv = int(floor(v + 0.5f));
            return uchar(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
        }

        struct Rgb2GrayParams
        {
            int width;
            int height;
            int srcStrideBytes;
            int dstStrideBytes;
        };

        struct ResizeBilinearParams
        {
            int srcW;
            int srcH;
            int srcStrideBytes;
            int dstW;
            int dstH;
            int dstStrideBytes;
        };

        struct GaussianBlurParams
        {
            int width;
            int height;
            int srcStrideBytes;
            int dstStrideBytes;
            int radius;
            float invTwoSigmaSq;
        };

        struct SobelParams
        {
            int width;
            int height;
            int srcStrideBytes;
            int dstStrideBytes;
        };

        struct FusedPreprocessParams
        {
            int srcW;
            int srcH;
            int srcStrideBytes;
            int dstW;
            int dstH;
            float scale;
            float meanR;
            float meanG;
            float meanB;
            float invStdR;
            float invStdG;
            float invStdB;
            int swapRB;
        };

        kernel void vision_rgb24_to_gray8(
            device const uchar* srcRgb [[buffer(0)]],
            device uchar* dstGray [[buffer(1)]],
            constant Rgb2GrayParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            int x = int(gid.x);
            int y = int(gid.y);
            if (x >= p.width || y >= p.height) return;

            device const uchar* row = srcRgb + size_t(y) * size_t(p.srcStrideBytes) + size_t(x) * 3ul;
            uint r = row[0];
            uint g = row[1];
            uint b = row[2];
            dstGray[size_t(y) * size_t(p.dstStrideBytes) + size_t(x)] =
                uchar((77u * r + 150u * g + 29u * b + 128u) >> 8u);
        }

        kernel void vision_resize_bilinear_u8(
            device const uchar* src [[buffer(0)]],
            device uchar* dst [[buffer(1)]],
            constant ResizeBilinearParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            int x = int(gid.x);
            int y = int(gid.y);
            if (x >= p.dstW || y >= p.dstH) return;

            float fx = (float(x) + 0.5f) * (float(p.srcW) / float(p.dstW)) - 0.5f;
            float fy = (float(y) + 0.5f) * (float(p.srcH) / float(p.dstH)) - 0.5f;
            int x0 = clamp_edge(int(floor(fx)), p.srcW);
            int y0 = clamp_edge(int(floor(fy)), p.srcH);
            int x1 = x0 + 1 < p.srcW ? x0 + 1 : x0;
            int y1 = y0 + 1 < p.srcH ? y0 + 1 : y0;
            float wx = clamp(fx - float(x0), 0.0f, 1.0f);
            float wy = clamp(fy - float(y0), 0.0f, 1.0f);

            device const uchar* r0 = src + size_t(y0) * size_t(p.srcStrideBytes);
            device const uchar* r1 = src + size_t(y1) * size_t(p.srcStrideBytes);
            float p00 = float(r0[x0]);
            float p10 = float(r0[x1]);
            float p01 = float(r1[x0]);
            float p11 = float(r1[x1]);
            float top = p00 + (p10 - p00) * wx;
            float bot = p01 + (p11 - p01) * wx;
            dst[size_t(y) * size_t(p.dstStrideBytes) + size_t(x)] = clamp_u8_float(top + (bot - top) * wy);
        }

        kernel void vision_gaussian_blur_u8(
            device const uchar* src [[buffer(0)]],
            device uchar* dst [[buffer(1)]],
            constant GaussianBlurParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            int x = int(gid.x);
            int y = int(gid.y);
            if (x >= p.width || y >= p.height) return;

            float wSum = 0.0f;
            float vSum = 0.0f;
            for (int dy = -p.radius; dy <= p.radius; dy++)
            {
                int sy = clamp_edge(y + dy, p.height);
                device const uchar* row = src + size_t(sy) * size_t(p.srcStrideBytes);
                float wy = exp(-float(dy * dy) * p.invTwoSigmaSq);
                for (int dx = -p.radius; dx <= p.radius; dx++)
                {
                    int sx = clamp_edge(x + dx, p.width);
                    float w = wy * exp(-float(dx * dx) * p.invTwoSigmaSq);
                    wSum += w;
                    vSum += w * float(row[sx]);
                }
            }
            dst[size_t(y) * size_t(p.dstStrideBytes) + size_t(x)] = clamp_u8_float(vSum / max(wSum, 1e-6f));
        }

        kernel void vision_sobel_u8(
            device const uchar* src [[buffer(0)]],
            device uchar* dst [[buffer(1)]],
            constant SobelParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            int x = int(gid.x);
            int y = int(gid.y);
            if (x >= p.width || y >= p.height) return;

            int ym = clamp_edge(y - 1, p.height);
            int yp = clamp_edge(y + 1, p.height);
            int xm = clamp_edge(x - 1, p.width);
            int xp = clamp_edge(x + 1, p.width);

            device const uchar* r0 = src + size_t(ym) * size_t(p.srcStrideBytes);
            device const uchar* r1 = src + size_t(y) * size_t(p.srcStrideBytes);
            device const uchar* r2 = src + size_t(yp) * size_t(p.srcStrideBytes);

            float gx = float((int(r0[xp]) + 2 * int(r1[xp]) + int(r2[xp])) - (int(r0[xm]) + 2 * int(r1[xm]) + int(r2[xm])));
            float gy = float((int(r2[xm]) + 2 * int(r2[x]) + int(r2[xp])) - (int(r0[xm]) + 2 * int(r0[x]) + int(r0[xp])));
            float mag = sqrt(gx * gx + gy * gy);
            dst[size_t(y) * size_t(p.dstStrideBytes) + size_t(x)] = clamp_u8_float(mag);
        }

        kernel void vision_fused_preprocess_nchw(
            device const uchar* srcRgb [[buffer(0)]],
            device float* dstNchw [[buffer(1)]],
            constant FusedPreprocessParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            int x = int(gid.x);
            int y = int(gid.y);
            if (x >= p.dstW || y >= p.dstH) return;

            float fx = (float(x) + 0.5f) * (float(p.srcW) / float(p.dstW)) - 0.5f;
            float fy = (float(y) + 0.5f) * (float(p.srcH) / float(p.dstH)) - 0.5f;
            int x0 = clamp_edge(int(floor(fx)), p.srcW);
            int y0 = clamp_edge(int(floor(fy)), p.srcH);
            int x1 = x0 + 1 < p.srcW ? x0 + 1 : x0;
            int y1 = y0 + 1 < p.srcH ? y0 + 1 : y0;
            float wx = clamp(fx - float(x0), 0.0f, 1.0f);
            float wy = clamp(fy - float(y0), 0.0f, 1.0f);

            device const uchar* p00 = srcRgb + size_t(y0) * size_t(p.srcStrideBytes) + size_t(x0) * 3ul;
            device const uchar* p10 = srcRgb + size_t(y0) * size_t(p.srcStrideBytes) + size_t(x1) * 3ul;
            device const uchar* p01 = srcRgb + size_t(y1) * size_t(p.srcStrideBytes) + size_t(x0) * 3ul;
            device const uchar* p11 = srcRgb + size_t(y1) * size_t(p.srcStrideBytes) + size_t(x1) * 3ul;

            float r00 = float(p00[0]), r10 = float(p10[0]), r01 = float(p01[0]), r11 = float(p11[0]);
            float g00 = float(p00[1]), g10 = float(p10[1]), g01 = float(p01[1]), g11 = float(p11[1]);
            float b00 = float(p00[2]), b10 = float(p10[2]), b01 = float(p01[2]), b11 = float(p11[2]);

            float r = (r00 + (r10 - r00) * wx) * (1.0f - wy) + (r01 + (r11 - r01) * wx) * wy;
            float g = (g00 + (g10 - g00) * wx) * (1.0f - wy) + (g01 + (g11 - g01) * wx) * wy;
            float b = (b00 + (b10 - b00) * wx) * (1.0f - wy) + (b01 + (b11 - b01) * wx) * wy;

            float nr = (r * p.scale - p.meanR) * p.invStdR;
            float ng = (g * p.scale - p.meanG) * p.invStdG;
            float nb = (b * p.scale - p.meanB) * p.invStdB;

            size_t plane = size_t(p.dstW) * size_t(p.dstH);
            size_t idx = size_t(y) * size_t(p.dstW) + size_t(x);
            if (p.swapRB != 0)
            {
                dstNchw[idx] = nb;
                dstNchw[plane + idx] = ng;
                dstNchw[plane * 2ul + idx] = nr;
            }
            else
            {
                dstNchw[idx] = nr;
                dstNchw[plane + idx] = ng;
                dstNchw[plane * 2ul + idx] = nb;
            }
        }
        """;
}
