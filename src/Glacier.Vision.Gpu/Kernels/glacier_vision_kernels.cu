#include "hip_compat.cuh"
#include <math.h>

static __device__ __forceinline__ int clamp_edge(int idx, int maxExclusive)
{
    return idx < 0 ? 0 : (idx >= maxExclusive ? maxExclusive - 1 : idx);
}

static __device__ __forceinline__ uint8_t clamp_u8_float(float v)
{
    int iv = (int)floorf(v + 0.5f);
    return (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

extern "C" __global__ void vision_rgb24_to_gray8(
    const uint8_t* __restrict__ srcRgb,
    uint8_t* __restrict__ dstGray,
    int width,
    int height,
    int srcStrideBytes,
    int dstStrideBytes)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    const uint8_t* row = srcRgb + (size_t)y * srcStrideBytes + (size_t)x * 3;
    uint32_t r = row[0];
    uint32_t g = row[1];
    uint32_t b = row[2];
    dstGray[(size_t)y * dstStrideBytes + x] = (uint8_t)((77u * r + 150u * g + 29u * b + 128u) >> 8);
}

extern "C" __global__ void vision_fused_preprocess_nchw(
    const uint8_t* __restrict__ srcRgb,
    float* __restrict__ dstNchw,
    int srcW,
    int srcH,
    int srcStrideBytes,
    int dstW,
    int dstH,
    float scale,
    float meanR,
    float meanG,
    float meanB,
    float invStdR,
    float invStdG,
    float invStdB,
    int swapRB)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dstW || y >= dstH) return;

    float fx = ((float)x + 0.5f) * ((float)srcW / (float)dstW) - 0.5f;
    float fy = ((float)y + 0.5f) * ((float)srcH / (float)dstH) - 0.5f;
    int x0 = clamp_edge((int)floorf(fx), srcW);
    int y0 = clamp_edge((int)floorf(fy), srcH);
    int x1 = x0 + 1 < srcW ? x0 + 1 : x0;
    int y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    wx = wx < 0.0f ? 0.0f : (wx > 1.0f ? 1.0f : wx);
    wy = wy < 0.0f ? 0.0f : (wy > 1.0f ? 1.0f : wy);

    const uint8_t* p00 = srcRgb + (size_t)y0 * srcStrideBytes + (size_t)x0 * 3;
    const uint8_t* p10 = srcRgb + (size_t)y0 * srcStrideBytes + (size_t)x1 * 3;
    const uint8_t* p01 = srcRgb + (size_t)y1 * srcStrideBytes + (size_t)x0 * 3;
    const uint8_t* p11 = srcRgb + (size_t)y1 * srcStrideBytes + (size_t)x1 * 3;

    float r = ((p00[0] + (p10[0] - p00[0]) * wx) * (1.0f - wy)) + ((p01[0] + (p11[0] - p01[0]) * wx) * wy);
    float g = ((p00[1] + (p10[1] - p00[1]) * wx) * (1.0f - wy)) + ((p01[1] + (p11[1] - p01[1]) * wx) * wy);
    float b = ((p00[2] + (p10[2] - p00[2]) * wx) * (1.0f - wy)) + ((p01[2] + (p11[2] - p01[2]) * wx) * wy);

    float nr = (r * scale - meanR) * invStdR;
    float ng = (g * scale - meanG) * invStdG;
    float nb = (b * scale - meanB) * invStdB;

    size_t plane = (size_t)dstW * (size_t)dstH;
    size_t idx = (size_t)y * (size_t)dstW + (size_t)x;
    if (swapRB)
    {
        dstNchw[idx] = nb;
        dstNchw[plane + idx] = ng;
        dstNchw[plane * 2 + idx] = nr;
    }
    else
    {
        dstNchw[idx] = nr;
        dstNchw[plane + idx] = ng;
        dstNchw[plane * 2 + idx] = nb;
    }
}

extern "C" __global__ void vision_gaussian_blur_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width,
    int height,
    int srcStride,
    int dstStride,
    int radius,
    float invTwoSigmaSq)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    float wSum = 0.0f;
    float vSum = 0.0f;
    for (int dy = -radius; dy <= radius; dy++)
    {
        int sy = clamp_edge(y + dy, height);
        const uint8_t* row = src + (size_t)sy * srcStride;
        float wy = expf(-(float)(dy * dy) * invTwoSigmaSq);
        for (int dx = -radius; dx <= radius; dx++)
        {
            int sx = clamp_edge(x + dx, width);
            float w = wy * expf(-(float)(dx * dx) * invTwoSigmaSq);
            wSum += w;
            vSum += w * (float)row[sx];
        }
    }
    dst[(size_t)y * dstStride + x] = clamp_u8_float(vSum / wSum);
}

extern "C" __global__ void vision_sobel_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width,
    int height,
    int srcStride,
    int dstStride)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    int ym = clamp_edge(y - 1, height);
    int yp = clamp_edge(y + 1, height);
    int xm = clamp_edge(x - 1, width);
    int xp = clamp_edge(x + 1, width);

    const uint8_t* r0 = src + (size_t)ym * srcStride;
    const uint8_t* r1 = src + (size_t)y * srcStride;
    const uint8_t* r2 = src + (size_t)yp * srcStride;

    float gx = (float)((r0[xp] + 2 * r1[xp] + r2[xp]) - (r0[xm] + 2 * r1[xm] + r2[xm]));
    float gy = (float)((r2[xm] + 2 * r2[x] + r2[xp]) - (r0[xm] + 2 * r0[x] + r0[xp]));
    float mag = sqrtf(gx * gx + gy * gy);
    dst[(size_t)y * dstStride + x] = clamp_u8_float(mag);
}

extern "C" __global__ void vision_resize_bilinear_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int srcW,
    int srcH,
    int srcStride,
    int dstW,
    int dstH,
    int dstStride)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dstW || y >= dstH) return;

    float fx = ((float)x + 0.5f) * ((float)srcW / (float)dstW) - 0.5f;
    float fy = ((float)y + 0.5f) * ((float)srcH / (float)dstH) - 0.5f;
    int x0 = clamp_edge((int)floorf(fx), srcW);
    int y0 = clamp_edge((int)floorf(fy), srcH);
    int x1 = x0 + 1 < srcW ? x0 + 1 : x0;
    int y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    wx = wx < 0.0f ? 0.0f : (wx > 1.0f ? 1.0f : wx);
    wy = wy < 0.0f ? 0.0f : (wy > 1.0f ? 1.0f : wy);

    const uint8_t* r0 = src + (size_t)y0 * srcStride;
    const uint8_t* r1 = src + (size_t)y1 * srcStride;
    float top = (float)r0[x0] + (float)(r0[x1] - r0[x0]) * wx;
    float bot = (float)r1[x0] + (float)(r1[x1] - r1[x0]) * wx;
    dst[(size_t)y * dstStride + x] = clamp_u8_float(top + (bot - top) * wy);
}

extern "C" __global__ void vision_box_morph_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width,
    int height,
    int srcStride,
    int dstStride,
    int radius,
    int isDilate)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    uint8_t acc = isDilate ? 0 : 255;
    for (int dy = -radius; dy <= radius; dy++)
    {
        int sy = clamp_edge(y + dy, height);
        const uint8_t* row = src + (size_t)sy * srcStride;
        for (int dx = -radius; dx <= radius; dx++)
        {
            uint8_t v = row[clamp_edge(x + dx, width)];
            if (isDilate) { if (v > acc) acc = v; }
            else { if (v < acc) acc = v; }
        }
    }
    dst[(size_t)y * dstStride + x] = acc;
}

extern "C" __global__ void vision_binary_threshold_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width,
    int height,
    int srcStride,
    int dstStride,
    uint8_t threshold,
    uint8_t hiVal,
    uint8_t loVal)
{
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    uint8_t v = src[(size_t)y * srcStride + x];
    dst[(size_t)y * dstStride + x] = v > threshold ? hiVal : loVal;
}
