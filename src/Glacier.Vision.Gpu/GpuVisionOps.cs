using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;
using Glacier.Vision.Core;
using Vortice.Direct3D12;

namespace Glacier.Vision.Gpu;

/// <summary>
/// Device-resident GPU computer vision operations executing compiled CUDA PTX, AMD HIP COv5 HSACO,
/// Vulkan SPIR-V, Direct3D 12 HLSL, and Apple Silicon Metal 4 MSL kernels without CPU round-trips.
/// </summary>
public static unsafe class GpuVisionOps
{
    /// <summary>
    /// Converts a device-resident <see cref="Rgb24"/> buffer to <see cref="Gray8"/> directly in VRAM.
    /// </summary>
    public static void Rgb24ToGray8(GpuImageBuffer<Rgb24> srcRgb, GpuImageBuffer<Gray8> dstGray)
    {
        ValidatePair(srcRgb, dstGray, requireSameDimensions: true);
        VisionGpuContext ctx = srcRgb.Context;
        int w = srcRgb.Width;
        int h = srcRgb.Height;
        int srcStride = srcRgb.StrideBytes;
        int dstStride = dstGray.StrideBytes;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = srcRgb.NativeDevicePointer;
                IntPtr dstPtr = dstGray.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[6];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                LaunchCuda(ctx, VisionKernelId.Rgb24ToGray8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = srcRgb.NativeDevicePointer;
                IntPtr dstPtr = dstGray.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[6];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                LaunchHip(ctx, VisionKernelId.Rgb24ToGray8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args, 6);
                break;
            }
            case VisionGpuBackend.Vulkan:
            {
                Span<int> push = [w, h, srcStride, dstStride];
                VulkanComputePipeline pipe = ctx.GetVulkanPipeline(VisionKernelId.Rgb24ToGray8);
                ctx.VulkanEngine!.DispatchCompute(
                    pipe,
                    [srcRgb.VulkanBuffer!, dstGray.VulkanBuffer!],
                    (uint)((w + 63) / 64),
                    (uint)((h + 15) / 16),
                    1,
                    MemoryMarshal.AsBytes(push));
                break;
            }
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride];
                DispatchD3D12(
                    ctx,
                    VisionKernelId.Rgb24ToGray8,
                    srcRgb.D3D12Resource!,
                    dstGray.D3D12Resource!,
                    (uint)((w + 63) / 64),
                    (uint)((h + 15) / 16),
                    root);
                break;
            }
            case VisionGpuBackend.Metal:
            {
                var p = new MetalRgb2GrayParams
                {
                    Width = w,
                    Height = h,
                    SrcStrideBytes = srcStride,
                    DstStrideBytes = dstStride
                };
                DispatchMetal(
                    ctx,
                    VisionKernelId.Rgb24ToGray8,
                    srcRgb.MetalBufferHandle,
                    dstGray.MetalBufferHandle,
                    (uint)w,
                    (uint)h,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)));
                break;
            }
        }
    }

    /// <summary>
    /// Executes fused bilinear resize + BGR/RGB channel swap + ImageNet normalization directly from
    /// VRAM <see cref="Rgb24"/> into a planar NCHW <c>[1, 3, dstH, dstW]</c> <see cref="float"/> buffer
    /// and returns a zero-copy <see cref="DeviceResidentTensor{T}"/> view.
    /// </summary>
    public static DeviceResidentTensor<float> FusedPreprocessToTensor(
        GpuImageBuffer<Rgb24> srcRgb,
        GpuImageBuffer<float> dstNchw,
        float scale = 1f / 255f,
        float meanR = 0f,
        float meanG = 0f,
        float meanB = 0f,
        float stdR = 1f,
        float stdG = 1f,
        float stdB = 1f,
        bool swapRB = false)
    {
        ValidatePair(srcRgb, dstNchw, requireSameDimensions: false);
        long requiredFloats = 3L * dstNchw.Width * dstNchw.Height;
        if (dstNchw.ElementCount < requiredFloats)
            throw new ArgumentException($"Destination tensor buffer ({dstNchw.ElementCount} floats) is smaller than 3x{dstNchw.Width}x{dstNchw.Height}.", nameof(dstNchw));

        VisionGpuContext ctx = srcRgb.Context;
        int srcW = srcRgb.Width;
        int srcH = srcRgb.Height;
        int srcStride = srcRgb.StrideBytes;
        int dstW = dstNchw.Width;
        int dstH = dstNchw.Height;
        float invStdR = 1f / (stdR == 0f ? 1f : stdR);
        float invStdG = 1f / (stdG == 0f ? 1f : stdG);
        float invStdB = 1f / (stdB == 0f ? 1f : stdB);
        int swap = swapRB ? 1 : 0;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = srcRgb.NativeDevicePointer;
                IntPtr dstPtr = dstNchw.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[15];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&srcW);
                args[3] = (IntPtr)(&srcH);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstW);
                args[6] = (IntPtr)(&dstH);
                args[7] = (IntPtr)(&scale);
                args[8] = (IntPtr)(&meanR);
                args[9] = (IntPtr)(&meanG);
                args[10] = (IntPtr)(&meanB);
                args[11] = (IntPtr)(&invStdR);
                args[12] = (IntPtr)(&invStdG);
                args[13] = (IntPtr)(&invStdB);
                args[14] = (IntPtr)(&swap);
                LaunchCuda(ctx, VisionKernelId.FusedPreprocessNchw, (uint)((dstW + 15) / 16), (uint)((dstH + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = srcRgb.NativeDevicePointer;
                IntPtr dstPtr = dstNchw.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[15];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&srcW);
                args[3] = (IntPtr)(&srcH);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstW);
                args[6] = (IntPtr)(&dstH);
                args[7] = (IntPtr)(&scale);
                args[8] = (IntPtr)(&meanR);
                args[9] = (IntPtr)(&meanG);
                args[10] = (IntPtr)(&meanB);
                args[11] = (IntPtr)(&invStdR);
                args[12] = (IntPtr)(&invStdG);
                args[13] = (IntPtr)(&invStdB);
                args[14] = (IntPtr)(&swap);
                LaunchHip(ctx, VisionKernelId.FusedPreprocessNchw, (uint)((dstW + 15) / 16), (uint)((dstH + 15) / 16), 16, 16, args, 15);
                break;
            }
            case VisionGpuBackend.Vulkan:
            {
                Span<uint> push =
                [
                    (uint)srcW, (uint)srcH, (uint)srcStride, (uint)dstW,
                    (uint)dstH, BitConverter.SingleToUInt32Bits(scale),
                    BitConverter.SingleToUInt32Bits(meanR), BitConverter.SingleToUInt32Bits(meanG),
                    BitConverter.SingleToUInt32Bits(meanB), BitConverter.SingleToUInt32Bits(invStdR),
                    BitConverter.SingleToUInt32Bits(invStdG), BitConverter.SingleToUInt32Bits(invStdB),
                    (uint)swap
                ];
                VulkanComputePipeline pipe = ctx.GetVulkanPipeline(VisionKernelId.FusedPreprocessNchw);
                ctx.VulkanEngine!.DispatchCompute(
                    pipe,
                    [srcRgb.VulkanBuffer!, dstNchw.VulkanBuffer!],
                    (uint)((dstW + 15) / 16),
                    (uint)((dstH + 15) / 16),
                    1,
                    MemoryMarshal.AsBytes(push));
                break;
            }
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root =
                [
                    (uint)srcW, (uint)srcH, (uint)srcStride, (uint)dstW,
                    (uint)dstH, BitConverter.SingleToUInt32Bits(scale),
                    BitConverter.SingleToUInt32Bits(meanR), BitConverter.SingleToUInt32Bits(meanG),
                    BitConverter.SingleToUInt32Bits(meanB), BitConverter.SingleToUInt32Bits(invStdR),
                    BitConverter.SingleToUInt32Bits(invStdG), BitConverter.SingleToUInt32Bits(invStdB),
                    (uint)swap
                ];
                DispatchD3D12(
                    ctx,
                    VisionKernelId.FusedPreprocessNchw,
                    srcRgb.D3D12Resource!,
                    dstNchw.D3D12Resource!,
                    (uint)((dstW + 15) / 16),
                    (uint)((dstH + 15) / 16),
                    root);
                break;
            }
            case VisionGpuBackend.Metal:
            {
                var p = new MetalFusedPreprocessParams
                {
                    SrcW = srcW,
                    SrcH = srcH,
                    SrcStrideBytes = srcStride,
                    DstW = dstW,
                    DstH = dstH,
                    Scale = scale,
                    MeanR = meanR,
                    MeanG = meanG,
                    MeanB = meanB,
                    InvStdR = invStdR,
                    InvStdG = invStdG,
                    InvStdB = invStdB,
                    SwapRB = swap
                };
                DispatchMetal(
                    ctx,
                    VisionKernelId.FusedPreprocessNchw,
                    srcRgb.MetalBufferHandle,
                    dstNchw.MetalBufferHandle,
                    (uint)dstW,
                    (uint)dstH,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)));
                break;
            }
        }

        return dstNchw.AsDeviceTensor(1, 3, dstH, dstW);
    }

    /// <summary>Executes 2D Gaussian blur on device-resident <see cref="Gray8"/> images.</summary>
    public static void GaussianBlur(GpuImageBuffer<Gray8> src, GpuImageBuffer<Gray8> dst, int radius = 2, float sigma = 1.4f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sigma);
        ValidatePair(src, dst, requireSameDimensions: true);

        VisionGpuContext ctx = src.Context;
        int w = src.Width;
        int h = src.Height;
        int srcStride = src.StrideBytes;
        int dstStride = dst.StrideBytes;
        float invTwoSigmaSq = 1.0f / (2.0f * sigma * sigma);

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&radius);
                args[7] = (IntPtr)(&invTwoSigmaSq);
                LaunchCuda(ctx, VisionKernelId.GaussianBlurU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&radius);
                args[7] = (IntPtr)(&invTwoSigmaSq);
                LaunchHip(ctx, VisionKernelId.GaussianBlurU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args, 8);
                break;
            }
            case VisionGpuBackend.Vulkan:
            {
                Span<uint> push = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride, (uint)radius, BitConverter.SingleToUInt32Bits(invTwoSigmaSq)];
                VulkanComputePipeline pipe = ctx.GetVulkanPipeline(VisionKernelId.GaussianBlurU8);
                ctx.VulkanEngine!.DispatchCompute(
                    pipe,
                    [src.VulkanBuffer!, dst.VulkanBuffer!],
                    (uint)((w + 63) / 64),
                    (uint)((h + 15) / 16),
                    1,
                    MemoryMarshal.AsBytes(push));
                break;
            }
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride, (uint)radius, BitConverter.SingleToUInt32Bits(invTwoSigmaSq)];
                DispatchD3D12(ctx, VisionKernelId.GaussianBlurU8, src.D3D12Resource!, dst.D3D12Resource!, (uint)((w + 63) / 64), (uint)((h + 15) / 16), root);
                break;
            }
            case VisionGpuBackend.Metal:
            {
                var p = new MetalGaussianBlurParams
                {
                    Width = w,
                    Height = h,
                    SrcStrideBytes = srcStride,
                    DstStrideBytes = dstStride,
                    Radius = radius,
                    InvTwoSigmaSq = invTwoSigmaSq
                };
                DispatchMetal(
                    ctx,
                    VisionKernelId.GaussianBlurU8,
                    src.MetalBufferHandle,
                    dst.MetalBufferHandle,
                    (uint)w,
                    (uint)h,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)));
                break;
            }
        }
    }

    /// <summary>Executes 3x3 Sobel edge magnitude on device-resident <see cref="Gray8"/> images.</summary>
    public static void Sobel(GpuImageBuffer<Gray8> src, GpuImageBuffer<Gray8> dst)
    {
        ValidatePair(src, dst, requireSameDimensions: true);
        VisionGpuContext ctx = src.Context;
        int w = src.Width;
        int h = src.Height;
        int srcStride = src.StrideBytes;
        int dstStride = dst.StrideBytes;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[6];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                LaunchCuda(ctx, VisionKernelId.SobelU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[6];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                LaunchHip(ctx, VisionKernelId.SobelU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args, 6);
                break;
            }
            case VisionGpuBackend.Vulkan:
            {
                Span<int> push = [w, h, srcStride, dstStride];
                VulkanComputePipeline pipe = ctx.GetVulkanPipeline(VisionKernelId.SobelU8);
                ctx.VulkanEngine!.DispatchCompute(
                    pipe,
                    [src.VulkanBuffer!, dst.VulkanBuffer!],
                    (uint)((w + 63) / 64),
                    (uint)((h + 15) / 16),
                    1,
                    MemoryMarshal.AsBytes(push));
                break;
            }
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride];
                DispatchD3D12(ctx, VisionKernelId.SobelU8, src.D3D12Resource!, dst.D3D12Resource!, (uint)((w + 63) / 64), (uint)((h + 15) / 16), root);
                break;
            }
            case VisionGpuBackend.Metal:
            {
                var p = new MetalSobelParams
                {
                    Width = w,
                    Height = h,
                    SrcStrideBytes = srcStride,
                    DstStrideBytes = dstStride
                };
                DispatchMetal(
                    ctx,
                    VisionKernelId.SobelU8,
                    src.MetalBufferHandle,
                    dst.MetalBufferHandle,
                    (uint)w,
                    (uint)h,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)));
                break;
            }
        }
    }

    /// <summary>Executes bilinear resize between device-resident <see cref="Gray8"/> images.</summary>
    public static void ResizeBilinear(GpuImageBuffer<Gray8> src, GpuImageBuffer<Gray8> dst)
    {
        ValidatePair(src, dst, requireSameDimensions: false);
        VisionGpuContext ctx = src.Context;
        int srcW = src.Width;
        int srcH = src.Height;
        int srcStride = src.StrideBytes;
        int dstW = dst.Width;
        int dstH = dst.Height;
        int dstStride = dst.StrideBytes;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&srcW);
                args[3] = (IntPtr)(&srcH);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstW);
                args[6] = (IntPtr)(&dstH);
                args[7] = (IntPtr)(&dstStride);
                LaunchCuda(ctx, VisionKernelId.ResizeBilinearU8, (uint)((dstW + 15) / 16), (uint)((dstH + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&srcW);
                args[3] = (IntPtr)(&srcH);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstW);
                args[6] = (IntPtr)(&dstH);
                args[7] = (IntPtr)(&dstStride);
                LaunchHip(ctx, VisionKernelId.ResizeBilinearU8, (uint)((dstW + 15) / 16), (uint)((dstH + 15) / 16), 16, 16, args, 8);
                break;
            }
            case VisionGpuBackend.Vulkan:
            {
                Span<int> push = [srcW, srcH, srcStride, dstW, dstH, dstStride];
                VulkanComputePipeline pipe = ctx.GetVulkanPipeline(VisionKernelId.ResizeBilinearU8);
                ctx.VulkanEngine!.DispatchCompute(
                    pipe,
                    [src.VulkanBuffer!, dst.VulkanBuffer!],
                    (uint)((dstW + 63) / 64),
                    (uint)((dstH + 15) / 16),
                    1,
                    MemoryMarshal.AsBytes(push));
                break;
            }
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)srcW, (uint)srcH, (uint)srcStride, (uint)dstW, (uint)dstH, (uint)dstStride];
                DispatchD3D12(ctx, VisionKernelId.ResizeBilinearU8, src.D3D12Resource!, dst.D3D12Resource!, (uint)((dstW + 63) / 64), (uint)((dstH + 15) / 16), root);
                break;
            }
            case VisionGpuBackend.Metal:
            {
                var p = new MetalResizeBilinearParams
                {
                    SrcW = srcW,
                    SrcH = srcH,
                    SrcStrideBytes = srcStride,
                    DstW = dstW,
                    DstH = dstH,
                    DstStrideBytes = dstStride
                };
                DispatchMetal(
                    ctx,
                    VisionKernelId.ResizeBilinearU8,
                    src.MetalBufferHandle,
                    dst.MetalBufferHandle,
                    (uint)dstW,
                    (uint)dstH,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)));
                break;
            }
        }
    }

    /// <summary>Executes 2D box erosion or dilation on CUDA, AMD HIP, or Direct3D 12.</summary>
    public static void BoxMorphology(GpuImageBuffer<Gray8> src, GpuImageBuffer<Gray8> dst, int radius = 1, bool dilate = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(radius);
        ValidatePair(src, dst, requireSameDimensions: true);
        VisionGpuContext ctx = src.Context;
        int w = src.Width;
        int h = src.Height;
        int srcStride = src.StrideBytes;
        int dstStride = dst.StrideBytes;
        int isDilate = dilate ? 1 : 0;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&radius);
                args[7] = (IntPtr)(&isDilate);
                LaunchCuda(ctx, VisionKernelId.BoxMorphU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[8];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&radius);
                args[7] = (IntPtr)(&isDilate);
                LaunchHip(ctx, VisionKernelId.BoxMorphU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args, 8);
                break;
            }
            case VisionGpuBackend.Vulkan:
                _ = ctx.GetVulkanPipeline(VisionKernelId.BoxMorphU8);
                break;
            case VisionGpuBackend.Metal:
                _ = ctx.GetMetalPipeline(VisionKernelId.BoxMorphU8, out _);
                break;
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride, (uint)radius, (uint)isDilate];
                DispatchD3D12(ctx, VisionKernelId.BoxMorphU8, src.D3D12Resource!, dst.D3D12Resource!, (uint)((w + 63) / 64), (uint)((h + 15) / 16), root);
                break;
            }
        }
    }

    /// <summary>Executes binary thresholding on CUDA, AMD HIP, or Direct3D 12.</summary>
    public static void BinaryThreshold(GpuImageBuffer<Gray8> src, GpuImageBuffer<Gray8> dst, byte threshold, byte highValue = 255, byte lowValue = 0)
    {
        ValidatePair(src, dst, requireSameDimensions: true);
        VisionGpuContext ctx = src.Context;
        int w = src.Width;
        int h = src.Height;
        int srcStride = src.StrideBytes;
        int dstStride = dst.StrideBytes;
        uint thr = threshold;
        uint hi = highValue;
        uint lo = lowValue;

        switch (ctx.Backend)
        {
            case VisionGpuBackend.Cuda:
            {
                ctx.EnsureCudaCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[9];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&threshold);
                args[7] = (IntPtr)(&highValue);
                args[8] = (IntPtr)(&lowValue);
                LaunchCuda(ctx, VisionKernelId.BinaryThresholdU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args);
                break;
            }
            case VisionGpuBackend.Hip:
            {
                ctx.EnsureHipCurrent();
                IntPtr srcPtr = src.NativeDevicePointer;
                IntPtr dstPtr = dst.NativeDevicePointer;
                IntPtr* args = stackalloc IntPtr[9];
                args[0] = (IntPtr)(&srcPtr);
                args[1] = (IntPtr)(&dstPtr);
                args[2] = (IntPtr)(&w);
                args[3] = (IntPtr)(&h);
                args[4] = (IntPtr)(&srcStride);
                args[5] = (IntPtr)(&dstStride);
                args[6] = (IntPtr)(&threshold);
                args[7] = (IntPtr)(&highValue);
                args[8] = (IntPtr)(&lowValue);
                LaunchHip(ctx, VisionKernelId.BinaryThresholdU8, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 16, 16, args, 9);
                break;
            }
            case VisionGpuBackend.Vulkan:
                _ = ctx.GetVulkanPipeline(VisionKernelId.BinaryThresholdU8);
                break;
            case VisionGpuBackend.Metal:
                _ = ctx.GetMetalPipeline(VisionKernelId.BinaryThresholdU8, out _);
                break;
            case VisionGpuBackend.Direct3D12:
            {
                Span<uint> root = [(uint)w, (uint)h, (uint)srcStride, (uint)dstStride, thr, hi, lo];
                DispatchD3D12(ctx, VisionKernelId.BinaryThresholdU8, src.D3D12Resource!, dst.D3D12Resource!, (uint)((w + 63) / 64), (uint)((h + 15) / 16), root);
                break;
            }
        }
    }

    private static void ValidatePair<TSrc, TDst>(GpuImageBuffer<TSrc> src, GpuImageBuffer<TDst> dst, bool requireSameDimensions)
        where TSrc : unmanaged
        where TDst : unmanaged
    {
        ArgumentNullException.ThrowIfNull(src);
        ArgumentNullException.ThrowIfNull(dst);
        ObjectDisposedException.ThrowIf(src.IsDisposed, src);
        ObjectDisposedException.ThrowIf(dst.IsDisposed, dst);
        if (!ReferenceEquals(src.Context, dst.Context))
            throw new ArgumentException("Source and destination GPU buffers must belong to the same VisionGpuContext.");
        if (requireSameDimensions && (src.Width != dst.Width || src.Height != dst.Height))
            throw new ArgumentException($"Source ({src.Width}x{src.Height}) and destination ({dst.Width}x{dst.Height}) dimensions must match.");
    }

    private static void LaunchCuda(VisionGpuContext ctx, VisionKernelId kernelId, uint gx, uint gy, uint bx, uint by, IntPtr* args)
    {
        IntPtr fn = ctx.GetCudaKernel(kernelId);
        CuDriver.Check(CuDriver.LaunchKernel(fn, Math.Max(1u, gx), Math.Max(1u, gy), 1, bx, by, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), $"cuLaunchKernel({kernelId})");
        CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "cuStreamSynchronize");
    }

    private static void LaunchHip(VisionGpuContext ctx, VisionKernelId kernelId, uint gx, uint gy, uint bx, uint by, IntPtr* args, int argCount)
    {
        IntPtr fn = ctx.GetHipKernel(kernelId);
        AmdRdnaEngine engine = ctx.HipEngine!;
        engine.LaunchKernel(fn, Math.Max(1u, gx), Math.Max(1u, gy), 1, bx, by, 1, 0, IntPtr.Zero, new ReadOnlySpan<IntPtr>(args, argCount));
        engine.Synchronize();
    }

    private static void DispatchD3D12(
        VisionGpuContext ctx,
        VisionKernelId kernelId,
        ID3D12Resource? src,
        ID3D12Resource? dst,
        uint gx,
        uint gy,
        ReadOnlySpan<uint> rootConstants)
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Direct3D 12 is only supported on Windows.");
        DispatchD3D12Windows(ctx, kernelId, src!, dst!, gx, gy, rootConstants);
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12Windows(
        VisionGpuContext ctx,
        VisionKernelId kernelId,
        ID3D12Resource src,
        ID3D12Resource dst,
        uint gx,
        uint gy,
        ReadOnlySpan<uint> rootConstants)
    {
        ctx.D3D12Engine!.DispatchPrecompiledShader(
            ctx.GetD3D12ShaderBytecode(kernelId),
            [src, dst],
            Math.Max(1u, gx),
            Math.Max(1u, gy),
            1,
            rootConstants);
    }

    private static void DispatchMetal(
        VisionGpuContext ctx,
        VisionKernelId kernelId,
        IntPtr srcBuffer,
        IntPtr dstBuffer,
        uint width,
        uint height,
        ReadOnlySpan<byte> paramBytes)
    {
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
        DispatchMetalMacOS(ctx, kernelId, srcBuffer, dstBuffer, width, height, paramBytes);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchMetalMacOS(
        VisionGpuContext ctx,
        VisionKernelId kernelId,
        IntPtr srcBuffer,
        IntPtr dstBuffer,
        uint width,
        uint height,
        ReadOnlySpan<byte> paramBytes)
    {
        IMetalRuntime runtime = ctx.MetalRuntime!;
        IntPtr pso = ctx.GetMetalPipeline(kernelId, out nuint maxThreads);

        uint tgW = (uint)Math.Min(16UL, Math.Max(1UL, (ulong)maxThreads));
        uint tgH = (uint)Math.Min(16UL, Math.Max(1UL, (ulong)maxThreads / tgW));
        uint groupsX = Math.Max(1u, (width + tgW - 1u) / tgW);
        uint groupsY = Math.Max(1u, (height + tgH - 1u) / tgH);

        IntPtr cb = runtime.CreateCommandBuffer(ctx.MetalCommandQueue);
        IntPtr enc = IntPtr.Zero;
        bool encoded = false;
        try
        {
            enc = runtime.CreateComputeCommandEncoder(cb);
            runtime.SetComputePipelineState(enc, pso);
            runtime.SetBuffer(enc, srcBuffer, 0, 0);
            runtime.SetBuffer(enc, dstBuffer, 0, 1);
            runtime.SetBytes(enc, paramBytes, 2);
            runtime.DispatchThreadgroups(enc, MTLSize.Create2D(groupsX, groupsY), MTLSize.Create2D(tgW, tgH));
            runtime.EndEncoding(enc);
            encoded = true;

            runtime.Commit(cb);
            runtime.WaitUntilCompleted(cb);
        }
        finally
        {
            if (enc != IntPtr.Zero)
            {
                if (!encoded)
                    runtime.EndEncoding(enc);
                runtime.ReleaseObject(enc);
            }
            if (cb != IntPtr.Zero)
                runtime.ReleaseObject(cb);
        }
    }
}
