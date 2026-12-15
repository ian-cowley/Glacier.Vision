using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Neural;

/// <summary>
/// Monocular depth estimator supporting Depth Anything V2 / MiDaS ONNX graphs with
/// zero-allocation preprocessing, optional GPU acceleration, and colormap visualization.
/// </summary>
public sealed class MonocularDepthEstimator : IDisposable
{
    private readonly VisionOnnxSession _session;
    private readonly int _inputWidth;
    private readonly int _inputHeight;

    public MonocularDepthEstimator(VisionOnnxSession session, int inputWidth = 518, int inputHeight = 518)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputHeight);
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
    }

    public static MonocularDepthEstimator Load(
        string modelPath,
        VisionInferenceDevice device = VisionInferenceDevice.Cpu,
        int inputWidth = 518,
        int inputHeight = 518)
    {
        var session = VisionOnnxSession.Load(modelPath, device);
        return new MonocularDepthEstimator(session, inputWidth, inputHeight);
    }

    /// <summary>
    /// Predicts dense single-precision depth resized back to <paramref name="image"/> dimensions.
    /// </summary>
    public ImageBuffer<Float32> EstimateDepth(ReadOnlyImageView<Rgb24> image)
    {
        int srcW = image.Width;
        int srcH = image.Height;
        ImageBuffer<Float32>? output = null;
        _session.RunImage(
            image,
            _inputWidth,
            _inputHeight,
            1f / 255f,
            ImageEmbedder.ImageNetMean,
            ImageEmbedder.ImageNetStd,
            swapRB: false,
            outputs =>
            {
                var tensor = outputs[0].Tensor;
                ReadOnlySpan<long> shape = tensor.Shape.Span;
                int outH = shape.Length >= 2 ? (int)shape[^2] : _inputHeight;
                int outW = shape.Length >= 1 ? (int)shape[^1] : _inputWidth;
                ReadOnlySpan<float> data = tensor.AsFloatSpan();

                if (outW == srcW && outH == srcH)
                {
                    output = new ImageBuffer<Float32>(outW, outH);
                    var dstView = output.AsView();
                    for (int y = 0; y < outH; y++)
                    {
                        var row = dstView.GetRow(y);
                        ReadOnlySpan<float> srcRow = data.Slice(y * outW, outW);
                        for (int x = 0; x < outW; x++)
                            row[x] = new Float32(srcRow[x]);
                    }
                    return;
                }

                using var modelDepth = new ImageBuffer<Float32>(outW, outH);
                var modelView = modelDepth.AsView();
                for (int y = 0; y < outH; y++)
                {
                    var row = modelView.GetRow(y);
                    ReadOnlySpan<float> srcRow = data.Slice(y * outW, outW);
                    for (int x = 0; x < outW; x++)
                        row[x] = new Float32(srcRow[x]);
                }

                output = new ImageBuffer<Float32>(srcW, srcH);
                ResizeFloatBilinear(modelDepth.AsReadOnlyView(), output.AsView());
            });

        return output ?? new ImageBuffer<Float32>(srcW, srcH);
    }

    /// <summary>
    /// Renders a predicted depth map to an RGB false-color heatmap using SIMD LUT mapping.
    /// </summary>
    public static ImageBuffer<Rgb24> Colorize(
        ReadOnlyImageView<Float32> depthMap,
        DepthColormap colormap = DepthColormap.Inferno)
    {
        var rgb = new ImageBuffer<Rgb24>(depthMap.Width, depthMap.Height);
        ColorConverter.ColorizeDepth(depthMap, rgb.AsView(), colormap);
        return rgb;
    }

    private static void ResizeFloatBilinear(ReadOnlyImageView<Float32> src, ImageView<Float32> dst)
    {
        float sx = (float)src.Width / dst.Width;
        float sy = (float)src.Height / dst.Height;
        for (int y = 0; y < dst.Height; y++)
        {
            float fy = Math.Clamp((y + 0.5f) * sy - 0.5f, 0f, src.Height - 1f);
            int y0 = (int)fy;
            int y1 = Math.Min(y0 + 1, src.Height - 1);
            float wy = fy - y0;
            var r0 = src.GetRow(y0);
            var r1 = src.GetRow(y1);
            var outRow = dst.GetRow(y);
            for (int x = 0; x < dst.Width; x++)
            {
                float fx = Math.Clamp((x + 0.5f) * sx - 0.5f, 0f, src.Width - 1f);
                int x0 = (int)fx;
                int x1 = Math.Min(x0 + 1, src.Width - 1);
                float wx = fx - x0;
                float v = (1f - wx) * (1f - wy) * r0[x0].Value
                        + wx * (1f - wy) * r0[x1].Value
                        + (1f - wx) * wy * r1[x0].Value
                        + wx * wy * r1[x1].Value;
                outRow[x] = new Float32(v);
            }
        }
    }

    public void Dispose() => _session.Dispose();
}
