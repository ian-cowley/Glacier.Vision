using Glacier.Onnx.Runtime;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Neural;

/// <summary>
/// Neural dense optical flow estimator (RAFT / FlowNet ONNX graphs) producing sub-pixel
/// per-pixel <see cref="Point2f"/> displacement vectors between consecutive frames.
/// </summary>
public sealed class RaftFlowEstimator : IDisposable
{
    private readonly VisionOnnxSession _session;
    private readonly int _inputWidth;
    private readonly int _inputHeight;
    private float[]? _prevScratch;
    private float[]? _nextScratch;
    private ImageBuffer<Rgb24>? _resizeScratch;

    public RaftFlowEstimator(VisionOnnxSession session, int inputWidth = 512, int inputHeight = 384)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputHeight);
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
    }

    /// <summary>Estimates dense optical flow from <paramref name="prev"/> to <paramref name="next"/>.</summary>
    public ImageBuffer<Point2f> EstimateFlow(ReadOnlyImageView<Rgb24> prev, ReadOnlyImageView<Rgb24> next)
    {
        if (prev.Width != next.Width || prev.Height != next.Height)
            throw new ArgumentException("Frame dimensions must match.");

        int nchwCount = 3 * _inputWidth * _inputHeight;
        _prevScratch ??= new float[nchwCount];
        _nextScratch ??= new float[nchwCount];

        PrepareFrame(prev, _prevScratch);
        PrepareFrame(next, _nextScratch);

        long[] shape = [1, 3, _inputHeight, _inputWidth];
        string in0 = _session.InputNames[0];
        string in1 = _session.InputNames.Count > 1 ? _session.InputNames[1] : "image2";

        NamedTensorView[] inputs =
        [
            new(in0, RuntimeTensorView.FromPlanarSpan(_prevScratch, nchwCount, shape)),
            new(in1, RuntimeTensorView.FromPlanarSpan(_nextScratch, nchwCount, shape))
        ];

        var outputs = new NamedTensorView[_session.OutputNames.Count];
        for (int i = 0; i < outputs.Length; i++)
            outputs[i] = new NamedTensorView(_session.OutputNames[i], default);

        _session.RunViews(inputs, outputs);
        ReadOnlySpan<float> flowRaw = outputs[0].Tensor.AsFloatSpan();
        ReadOnlySpan<long> outShape = outputs[0].Tensor.Shape.Span;

        int fh = outShape.Length >= 3 ? (int)outShape[^2] : _inputHeight;
        int fw = outShape.Length >= 2 ? (int)outShape[^1] : _inputWidth;
        int plane = fw * fh;

        var flow = new ImageBuffer<Point2f>(prev.Width, prev.Height);
        var flowView = flow.AsView();
        float sx = (float)fw / prev.Width;
        float sy = (float)fh / prev.Height;
        float rescaleX = (float)prev.Width / fw;
        float rescaleY = (float)prev.Height / fh;

        for (int y = 0; y < prev.Height; y++)
        {
            int fy = Math.Clamp((int)(y * sy), 0, fh - 1);
            var row = flowView.GetRow(y);
            for (int x = 0; x < prev.Width; x++)
            {
                int fx = Math.Clamp((int)(x * sx), 0, fw - 1);
                int idx = fy * fw + fx;
                float dx = flowRaw[idx] * rescaleX;
                float dy = flowRaw[plane + idx] * rescaleY;
                row[x] = new Point2f(dx, dy);
            }
        }

        return flow;
    }

    private void PrepareFrame(ReadOnlyImageView<Rgb24> src, float[] dstNchw)
    {
        ReadOnlyImageView<Rgb24> view = src;
        if (src.Width != _inputWidth || src.Height != _inputHeight)
        {
            if (_resizeScratch is null || _resizeScratch.Width != _inputWidth || _resizeScratch.Height != _inputHeight)
            {
                _resizeScratch?.Dispose();
                _resizeScratch = new ImageBuffer<Rgb24>(_inputWidth, _inputHeight);
            }
            ImageGeometry.Resize(src, _resizeScratch.AsView(), InterpolationMode.Bilinear);
            view = _resizeScratch.AsReadOnlyView();
        }

        int plane = _inputWidth * _inputHeight;
        for (int y = 0; y < _inputHeight; y++)
        {
            var row = view.GetRow(y);
            int rowOff = y * _inputWidth;
            for (int x = 0; x < _inputWidth; x++)
            {
                Rgb24 px = row[x];
                dstNchw[rowOff + x] = px.R * (2f / 255f) - 1f;
                dstNchw[plane + rowOff + x] = px.G * (2f / 255f) - 1f;
                dstNchw[2 * plane + rowOff + x] = px.B * (2f / 255f) - 1f;
            }
        }
    }

    public void Dispose()
    {
        _resizeScratch?.Dispose();
        _session.Dispose();
    }
}
