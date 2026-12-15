using Glacier.Onnx.Runtime;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Neural;

/// <summary>Prompt point for SAM2 / interactive mask decoders.</summary>
public readonly record struct PromptPoint(float X, float Y, bool IsForeground = true);

/// <summary>Instance segmentation output containing bounding box, class confidence, and binary mask.</summary>
public sealed class SegmentationResult : IDisposable
{
    public RectI Bounds { get; }
    public int ClassId { get; }
    public float Confidence { get; }
    public string Label { get; }
    public ImageBuffer<Gray8> Mask { get; }

    public SegmentationResult(RectI bounds, int classId, float confidence, string label, ImageBuffer<Gray8> mask)
    {
        Bounds = bounds;
        ClassId = classId;
        Confidence = confidence;
        Label = label;
        Mask = mask;
    }

    public void Dispose() => Mask.Dispose();
}

/// <summary>
/// Instance segmentation pipeline supporting YOLO-Seg / FastSAM prototype-mask heads
/// (<c>[1, 4+C+M, N]</c> + <c>[1, M, Hm, Wm]</c>) and SAM2 point-prompted mask decoders.
/// </summary>
public sealed class InstanceSegmenter : IDisposable
{
    private readonly VisionOnnxSession _session;
    private readonly int _inputWidth;
    private readonly int _inputHeight;
    private readonly float _confidenceThreshold;
    private readonly float _nmsIoUThreshold;
    private readonly int _maskDim;
    private readonly IReadOnlyList<string>? _labels;

    public InstanceSegmenter(
        VisionOnnxSession session,
        int inputWidth = 640,
        int inputHeight = 640,
        float confidenceThreshold = 0.25f,
        float nmsIoUThreshold = 0.45f,
        int maskDim = 32,
        IReadOnlyList<string>? labels = null)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputHeight);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maskDim);
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
        _confidenceThreshold = confidenceThreshold;
        _nmsIoUThreshold = nmsIoUThreshold;
        _maskDim = maskDim;
        _labels = labels;
    }

    /// <summary>Runs YOLO-Seg / FastSAM instance segmentation on <paramref name="image"/>.</summary>
    public SegmentationResult[] SegmentInstances(ReadOnlyImageView<Rgb24> image)
    {
        if (image.IsEmpty) return [];

        int srcW = image.Width;
        int srcH = image.Height;
        SegmentationResult[]? output = null;
        _session.RunImage(
            image,
            _inputWidth,
            _inputHeight,
            1f / 255f,
            (0f, 0f, 0f),
            (1f, 1f, 1f),
            swapRB: false,
            outputs =>
            {
                if (outputs.Length < 2)
                {
                    output = DecodeDirectMask(outputs[0].Tensor, srcW, srcH);
                    return;
                }

                output = DecodePrototypeMasks(
                    outputs[0].Tensor.AsFloatSpan(),
                    outputs[0].Tensor.Shape.Span,
                    outputs[1].Tensor.AsFloatSpan(),
                    outputs[1].Tensor.Shape.Span,
                    srcW,
                    srcH);
            });

        return output ?? [];
    }

    /// <summary>
    /// Runs SAM2 / interactive mask decoder using multi-input tensor bindings (<c>image</c>, <c>point_coords</c>, <c>point_labels</c>).
    /// </summary>
    public ImageBuffer<Gray8> SegmentWithPrompt(ReadOnlyImageView<Rgb24> image, ReadOnlySpan<PromptPoint> prompts)
    {
        if (image.IsEmpty) return new ImageBuffer<Gray8>(1, 1);
        if (prompts.IsEmpty)
            throw new ArgumentException("At least one foreground or background prompt point is required.", nameof(prompts));

        float[] nchw = _session.PrepareNchwBuffer(
            image,
            _inputWidth,
            _inputHeight,
            1f / 255f,
            ImageEmbedder.ImageNetMean,
            ImageEmbedder.ImageNetStd,
            swapRB: false);

        float scaleX = (float)_inputWidth / image.Width;
        float scaleY = (float)_inputHeight / image.Height;
        float[] ptCoords = new float[prompts.Length * 2];
        float[] ptLabels = new float[prompts.Length];
        for (int i = 0; i < prompts.Length; i++)
        {
            ptCoords[i * 2] = prompts[i].X * scaleX;
            ptCoords[i * 2 + 1] = prompts[i].Y * scaleY;
            ptLabels[i] = prompts[i].IsForeground ? 1f : 0f;
        }

        string inImg = _session.InputNames[0];
        string inCoords = _session.InputNames.Count > 1 ? _session.InputNames[1] : "point_coords";
        string inLabels = _session.InputNames.Count > 2 ? _session.InputNames[2] : "point_labels";

        NamedTensorView[] inputs =
        [
            new(inImg, RuntimeTensorView.FromPlanarSpan(nchw, 3 * _inputWidth * _inputHeight, new long[] { 1, 3, _inputHeight, _inputWidth })),
            new(inCoords, RuntimeTensorView.FromFloats(ptCoords, new long[] { 1, prompts.Length, 2 })),
            new(inLabels, RuntimeTensorView.FromFloats(ptLabels, new long[] { 1, prompts.Length }))
        ];

        var outputs = new NamedTensorView[_session.OutputNames.Count];
        for (int i = 0; i < outputs.Length; i++)
            outputs[i] = new NamedTensorView(_session.OutputNames[i], default);

        _session.RunViews(inputs, outputs);
        ReadOnlySpan<float> logits = outputs[0].Tensor.AsFloatSpan();
        ReadOnlySpan<long> outShape = outputs[0].Tensor.Shape.Span;
        int mh = outShape.Length >= 2 ? (int)outShape[^2] : _inputHeight;
        int mw = outShape.Length >= 1 ? (int)outShape[^1] : _inputWidth;

        return ResizeMaskLogitsToBinary(logits, mw, mh, image.Width, image.Height);
    }

    private SegmentationResult[] DecodePrototypeMasks(
        ReadOnlySpan<float> detRaw,
        ReadOnlySpan<long> detShape,
        ReadOnlySpan<float> protoRaw,
        ReadOnlySpan<long> protoShape,
        int srcW,
        int srcH)
    {
        if (detShape.Length < 3 || protoShape.Length < 4) return [];

        int d1 = (int)detShape[1];
        int d2 = (int)detShape[2];
        bool channelsFirst = d2 < (5 + _maskDim) || d1 <= d2;
        int channels = channelsFirst ? d1 : d2;
        int anchors = channelsFirst ? d2 : d1;
        int protoC = (int)protoShape[1];
        int protoH = (int)protoShape[2];
        int protoW = (int)protoShape[3];
        int maskDim = Math.Min(_maskDim, protoC);
        int numClasses = channels - 4 - maskDim;
        if (numClasses <= 0) return [];

        float sx = (float)srcW / _inputWidth;
        float sy = (float)srcH / _inputHeight;

        var candidates = new List<(DetectionBox Box, int Anchor)>();
        for (int a = 0; a < anchors; a++)
        {
            int bestCls = 0;
            float bestScore = float.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
            {
                float s = channelsFirst ? detRaw[(4 + c) * anchors + a] : detRaw[a * channels + 4 + c];
                if (s > bestScore)
                {
                    bestScore = s;
                    bestCls = c;
                }
            }

            if (bestScore < _confidenceThreshold) continue;

            float cx = (channelsFirst ? detRaw[0 * anchors + a] : detRaw[a * channels + 0]) * sx;
            float cy = (channelsFirst ? detRaw[1 * anchors + a] : detRaw[a * channels + 1]) * sy;
            float bw = (channelsFirst ? detRaw[2 * anchors + a] : detRaw[a * channels + 2]) * sx;
            float bh = (channelsFirst ? detRaw[3 * anchors + a] : detRaw[a * channels + 3]) * sy;

            float x1 = Math.Clamp(cx - bw * 0.5f, 0f, srcW);
            float y1 = Math.Clamp(cy - bh * 0.5f, 0f, srcH);
            float x2 = Math.Clamp(cx + bw * 0.5f, 0f, srcW);
            float y2 = Math.Clamp(cy + bh * 0.5f, 0f, srcH);
            if (x2 <= x1 || y2 <= y1) continue;

            int ix = (int)MathF.Floor(x1);
            int iy = (int)MathF.Floor(y1);
            var rect = new RectI(ix, iy, Math.Max(1, (int)MathF.Ceiling(x2) - ix), Math.Max(1, (int)MathF.Ceiling(y2) - iy));
            string label = _labels is not null && (uint)bestCls < (uint)_labels.Count ? _labels[bestCls] : $"class_{bestCls}";
            candidates.Add((new DetectionBox(rect, x1, y1, x2, y2, bestCls, bestScore, label), a));
        }

        if (candidates.Count == 0) return [];
        candidates.Sort(static (a, b) => b.Box.Confidence.CompareTo(a.Box.Confidence));

        var boxesOnly = new List<DetectionBox>(candidates.Count);
        for (int i = 0; i < candidates.Count; i++)
            boxesOnly.Add(candidates[i].Box);
        DetectionBox[] kept = ObjectDetector.ApplyClassAwareNms(boxesOnly, _nmsIoUThreshold);

        var results = new List<SegmentationResult>(kept.Length);
        Span<float> coeff = stackalloc float[Math.Min(128, maskDim)];
        int protoPlane = protoH * protoW;

        foreach (DetectionBox box in kept)
        {
            int anchorIdx = -1;
            for (int i = 0; i < candidates.Count; i++)
            {
                if (candidates[i].Box == box)
                {
                    anchorIdx = candidates[i].Anchor;
                    break;
                }
            }
            if (anchorIdx < 0) continue;

            for (int m = 0; m < coeff.Length; m++)
            {
                int ch = 4 + numClasses + m;
                coeff[m] = channelsFirst ? detRaw[ch * anchors + anchorIdx] : detRaw[anchorIdx * channels + ch];
            }

            var mask = new ImageBuffer<Gray8>(srcW, srcH);
            var maskView = mask.AsView();
            float pScaleX = (float)protoW / srcW;
            float pScaleY = (float)protoH / srcH;

            for (int y = box.Bounds.Y; y < Math.Min(srcH, box.Bounds.Bottom); y++)
            {
                int py = Math.Clamp((int)(y * pScaleY), 0, protoH - 1);
                var row = maskView.GetRow(y);
                for (int x = box.Bounds.X; x < Math.Min(srcW, box.Bounds.Right); x++)
                {
                    int px = Math.Clamp((int)(x * pScaleX), 0, protoW - 1);
                    int pIdx = py * protoW + px;
                    float dot = 0f;
                    for (int m = 0; m < coeff.Length; m++)
                        dot += coeff[m] * protoRaw[m * protoPlane + pIdx];

                    row[x] = dot >= 0f ? Gray8.White : Gray8.Black;
                }
            }

            results.Add(new SegmentationResult(box.Bounds, box.ClassId, box.Confidence, box.Label, mask));
        }

        return results.ToArray();
    }

    private SegmentationResult[] DecodeDirectMask(RuntimeTensorView tensor, int srcW, int srcH)
    {
        ReadOnlySpan<long> shape = tensor.Shape.Span;
        int mh = shape.Length >= 2 ? (int)shape[^2] : _inputHeight;
        int mw = shape.Length >= 1 ? (int)shape[^1] : _inputWidth;
        var mask = ResizeMaskLogitsToBinary(tensor.AsFloatSpan(), mw, mh, srcW, srcH);
        return [new SegmentationResult(new RectI(0, 0, srcW, srcH), 0, 1f, "foreground", mask)];
    }

    private static ImageBuffer<Gray8> ResizeMaskLogitsToBinary(ReadOnlySpan<float> logits, int mw, int mh, int dstW, int dstH)
    {
        var mask = new ImageBuffer<Gray8>(dstW, dstH);
        var view = mask.AsView();
        float sx = (float)mw / dstW;
        float sy = (float)mh / dstH;
        for (int y = 0; y < dstH; y++)
        {
            float fy = Math.Clamp((y + 0.5f) * sy - 0.5f, 0f, mh - 1f);
            int y0 = (int)fy;
            int y1 = Math.Min(y0 + 1, mh - 1);
            float wy = fy - y0;
            var row = view.GetRow(y);
            for (int x = 0; x < dstW; x++)
            {
                float fx = Math.Clamp((x + 0.5f) * sx - 0.5f, 0f, mw - 1f);
                int x0 = (int)fx;
                int x1 = Math.Min(x0 + 1, mw - 1);
                float wx = fx - x0;
                float val = (1f - wx) * (1f - wy) * logits[y0 * mw + x0]
                          + wx * (1f - wy) * logits[y0 * mw + x1]
                          + (1f - wx) * wy * logits[y1 * mw + x0]
                          + wx * wy * logits[y1 * mw + x1];
                row[x] = val > 0f ? Gray8.White : Gray8.Black;
            }
        }
        return mask;
    }

    public void Dispose() => _session.Dispose();
}
