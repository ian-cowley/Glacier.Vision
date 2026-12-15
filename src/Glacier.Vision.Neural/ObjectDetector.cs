using System.Runtime.CompilerServices;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Neural;

/// <summary>Supported object detector head architectures.</summary>
public enum ObjectDetectorArchitecture
{
    Yolo = 0,
    RtDetr = 1
}

/// <summary>Configuration for <see cref="ObjectDetector"/>.</summary>
public sealed record ObjectDetectorOptions(
    int InputWidth = 640,
    int InputHeight = 640,
    float ConfidenceThreshold = 0.25f,
    float NmsIoUThreshold = 0.45f,
    ObjectDetectorArchitecture Architecture = ObjectDetectorArchitecture.Yolo,
    IReadOnlyList<string>? Labels = null);

/// <summary>Detected object bounding box in source image pixel coordinates.</summary>
public readonly record struct DetectionBox(
    RectI Bounds,
    float X1,
    float Y1,
    float X2,
    float Y2,
    int ClassId,
    float Confidence,
    string Label);

/// <summary>
/// High-performance neural object detector supporting anchor-free YOLO (v8/11/12) and RT-DETR ONNX models
/// via <see cref="VisionOnnxSession"/> with aspect-preserving letterboxing and class-aware IoU NMS.
/// </summary>
public sealed class ObjectDetector : IDisposable
{
    private readonly VisionOnnxSession _session;
    private readonly ObjectDetectorOptions _options;
    private ImageBuffer<Rgb24>? _letterboxBuffer;

    public ObjectDetectorOptions Options => _options;

    public ObjectDetector(VisionOnnxSession session, ObjectDetectorOptions? options = null)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _options = options ?? new ObjectDetectorOptions();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(_options.InputWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(_options.InputHeight);
    }

    public static ObjectDetector Load(
        string modelPath,
        VisionInferenceDevice device = VisionInferenceDevice.Cpu,
        ObjectDetectorOptions? options = null)
    {
        var session = VisionOnnxSession.Load(modelPath, device);
        return new ObjectDetector(session, options);
    }

    /// <summary>Detects objects in <paramref name="image"/> and returns post-NMS boxes in image coordinates.</summary>
    public DetectionBox[] Detect(ReadOnlyImageView<Rgb24> image)
    {
        if (image.IsEmpty) return [];

        int srcW = image.Width;
        int srcH = image.Height;
        (float scale, int padX, int padY, ImageBuffer<Rgb24> letterboxed) = PrepareLetterbox(image);
        List<DetectionBox>? decoded = null;

        _session.RunImage(
            letterboxed.AsReadOnlyView(),
            _options.InputWidth,
            _options.InputHeight,
            1f / 255f,
            (0f, 0f, 0f),
            (1f, 1f, 1f),
            swapRB: false,
            outputs =>
            {
                if (_options.Architecture == ObjectDetectorArchitecture.RtDetr && outputs.Length >= 2)
                {
                    decoded = DecodeRtDetr(
                        outputs[0].Tensor.AsFloatSpan(),
                        outputs[0].Tensor.Shape.Span,
                        outputs[1].Tensor.AsFloatSpan(),
                        outputs[1].Tensor.Shape.Span,
                        scale, padX, padY, srcW, srcH);
                }
                else
                {
                    decoded = DecodeYolo(
                        outputs[0].Tensor.AsFloatSpan(),
                        outputs[0].Tensor.Shape.Span,
                        scale, padX, padY, srcW, srcH);
                }
            });

        if (decoded is null || decoded.Count == 0)
            return [];

        return ApplyClassAwareNms(decoded, _options.NmsIoUThreshold);
    }

    private (float Scale, int PadX, int PadY, ImageBuffer<Rgb24> Buffer) PrepareLetterbox(ReadOnlyImageView<Rgb24> src)
    {
        int dstW = _options.InputWidth;
        int dstH = _options.InputHeight;

        if (_letterboxBuffer is null || _letterboxBuffer.Width != dstW || _letterboxBuffer.Height != dstH)
        {
            _letterboxBuffer?.Dispose();
            _letterboxBuffer = new ImageBuffer<Rgb24>(dstW, dstH);
        }

        float scale = MathF.Min((float)dstW / src.Width, (float)dstH / src.Height);
        int newW = Math.Max(1, (int)MathF.Round(src.Width * scale));
        int newH = Math.Max(1, (int)MathF.Round(src.Height * scale));
        int padX = (dstW - newW) / 2;
        int padY = (dstH - newH) / 2;

        // Fill letterbox background with neutral gray (114).
        var dstView = _letterboxBuffer.AsView();
        var gray114 = new Rgb24(114, 114, 114);
        for (int y = 0; y < dstH; y++)
            dstView.GetRow(y).Fill(gray114);

        if (newW == src.Width && newH == src.Height)
        {
            var dstSlice = dstView.Slice(padX, padY, newW, newH);
            for (int y = 0; y < newH; y++)
                src.GetRow(y).CopyTo(dstSlice.GetRow(y));
        }
        else
        {
            ImageGeometry.Resize(src, dstView.Slice(padX, padY, newW, newH), InterpolationMode.Bilinear);
        }

        return (scale, padX, padY, _letterboxBuffer);
    }

    private List<DetectionBox> DecodeYolo(
        ReadOnlySpan<float> raw,
        ReadOnlySpan<long> shape,
        float scale,
        int padX,
        int padY,
        int srcW,
        int srcH)
    {
        var results = new List<DetectionBox>();
        if (raw.IsEmpty) return results;

        int d1;
        int d2;
        if (shape.Length >= 3)
        {
            d1 = (int)shape[1];
            d2 = (int)shape[2];
        }
        else if (shape.Length == 2)
        {
            d1 = (int)shape[0];
            d2 = (int)shape[1];
        }
        else
        {
            return results;
        }

        if (d1 < 5 && d2 < 5) return results;

        // Heuristic: if one dimension is < 5 it cannot hold 4 box coords + >=1 class; otherwise [4+C, N] has fewer channels than anchors.
        bool channelsFirst = d2 < 5 || (d1 >= 5 && d1 <= d2);
        int numChannels = channelsFirst ? d1 : d2;
        int numAnchors = channelsFirst ? d2 : d1;
        int numClasses = numChannels - 4;
        if (numClasses <= 0) return results;

        float confThresh = _options.ConfidenceThreshold;
        for (int a = 0; a < numAnchors; a++)
        {
            float cx = channelsFirst ? raw[0 * numAnchors + a] : raw[a * numChannels + 0];
            float cy = channelsFirst ? raw[1 * numAnchors + a] : raw[a * numChannels + 1];
            float w = channelsFirst ? raw[2 * numAnchors + a] : raw[a * numChannels + 2];
            float h = channelsFirst ? raw[3 * numAnchors + a] : raw[a * numChannels + 3];

            int bestCls = 0;
            float bestScore = float.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
            {
                float s = channelsFirst ? raw[(4 + c) * numAnchors + a] : raw[a * numChannels + 4 + c];
                if (s > bestScore)
                {
                    bestScore = s;
                    bestCls = c;
                }
            }

            if (bestScore < confThresh)
                continue;

            // Convert normalized [0,1] boxes if model emits normalized coords.
            if (cx <= 2f && cy <= 2f && w <= 2f && h <= 2f && _options.InputWidth > 8)
            {
                cx *= _options.InputWidth;
                cy *= _options.InputHeight;
                w *= _options.InputWidth;
                h *= _options.InputHeight;
            }

            float x1 = Math.Clamp(((cx - w * 0.5f) - padX) / scale, 0f, srcW);
            float y1 = Math.Clamp(((cy - h * 0.5f) - padY) / scale, 0f, srcH);
            float x2 = Math.Clamp(((cx + w * 0.5f) - padX) / scale, 0f, srcW);
            float y2 = Math.Clamp(((cy + h * 0.5f) - padY) / scale, 0f, srcH);
            if (x2 <= x1 || y2 <= y1) continue;

            int ix = (int)MathF.Floor(x1);
            int iy = (int)MathF.Floor(y1);
            int iw = Math.Max(1, (int)MathF.Ceiling(x2) - ix);
            int ih = Math.Max(1, (int)MathF.Ceiling(y2) - iy);
            results.Add(new DetectionBox(new RectI(ix, iy, iw, ih), x1, y1, x2, y2, bestCls, bestScore, ResolveLabel(bestCls)));
        }

        return results;
    }

    private List<DetectionBox> DecodeRtDetr(
        ReadOnlySpan<float> boxesRaw,
        ReadOnlySpan<long> boxShape,
        ReadOnlySpan<float> logitsRaw,
        ReadOnlySpan<long> logitShape,
        float scale,
        int padX,
        int padY,
        int srcW,
        int srcH)
    {
        var results = new List<DetectionBox>();
        int queries = boxShape.Length >= 2 ? (int)boxShape[^2] : 0;
        int classes = logitShape.Length >= 2 ? (int)logitShape[^1] : 0;
        if (queries <= 0 || classes <= 0) return results;

        for (int q = 0; q < queries; q++)
        {
            int bestCls = 0;
            float bestProb = 0f;
            int lBase = q * classes;
            for (int c = 0; c < classes; c++)
            {
                float rawLogit = logitsRaw[lBase + c];
                float prob = rawLogit >= 0f && rawLogit <= 1f ? rawLogit : 1f / (1f + MathF.Exp(-rawLogit));
                if (prob > bestProb)
                {
                    bestProb = prob;
                    bestCls = c;
                }
            }

            if (bestProb < _options.ConfidenceThreshold) continue;

            int bBase = q * 4;
            float cx = boxesRaw[bBase + 0] * _options.InputWidth;
            float cy = boxesRaw[bBase + 1] * _options.InputHeight;
            float bw = boxesRaw[bBase + 2] * _options.InputWidth;
            float bh = boxesRaw[bBase + 3] * _options.InputHeight;

            float x1 = Math.Clamp(((cx - bw * 0.5f) - padX) / scale, 0f, srcW);
            float y1 = Math.Clamp(((cy - bh * 0.5f) - padY) / scale, 0f, srcH);
            float x2 = Math.Clamp(((cx + bw * 0.5f) - padX) / scale, 0f, srcW);
            float y2 = Math.Clamp(((cy + bh * 0.5f) - padY) / scale, 0f, srcH);
            if (x2 <= x1 || y2 <= y1) continue;

            int ix = (int)MathF.Floor(x1);
            int iy = (int)MathF.Floor(y1);
            int iw = Math.Max(1, (int)MathF.Ceiling(x2) - ix);
            int ih = Math.Max(1, (int)MathF.Ceiling(y2) - iy);
            results.Add(new DetectionBox(new RectI(ix, iy, iw, ih), x1, y1, x2, y2, bestCls, bestProb, ResolveLabel(bestCls)));
        }
        return results;
    }

    private string ResolveLabel(int classId)
    {
        var labels = _options.Labels;
        if (labels is not null && (uint)classId < (uint)labels.Count)
            return labels[classId];
        return $"class_{classId}";
    }

    internal static DetectionBox[] ApplyClassAwareNms(List<DetectionBox> boxes, float iouThreshold)
    {
        boxes.Sort(static (a, b) => b.Confidence.CompareTo(a.Confidence));
        bool[] suppressed = new bool[boxes.Count];
        var kept = new List<DetectionBox>(Math.Min(boxes.Count, 128));

        for (int i = 0; i < boxes.Count; i++)
        {
            if (suppressed[i]) continue;
            DetectionBox a = boxes[i];
            kept.Add(a);

            for (int j = i + 1; j < boxes.Count; j++)
            {
                if (suppressed[j]) continue;
                DetectionBox b = boxes[j];
                if (b.ClassId != a.ClassId) continue;
                if (ComputeIoU(in a, in b) > iouThreshold)
                    suppressed[j] = true;
            }
        }

        return kept.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ComputeIoU(in DetectionBox a, in DetectionBox b)
    {
        float ix1 = MathF.Max(a.X1, b.X1);
        float iy1 = MathF.Max(a.Y1, b.Y1);
        float ix2 = MathF.Min(a.X2, b.X2);
        float iy2 = MathF.Min(a.Y2, b.Y2);
        float iw = MathF.Max(0f, ix2 - ix1);
        float ih = MathF.Max(0f, iy2 - iy1);
        float inter = iw * ih;
        if (inter <= 0f) return 0f;
        float areaA = (a.X2 - a.X1) * (a.Y2 - a.Y1);
        float areaB = (b.X2 - b.X1) * (b.Y2 - b.Y1);
        float union = areaA + areaB - inter;
        return union > 0f ? inter / union : 0f;
    }

    public void Dispose()
    {
        _letterboxBuffer?.Dispose();
        _session.Dispose();
    }
}
