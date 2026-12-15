using System.Text;
using Glacier.Vision.Core;
using Glacier.Vision.Features;

namespace Glacier.Vision.Neural;

/// <summary>Recognized text region from <see cref="PaddleOcrPipeline"/>.</summary>
public readonly record struct OcrRegion(RectI Bounds, string Text, float Confidence);

/// <summary>
/// Two-stage OCR pipeline pairing a DBNet neural text detector with a CRNN / SVTR CTC text recognizer
/// running natively on <see cref="VisionOnnxSession"/>.
/// </summary>
public sealed class PaddleOcrPipeline : IDisposable
{
    public const string DefaultAsciiAlphabet =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ ";

    private readonly VisionOnnxSession _detector;
    private readonly VisionOnnxSession _recognizer;
    private readonly string _alphabet;
    private readonly int _detWidth;
    private readonly int _detHeight;
    private readonly int _recWidth;
    private readonly int _recHeight;
    private readonly float _detThreshold;

    public PaddleOcrPipeline(
        VisionOnnxSession detector,
        VisionOnnxSession recognizer,
        string? alphabet = null,
        int detWidth = 640,
        int detHeight = 640,
        int recWidth = 320,
        int recHeight = 48,
        float detThreshold = 0.30f)
    {
        _detector = detector ?? throw new ArgumentNullException(nameof(detector));
        _recognizer = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
        _alphabet = string.IsNullOrEmpty(alphabet) ? DefaultAsciiAlphabet : alphabet;
        _detWidth = detWidth;
        _detHeight = detHeight;
        _recWidth = recWidth;
        _recHeight = recHeight;
        _detThreshold = detThreshold;
    }

    /// <summary>Runs DBNet text detection followed by CRNN/SVTR CTC decoding on each text crop.</summary>
    public OcrRegion[] Recognize(ReadOnlyImageView<Rgb24> image)
    {
        if (image.IsEmpty) return [];

        RectI[] boxes = DetectTextBoxes(image);
        if (boxes.Length == 0) return [];

        var results = new List<OcrRegion>(boxes.Length);
        foreach (RectI box in boxes)
        {
            if (box.Width < 2 || box.Height < 2) continue;
            var crop = image.Slice(box.X, box.Y, box.Width, box.Height);
            (string text, float conf) = RecognizeLine(crop);
            if (!string.IsNullOrWhiteSpace(text))
                results.Add(new OcrRegion(box, text, conf));
        }

        return results.ToArray();
    }

    /// <summary>Executes the text-detection stage and returns bounding boxes in reading order.</summary>
    public RectI[] DetectTextBoxes(ReadOnlyImageView<Rgb24> image)
    {
        int srcW = image.Width;
        int srcH = image.Height;
        RectI[]? found = null;
        _detector.RunImage(
            image,
            _detWidth,
            _detHeight,
            1f / 255f,
            ImageEmbedder.ImageNetMean,
            ImageEmbedder.ImageNetStd,
            swapRB: false,
            outputs =>
            {
                var tensor = outputs[0].Tensor;
                ReadOnlySpan<long> shape = tensor.Shape.Span;
                int mh = shape.Length >= 2 ? (int)shape[^2] : _detHeight;
                int mw = shape.Length >= 1 ? (int)shape[^1] : _detWidth;
                ReadOnlySpan<float> prob = tensor.AsFloatSpan();

                using var binMask = new ImageBuffer<Gray8>(mw, mh);
                using var labels = new ImageBuffer<int>(mw, mh);
                var maskView = binMask.AsView();
                for (int y = 0; y < mh; y++)
                {
                    var row = maskView.GetRow(y);
                    ReadOnlySpan<float> pRow = prob.Slice(y * mw, mw);
                    for (int x = 0; x < mw; x++)
                        row[x] = pRow[x] >= _detThreshold ? Gray8.White : Gray8.Black;
                }

                ComponentStats[] stats = FeatureDetectors.ConnectedComponents(binMask.AsReadOnlyView(), labels.AsView());
                float sx = (float)srcW / mw;
                float sy = (float)srcH / mh;
                var list = new List<RectI>(stats.Length);
                foreach (ComponentStats st in stats)
                {
                    if (st.Area < 4) continue;
                    int x = Math.Clamp((int)MathF.Floor(st.BoundingBox.X * sx), 0, srcW - 1);
                    int y = Math.Clamp((int)MathF.Floor(st.BoundingBox.Y * sy), 0, srcH - 1);
                    int r = Math.Clamp((int)MathF.Ceiling(st.BoundingBox.Right * sx), x + 1, srcW);
                    int b = Math.Clamp((int)MathF.Ceiling(st.BoundingBox.Bottom * sy), y + 1, srcH);
                    list.Add(new RectI(x, y, r - x, b - y));
                }

                list.Sort(static (a, b) => a.Y != b.Y ? a.Y.CompareTo(b.Y) : a.X.CompareTo(b.X));
                found = list.ToArray();
            });

        return found ?? [];
    }

    /// <summary>Executes CTC text recognition on a single cropped line image.</summary>
    public (string Text, float Confidence) RecognizeLine(ReadOnlyImageView<Rgb24> lineCrop)
    {
        if (lineCrop.IsEmpty) return (string.Empty, 0f);

        string text = string.Empty;
        float conf = 0f;
        _recognizer.RunImage(
            lineCrop,
            _recWidth,
            _recHeight,
            1f / 127.5f,
            (1f, 1f, 1f),
            (1f, 1f, 1f),
            swapRB: false,
            outputs =>
            {
                var tensor = outputs[0].Tensor;
                ReadOnlySpan<long> shape = tensor.Shape.Span;
                int timesteps = shape.Length >= 2 ? (int)shape[^2] : 1;
                int vocabSize = shape.Length >= 1 ? (int)shape[^1] : tensor.ElementCount;
                (text, conf) = DecodeCtcGreedy(tensor.AsFloatSpan(), timesteps, vocabSize, _alphabet);
            });

        return (text, conf);
    }

    /// <summary>
    /// Greedy CTC decoder collapsing blank tokens (index 0) and consecutive duplicate symbols.
    /// </summary>
    public static (string Text, float Confidence) DecodeCtcGreedy(
        ReadOnlySpan<float> logits,
        int timesteps,
        int vocabSize,
        string alphabet)
    {
        if (timesteps <= 0 || vocabSize <= 1 || logits.Length < timesteps * vocabSize)
            return (string.Empty, 0f);

        var sb = new StringBuilder(timesteps);
        int prevIdx = -1;
        float probSum = 0f;
        int charCount = 0;

        for (int t = 0; t < timesteps; t++)
        {
            ReadOnlySpan<float> step = logits.Slice(t * vocabSize, vocabSize);
            int bestIdx = 0;
            float bestVal = step[0];
            for (int c = 1; c < vocabSize; c++)
            {
                if (step[c] > bestVal)
                {
                    bestVal = step[c];
                    bestIdx = c;
                }
            }

            if (bestIdx != 0 && bestIdx != prevIdx)
            {
                int charPos = bestIdx - 1;
                if ((uint)charPos < (uint)alphabet.Length)
                {
                    sb.Append(alphabet[charPos]);
                    // If raw logits aren't probabilities, approximate softmax max confidence cleanly.
                    float maxProb = bestVal is >= 0f and <= 1f ? bestVal : ComputeSoftmaxMax(step, bestVal);
                    probSum += maxProb;
                    charCount++;
                }
            }

            prevIdx = bestIdx;
        }

        float avgConf = charCount > 0 ? probSum / charCount : 0f;
        return (sb.ToString(), avgConf);
    }

    private static float ComputeSoftmaxMax(ReadOnlySpan<float> logits, float maxLogit)
    {
        float sum = 0f;
        for (int i = 0; i < logits.Length; i++)
            sum += MathF.Exp(logits[i] - maxLogit);
        return sum > 0f ? 1f / sum : 0f;
    }

    public void Dispose()
    {
        _detector.Dispose();
        _recognizer.Dispose();
    }
}
