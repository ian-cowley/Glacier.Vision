using System.Numerics;
using System.Runtime.CompilerServices;
using Glacier.Vision.Core;

namespace Glacier.Vision.Neural;

/// <summary>
/// Neural image embedding extractor supporting Vision Transformer models (DINOv2, CLIP ViT-B/L)
/// with ImageNet or CLIP normalization, L2 normalization, and AVX-512 SIMD cosine similarity.
/// </summary>
public sealed class ImageEmbedder : IDisposable
{
    private readonly VisionOnnxSession _session;
    private readonly int _inputWidth;
    private readonly int _inputHeight;
    private readonly (float R, float G, float B) _mean;
    private readonly (float R, float G, float B) _std;
    private readonly float _scale;

    public static readonly (float R, float G, float B) ImageNetMean = (0.485f, 0.456f, 0.406f);
    public static readonly (float R, float G, float B) ImageNetStd = (0.229f, 0.224f, 0.225f);
    public static readonly (float R, float G, float B) ClipMean = (0.48145466f, 0.4578275f, 0.40821073f);
    public static readonly (float R, float G, float B) ClipStd = (0.26862954f, 0.26130258f, 0.27577711f);

    public ImageEmbedder(
        VisionOnnxSession session,
        int inputWidth = 224,
        int inputHeight = 224,
        bool useClipNormalization = false)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputHeight);
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
        _scale = 1f / 255f;
        _mean = useClipNormalization ? ClipMean : ImageNetMean;
        _std = useClipNormalization ? ClipStd : ImageNetStd;
    }

    public static ImageEmbedder Load(
        string modelPath,
        VisionInferenceDevice device = VisionInferenceDevice.Cpu,
        int inputWidth = 224,
        int inputHeight = 224,
        bool useClipNormalization = false)
    {
        var session = VisionOnnxSession.Load(modelPath, device);
        return new ImageEmbedder(session, inputWidth, inputHeight, useClipNormalization);
    }

    /// <summary>Extracts an L2-normalized embedding vector from <paramref name="image"/>.</summary>
    public float[] ComputeEmbedding(ReadOnlyImageView<Rgb24> image, bool l2Normalize = true)
    {
        float[]? result = null;
        _session.RunImage(image, _inputWidth, _inputHeight, _scale, _mean, _std, swapRB: false, outputs =>
        {
            ReadOnlySpan<float> src = outputs[0].Tensor.AsFloatSpan();
            result = new float[src.Length];
            src.CopyTo(result);
            if (l2Normalize)
                NormalizeL2(result);
        });
        return result ?? [];
    }

    /// <summary>Computes L2 norm and normalizes <paramref name="vector"/> in place using SIMD.</summary>
    public static void NormalizeL2(Span<float> vector)
    {
        if (vector.IsEmpty) return;
        float dot = DotProduct(vector, vector);
        if (dot <= 1e-12f) return;
        float invNorm = 1.0f / MathF.Sqrt(dot);

        int i = 0;
        if (Vector.IsHardwareAccelerated && vector.Length >= Vector<float>.Count)
        {
            var vScale = new Vector<float>(invNorm);
            int limit = vector.Length - Vector<float>.Count;
            for (; i <= limit; i += Vector<float>.Count)
            {
                var v = new Vector<float>(vector.Slice(i));
                (v * vScale).CopyTo(vector.Slice(i));
            }
        }
        for (; i < vector.Length; i++)
            vector[i] *= invNorm;
    }

    /// <summary>Computes cosine similarity between two embedding vectors using SIMD dot products.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Embedding vectors must have matching dimensionality.");
        if (a.IsEmpty) return 0f;

        float dot = DotProduct(a, b);
        float normA = DotProduct(a, a);
        float normB = DotProduct(b, b);
        float denom = MathF.Sqrt(normA * normB);
        return denom > 1e-12f ? dot / denom : 0f;
    }

    private static float DotProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0f;
        int i = 0;
        if (Vector.IsHardwareAccelerated && a.Length >= Vector<float>.Count)
        {
            Vector<float> acc = Vector<float>.Zero;
            int limit = a.Length - Vector<float>.Count;
            for (; i <= limit; i += Vector<float>.Count)
            {
                var va = new Vector<float>(a.Slice(i));
                var vb = new Vector<float>(b.Slice(i));
                acc += va * vb;
            }
            sum = Vector.Sum(acc);
        }
        for (; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    public void Dispose() => _session.Dispose();
}
