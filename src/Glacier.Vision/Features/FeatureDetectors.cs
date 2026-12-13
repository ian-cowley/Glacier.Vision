using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;

namespace Glacier.Vision.Features;

/// <summary>
/// Statistics for a labeled connected component.
/// </summary>
public readonly record struct ComponentStats(int Label, int Area, RectI BoundingBox, Point2f Centroid);

/// <summary>
/// Extracted outer contour with geometric measurements.
/// </summary>
public sealed record ContourInfo(
    int Label,
    RectI BoundingBox,
    double Area,
    double Perimeter,
    Point2f Centroid,
    IReadOnlyList<PointI> Points);

/// <summary>
/// Detected corner or oriented keypoint feature.
/// </summary>
public readonly record struct CornerFeature(Point2f Position, float Score, float AngleRadians = 0f, int Octave = 0);

/// <summary>
/// 256-bit binary feature descriptor (BRIEF / ORB) stored inline in 32 bytes.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 32)]
public readonly record struct Descriptor256(ulong W0, ulong W1, ulong W2, ulong W3)
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int HammingDistance(in Descriptor256 other)
    {
        return BitOperations.PopCount(W0 ^ other.W0)
             + BitOperations.PopCount(W1 ^ other.W1)
             + BitOperations.PopCount(W2 ^ other.W2)
             + BitOperations.PopCount(W3 ^ other.W3);
    }
}

/// <summary>
/// Matched keypoint pair and Hamming distance.
/// </summary>
public readonly record struct DescriptorMatch(int QueryIndex, int TrainIndex, int Distance);

/// <summary>
/// Classical feature extraction and matching: Connected Components, Contours, Harris, FAST-9, BRIEF/ORB, and SIMD Hamming matching.
/// </summary>
public static class FeatureDetectors
{
    private static readonly (int Dx, int Dy)[] Fast16Offsets =
    [
        (0, -3), (1, -3), (2, -2), (3, -1),
        (3, 0), (3, 1), (2, 2), (1, 3),
        (0, 3), (-1, 3), (-2, 2), (-3, 1),
        (-3, 0), (-3, -1), (-2, -2), (-1, -3)
    ];

    private static readonly (sbyte X1, sbyte Y1, sbyte X2, sbyte Y2)[] BriefPattern256 = BuildBriefPattern();

    private static (sbyte, sbyte, sbyte, sbyte)[] BuildBriefPattern()
    {
        // Deterministic quasi-Gaussian BRIEF sampling pairs within [-15, 15]
        var pairs = new (sbyte, sbyte, sbyte, sbyte)[256];
        uint state = 0x5A17C0DEu;
        for (int i = 0; i < 256; i++)
        {
            sbyte x1 = NextBriefCoord(ref state);
            sbyte y1 = NextBriefCoord(ref state);
            sbyte x2 = NextBriefCoord(ref state);
            sbyte y2 = NextBriefCoord(ref state);
            if (x1 == x2 && y1 == y2) x2 = (sbyte)(x1 == 15 ? -15 : x1 + 1);
            pairs[i] = (x1, y1, x2, y2);
        }
        return pairs;
    }

    private static sbyte NextBriefCoord(ref uint state)
    {
        // Sum of two uniform draws approximates a centered triangular distribution in [-14, 14]
        int a = (int)(NextUInt(ref state) % 15) - 7;
        int b = (int)(NextUInt(ref state) % 15) - 7;
        return (sbyte)(a + b);
    }

    private static uint NextUInt(ref uint state)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    /// <summary>
    /// Labels foreground connected components (> 0) using two-pass Union-Find and returns per-component statistics.
    /// </summary>
    public static ComponentStats[] ConnectedComponents(
        ReadOnlyImageView<Gray8> binaryMask,
        ImageView<int> labels,
        bool eightConnected = true)
    {
        VisionValidation.EnsureSameSize(binaryMask, labels);
        if (binaryMask.IsEmpty) return [];

        int w = binaryMask.Width;
        int h = binaryMask.Height;
        int maxLabels = (w * h) / 2 + 4;

        using var parentPool = new PooledScratch<int>(maxLabels);
        Span<int> parent = parentPool.Span;
        int nextLabel = 1;

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> sRow = binaryMask.GetRowBytes(y);
            Span<int> lRow = labels.GetRow(y);
            Span<int> prevRow = y > 0 ? labels.GetRow(y - 1) : Span<int>.Empty;

            for (int x = 0; x < w; x++)
            {
                if (sRow[x] == 0)
                {
                    lRow[x] = 0;
                    continue;
                }

                int minNbr = 0;
                if (x > 0 && lRow[x - 1] > 0) minNbr = lRow[x - 1];
                if (y > 0)
                {
                    int top = prevRow[x];
                    if (top > 0) minNbr = minNbr == 0 ? top : Math.Min(minNbr, top);
                    if (eightConnected)
                    {
                        if (x > 0 && prevRow[x - 1] > 0)
                            minNbr = minNbr == 0 ? prevRow[x - 1] : Math.Min(minNbr, prevRow[x - 1]);
                        if (x + 1 < w && prevRow[x + 1] > 0)
                            minNbr = minNbr == 0 ? prevRow[x + 1] : Math.Min(minNbr, prevRow[x + 1]);
                    }
                }

                if (minNbr == 0)
                {
                    int lbl = nextLabel++;
                    parent[lbl] = lbl;
                    lRow[x] = lbl;
                }
                else
                {
                    lRow[x] = minNbr;
                    if (x > 0 && lRow[x - 1] > 0) Union(parent, minNbr, lRow[x - 1]);
                    if (y > 0)
                    {
                        if (prevRow[x] > 0) Union(parent, minNbr, prevRow[x]);
                        if (eightConnected)
                        {
                            if (x > 0 && prevRow[x - 1] > 0) Union(parent, minNbr, prevRow[x - 1]);
                            if (x + 1 < w && prevRow[x + 1] > 0) Union(parent, minNbr, prevRow[x + 1]);
                        }
                    }
                }
            }
        }

        // Flatten roots and assign sequential 1..K IDs
        using var remapPool = new PooledScratch<int>(nextLabel);
        Span<int> remap = remapPool.Span;
        remap.Clear();
        int finalCount = 0;

        for (int i = 1; i < nextLabel; i++)
        {
            int root = Find(parent, i);
            if (remap[root] == 0)
                remap[root] = ++finalCount;
            remap[i] = remap[root];
        }

        if (finalCount == 0) return [];

        using var areaPool = new PooledScratch<int>(finalCount + 1);
        using var minXPool = new PooledScratch<int>(finalCount + 1);
        using var minYPool = new PooledScratch<int>(finalCount + 1);
        using var maxXPool = new PooledScratch<int>(finalCount + 1);
        using var maxYPool = new PooledScratch<int>(finalCount + 1);
        using var sumXPool = new PooledScratch<long>(finalCount + 1);
        using var sumYPool = new PooledScratch<long>(finalCount + 1);

        Span<int> areas = areaPool.Span;
        Span<int> minX = minXPool.Span;
        Span<int> minY = minYPool.Span;
        Span<int> maxX = maxXPool.Span;
        Span<int> maxY = maxYPool.Span;
        Span<long> sumX = sumXPool.Span;
        Span<long> sumY = sumYPool.Span;

        areas.Clear();
        sumX.Clear();
        sumY.Clear();
        minX.Fill(int.MaxValue);
        minY.Fill(int.MaxValue);
        maxX.Fill(int.MinValue);
        maxY.Fill(int.MinValue);

        for (int y = 0; y < h; y++)
        {
            Span<int> lRow = labels.GetRow(y);
            for (int x = 0; x < w; x++)
            {
                int raw = lRow[x];
                if (raw == 0) continue;
                int id = remap[raw];
                lRow[x] = id;

                areas[id]++;
                sumX[id] += x;
                sumY[id] += y;
                if (x < minX[id]) minX[id] = x;
                if (y < minY[id]) minY[id] = y;
                if (x > maxX[id]) maxX[id] = x;
                if (y > maxY[id]) maxY[id] = y;
            }
        }

        var stats = new ComponentStats[finalCount];
        for (int id = 1; id <= finalCount; id++)
        {
            int area = areas[id];
            var box = new RectI(minX[id], minY[id], maxX[id] - minX[id] + 1, maxY[id] - minY[id] + 1);
            var centroid = new Point2f((float)sumX[id] / area, (float)sumY[id] / area);
            stats[id - 1] = new ComponentStats(id, area, box, centroid);
        }
        return stats;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Find(Span<int> parent, int x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Union(Span<int> parent, int a, int b)
    {
        int ra = Find(parent, a);
        int rb = Find(parent, b);
        if (ra != rb)
        {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    }

    /// <summary>
    /// Extracts outer contours, bounding boxes, areas, and arc-length perimeters from a binary mask.
    /// </summary>
    public static ContourInfo[] FindContours(ReadOnlyImageView<Gray8> binaryMask, int minArea = 4)
    {
        if (binaryMask.IsEmpty) return [];

        int w = binaryMask.Width;
        int h = binaryMask.Height;
        using var labelBuf = new ImageBuffer<int>(w, h);
        ComponentStats[] components = ConnectedComponents(binaryMask, labelBuf.AsView(), eightConnected: true);
        if (components.Length == 0) return [];

        ReadOnlyImageView<int> lblView = labelBuf.AsReadOnlyView();
        var contours = new List<ContourInfo>();

        // 8-connectivity clockwise directions starting from West (index 0)
        ReadOnlySpan<int> dx = [-1, -1, 0, 1, 1, 1, 0, -1];
        ReadOnlySpan<int> dy = [0, -1, -1, -1, 0, 1, 1, 1];

        foreach (ComponentStats comp in components)
        {
            if (comp.Area < minArea) continue;

            // Locate top-leftmost pixel belonging to comp.Label
            int startX = -1, startY = -1;
            for (int y = comp.BoundingBox.Y; y < comp.BoundingBox.Bottom && startX < 0; y++)
            {
                ReadOnlySpan<int> row = lblView.GetRow(y);
                for (int x = comp.BoundingBox.X; x < comp.BoundingBox.Right; x++)
                {
                    if (row[x] == comp.Label)
                    {
                        startX = x;
                        startY = y;
                        break;
                    }
                }
            }

            if (startX < 0) continue;

            var points = new List<PointI>(Math.Min(4096, comp.BoundingBox.Width * 2 + comp.BoundingBox.Height * 2));
            int cx = startX;
            int cy = startY;
            int enterDir = 0; // Entered from West (background)
            int maxSteps = Math.Max(64, comp.Area * 4 + 16);

            points.Add(new PointI(cx, cy));

            for (int step = 0; step < maxSteps; step++)
            {
                int searchStart = (enterDir + 1) & 7;
                bool found = false;
                int nextX = cx, nextY = cy, nextBackDir = enterDir;

                for (int i = 0; i < 8; i++)
                {
                    int dir = (searchStart + i) & 7;
                    int nx = cx + dx[dir];
                    int ny = cy + dy[dir];
                    if ((uint)nx < (uint)w && (uint)ny < (uint)h && lblView[nx, ny] == comp.Label)
                    {
                        nextX = nx;
                        nextY = ny;
                        nextBackDir = (dir + 4) & 7;
                        found = true;
                        break;
                    }
                }

                if (!found) break;
                if (nextX == startX && nextY == startY && points.Count > 2) break;

                points.Add(new PointI(nextX, nextY));
                cx = nextX;
                cy = nextY;
                enterDir = nextBackDir;
            }

            double perimeter = 0.0;
            for (int i = 0; i < points.Count; i++)
            {
                PointI a = points[i];
                PointI b = points[(i + 1) % points.Count];
                double ddx = b.X - a.X;
                double ddy = b.Y - a.Y;
                perimeter += Math.Sqrt(ddx * ddx + ddy * ddy);
            }

            contours.Add(new ContourInfo(
                comp.Label,
                comp.BoundingBox,
                comp.Area,
                perimeter,
                comp.Centroid,
                points));
        }

        return contours.ToArray();
    }

    /// <summary>
    /// Detects corners using the Harris-Stephens structure tensor response with 3x3 non-maximum suppression.
    /// </summary>
    public static CornerFeature[] HarrisCorners(
        ReadOnlyImageView<Gray8> src,
        float k = 0.04f,
        float thresholdRatio = 0.01f,
        int maxCorners = 500)
    {
        if (src.Width < 5 || src.Height < 5) return [];

        int w = src.Width;
        int h = src.Height;

        using var gxBuf = new ImageBuffer<Float32>(w, h);
        using var gyBuf = new ImageBuffer<Float32>(w, h);
        EdgeDetectors.SobelGradients(src, gxBuf.AsView(), gyBuf.AsView());

        using var ixxBuf = new ImageBuffer<Float32>(w, h);
        using var iyyBuf = new ImageBuffer<Float32>(w, h);
        using var ixyBuf = new ImageBuffer<Float32>(w, h);
        using var sxxBuf = new ImageBuffer<Float32>(w, h);
        using var syyBuf = new ImageBuffer<Float32>(w, h);
        using var sxyBuf = new ImageBuffer<Float32>(w, h);

        ReadOnlyImageView<Float32> gx = gxBuf.AsReadOnlyView();
        ReadOnlyImageView<Float32> gy = gyBuf.AsReadOnlyView();
        ImageView<Float32> ixx = ixxBuf.AsView();
        ImageView<Float32> iyy = iyyBuf.AsView();
        ImageView<Float32> ixy = ixyBuf.AsView();

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<float> rx = MemoryMarshal.Cast<Float32, float>(gx.GetRow(y));
            ReadOnlySpan<float> ry = MemoryMarshal.Cast<Float32, float>(gy.GetRow(y));
            Span<float> dxx = MemoryMarshal.Cast<Float32, float>(ixx.GetRow(y));
            Span<float> dyy = MemoryMarshal.Cast<Float32, float>(iyy.GetRow(y));
            Span<float> dxy = MemoryMarshal.Cast<Float32, float>(ixy.GetRow(y));
            for (int x = 0; x < w; x++)
            {
                float vx = rx[x] / 255f;
                float vy = ry[x] / 255f;
                dxx[x] = vx * vx;
                dyy[x] = vy * vy;
                dxy[x] = vx * vy;
            }
        }

        ImageFilters.GaussianBlur(ixx.AsReadOnly(), sxxBuf.AsView(), 1.2f, 2);
        ImageFilters.GaussianBlur(iyy.AsReadOnly(), syyBuf.AsView(), 1.2f, 2);
        ImageFilters.GaussianBlur(ixy.AsReadOnly(), sxyBuf.AsView(), 1.2f, 2);

        using var respPool = new PooledScratch<float>(w * h);
        Span<float> resp = respPool.Span;
        float maxResp = 0f;

        ReadOnlyImageView<Float32> sxx = sxxBuf.AsReadOnlyView();
        ReadOnlyImageView<Float32> syy = syyBuf.AsReadOnlyView();
        ReadOnlyImageView<Float32> sxy = sxyBuf.AsReadOnlyView();

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<float> rxx = MemoryMarshal.Cast<Float32, float>(sxx.GetRow(y));
            ReadOnlySpan<float> ryy = MemoryMarshal.Cast<Float32, float>(syy.GetRow(y));
            ReadOnlySpan<float> rxy = MemoryMarshal.Cast<Float32, float>(sxy.GetRow(y));
            int rowOff = y * w;
            for (int x = 0; x < w; x++)
            {
                float a = rxx[x];
                float b = ryy[x];
                float c = rxy[x];
                float det = a * b - c * c;
                float trace = a + b;
                float r = det - k * trace * trace;
                resp[rowOff + x] = r;
                if (r > maxResp) maxResp = r;
            }
        }

        float thresh = maxResp * thresholdRatio;
        if (thresh <= 1e-9f) return [];

        var corners = new List<CornerFeature>();
        for (int y = 2; y < h - 2; y++)
        {
            int rowOff = y * w;
            for (int x = 2; x < w - 2; x++)
            {
                float r = resp[rowOff + x];
                if (r <= thresh) continue;

                if (r >= resp[rowOff + x - 1] && r >= resp[rowOff + x + 1] &&
                    r >= resp[rowOff - w + x - 1] && r >= resp[rowOff - w + x] && r >= resp[rowOff - w + x + 1] &&
                    r >= resp[rowOff + w + x - 1] && r >= resp[rowOff + w + x] && r >= resp[rowOff + w + x + 1])
                {
                    corners.Add(new CornerFeature(new Point2f(x, y), r));
                }
            }
        }

        corners.Sort((a, b) => b.Score.CompareTo(a.Score));
        if (corners.Count > maxCorners)
            corners.RemoveRange(maxCorners, corners.Count - maxCorners);

        return corners.ToArray();
    }

    /// <summary>
    /// Detects FAST-9 corners on a 16-pixel Bresenham circle with optional 3x3 non-maximum suppression.
    /// </summary>
    public static CornerFeature[] Fast9Corners(
        ReadOnlyImageView<Gray8> src,
        byte threshold = 20,
        bool nonMaxSuppression = true,
        int maxCorners = 1000)
    {
        if (src.Width < 7 || src.Height < 7) return [];

        int w = src.Width;
        int h = src.Height;
        using var scorePool = new PooledScratch<float>(w * h);
        Span<float> scores = scorePool.Span;
        scores.Clear();

        Span<byte> ring = stackalloc byte[16];
        var candidates = new List<CornerFeature>();

        for (int y = 3; y < h - 3; y++)
        {
            ReadOnlySpan<byte> centerRow = src.GetRowBytes(y);
            for (int x = 3; x < w - 3; x++)
            {
                int center = centerRow[x];
                int hi = center + threshold;
                int lo = center - threshold;

                // High-speed cardinal pre-test (indices 0, 4, 8, 12)
                byte c0 = src[x, y - 3];
                byte c4 = src[x + 3, y];
                byte c8 = src[x, y + 3];
                byte c12 = src[x - 3, y];

                int hiCard = (c0 > hi ? 1 : 0) + (c4 > hi ? 1 : 0) + (c8 > hi ? 1 : 0) + (c12 > hi ? 1 : 0);
                int loCard = (c0 < lo ? 1 : 0) + (c4 < lo ? 1 : 0) + (c8 < lo ? 1 : 0) + (c12 < lo ? 1 : 0);
                if (hiCard < 3 && loCard < 3) continue;

                for (int i = 0; i < 16; i++)
                    ring[i] = src[x + Fast16Offsets[i].Dx, y + Fast16Offsets[i].Dy];

                bool isCorner = HasContiguousArc9(ring, hi, isBright: true) || HasContiguousArc9(ring, lo, isBright: false);
                if (!isCorner) continue;

                float score = 0f;
                for (int i = 0; i < 16; i++)
                    score += MathF.Abs(ring[i] - center);

                scores[y * w + x] = score;
                if (!nonMaxSuppression)
                    candidates.Add(new CornerFeature(new Point2f(x, y), score));
            }
        }

        if (nonMaxSuppression)
        {
            for (int y = 3; y < h - 3; y++)
            {
                int rowOff = y * w;
                for (int x = 3; x < w - 3; x++)
                {
                    float s = scores[rowOff + x];
                    if (s <= 0f) continue;

                    if (s >= scores[rowOff + x - 1] && s > scores[rowOff + x + 1] &&
                        s >= scores[rowOff - w + x - 1] && s >= scores[rowOff - w + x] && s >= scores[rowOff - w + x + 1] &&
                        s > scores[rowOff + w + x - 1] && s > scores[rowOff + w + x] && s > scores[rowOff + w + x + 1])
                    {
                        candidates.Add(new CornerFeature(new Point2f(x, y), s));
                    }
                }
            }
        }

        candidates.Sort((a, b) => b.Score.CompareTo(a.Score));
        if (candidates.Count > maxCorners)
            candidates.RemoveRange(maxCorners, candidates.Count - maxCorners);

        return candidates.ToArray();
    }

    private static bool HasContiguousArc9(ReadOnlySpan<byte> ring, int bound, bool isBright)
    {
        int run = 0;
        for (int i = 0; i < 24; i++)
        {
            byte val = ring[i & 15];
            bool ok = isBright ? val > bound : val < bound;
            if (ok)
            {
                run++;
                if (run >= 9) return true;
            }
            else
            {
                run = 0;
            }
        }
        return false;
    }

    /// <summary>
    /// Computes oriented FAST-9 + rotated 256-bit BRIEF (ORB-style) keypoints and binary descriptors.
    /// </summary>
    public static (CornerFeature[] Keypoints, Descriptor256[] Descriptors) ExtractOrbFeatures(
        ReadOnlyImageView<Gray8> src,
        int maxFeatures = 500,
        byte fastThreshold = 20)
    {
        CornerFeature[] raw = Fast9Corners(src, fastThreshold, nonMaxSuppression: true, maxCorners: maxFeatures * 2);
        if (raw.Length == 0 || src.Width < 36 || src.Height < 36)
            return ([], []);

        using var smoothBuf = new ImageBuffer<Gray8>(src.Width, src.Height);
        ImageFilters.GaussianBlur(src, smoothBuf.AsView(), 1.2f, 2);
        ReadOnlyImageView<Gray8> smooth = smoothBuf.AsReadOnlyView();

        int w = src.Width;
        int h = src.Height;
        var keptKps = new List<CornerFeature>(Math.Min(maxFeatures, raw.Length));
        var keptDesc = new List<Descriptor256>(Math.Min(maxFeatures, raw.Length));

        foreach (CornerFeature kp in raw)
        {
            int cx = (int)MathF.Round(kp.Position.X);
            int cy = (int)MathF.Round(kp.Position.Y);
            if (cx < 16 || cx >= w - 16 || cy < 16 || cy >= h - 16) continue;

            // Intensity centroid orientation over 15px circular patch
            float m10 = 0f, m01 = 0f;
            for (int dy = -7; dy <= 7; dy++)
            {
                int rowLimit = (int)MathF.Sqrt(49f - dy * dy);
                ReadOnlySpan<byte> row = smooth.GetRowBytes(cy + dy);
                for (int dx = -rowLimit; dx <= rowLimit; dx++)
                {
                    float intensity = row[cx + dx];
                    m10 += dx * intensity;
                    m01 += dy * intensity;
                }
            }

            float angle = MathF.Atan2(m01, m10);
            float cos = MathF.Cos(angle);
            float sin = MathF.Sin(angle);

            ulong w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            for (int bit = 0; bit < 256; bit++)
            {
                var (x1, y1, x2, y2) = BriefPattern256[bit];
                int rx1 = cx + (int)MathF.Round(x1 * cos - y1 * sin);
                int ry1 = cy + (int)MathF.Round(x1 * sin + y1 * cos);
                int rx2 = cx + (int)MathF.Round(x2 * cos - y2 * sin);
                int ry2 = cy + (int)MathF.Round(x2 * sin + y2 * cos);

                rx1 = Math.Clamp(rx1, 0, w - 1);
                ry1 = Math.Clamp(ry1, 0, h - 1);
                rx2 = Math.Clamp(rx2, 0, w - 1);
                ry2 = Math.Clamp(ry2, 0, h - 1);

                if (smooth[rx1, ry1] < smooth[rx2, ry2])
                {
                    int localBit = bit & 63;
                    ulong mask = 1UL << localBit;
                    switch (bit >> 6)
                    {
                        case 0: w0 |= mask; break;
                        case 1: w1 |= mask; break;
                        case 2: w2 |= mask; break;
                        default: w3 |= mask; break;
                    }
                }
            }

            keptKps.Add(kp with { AngleRadians = angle });
            keptDesc.Add(new Descriptor256(w0, w1, w2, w3));
            if (keptKps.Count >= maxFeatures) break;
        }

        return (keptKps.ToArray(), keptDesc.ToArray());
    }

    /// <summary>
    /// Matches 256-bit binary descriptors via hardware PopCount Hamming distance with Lowe's ratio test.
    /// </summary>
    public static DescriptorMatch[] MatchDescriptorsHamming(
        ReadOnlySpan<Descriptor256> query,
        ReadOnlySpan<Descriptor256> train,
        int maxDistance = 64,
        float ratioThreshold = 0.8f)
    {
        if (query.IsEmpty || train.IsEmpty) return [];

        var matches = new List<DescriptorMatch>();
        for (int qi = 0; qi < query.Length; qi++)
        {
            ref readonly Descriptor256 q = ref query[qi];
            int bestDist = int.MaxValue;
            int secondDist = int.MaxValue;
            int bestTrain = -1;

            for (int ti = 0; ti < train.Length; ti++)
            {
                int d = q.HammingDistance(in train[ti]);
                if (d < bestDist)
                {
                    secondDist = bestDist;
                    bestDist = d;
                    bestTrain = ti;
                }
                else if (d < secondDist)
                {
                    secondDist = d;
                }
            }

            if (bestTrain >= 0 && bestDist <= maxDistance)
            {
                if (train.Length == 1 || secondDist == 0 || bestDist <= ratioThreshold * secondDist)
                    matches.Add(new DescriptorMatch(qi, bestTrain, bestDist));
            }
        }

        matches.Sort((a, b) => a.Distance.CompareTo(b.Distance));
        return matches.ToArray();
    }
}
