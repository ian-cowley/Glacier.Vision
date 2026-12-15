using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Vision.Core;
using Glacier.Vision.Edges;
using Glacier.Vision.Filters;
using Glacier.Vision.Geometry;

namespace Glacier.Vision.Features;

/// <summary>
/// Statistics for a labeled connected component.
/// </summary>
public readonly record struct ComponentStats(int Label, int Area, RectI BoundingBox, Point2f Centroid);

/// <summary>
/// Topological hierarchy link for a contour (Suzuki-Abe style parent/child/sibling indices).
/// </summary>
public readonly record struct ContourHierarchy(int Next, int Previous, int FirstChild, int Parent, bool IsHole);

/// <summary>
/// Extracted outer or nested contour with geometric measurements and optional hierarchy.
/// </summary>
public sealed record ContourInfo(
    int Label,
    RectI BoundingBox,
    double Area,
    double Perimeter,
    Point2f Centroid,
    IReadOnlyList<PointI> Points,
    ContourHierarchy Hierarchy = default);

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
/// Matched keypoint pair and distance score.
/// </summary>
public readonly record struct DescriptorMatch(int QueryIndex, int TrainIndex, int Distance, float FloatDistance = 0f);

/// <summary>
/// Classical feature extraction and matching: Connected Components, Contours, Harris, Shi-Tomasi, FAST-9, CornerSubPix, multi-octave ORB, and SIMD Hamming/L2 matching.
/// Zero-allocation <see cref="Span{T}"/> overloads execute with 0 B steady-state heap allocations via <see cref="VisionArena"/>.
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
    /// Labels foreground connected components (&gt; 0) using two-pass Union-Find and returns per-component statistics.
    /// </summary>
    public static ComponentStats[] ConnectedComponents(
        ReadOnlyImageView<Gray8> binaryMask,
        ImageView<int> labels,
        bool eightConnected = true)
    {
        VisionValidation.EnsureSameSize(binaryMask, labels);
        if (binaryMask.IsEmpty) return [];

        int maxEst = Math.Min(binaryMask.Width * binaryMask.Height / 2 + 4, 65536);
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<ComponentStats> scratch = VisionArena.ThreadShared.AllocateSpan<ComponentStats>(maxEst);
        int count = ConnectedComponentsCore(binaryMask, labels, scratch, eightConnected, out int totalFound);
        if (totalFound == 0) return [];
        if (totalFound > scratch.Length)
        {
            var full = new ComponentStats[totalFound];
            ConnectedComponentsCore(binaryMask, labels, full, eightConnected, out _);
            return full;
        }
        return scratch.Slice(0, count).ToArray();
    }

    /// <summary>
    /// Zero-allocation two-pass Union-Find connected component labeling writing statistics directly into <paramref name="statsDst"/>.
    /// </summary>
    public static int ConnectedComponents(
        ReadOnlyImageView<Gray8> binaryMask,
        ImageView<int> labels,
        Span<ComponentStats> statsDst,
        bool eightConnected = true)
    {
        VisionValidation.EnsureSameSize(binaryMask, labels);
        if (binaryMask.IsEmpty) return 0;
        return ConnectedComponentsCore(binaryMask, labels, statsDst, eightConnected, out _);
    }

    private static int ConnectedComponentsCore(
        ReadOnlyImageView<Gray8> binaryMask,
        ImageView<int> labels,
        Span<ComponentStats> statsDst,
        bool eightConnected,
        out int totalFound)
    {
        int w = binaryMask.Width;
        int h = binaryMask.Height;
        int maxLabels = (w * h) / 2 + 4;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<int> parent = VisionArena.ThreadShared.AllocateSpan<int>(maxLabels);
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

        Span<int> remap = VisionArena.ThreadShared.AllocateSpan<int>(nextLabel, clear: true);
        int finalCount = 0;

        for (int i = 1; i < nextLabel; i++)
        {
            int root = Find(parent, i);
            if (remap[root] == 0)
                remap[root] = ++finalCount;
            remap[i] = remap[root];
        }

        totalFound = finalCount;
        if (finalCount == 0) return 0;

        Span<int> areas = VisionArena.ThreadShared.AllocateSpan<int>(finalCount + 1, clear: true);
        Span<int> minX = VisionArena.ThreadShared.AllocateSpan<int>(finalCount + 1);
        Span<int> minY = VisionArena.ThreadShared.AllocateSpan<int>(finalCount + 1);
        Span<int> maxX = VisionArena.ThreadShared.AllocateSpan<int>(finalCount + 1);
        Span<int> maxY = VisionArena.ThreadShared.AllocateSpan<int>(finalCount + 1);
        Span<long> sumX = VisionArena.ThreadShared.AllocateSpan<long>(finalCount + 1, clear: true);
        Span<long> sumY = VisionArena.ThreadShared.AllocateSpan<long>(finalCount + 1, clear: true);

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

        int written = Math.Min(finalCount, statsDst.Length);
        for (int id = 1; id <= written; id++)
        {
            int area = areas[id];
            var box = new RectI(minX[id], minY[id], maxX[id] - minX[id] + 1, maxY[id] - minY[id] + 1);
            var centroid = new Point2f((float)sumX[id] / area, (float)sumY[id] / area);
            statsDst[id - 1] = new ComponentStats(id, area, box, centroid);
        }
        return written;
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
        => FindContoursWithHierarchy(binaryMask, minArea, includeHoles: false);

    /// <summary>
    /// Extracts contours and topological parent/child hierarchy (including interior holes when <paramref name="includeHoles"/> is true).
    /// </summary>
    public static ContourInfo[] FindContoursWithHierarchy(
        ReadOnlyImageView<Gray8> binaryMask,
        int minArea = 4,
        bool includeHoles = true)
    {
        if (binaryMask.IsEmpty) return [];

        int w = binaryMask.Width;
        int h = binaryMask.Height;
        using var labelBuf = new ImageBuffer<int>(w, h);
        ComponentStats[] components = ConnectedComponents(binaryMask, labelBuf.AsView(), eightConnected: true);
        if (components.Length == 0) return [];

        ReadOnlyImageView<int> lblView = labelBuf.AsReadOnlyView();
        var contours = new List<ContourInfo>();

        ReadOnlySpan<int> dx = [-1, -1, 0, 1, 1, 1, 0, -1];
        ReadOnlySpan<int> dy = [0, -1, -1, -1, 0, 1, 1, 1];

        foreach (ComponentStats comp in components)
        {
            if (comp.Area < minArea) continue;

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

            var points = TraceBoundary(lblView, w, h, comp.Label, startX, startY, comp.Area, dx, dy);
            double perimeter = ComputePerimeter(points);

            int outerIdx = contours.Count;
            contours.Add(new ContourInfo(
                comp.Label,
                comp.BoundingBox,
                comp.Area,
                perimeter,
                comp.Centroid,
                points,
                new ContourHierarchy(Next: -1, Previous: outerIdx > 0 ? outerIdx - 1 : -1, FirstChild: -1, Parent: -1, IsHole: false)));

            if (includeHoles && comp.BoundingBox.Width >= 3 && comp.BoundingBox.Height >= 3)
            {
                using var holeMask = new ImageBuffer<Gray8>(comp.BoundingBox.Width, comp.BoundingBox.Height);
                ImageView<Gray8> hm = holeMask.AsView();
                int bx = comp.BoundingBox.X;
                int by = comp.BoundingBox.Y;
                for (int y = 1; y < comp.BoundingBox.Height - 1; y++)
                {
                    ReadOnlySpan<int> lRow = lblView.GetRow(by + y);
                    Span<byte> hRow = hm.GetRowBytes(y);
                    for (int x = 1; x < comp.BoundingBox.Width - 1; x++)
                    {
                        if (lRow[bx + x] == 0)
                            hRow[x] = 255;
                    }
                }

                using var holeLabels = new ImageBuffer<int>(comp.BoundingBox.Width, comp.BoundingBox.Height);
                ComponentStats[] holes = ConnectedComponents(hm.AsReadOnly(), holeLabels.AsView(), eightConnected: false);
                ReadOnlyImageView<int> hlView = holeLabels.AsReadOnlyView();
                int firstChild = -1;
                int prevChild = -1;

                foreach (ComponentStats hole in holes)
                {
                    if (hole.Area < minArea) continue;
                    // Reject background components touching bounding-box border
                    if (hole.BoundingBox.X <= 0 || hole.BoundingBox.Y <= 0 ||
                        hole.BoundingBox.Right >= comp.BoundingBox.Width || hole.BoundingBox.Bottom >= comp.BoundingBox.Height)
                    {
                        continue;
                    }

                    int hsx = -1, hsy = -1;
                    for (int y = hole.BoundingBox.Y; y < hole.BoundingBox.Bottom && hsx < 0; y++)
                    {
                        ReadOnlySpan<int> r = hlView.GetRow(y);
                        for (int x = hole.BoundingBox.X; x < hole.BoundingBox.Right; x++)
                        {
                            if (r[x] == hole.Label) { hsx = x; hsy = y; break; }
                        }
                    }
                    if (hsx < 0) continue;

                    var localPts = TraceBoundary(hlView, comp.BoundingBox.Width, comp.BoundingBox.Height, hole.Label, hsx, hsy, hole.Area, dx, dy);
                    for (int i = 0; i < localPts.Count; i++)
                        localPts[i] = new PointI(localPts[i].X + bx, localPts[i].Y + by);

                    int childIdx = contours.Count;
                    if (firstChild < 0) firstChild = childIdx;
                    if (prevChild >= 0)
                        contours[prevChild] = contours[prevChild] with { Hierarchy = contours[prevChild].Hierarchy with { Next = childIdx } };

                    contours.Add(new ContourInfo(
                        -hole.Label,
                        new RectI(hole.BoundingBox.X + bx, hole.BoundingBox.Y + by, hole.BoundingBox.Width, hole.BoundingBox.Height),
                        hole.Area,
                        ComputePerimeter(localPts),
                        new Point2f(hole.Centroid.X + bx, hole.Centroid.Y + by),
                        localPts,
                        new ContourHierarchy(Next: -1, Previous: prevChild, FirstChild: -1, Parent: outerIdx, IsHole: true)));
                    prevChild = childIdx;
                }

                if (firstChild >= 0)
                    contours[outerIdx] = contours[outerIdx] with { Hierarchy = contours[outerIdx].Hierarchy with { FirstChild = firstChild } };
            }
        }

        return contours.ToArray();
    }

    private static List<PointI> TraceBoundary(
        ReadOnlyImageView<int> lblView, int w, int h, int label, int startX, int startY, int area,
        ReadOnlySpan<int> dx, ReadOnlySpan<int> dy)
    {
        var points = new List<PointI>(Math.Min(4096, w * 2 + h * 2));
        int cx = startX, cy = startY, enterDir = 0;
        int maxSteps = Math.Max(64, area * 4 + 16);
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
                if ((uint)nx < (uint)w && (uint)ny < (uint)h && lblView[nx, ny] == label)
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
        return points;
    }

    private static double ComputePerimeter(IReadOnlyList<PointI> points)
    {
        double perimeter = 0.0;
        for (int i = 0; i < points.Count; i++)
        {
            PointI a = points[i];
            PointI b = points[(i + 1) % points.Count];
            double ddx = b.X - a.X;
            double ddy = b.Y - a.Y;
            perimeter += Math.Sqrt(ddx * ddx + ddy * ddy);
        }
        return perimeter;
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
        if (src.Width < 5 || src.Height < 5 || maxCorners <= 0) return [];
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<CornerFeature> buf = VisionArena.ThreadShared.AllocateSpan<CornerFeature>(maxCorners);
        int count = HarrisCorners(src, buf, k, thresholdRatio);
        return buf.Slice(0, count).ToArray();
    }

    /// <summary>
    /// Zero-allocation Harris-Stephens corner detector writing top corners into <paramref name="dst"/>.
    /// </summary>
    public static int HarrisCorners(
        ReadOnlyImageView<Gray8> src,
        Span<CornerFeature> dst,
        float k = 0.04f,
        float thresholdRatio = 0.01f)
    {
        if (src.Width < 5 || src.Height < 5 || dst.IsEmpty) return 0;

        int w = src.Width;
        int h = src.Height;

        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Float32> gx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> gy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        EdgeDetectors.SobelGradients(src, gx, gy);

        ImageView<Float32> ixx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> iyy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> ixy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> sxx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> syy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> sxy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);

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

        ImageFilters.GaussianBlur(ixx.AsReadOnly(), sxx, 1.2f, 2);
        ImageFilters.GaussianBlur(iyy.AsReadOnly(), syy, 1.2f, 2);
        ImageFilters.GaussianBlur(ixy.AsReadOnly(), sxy, 1.2f, 2);

        Span<float> resp = VisionArena.ThreadShared.AllocateSpan<float>(w * h);
        float maxResp = 0f;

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
        if (thresh <= 1e-9f) return 0;

        int found = 0;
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
                    InsertTopCorner(dst, ref found, new CornerFeature(new Point2f(x, y), r));
                }
            }
        }
        return found;
    }

    /// <summary>
    /// Zero-allocation Shi-Tomasi (Good Features to Track) corner detector using minimum structure-tensor eigenvalue and minimum distance enforcement.
    /// </summary>
    public static int ShiTomasiCorners(
        ReadOnlyImageView<Gray8> src,
        Span<CornerFeature> dst,
        float qualityLevel = 0.01f,
        float minDistance = 5f)
    {
        if (src.Width < 5 || src.Height < 5 || dst.IsEmpty) return 0;

        int w = src.Width;
        int h = src.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();

        ImageView<Float32> gx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> gy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        EdgeDetectors.SobelGradients(src, gx, gy);

        ImageView<Float32> ixx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> iyy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> ixy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> sxx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> syy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> sxy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);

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

        ImageFilters.GaussianBlur(ixx.AsReadOnly(), sxx, 1.2f, 2);
        ImageFilters.GaussianBlur(iyy.AsReadOnly(), syy, 1.2f, 2);
        ImageFilters.GaussianBlur(ixy.AsReadOnly(), sxy, 1.2f, 2);

        Span<float> minEig = VisionArena.ThreadShared.AllocateSpan<float>(w * h);
        float maxEig = 0f;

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
                float halfTrace = 0.5f * (a + b);
                float disc = MathF.Sqrt(MathF.Max(0f, (a - b) * (a - b) * 0.25f + c * c));
                float lamMin = halfTrace - disc;
                minEig[rowOff + x] = lamMin;
                if (lamMin > maxEig) maxEig = lamMin;
            }
        }

        float thresh = maxEig * qualityLevel;
        if (thresh <= 1e-9f) return 0;

        int maxCandidates = Math.Min(w * h / 4, dst.Length * 4);
        Span<CornerFeature> cand = VisionArena.ThreadShared.AllocateSpan<CornerFeature>(maxCandidates);
        int candCount = 0;

        for (int y = 2; y < h - 2; y++)
        {
            int rowOff = y * w;
            for (int x = 2; x < w - 2; x++)
            {
                float r = minEig[rowOff + x];
                if (r <= thresh) continue;
                if (r >= minEig[rowOff + x - 1] && r >= minEig[rowOff + x + 1] &&
                    r >= minEig[rowOff - w + x - 1] && r >= minEig[rowOff - w + x] && r >= minEig[rowOff - w + x + 1] &&
                    r >= minEig[rowOff + w + x - 1] && r >= minEig[rowOff + w + x] && r >= minEig[rowOff + w + x + 1])
                {
                    InsertTopCorner(cand, ref candCount, new CornerFeature(new Point2f(x, y), r));
                }
            }
        }

        float minDistSq = minDistance * minDistance;
        int outCount = 0;
        for (int i = 0; i < candCount && outCount < dst.Length; i++)
        {
            Point2f p = cand[i].Position;
            bool tooClose = false;
            if (minDistSq > 0f)
            {
                for (int j = 0; j < outCount; j++)
                {
                    float dx = p.X - dst[j].Position.X;
                    float dy = p.Y - dst[j].Position.Y;
                    if (dx * dx + dy * dy < minDistSq) { tooClose = true; break; }
                }
            }
            if (!tooClose)
                dst[outCount++] = cand[i];
        }
        return outCount;
    }

    /// <summary>
    /// Refines corner coordinates to sub-pixel accuracy by minimizing gradient orthogonality around each corner.
    /// </summary>
    public static void CornerSubPix(
        ReadOnlyImageView<Gray8> src,
        Span<Point2f> corners,
        int winRadius = 3,
        int maxIterations = 10)
    {
        if (src.Width < 5 || src.Height < 5 || corners.IsEmpty) return;

        int w = src.Width;
        int h = src.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Float32> gx = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        ImageView<Float32> gy = VisionArena.ThreadShared.AllocateView<Float32>(w, h);
        EdgeDetectors.SobelGradients(src, gx, gy);

        ReadOnlyImageView<Float32> gxRo = gx.AsReadOnly();
        ReadOnlyImageView<Float32> gyRo = gy.AsReadOnly();

        for (int i = 0; i < corners.Length; i++)
        {
            float cx = corners[i].X;
            float cy = corners[i].Y;
            float initX = cx, initY = cy;

            for (int iter = 0; iter < maxIterations; iter++)
            {
                double a00 = 0, a01 = 0, a11 = 0;
                double b0 = 0, b1 = 0;

                for (int dy = -winRadius; dy <= winRadius; dy++)
                {
                    int py = (int)MathF.Round(cy) + dy;
                    if ((uint)py >= (uint)h) continue;
                    for (int dx = -winRadius; dx <= winRadius; dx++)
                    {
                        int px = (int)MathF.Round(cx) + dx;
                        if ((uint)px >= (uint)w) continue;
                        float ix = gxRo[px, py].Value;
                        float iy = gyRo[px, py].Value;
                        float gxx = ix * ix;
                        float gyy = iy * iy;
                        float gxy = ix * iy;

                        a00 += gxx;
                        a01 += gxy;
                        a11 += gyy;
                        b0 += gxx * px + gxy * py;
                        b1 += gxy * px + gyy * py;
                    }
                }

                double det = a00 * a11 - a01 * a01;
                if (det < 1e-6) break;

                float nx = (float)((a11 * b0 - a01 * b1) / det);
                float ny = (float)((a00 * b1 - a01 * b0) / det);
                if (MathF.Abs(nx - initX) > winRadius || MathF.Abs(ny - initY) > winRadius) break;

                float stepSq = (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy);
                cx = nx;
                cy = ny;
                if (stepSq < 1e-5f) break;
            }

            corners[i] = new Point2f(Math.Clamp(cx, 0f, w - 1), Math.Clamp(cy, 0f, h - 1));
        }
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
        if (src.Width < 7 || src.Height < 7 || maxCorners <= 0) return [];
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<CornerFeature> buf = VisionArena.ThreadShared.AllocateSpan<CornerFeature>(maxCorners);
        int count = Fast9Corners(src, buf, threshold, nonMaxSuppression);
        return buf.Slice(0, count).ToArray();
    }

    /// <summary>
    /// Zero-allocation FAST-9 corner detector writing top-scoring corners into <paramref name="dst"/>.
    /// Steady-state invocations allocate 0 bytes via <see cref="VisionArena"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int Fast9Corners(
        ReadOnlyImageView<Gray8> src,
        Span<CornerFeature> dst,
        byte threshold = 20,
        bool nonMaxSuppression = true)
    {
        if (src.Width < 7 || src.Height < 7 || dst.IsEmpty) return 0;

        int w = src.Width;
        int h = src.Height;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<float> scores = VisionArena.ThreadShared.AllocateSpan<float>(w * h, clear: true);

        Span<byte> ring = stackalloc byte[16];
        int outCount = 0;

        for (int y = 3; y < h - 3; y++)
        {
            ReadOnlySpan<byte> centerRow = src.GetRowBytes(y);
            ReadOnlySpan<byte> rm3 = src.GetRowBytes(y - 3);
            ReadOnlySpan<byte> rm2 = src.GetRowBytes(y - 2);
            ReadOnlySpan<byte> rm1 = src.GetRowBytes(y - 1);
            ReadOnlySpan<byte> rp1 = src.GetRowBytes(y + 1);
            ReadOnlySpan<byte> rp2 = src.GetRowBytes(y + 2);
            ReadOnlySpan<byte> rp3 = src.GetRowBytes(y + 3);

            for (int x = 3; x < w - 3; x++)
            {
                int center = centerRow[x];
                int hi = center + threshold;
                int lo = center - threshold;

                byte c0 = rm3[x];
                byte c4 = centerRow[x + 3];
                byte c8 = rp3[x];
                byte c12 = centerRow[x - 3];

                int hiCard = (c0 > hi ? 1 : 0) + (c4 > hi ? 1 : 0) + (c8 > hi ? 1 : 0) + (c12 > hi ? 1 : 0);
                int loCard = (c0 < lo ? 1 : 0) + (c4 < lo ? 1 : 0) + (c8 < lo ? 1 : 0) + (c12 < lo ? 1 : 0);
                if (hiCard < 3 && loCard < 3) continue;

                ring[0] = c0;
                ring[1] = rm3[x + 1];
                ring[2] = rm2[x + 2];
                ring[3] = rm1[x + 3];
                ring[4] = c4;
                ring[5] = rp1[x + 3];
                ring[6] = rp2[x + 2];
                ring[7] = rp3[x + 1];
                ring[8] = c8;
                ring[9] = rp3[x - 1];
                ring[10] = rp2[x - 2];
                ring[11] = rp1[x - 3];
                ring[12] = c12;
                ring[13] = rm1[x - 3];
                ring[14] = rm2[x - 2];
                ring[15] = rm3[x - 1];

                bool isCorner = HasContiguousArc9(ring, hi, isBright: true) || HasContiguousArc9(ring, lo, isBright: false);
                if (!isCorner) continue;

                float score = 0f;
                for (int i = 0; i < 16; i++)
                    score += MathF.Abs(ring[i] - center);

                scores[y * w + x] = score;
                if (!nonMaxSuppression)
                    InsertTopCorner(dst, ref outCount, new CornerFeature(new Point2f(x, y), score));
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
                        InsertTopCorner(dst, ref outCount, new CornerFeature(new Point2f(x, y), s));
                    }
                }
            }
        }

        return outCount;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void InsertTopCorner(Span<CornerFeature> dst, ref int count, in CornerFeature item)
    {
        if (count < dst.Length)
        {
            int idx = count++;
            while (idx > 0 && dst[idx - 1].Score < item.Score)
            {
                dst[idx] = dst[idx - 1];
                idx--;
            }
            dst[idx] = item;
        }
        else if (item.Score > dst[dst.Length - 1].Score)
        {
            int idx = dst.Length - 1;
            while (idx > 0 && dst[idx - 1].Score < item.Score)
            {
                dst[idx] = dst[idx - 1];
                idx--;
            }
            dst[idx] = item;
        }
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
    /// Computes multi-octave oriented FAST-9 + rotated 256-bit BRIEF (ORB-style) keypoints and binary descriptors.
    /// </summary>
    public static (CornerFeature[] Keypoints, Descriptor256[] Descriptors) ExtractOrbFeatures(
        ReadOnlyImageView<Gray8> src,
        int maxFeatures = 500,
        byte fastThreshold = 20,
        int pyramidLevels = 4,
        float scaleFactor = 1.2f)
    {
        if (maxFeatures <= 0 || src.Width < 36 || src.Height < 36)
            return ([], []);

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<CornerFeature> kpsBuf = VisionArena.ThreadShared.AllocateSpan<CornerFeature>(maxFeatures);
        Span<Descriptor256> descBuf = VisionArena.ThreadShared.AllocateSpan<Descriptor256>(maxFeatures);
        int count = ExtractOrbFeatures(src, kpsBuf, descBuf, fastThreshold, pyramidLevels, scaleFactor);
        return (kpsBuf.Slice(0, count).ToArray(), descBuf.Slice(0, count).ToArray());
    }

    /// <summary>
    /// Zero-allocation multi-octave ORB feature extractor writing keypoints and descriptors into caller-supplied spans.
    /// </summary>
    public static int ExtractOrbFeatures(
        ReadOnlyImageView<Gray8> src,
        Span<CornerFeature> keypointsOut,
        Span<Descriptor256> descriptorsOut,
        byte fastThreshold = 20,
        int pyramidLevels = 4,
        float scaleFactor = 1.2f)
    {
        int maxFeatures = Math.Min(keypointsOut.Length, descriptorsOut.Length);
        if (maxFeatures <= 0 || src.Width < 36 || src.Height < 36)
            return 0;

        int levels = Math.Clamp(pyramidLevels, 1, 6);
        float invScaleStep = 1f / Math.Max(1.05f, scaleFactor);
        int totalWritten = 0;

        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Gray8> currLevel = VisionArena.ThreadShared.AllocateView<Gray8>(src.Width, src.Height);
        for (int y = 0; y < src.Height; y++)
            src.GetRowBytes(y).CopyTo(currLevel.GetRowBytes(y));

        float cumulativeScale = 1f;

        for (int oct = 0; oct < levels && totalWritten < maxFeatures; oct++)
        {
            int lw = currLevel.Width;
            int lh = currLevel.Height;
            if (lw < 36 || lh < 36) break;

            int quota = Math.Max(1, (maxFeatures - totalWritten + (levels - oct - 1)) / (levels - oct));
            int candCap = Math.Min(lw * lh, quota * 2);
            Span<CornerFeature> raw = VisionArena.ThreadShared.AllocateSpan<CornerFeature>(candCap);
            int rawCount = Fast9Corners(currLevel.AsReadOnly(), raw, fastThreshold, nonMaxSuppression: true);

            if (rawCount > 0)
            {
                ImageView<Gray8> smooth = VisionArena.ThreadShared.AllocateView<Gray8>(lw, lh);
                ImageFilters.GaussianBlur(currLevel.AsReadOnly(), smooth, 1.2f, 2);
                ReadOnlyImageView<Gray8> smoothRo = smooth.AsReadOnly();

                for (int i = 0; i < rawCount && totalWritten < maxFeatures; i++)
                {
                    CornerFeature kp = raw[i];
                    int cx = (int)MathF.Round(kp.Position.X);
                    int cy = (int)MathF.Round(kp.Position.Y);
                    if (cx < 16 || cx >= lw - 16 || cy < 16 || cy >= lh - 16) continue;

                    float m10 = 0f, m01 = 0f;
                    for (int dy = -7; dy <= 7; dy++)
                    {
                        int rowLimit = (int)MathF.Sqrt(49f - dy * dy);
                        ReadOnlySpan<byte> row = smoothRo.GetRowBytes(cy + dy);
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
                        int rx1 = Math.Clamp(cx + (int)MathF.Round(x1 * cos - y1 * sin), 0, lw - 1);
                        int ry1 = Math.Clamp(cy + (int)MathF.Round(x1 * sin + y1 * cos), 0, lh - 1);
                        int rx2 = Math.Clamp(cx + (int)MathF.Round(x2 * cos - y2 * sin), 0, lw - 1);
                        int ry2 = Math.Clamp(cy + (int)MathF.Round(x2 * sin + y2 * cos), 0, lh - 1);

                        if (smoothRo[rx1, ry1] < smoothRo[rx2, ry2])
                        {
                            ulong mask = 1UL << (bit & 63);
                            switch (bit >> 6)
                            {
                                case 0: w0 |= mask; break;
                                case 1: w1 |= mask; break;
                                case 2: w2 |= mask; break;
                                default: w3 |= mask; break;
                            }
                        }
                    }

                    keypointsOut[totalWritten] = new CornerFeature(
                        new Point2f(kp.Position.X * cumulativeScale, kp.Position.Y * cumulativeScale),
                        kp.Score,
                        angle,
                        oct);
                    descriptorsOut[totalWritten] = new Descriptor256(w0, w1, w2, w3);
                    totalWritten++;
                }
            }

            if (oct + 1 < levels)
            {
                int nw = (int)MathF.Round(lw * invScaleStep);
                int nh = (int)MathF.Round(lh * invScaleStep);
                if (nw < 36 || nh < 36) break;

                ImageView<Gray8> blurred = VisionArena.ThreadShared.AllocateView<Gray8>(lw, lh);
                ImageFilters.GaussianBlur(currLevel.AsReadOnly(), blurred, 1.0f, 1);
                ImageView<Gray8> nextLevel = VisionArena.ThreadShared.AllocateView<Gray8>(nw, nh);
                ImageGeometry.Resize(blurred.AsReadOnly(), nextLevel, InterpolationMode.Bilinear);
                currLevel = nextLevel;
                cumulativeScale *= scaleFactor;
            }
        }

        return totalWritten;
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
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<DescriptorMatch> buf = VisionArena.ThreadShared.AllocateSpan<DescriptorMatch>(query.Length);
        int count = MatchDescriptorsHamming(query, train, buf, maxDistance, ratioThreshold);
        return buf.Slice(0, count).ToArray();
    }

    /// <summary>
    /// Zero-allocation 256-bit binary descriptor matcher writing sorted matches into <paramref name="matchesOut"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int MatchDescriptorsHamming(
        ReadOnlySpan<Descriptor256> query,
        ReadOnlySpan<Descriptor256> train,
        Span<DescriptorMatch> matchesOut,
        int maxDistance = 64,
        float ratioThreshold = 0.8f,
        bool crossCheck = false)
    {
        if (query.IsEmpty || train.IsEmpty || matchesOut.IsEmpty) return 0;

        int count = 0;
        for (int qi = 0; qi < query.Length && count < matchesOut.Length; qi++)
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
                {
                    if (crossCheck)
                    {
                        ref readonly Descriptor256 tBest = ref train[bestTrain];
                        int reverseBestQ = -1;
                        int reverseBestD = int.MaxValue;
                        for (int rqi = 0; rqi < query.Length; rqi++)
                        {
                            int rd = tBest.HammingDistance(in query[rqi]);
                            if (rd < reverseBestD) { reverseBestD = rd; reverseBestQ = rqi; }
                        }
                        if (reverseBestQ != qi) continue;
                    }
                    matchesOut[count++] = new DescriptorMatch(qi, bestTrain, bestDist, bestDist);
                }
            }
        }

        matchesOut.Slice(0, count).Sort(static (a, b) => a.Distance.CompareTo(b.Distance));
        return count;
    }

    /// <summary>
    /// Zero-allocation SIMD L2-distance matcher for normalized neural embeddings (DINOv2, CLIP, ReID).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe int MatchFloatDescriptorsL2(
        ReadOnlySpan<float> queryVectors,
        ReadOnlySpan<float> trainVectors,
        int dim,
        Span<DescriptorMatch> matchesOut,
        float maxDistance = float.MaxValue)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        if (queryVectors.IsEmpty || trainVectors.IsEmpty || matchesOut.IsEmpty) return 0;

        int qCount = queryVectors.Length / dim;
        int tCount = trainVectors.Length / dim;
        int outCount = 0;

        fixed (float* pQBase = queryVectors)
        fixed (float* pTBase = trainVectors)
        {
            for (int qi = 0; qi < qCount && outCount < matchesOut.Length; qi++)
            {
                float* pQ = pQBase + qi * dim;
                float bestSq = float.PositiveInfinity;
                int bestTi = -1;

                for (int ti = 0; ti < tCount; ti++)
                {
                    float* pT = pTBase + ti * dim;
                    float sq = ComputeL2SquaredSimd(pQ, pT, dim);
                    if (sq < bestSq)
                    {
                        bestSq = sq;
                        bestTi = ti;
                    }
                }

                if (bestTi >= 0)
                {
                    float dist = MathF.Sqrt(bestSq);
                    if (dist <= maxDistance)
                        matchesOut[outCount++] = new DescriptorMatch(qi, bestTi, (int)MathF.Round(dist * 1000f), dist);
                }
            }
        }

        matchesOut.Slice(0, outCount).Sort(static (a, b) => a.FloatDistance.CompareTo(b.FloatDistance));
        return outCount;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float ComputeL2SquaredSimd(float* a, float* b, int dim)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            for (; i + 16 <= dim; i += 16)
            {
                Vector512<float> d = Unsafe.ReadUnaligned<Vector512<float>>(a + i) - Unsafe.ReadUnaligned<Vector512<float>>(b + i);
                acc += d * d;
            }
            sum += Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            for (; i + 8 <= dim; i += 8)
            {
                Vector256<float> d = Unsafe.ReadUnaligned<Vector256<float>>(a + i) - Unsafe.ReadUnaligned<Vector256<float>>(b + i);
                acc += d * d;
            }
            sum += Vector256.Sum(acc);
        }
        for (; i < dim; i++)
        {
            float d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }
}
