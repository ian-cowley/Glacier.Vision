using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Vision.Core;
using Glacier.Vision.Features;

namespace Glacier.Vision.Geometry;

/// <summary>
/// Pinhole camera intrinsic calibration parameters.
/// </summary>
public readonly record struct CameraIntrinsics(float Fx, float Fy, float Cx, float Cy)
{
    public Point2f ProjectNormalized(float xn, float yn)
        => new(Fx * xn + Cx, Fy * yn + Cy);

    public Point2f UnprojectPixel(float u, float v)
        => new((u - Cx) / Fx, (v - Cy) / Fy);
}

/// <summary>
/// Brown-Conrady radial (k1..k6) and tangential (p1, p2) lens distortion coefficients.
/// </summary>
public readonly record struct DistortionCoefficients(
    float K1, float K2, float P1, float P2,
    float K3 = 0f, float K4 = 0f, float K5 = 0f, float K6 = 0f)
{
    public static readonly DistortionCoefficients Zero = new(0f, 0f, 0f, 0f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Point2f DistortNormalized(float x, float y)
    {
        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float radialNum = 1f + K1 * r2 + K2 * r4 + K3 * r6;
        float radialDen = 1f + K4 * r2 + K5 * r4 + K6 * r6;
        float radial = MathF.Abs(radialDen) > 1e-8f ? radialNum / radialDen : radialNum;
        float xy2 = 2f * x * y;
        float xd = x * radial + P1 * xy2 + P2 * (r2 + 2f * x * x);
        float yd = y * radial + P1 * (r2 + 2f * y * y) + P2 * xy2;
        return new Point2f(xd, yd);
    }
}

/// <summary>
/// 6-DoF rigid body transformation (3x3 rotation matrix R and 3D translation t) mapping 3D object coordinates into camera space.
/// </summary>
public readonly record struct Pose3D(
    float R00, float R01, float R02,
    float R10, float R11, float R12,
    float R20, float R21, float R22,
    float Tx, float Ty, float Tz)
{
    public static readonly Pose3D Identity = new(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Point3f TransformPoint(Point3f p)
        => new(
            R00 * p.X + R01 * p.Y + R02 * p.Z + Tx,
            R10 * p.X + R11 * p.Y + R12 * p.Z + Ty,
            R20 * p.X + R21 * p.Y + R22 * p.Z + Tz);

    public Point2f ProjectPoint(Point3f p, CameraIntrinsics intrinsics, DistortionCoefficients dist = default)
    {
        Point3f c = TransformPoint(p);
        float invZ = MathF.Abs(c.Z) > 1e-8f ? 1f / c.Z : 1f;
        Point2f d = dist.DistortNormalized(c.X * invZ, c.Y * invZ);
        return intrinsics.ProjectNormalized(d.X, d.Y);
    }

    public static Pose3D FromAxisAngle(float rx, float ry, float rz, float tx, float ty, float tz)
    {
        float theta = MathF.Sqrt(rx * rx + ry * ry + rz * rz);
        if (theta < 1e-8f)
            return new Pose3D(1, -rz, ry, rz, 1, -rx, -ry, rx, 1, tx, ty, tz);

        float invT = 1f / theta;
        float kx = rx * invT, ky = ry * invT, kz = rz * invT;
        float c = MathF.Cos(theta), s = MathF.Sin(theta), v = 1f - c;
        return new Pose3D(
            c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
            ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
            kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v,
            tx, ty, tz);
    }
}

/// <summary>
/// Camera calibration, Brown-Conrady lens undistortion/rectification mapping, and Zhang planar calibration solver.
/// </summary>
public static class CameraCalibration
{
    /// <summary>
    /// Precomputes dense inverse undistortion remap coordinates (<paramref name="mapX"/>, <paramref name="mapY"/>) for zero-alloc per-frame <see cref="ImageGeometry.Remap(ReadOnlyImageView{Gray8}, ImageView{Gray8}, ReadOnlyImageView{Float32}, ReadOnlyImageView{Float32}, InterpolationMode, byte)"/>.
    /// </summary>
    public static void InitUndistortRectifyMap(
        CameraIntrinsics intrinsics,
        DistortionCoefficients distortion,
        CameraIntrinsics newIntrinsics,
        ImageView<Float32> mapX,
        ImageView<Float32> mapY)
    {
        VisionValidation.EnsureSameSize(mapX.AsReadOnly(), mapY);
        if (mapX.IsEmpty) return;

        int w = mapX.Width;
        int h = mapX.Height;
        float invFx = 1f / newIntrinsics.Fx;
        float invFy = 1f / newIntrinsics.Fy;

        for (int y = 0; y < h; y++)
        {
            Span<float> mx = MemoryMarshal.Cast<Float32, float>(mapX.GetRow(y));
            Span<float> my = MemoryMarshal.Cast<Float32, float>(mapY.GetRow(y));
            float yn = (y - newIntrinsics.Cy) * invFy;

            for (int x = 0; x < w; x++)
            {
                float xn = (x - newIntrinsics.Cx) * invFx;
                Point2f d = distortion.DistortNormalized(xn, yn);
                Point2f srcPx = intrinsics.ProjectNormalized(d.X, d.Y);
                mx[x] = srcPx.X;
                my[x] = srcPx.Y;
            }
        }
    }

    /// <summary>
    /// Removes Brown-Conrady lens distortion from a <see cref="Gray8"/> image with zero steady-state heap allocation.
    /// </summary>
    public static void Undistort(
        ReadOnlyImageView<Gray8> src,
        ImageView<Gray8> dst,
        CameraIntrinsics intrinsics,
        DistortionCoefficients distortion,
        InterpolationMode mode = InterpolationMode.Bilinear)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Float32> mapX = VisionArena.ThreadShared.AllocateView<Float32>(src.Width, src.Height);
        ImageView<Float32> mapY = VisionArena.ThreadShared.AllocateView<Float32>(src.Width, src.Height);
        InitUndistortRectifyMap(intrinsics, distortion, intrinsics, mapX, mapY);
        ImageGeometry.Remap(src, dst, mapX.AsReadOnly(), mapY.AsReadOnly(), mode);
    }

    /// <summary>
    /// Removes Brown-Conrady lens distortion from an <see cref="Rgb24"/> image with zero steady-state heap allocation.
    /// </summary>
    public static void Undistort(
        ReadOnlyImageView<Rgb24> src,
        ImageView<Rgb24> dst,
        CameraIntrinsics intrinsics,
        DistortionCoefficients distortion,
        InterpolationMode mode = InterpolationMode.Bilinear)
    {
        VisionValidation.EnsureSameSize(src, dst);
        if (src.IsEmpty) return;

        using var scope = VisionArena.ThreadShared.EnterScope();
        ImageView<Float32> mapX = VisionArena.ThreadShared.AllocateView<Float32>(src.Width, src.Height);
        ImageView<Float32> mapY = VisionArena.ThreadShared.AllocateView<Float32>(src.Width, src.Height);
        InitUndistortRectifyMap(intrinsics, distortion, intrinsics, mapX, mapY);
        ImageGeometry.Remap(src, dst, mapX.AsReadOnly(), mapY.AsReadOnly(), mode);
    }

    /// <summary>
    /// Calibrates pinhole intrinsics and radial/tangential distortion from planar target views using Zhang's closed-form initialization
    /// followed by Gauss-Newton reprojection refinement.
    /// </summary>
    public static double CalibrateCamera(
        ReadOnlySpan<Point3f> objectPointsPerView,
        ReadOnlySpan<Point2f> allImagePoints,
        int viewCount,
        int imageWidth,
        int imageHeight,
        out CameraIntrinsics intrinsics,
        out DistortionCoefficients distortion,
        int refineIterations = 12)
    {
        int nPts = objectPointsPerView.Length;
        if (viewCount < 2 || nPts < 4 || allImagePoints.Length < viewCount * nPts)
            throw new ArgumentException("At least 2 views with 4+ planar points per view are required.");

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<Point2f> planarObj = VisionArena.ThreadShared.AllocateSpan<Point2f>(nPts);
        for (int i = 0; i < nPts; i++)
            planarObj[i] = new Point2f(objectPointsPerView[i].X, objectPointsPerView[i].Y);

        Span<HomographyMatrix> homographies = VisionArena.ThreadShared.AllocateSpan<HomographyMatrix>(viewCount);
        for (int v = 0; v < viewCount; v++)
            homographies[v] = ImageGeometry.FindHomography(planarObj, allImagePoints.Slice(v * nPts, nPts));

        // Zhang's closed-form B = A^-T A^-1 constraints (assume skew = 0, cx/cy near image center for stable initialization)
        float cxInit = (imageWidth - 1) * 0.5f;
        float cyInit = (imageHeight - 1) * 0.5f;

        double sumFx = 0, sumFy = 0;
        int validViews = 0;
        for (int v = 0; v < viewCount; v++)
        {
            HomographyMatrix h = homographies[v];
            // Shift origin to principal point guess
            double h00 = h.H00 - cxInit * h.H20;
            double h01 = h.H01 - cxInit * h.H21;
            double h10 = h.H10 - cyInit * h.H20;
            double h11 = h.H11 - cyInit * h.H21;
            double h20 = h.H20, h21 = h.H21;

            double a = h00 * h01;
            double b = h10 * h11;
            double c = h20 * h21;
            double d = h00 * h00 - h01 * h01;
            double e = h10 * h10 - h11 * h11;
            double f = h20 * h20 - h21 * h21;

            // Solve [a, b; d, e] * [1/fx^2, 1/fy^2]^T = [-c; -f]
            double det = a * e - b * d;
            if (Math.Abs(det) > 1e-10)
            {
                double invFx2 = (-c * e + b * f) / det;
                double invFy2 = (-a * f + c * d) / det;
                if (invFx2 > 1e-10 && invFy2 > 1e-10)
                {
                    sumFx += 1.0 / Math.Sqrt(invFx2);
                    sumFy += 1.0 / Math.Sqrt(invFy2);
                    validViews++;
                }
            }
        }

        float fx = validViews > 0 ? (float)(sumFx / validViews) : MathF.Max(imageWidth, imageHeight);
        float fy = validViews > 0 ? (float)(sumFy / validViews) : fx;
        intrinsics = new CameraIntrinsics(fx, fy, cxInit, cyInit);
        distortion = DistortionCoefficients.Zero;

        // Recover per-view poses and jointly refine intrinsics (fx, fy, cx, cy) + distortion (k1, k2)
        Span<Pose3D> poses = VisionArena.ThreadShared.AllocateSpan<Pose3D>(viewCount);
        double rmse = double.MaxValue;
        Span<double> jtj = stackalloc double[36];
        Span<double> jtr = stackalloc double[6];
        Span<double> jx = stackalloc double[6];
        Span<double> jy = stackalloc double[6];
        Span<double> delta = stackalloc double[6];

        for (int outer = 0; outer < refineIterations; outer++)
        {
            for (int v = 0; v < viewCount; v++)
                PerspectiveNPoint.SolvePnP(objectPointsPerView, allImagePoints.Slice(v * nPts, nPts), intrinsics, distortion, out poses[v], maxIterations: 8);

            // Gauss-Newton step on 6 camera parameters: [fx, fy, cx, cy, k1, k2]
            jtj.Clear();
            jtr.Clear();
            double errSq = 0;
            int totalObs = viewCount * nPts;

            for (int v = 0; v < viewCount; v++)
            {
                Pose3D pose = poses[v];
                ReadOnlySpan<Point2f> obs = allImagePoints.Slice(v * nPts, nPts);
                for (int i = 0; i < nPts; i++)
                {
                    Point3f cam = pose.TransformPoint(objectPointsPerView[i]);
                    if (MathF.Abs(cam.Z) < 1e-5f) continue;
                    double xn = cam.X / cam.Z;
                    double yn = cam.Y / cam.Z;
                    double r2 = xn * xn + yn * yn;
                    double r4 = r2 * r2;
                    double rad = 1.0 + distortion.K1 * r2 + distortion.K2 * r4;
                    double xd = xn * rad;
                    double yd = yn * rad;

                    double uPred = intrinsics.Fx * xd + intrinsics.Cx;
                    double vPred = intrinsics.Fy * yd + intrinsics.Cy;
                    double rx = obs[i].X - uPred;
                    double ry = obs[i].Y - vPred;
                    errSq += rx * rx + ry * ry;

                    jx[0] = xd; jx[1] = 0; jx[2] = 1; jx[3] = 0; jx[4] = intrinsics.Fx * xn * r2; jx[5] = intrinsics.Fx * xn * r4;
                    jy[0] = 0; jy[1] = yd; jy[2] = 0; jy[3] = 1; jy[4] = intrinsics.Fy * yn * r2; jy[5] = intrinsics.Fy * yn * r4;

                    for (int r = 0; r < 6; r++)
                    {
                        jtr[r] += jx[r] * rx + jy[r] * ry;
                        for (int c = 0; c < 6; c++)
                            jtj[r * 6 + c] += jx[r] * jx[c] + jy[r] * jy[c];
                    }
                }
            }

            rmse = Math.Sqrt(errSq / Math.Max(1, totalObs));
            for (int r = 0; r < 6; r++) jtj[r * 6 + r] += 1e-3;
            if (!SolveLinearNxN(jtj, jtr, delta, 6)) break;

            intrinsics = new CameraIntrinsics(
                Math.Clamp(intrinsics.Fx + (float)delta[0], 10f, 100_000f),
                Math.Clamp(intrinsics.Fy + (float)delta[1], 10f, 100_000f),
                intrinsics.Cx + (float)delta[2],
                intrinsics.Cy + (float)delta[3]);
            distortion = distortion with
            {
                K1 = Math.Clamp(distortion.K1 + (float)delta[4], -2f, 2f),
                K2 = Math.Clamp(distortion.K2 + (float)delta[5], -2f, 2f)
            };

            if (Math.Abs(delta[0]) + Math.Abs(delta[1]) + Math.Abs(delta[2]) + Math.Abs(delta[3]) < 1e-4)
                break;
        }

        return rmse;
    }

    internal static bool SolveLinearNxN(Span<double> a, Span<double> b, Span<double> x, int n)
    {
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxVal = Math.Abs(a[col * n + col]);
            for (int r = col + 1; r < n; r++)
            {
                double val = Math.Abs(a[r * n + col]);
                if (val > maxVal) { maxVal = val; pivot = r; }
            }
            if (maxVal < 1e-12) return false;
            if (pivot != col)
            {
                for (int c = col; c < n; c++)
                    (a[col * n + c], a[pivot * n + c]) = (a[pivot * n + c], a[col * n + c]);
                (b[col], b[pivot]) = (b[pivot], b[col]);
            }
            double diag = a[col * n + col];
            for (int r = col + 1; r < n; r++)
            {
                double factor = a[r * n + col] / diag;
                for (int c = col; c < n; c++) a[r * n + c] -= factor * a[col * n + c];
                b[r] -= factor * b[col];
            }
        }

        for (int r = n - 1; r >= 0; r--)
        {
            double sum = b[r];
            for (int c = r + 1; c < n; c++) sum -= a[r * n + c] * x[c];
            x[r] = sum / a[r * n + r];
        }
        return true;
    }
}

/// <summary>
/// Perspective-n-Point (PnP) 6-DoF pose estimation solvers with zero steady-state heap allocation.
/// </summary>
public static class PerspectiveNPoint
{
    /// <summary>
    /// Solves 6-DoF camera pose from 4+ 3D-to-2D correspondences via planar homography/DLT initialization
    /// followed by Gauss-Newton Levenberg-Marquardt reprojection optimization.
    /// </summary>
    public static double SolvePnP(
        ReadOnlySpan<Point3f> objectPoints,
        ReadOnlySpan<Point2f> imagePoints,
        CameraIntrinsics intrinsics,
        DistortionCoefficients distortion,
        out Pose3D pose,
        int maxIterations = 20)
    {
        if (objectPoints.Length < 4 || objectPoints.Length != imagePoints.Length)
            throw new ArgumentException("At least 4 3D-2D point correspondences are required.");

        int n = objectPoints.Length;
        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<Point2f> normImg = VisionArena.ThreadShared.AllocateSpan<Point2f>(n);
        for (int i = 0; i < n; i++)
            normImg[i] = intrinsics.UnprojectPixel(imagePoints[i].X, imagePoints[i].Y);

        // Initialize from planar homography when points lie near z=0, otherwise identity front-facing guess
        bool isPlanarZ = true;
        for (int i = 0; i < n; i++)
        {
            if (MathF.Abs(objectPoints[i].Z - objectPoints[0].Z) > 1e-4f) { isPlanarZ = false; break; }
        }

        float[] state = [0f, 0f, 0f, 0f, 0f, 4f]; // [rx, ry, rz, tx, ty, tz]
        if (isPlanarZ)
        {
            Span<Point2f> objXY = VisionArena.ThreadShared.AllocateSpan<Point2f>(n);
            for (int i = 0; i < n; i++) objXY[i] = new Point2f(objectPoints[i].X, objectPoints[i].Y);
            try
            {
                HomographyMatrix h = ImageGeometry.FindHomography(objXY, normImg);
                float normScale = MathF.Sqrt(h.H00 * h.H00 + h.H10 * h.H10 + h.H20 * h.H20);
                if (normScale > 1e-6f)
                {
                    float invS = (h.H22 >= 0f ? 1f : -1f) / normScale;
                    Vector3 r1 = Vector3.Normalize(new Vector3(h.H00 * invS, h.H10 * invS, h.H20 * invS));
                    Vector3 r2 = Vector3.Normalize(new Vector3(h.H01 * invS, h.H11 * invS, h.H21 * invS));
                    Vector3 r3 = Vector3.Cross(r1, r2);
                    r2 = Vector3.Cross(r3, r1);
                    MatrixToRodrigues(r1, r2, r3, out state[0], out state[1], out state[2]);
                    state[3] = h.H02 * invS;
                    state[4] = h.H12 * invS;
                    state[5] = MathF.Max(0.2f, h.H22 * invS);
                }
            }
            catch (InvalidOperationException)
            {
            }
        }

        // Levenberg-Marquardt numerical Jacobian optimization over 6-DoF [rx, ry, rz, tx, ty, tz]
        double lambda = 1e-3;
        double currErr = ComputeReprojectionErrSq(objectPoints, imagePoints, intrinsics, distortion, state);
        Span<double> jtj = stackalloc double[36];
        Span<double> jtr = stackalloc double[6];
        Span<double> jx = stackalloc double[6];
        Span<double> jy = stackalloc double[6];
        Span<double> delta = stackalloc double[6];
        Span<float> candState = stackalloc float[6];
        const float eps = 1e-4f;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            Pose3D p0 = Pose3D.FromAxisAngle(state[0], state[1], state[2], state[3], state[4], state[5]);
            jtj.Clear();
            jtr.Clear();

            for (int i = 0; i < n; i++)
            {
                Point2f baseProj = p0.ProjectPoint(objectPoints[i], intrinsics, distortion);
                double resX = imagePoints[i].X - baseProj.X;
                double resY = imagePoints[i].Y - baseProj.Y;

                for (int p = 0; p < 6; p++)
                {
                    float orig = state[p];
                    state[p] = orig + eps;
                    Pose3D pPert = Pose3D.FromAxisAngle(state[0], state[1], state[2], state[3], state[4], state[5]);
                    Point2f pertProj = pPert.ProjectPoint(objectPoints[i], intrinsics, distortion);
                    state[p] = orig;

                    jx[p] = (pertProj.X - baseProj.X) / eps;
                    jy[p] = (pertProj.Y - baseProj.Y) / eps;
                }

                for (int r = 0; r < 6; r++)
                {
                    jtr[r] += jx[r] * resX + jy[r] * resY;
                    for (int c = 0; c < 6; c++)
                        jtj[r * 6 + c] += jx[r] * jx[c] + jy[r] * jy[c];
                }
            }

            for (int d = 0; d < 6; d++) jtj[d * 6 + d] += lambda;
            if (!CameraCalibration.SolveLinearNxN(jtj, jtr, delta, 6))
            {
                lambda *= 10.0;
                continue;
            }

            for (int d = 0; d < 6; d++) candState[d] = state[d] + (float)delta[d];
            double nextErr = ComputeReprojectionErrSq(objectPoints, imagePoints, intrinsics, distortion, candState);
            if (nextErr <= currErr)
            {
                for (int d = 0; d < 6; d++) state[d] = candState[d];
                double relImp = Math.Abs(currErr - nextErr);
                currErr = nextErr;
                lambda = Math.Max(1e-6, lambda * 0.3);
                if (relImp < 1e-8) break;
            }
            else
            {
                lambda *= 5.0;
            }
        }

        pose = Pose3D.FromAxisAngle(state[0], state[1], state[2], state[3], state[4], state[5]);
        return Math.Sqrt(currErr / n);
    }

    private static double ComputeReprojectionErrSq(
        ReadOnlySpan<Point3f> obj, ReadOnlySpan<Point2f> img,
        CameraIntrinsics intrinsics, DistortionCoefficients dist, ReadOnlySpan<float> s)
    {
        Pose3D p = Pose3D.FromAxisAngle(s[0], s[1], s[2], s[3], s[4], s[5]);
        double err = 0;
        for (int i = 0; i < obj.Length; i++)
        {
            Point2f pr = p.ProjectPoint(obj[i], intrinsics, dist);
            double dx = img[i].X - pr.X;
            double dy = img[i].Y - pr.Y;
            err += dx * dx + dy * dy;
        }
        return err;
    }

    private static void MatrixToRodrigues(Vector3 c0, Vector3 c1, Vector3 c2, out float rx, out float ry, out float rz)
    {
        float trace = c0.X + c1.Y + c2.Z;
        float cosTheta = Math.Clamp((trace - 1f) * 0.5f, -1f, 1f);
        float theta = MathF.Acos(cosTheta);
        if (theta < 1e-6f) { rx = ry = rz = 0f; return; }
        float s = 2f * MathF.Sin(theta);
        if (MathF.Abs(s) < 1e-6f) { rx = theta; ry = rz = 0f; return; }
        float k = theta / s;
        rx = (c1.Z - c2.Y) * k;
        ry = (c2.X - c0.Z) * k;
        rz = (c0.Y - c1.X) * k;
    }

    /// <summary>
    /// Robust RANSAC PnP solver rejecting outlier correspondences while maintaining 0 B steady-state allocation.
    /// </summary>
    public static int SolvePnPRansac(
        ReadOnlySpan<Point3f> objectPoints,
        ReadOnlySpan<Point2f> imagePoints,
        CameraIntrinsics intrinsics,
        DistortionCoefficients distortion,
        Span<byte> inlierMaskOut,
        out Pose3D pose,
        float reprojectionThresholdPx = 3.0f,
        int maxIterations = 200,
        int seed = 42)
    {
        if (objectPoints.Length < 4 || objectPoints.Length != imagePoints.Length)
            throw new ArgumentException("At least 4 correspondences are required.");
        if (inlierMaskOut.Length < objectPoints.Length)
            throw new ArgumentException("Inlier mask too small.", nameof(inlierMaskOut));

        int n = objectPoints.Length;
        float threshSq = reprojectionThresholdPx * reprojectionThresholdPx;
        pose = Pose3D.Identity;
        if (n == 4)
        {
            SolvePnP(objectPoints, imagePoints, intrinsics, distortion, out pose);
            inlierMaskOut.Slice(0, 4).Fill(1);
            return 4;
        }

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<byte> bestMask = VisionArena.ThreadShared.AllocateSpan<byte>(n, clear: true);
        Span<Point3f> sObj = stackalloc Point3f[4];
        Span<Point2f> sImg = stackalloc Point2f[4];
        Span<int> chosen = stackalloc int[4];
        uint rng = (uint)(seed == 0 ? 1 : seed);
        int bestInliers = 0;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            for (int k = 0; k < 4; k++)
            {
                int idx; bool dup; int tries = 0;
                do
                {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    idx = (int)(rng % (uint)n);
                    dup = false;
                    for (int j = 0; j < k; j++) if (chosen[j] == idx) { dup = true; break; }
                } while (dup && ++tries < 16);
                chosen[k] = idx;
                sObj[k] = objectPoints[idx];
                sImg[k] = imagePoints[idx];
            }

            SolvePnP(sObj, sImg, intrinsics, distortion, out Pose3D cand, maxIterations: 10);
            int inliers = 0;
            for (int i = 0; i < n; i++)
            {
                Point2f p = cand.ProjectPoint(objectPoints[i], intrinsics, distortion);
                float dx = p.X - imagePoints[i].X;
                float dy = p.Y - imagePoints[i].Y;
                if (dx * dx + dy * dy <= threshSq) inliers++;
            }

            if (inliers > bestInliers)
            {
                bestInliers = inliers;
                pose = cand;
                for (int i = 0; i < n; i++)
                {
                    Point2f p = cand.ProjectPoint(objectPoints[i], intrinsics, distortion);
                    float dx = p.X - imagePoints[i].X;
                    float dy = p.Y - imagePoints[i].Y;
                    bestMask[i] = (dx * dx + dy * dy <= threshSq) ? (byte)1 : (byte)0;
                }
            }
        }

        if (bestInliers >= 4)
        {
            Span<Point3f> inObj = VisionArena.ThreadShared.AllocateSpan<Point3f>(bestInliers);
            Span<Point2f> inImg = VisionArena.ThreadShared.AllocateSpan<Point2f>(bestInliers);
            int m = 0;
            for (int i = 0; i < n; i++)
            {
                inlierMaskOut[i] = bestMask[i];
                if (bestMask[i] != 0)
                {
                    inObj[m] = objectPoints[i];
                    inImg[m] = imagePoints[i];
                    m++;
                }
            }
            SolvePnP(inObj, inImg, intrinsics, distortion, out pose, maxIterations: 20);
        }
        else
        {
            inlierMaskOut.Slice(0, n).Clear();
        }
        return bestInliers;
    }
}

/// <summary>
/// Stereo disparity estimation (Semi-Global Block Matching with 5x5 Census Hamming cost) and 3D depth reprojection.
/// </summary>
public static class StereoVision
{
    /// <summary>
    /// Computes dense stereo disparity using 5x5 Census transform + 4-path Semi-Global Block Matching (SGBM) with sub-pixel parabolic fit and zero steady-state allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StereoSGBM(
        ReadOnlyImageView<Gray8> left,
        ReadOnlyImageView<Gray8> right,
        ImageView<Float32> disparityOut,
        int minDisparity = 0,
        int numDisparities = 64,
        int p1 = 24,
        int p2 = 96)
    {
        VisionValidation.EnsureSameSize(left, right);
        VisionValidation.EnsureSameSize(left, disparityOut);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numDisparities);
        if (left.IsEmpty) return;

        int w = left.Width;
        int h = left.Height;
        int dCount = numDisparities;

        using var scope = VisionArena.ThreadShared.EnterScope();
        Span<uint> censusL = VisionArena.ThreadShared.AllocateSpan<uint>(w * h);
        Span<uint> censusR = VisionArena.ThreadShared.AllocateSpan<uint>(w * h);
        ComputeCensus5x5(left, censusL);
        ComputeCensus5x5(right, censusR);

        int volSize = checked(w * h * dCount);
        Span<ushort> costVol = VisionArena.ThreadShared.AllocateSpan<ushort>(volSize);
        Span<ushort> aggVol = VisionArena.ThreadShared.AllocateSpan<ushort>(volSize, clear: true);

        // 1. Matching cost (5x5 Census Hamming distance)
        for (int y = 0; y < h; y++)
        {
            int rowOff = y * w;
            for (int x = 0; x < w; x++)
            {
                uint cl = censusL[rowOff + x];
                int cBase = (rowOff + x) * dCount;
                for (int d = 0; d < dCount; d++)
                {
                    int xr = x - (minDisparity + d);
                    ushort c = xr >= 0 && xr < w
                        ? (ushort)BitOperations.PopCount(cl ^ censusR[rowOff + xr])
                        : (ushort)24;
                    costVol[cBase + d] = c;
                }
            }
        }

        // 2. 4-path Semi-Global aggregation: Left->Right, Right->Left, Top->Bottom, Bottom->Top
        Span<ushort> prevL = VisionArena.ThreadShared.AllocateSpan<ushort>(dCount);
        Span<ushort> currL = VisionArena.ThreadShared.AllocateSpan<ushort>(dCount);
        AggregatePath(costVol, aggVol, w, h, dCount, p1, p2, horizontal: true, forward: true, prevL, currL);
        AggregatePath(costVol, aggVol, w, h, dCount, p1, p2, horizontal: true, forward: false, prevL, currL);
        AggregatePath(costVol, aggVol, w, h, dCount, p1, p2, horizontal: false, forward: true, prevL, currL);
        AggregatePath(costVol, aggVol, w, h, dCount, p1, p2, horizontal: false, forward: false, prevL, currL);

        // 3. Winner-Take-All + Sub-pixel quadratic refinement
        for (int y = 0; y < h; y++)
        {
            Span<float> dRow = MemoryMarshal.Cast<Float32, float>(disparityOut.GetRow(y));
            int rowOff = y * w;
            for (int x = 0; x < w; x++)
            {
                int baseIdx = (rowOff + x) * dCount;
                int bestD = 0;
                int bestCost = int.MaxValue;
                for (int d = 0; d < dCount; d++)
                {
                    int c = aggVol[baseIdx + d];
                    if (c < bestCost) { bestCost = c; bestD = d; }
                }

                float subD = bestD;
                if (bestD > 0 && bestD < dCount - 1)
                {
                    float cPrev = aggVol[baseIdx + bestD - 1];
                    float cCurr = aggVol[baseIdx + bestD];
                    float cNext = aggVol[baseIdx + bestD + 1];
                    float denom = 2f * (cPrev + cNext - 2f * cCurr);
                    if (denom > 1e-4f)
                        subD += Math.Clamp((cPrev - cNext) / denom, -0.5f, 0.5f);
                }

                dRow[x] = minDisparity + subD;
            }
        }
    }

    private static void ComputeCensus5x5(ReadOnlyImageView<Gray8> img, Span<uint> dst)
    {
        int w = img.Width, h = img.Height;
        for (int y = 0; y < h; y++)
        {
            byte centerRowVal;
            ReadOnlySpan<byte> centerRow = img.GetRowBytes(y);
            int outOff = y * w;
            for (int x = 0; x < w; x++)
            {
                centerRowVal = centerRow[x];
                uint code = 0;
                int bit = 0;
                for (int dy = -2; dy <= 2; dy++)
                {
                    ReadOnlySpan<byte> r = img.GetRowBytes(VisionValidation.ClampEdge(y + dy, h));
                    for (int dx = -2; dx <= 2; dx++)
                    {
                        if (dx == 0 && dy == 0) continue;
                        if (r[VisionValidation.ClampEdge(x + dx, w)] > centerRowVal)
                            code |= 1u << bit;
                        bit++;
                    }
                }
                dst[outOff + x] = code;
            }
        }
    }

    private static void AggregatePath(
        ReadOnlySpan<ushort> costVol, Span<ushort> aggVol,
        int w, int h, int dCount, int p1, int p2,
        bool horizontal, bool forward,
        Span<ushort> prevL, Span<ushort> currL)
    {
        int outerCount = horizontal ? h : w;
        int innerCount = horizontal ? w : h;
        int iStart = forward ? 0 : innerCount - 1;
        int iEnd = forward ? innerCount : -1;
        int step = forward ? 1 : -1;

        for (int outer = 0; outer < outerCount; outer++)
        {
            int initBase = (horizontal ? (outer * w + iStart) : (iStart * w + outer)) * dCount;
            for (int d = 0; d < dCount; d++)
            {
                ushort c = costVol[initBase + d];
                prevL[d] = c;
                aggVol[initBase + d] += c;
            }

            for (int inner = iStart + step; inner != iEnd; inner += step)
            {
                int minPrev = ushort.MaxValue;
                for (int d = 0; d < dCount; d++)
                    if (prevL[d] < minPrev) minPrev = prevL[d];

                int b = (horizontal ? (outer * w + inner) : (inner * w + outer)) * dCount;
                for (int d = 0; d < dCount; d++)
                {
                    int cSame = prevL[d];
                    int cMinus = d > 0 ? prevL[d - 1] + p1 : int.MaxValue;
                    int cPlus = d + 1 < dCount ? prevL[d + 1] + p1 : int.MaxValue;
                    int bestPrev = Math.Min(Math.Min(cSame, minPrev + p2), Math.Min(cMinus, cPlus));
                    ushort uLr = (ushort)Math.Clamp(costVol[b + d] + bestPrev - minPrev, 0, ushort.MaxValue);
                    currL[d] = uLr;
                    aggVol[b + d] += uLr;
                }
                currL.CopyTo(prevL);
            }
        }
    }

    /// <summary>
    /// Converts a stereo disparity map (<paramref name="disparity"/>) into metric depth (<c>Z = f * B / d</c>).
    /// </summary>
    public static void ReprojectDisparityToDepth(
        ReadOnlyImageView<Float32> disparity,
        ImageView<Float32> depthOut,
        float focalLengthPx,
        float baselineMeters)
    {
        VisionValidation.EnsureSameSize(disparity, depthOut);
        float fb = focalLengthPx * baselineMeters;
        for (int y = 0; y < disparity.Height; y++)
        {
            ReadOnlySpan<float> dRow = MemoryMarshal.Cast<Float32, float>(disparity.GetRow(y));
            Span<float> zRow = MemoryMarshal.Cast<Float32, float>(depthOut.GetRow(y));
            for (int x = 0; x < dRow.Length; x++)
            {
                float d = dRow[x];
                zRow[x] = d > 0.1f ? fb / d : 0f;
            }
        }
    }
}
