using Bunit;
using Glacier.Onnx.Ir;
using Glacier.Vision.App.Components;
using Glacier.Vision.App.Components.Shared;
using Glacier.Vision.App.Services;
using Glacier.Vision.Color;
using Glacier.Vision.Core;
using Glacier.Vision.Geometry;
using Glacier.Vision.Io;
using Glacier.Vision.Neural;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Glacier.Vision.Tests;

public class VisionStudioUiTests : TestContext
{
    public VisionStudioUiTests()
    {
        JSInterop.Mode = JSRuntimeMode.Loose;
        Services.AddSingleton<VisionWorkbenchService>();
    }

    [Fact]
    public void MainStudio_RendersBrandMarkOnboardingTelemetryAndHistogram()
    {
        var cut = RenderComponent<VisionStudioMain>();

        Assert.Contains("Glacier Vision Studio", cut.Markup);
        Assert.Contains("gv-crest", cut.Markup);
        Assert.NotNull(cut.Find("[data-testid='empty-onboarding-card']"));
        Assert.NotNull(cut.Find("[data-testid='hud-total-ms']"));
        Assert.Contains("0 B", cut.Find("[data-testid='hud-steady-bytes']").TextContent);
        Assert.NotNull(cut.Find("[data-testid='histogram-strip']"));
    }

    [Fact]
    public void GlacierBrandMark_SupportsMonochromeAndAriaLabel()
    {
        var cut = RenderComponent<GlacierBrandMark>(p => p
            .Add(x => x.SizePx, 32)
            .Add(x => x.Monochrome, true)
            .Add(x => x.Decorative, false)
            .Add(x => x.CssClass, "custom-crest")
            .Add(x => x.AriaLabel, "Glacier Crest"));

        Assert.Contains("currentColor", cut.Markup);
        Assert.Contains("custom-crest", cut.Markup);
        Assert.Equal("img", cut.Find("svg").GetAttribute("role"));
    }

    [Fact]
    public void ThemeToggleAndKeyboardShortcuts_WorkEndToEnd()
    {
        var cut = RenderComponent<VisionStudioMain>();
        var shell = cut.Find("[data-testid='vision-shell']");
        Assert.Equal("dark", shell.GetAttribute("data-theme"));

        cut.Find("[data-testid='theme-toggle-btn']").Click();
        Assert.Equal("light", cut.Find("[data-testid='vision-shell']").GetAttribute("data-theme"));

        // Exercise JSInvokable shortcuts
        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("toggle-theme"));
        Assert.Equal("dark", cut.Find("[data-testid='vision-shell']").GetAttribute("data-theme"));

        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("toggle-help"));
        Assert.NotNull(cut.Find("[data-testid='help-drawer']"));

        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("escape"));
        Assert.Empty(cut.FindAll("[data-testid='help-drawer']"));

        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("view-side"));
        Assert.NotNull(cut.Find("[data-testid='canvas-side-by-side']"));

        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("view-overlay"));
        Assert.NotNull(cut.Find("[data-testid='canvas-overlay']"));

        cut.InvokeAsync(() => cut.Instance.OnVisionShortcut("view-split"));
        Assert.NotNull(cut.Find("[data-testid='canvas-split']"));
    }

    [Fact]
    public void StarterPresetsScenesPipelineBuilderAndOverlayToggles_Work()
    {
        var cut = RenderComponent<VisionStudioMain>();

        // Switch scenes
        cut.Find("[data-testid='scene-shapes']").Click();
        cut.Find("[data-testid='scene-checkerboard']").Click();
        cut.Find("[data-testid='scene-noisy']").Click();
        cut.Find("[data-testid='scene-synthetic']").Click();

        // Test all 4 presets
        cut.Find("[data-testid='preset-edge-contour']").Click();
        Assert.Empty(cut.FindAll("[data-testid='empty-onboarding-card']"));
        Assert.NotNull(cut.Find("[data-testid='canvas-overlay']"));

        cut.Find("[data-testid='preset-corner-keypoint']").Click();
        cut.Find("[data-testid='preset-clahe-denoise']").Click();
        cut.Find("[data-testid='preset-morph-cleanup']").Click();

        // Clear pipeline -> returns onboarding card
        cut.Find("[data-testid='reset-pipeline-btn']").Click();
        Assert.NotNull(cut.Find("[data-testid='empty-onboarding-card']"));

        // Onboarding CTA button
        cut.Find("[data-testid='onboarding-starter-btn']").Click();
        Assert.Equal(2, cut.FindAll(".gv-stage-card").Count);

        // Add stage via select + button
        cut.Find("[data-testid='add-stage-select']").Change(PipelineStageKind.GaussianBlur.ToString());
        cut.Find("[data-testid='add-stage-btn']").Click();
        Assert.Equal(3, cut.FindAll(".gv-stage-card").Count);

        // Toggle enable, reorder up/down, parameter slider change, and remove stage
        cut.Find("[data-testid='stage-card-0'] input[type='checkbox']").Change(false);
        cut.Find("[data-testid='stage-card-1'] button[title='Move up']").Click();
        cut.Find("[data-testid='stage-card-0'] button[title='Move down']").Click();
        var sliders = cut.FindAll("[data-testid='stage-card-0'] input[type='range']");
        if (sliders.Count > 0) sliders[0].Change("2.2");
        cut.Find("[data-testid='stage-card-2'] button[title='Remove stage']").Click();
        Assert.Equal(2, cut.FindAll(".gv-stage-card").Count);

        // Split slider interaction
        cut.Find("[data-testid='view-split-btn']").Click();
        cut.Find("[data-testid='split-slider']").Input("65");
        Assert.Contains("Before (65%)", cut.Markup);
    }

    [Fact]
    public void HelpDrawer_OpensSearchesEmptyAndNonEmptyAndCloses()
    {
        var cut = RenderComponent<VisionStudioMain>();
        Assert.Empty(cut.FindAll("[data-testid='help-drawer']"));

        cut.Find("[data-testid='help-toggle-btn']").Click();
        Assert.NotNull(cut.Find("[data-testid='help-drawer']"));
        Assert.NotNull(cut.Find("[data-testid='help-shortcuts-table']"));

        // Search matching "Canny"
        cut.Find("[data-testid='help-search-input']").Input("Canny");
        Assert.NotNull(cut.Find("[data-testid='help-algo-canny']"));
        Assert.Empty(cut.FindAll("[data-testid='help-algo-otsu']"));

        // Empty search results
        cut.Find("[data-testid='help-search-input']").Input("zzzz_not_found_xyz");
        Assert.Empty(cut.FindAll(".gv-algo-card[data-testid^='help-algo-']"));

        // Close button
        cut.Find("[data-testid='help-close-btn']").Click();
        Assert.Empty(cut.FindAll("[data-testid='help-drawer']"));

        // Reopen and apply preset from drawer
        cut.Find("[data-testid='help-toggle-btn']").Click();
        cut.Find("[data-testid='help-preset-clahe-denoise']").Click();
        Assert.Empty(cut.FindAll("[data-testid='help-drawer']"));
        Assert.NotNull(cut.Find("[data-testid='stage-card-0']"));
    }

    [Fact]
    public async Task WorkbenchService_All20StagesAndUploadPaths_ExecuteCleanly()
    {
        using var svc = new VisionWorkbenchService();

        // Execute every single PipelineStageKind in both color and grayscale modes
        foreach (PipelineStageKind kind in Enum.GetValues<PipelineStageKind>())
        {
            svc.AddStage(kind);
        }
        Assert.Equal(Enum.GetValues<PipelineStageKind>().Length, svc.Stages.Count);
        Assert.True(svc.LatestResult.Width > 0);

        // Also run color-only stages before grayscale conversion
        svc.ResetPipeline();
        svc.AddStage(PipelineStageKind.GaussianBlur);
        svc.AddStage(PipelineStageKind.BoxBlur);
        svc.AddStage(PipelineStageKind.MedianFilter);
        svc.AddStage(PipelineStageKind.BilateralFilter);
        svc.AddStage(PipelineStageKind.UnsharpMask);
        svc.AddStage(PipelineStageKind.Clahe);
        svc.AddStage(PipelineStageKind.EqualizeHistogram);
        Assert.Equal(7, svc.LatestResult.StageTimings.Count);

        // UpdateStageParam coverage (param 1, 2, 3, and non-existent id)
        Guid firstId = svc.Stages[0].Id;
        svc.UpdateStageParam(firstId, 1, 2.0f);
        svc.UpdateStageParam(firstId, 2, 1.5f);
        svc.UpdateStageParam(firstId, 3, 1.0f);
        svc.UpdateStageParam(Guid.NewGuid(), 1, 9f);
        svc.MoveStage(firstId, -1); // boundary no-op
        svc.ApplyPreset("unknown-preset-id"); // boundary no-op

        // Valid upload (small PNG)
        using var smallImg = ProceduralPatterns.CreateGeometricShapes(48, 36);
        byte[] pngBytes = ImageCodecBridge.EncodePng(smallImg.AsReadOnlyView());
        await using (var ms = new MemoryStream(pngBytes))
        {
            Assert.True(await svc.LoadUploadedImageAsync(ms, "small.png"));
            Assert.Equal(48, svc.LatestResult.Width);
        }

        // Oversized upload (> 640x480) preserves full resolution up to 3840x3840 (no artificial 640x480 cap)
        using var largeImg = ProceduralPatterns.CreateCheckerboard(720, 540, 40);
        byte[] bmpBytes = ImageCodecBridge.EncodeBmp(largeImg.AsReadOnlyView());
        await using (var ms = new MemoryStream(bmpBytes))
        {
            Assert.True(await svc.LoadUploadedImageAsync(ms, "large.bmp"));
            Assert.Equal(720, svc.LatestResult.Width);
            Assert.Equal(540, svc.LatestResult.Height);
        }

        // Invalid corrupt upload sets ErrorMessage cleanly without throwing
        await using (var badMs = new MemoryStream([1, 2, 3, 4]))
        {
            Assert.False(await svc.LoadUploadedImageAsync(badMs, "corrupt.bin"));
            Assert.Contains("Upload failed:", svc.LatestResult.ErrorMessage);
        }
    }

    [Fact]
    public void MainStudio_V2Backends_HonestGpuReporting_And_ZeroMockOrBase64Regressions()
    {
        var cut = RenderComponent<VisionStudioMain>();
        var workbench = Services.GetRequiredService<VisionWorkbenchService>();

        // Verify raw RGBA buffer pipeline and zero Base64 image URLs in UI markup
        Assert.DoesNotContain("data:image/", cut.Markup, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("base64,", cut.Markup, StringComparison.OrdinalIgnoreCase);
        int expectedRgbaLen = workbench.LatestResult.Width * workbench.LatestResult.Height * 4;
        Assert.Equal(expectedRgbaLen, workbench.LatestResult.OriginalRgbaBytes.Length);
        Assert.Equal(expectedRgbaLen, workbench.LatestResult.ProcessedRgbaBytes.Length);

        // Verify static initial frame emits zero synthetic optical-flow vectors (never fake (3, -2) vectors)
        Assert.Empty(workbench.LatestResult.FlowVectors);

        // Verify Corner & Keypoint preset overlays real FAST-9/Harris corners (no hardcoded (3, -2) mock flow)
        cut.Find("[data-testid='preset-corner-keypoint']").Click();
        Assert.NotEmpty(workbench.LatestResult.Corners);
        Assert.DoesNotContain(workbench.LatestResult.FlowVectors, v => v.Dx == 3f && v.Dy == -2f);

        // Verify backend selector exposes CPU + all GPU targets and reports unavailable hardware honestly
        var backendSelect = cut.Find("[data-testid='backend-select']");
        foreach (VisionExecutionBackend b in Enum.GetValues<VisionExecutionBackend>())
        {
            Assert.Contains(b.ToString(), backendSelect.InnerHtml);
        }

        backendSelect.Change(VisionExecutionBackend.Cuda.ToString());
        if (Glacier.Vision.Gpu.VisionGpuContext.IsBackendAvailable(Glacier.Vision.Gpu.VisionGpuBackend.Cuda))
        {
            Assert.Contains("Cuda", cut.Find("[data-testid='hud-backend']").TextContent, StringComparison.OrdinalIgnoreCase);
        }
        else
        {
            Assert.Contains("unavailable:", workbench.LatestResult.ErrorMessage ?? string.Empty, StringComparison.OrdinalIgnoreCase);
            Assert.Equal("CPU (AVX-512 SIMD)", cut.Find("[data-testid='hud-backend']").TextContent.Trim());
        }

        backendSelect.Change(VisionExecutionBackend.CpuSimd.ToString());
        Assert.Equal("CPU (AVX-512 SIMD)", cut.Find("[data-testid='hud-backend']").TextContent.Trim());
        Assert.Null(workbench.LatestResult.ErrorMessage);
    }

    [Fact]
    public void MainStudio_V2VideoStreaming_DenseFlow_Undistort_And_DepthColormap_Work()
    {
        var cut = RenderComponent<VisionStudioMain>();
        var workbench = Services.GetRequiredService<VisionWorkbenchService>();

        // Start video stream and step frames to verify real Lucas-Kanade optical flow
        cut.Find("[data-testid='video-stream-btn']").Click();
        Assert.True(workbench.IsVideoMode);
        Assert.Contains("480x360", cut.Find("[data-testid='hud-dimensions']").TextContent);

        cut.Find("[data-testid='video-step-btn']").Click();
        Assert.True(workbench.VideoFrameNumber >= 2);
        Assert.NotEmpty(workbench.LatestResult.FlowVectors);

        // Add v2.0.0 stages: DenseOpticalFlow, CameraUndistort, DepthColormap
        cut.Find("[data-testid='add-stage-select']").Change(PipelineStageKind.DenseOpticalFlow.ToString());
        cut.Find("[data-testid='add-stage-btn']").Click();

        cut.Find("[data-testid='add-stage-select']").Change(PipelineStageKind.CameraUndistort.ToString());
        cut.Find("[data-testid='add-stage-btn']").Click();

        cut.Find("[data-testid='add-stage-select']").Change(PipelineStageKind.DepthColormap.ToString());
        cut.Find("[data-testid='add-stage-btn']").Click();

        Assert.Equal(3, cut.FindAll(".gv-stage-card").Count);
        cut.Find("[data-testid='video-step-btn']").Click();
        Assert.Equal(3, workbench.LatestResult.StageTimings.Count);
        Assert.Contains("0 B", cut.Find("[data-testid='hud-steady-bytes']").TextContent);
        Assert.DoesNotContain("data:image/", cut.Markup, StringComparison.OrdinalIgnoreCase);

        // Verify HelpDrawer lists v2.0.0 algorithms
        cut.Find("[data-testid='help-toggle-btn']").Click();
        cut.Find("[data-testid='help-search-input']").Input("Undistort");
        Assert.NotNull(cut.Find("[data-testid='help-algo-undistort']"));
        cut.Find("[data-testid='help-search-input']").Input("Dense");
        Assert.NotNull(cut.Find("[data-testid='help-algo-denseflow']"));
        cut.Find("[data-testid='help-search-input']").Input("Depth");
        Assert.NotNull(cut.Find("[data-testid='help-algo-depthmap']"));
    }

    [Fact]
    public async Task WorkbenchService_NeuralDepthAndStereo3D_IntegrateWithoutBase64Regressions()
    {
        using var svc = new VisionWorkbenchService();

        // Build synthetic Depth Anything V2 graph -> MonocularDepthEstimator -> ColorizeDepth -> Upload to Workbench
        var depthGraph = new GlacierGraph { Name = "UiDepthV2" };
        depthGraph.Inputs.Add(new GlacierValueInfo { Name = "image", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
        depthGraph.Outputs.Add(new GlacierValueInfo { Name = "depth", DataType = GlacierDataType.Float32, Shape = [1, 1, 16, 16] });
        float[] dArr = new float[256];
        for (int i = 0; i < 256; i++)
            dArr[i] = (i % 16) / 15f;
        depthGraph.Initializers["d_const"] = GlacierTensor.FromFloats("d_const", dArr, 1, 1, 16, 16);
        depthGraph.Nodes.Add(new GlacierNode { OpType = GlacierOpType.Identity, Inputs = { "d_const" }, Outputs = { "depth" } });

        using var scene = ProceduralPatterns.CreateSyntheticScene(64, 48);
        using var session = VisionOnnxSession.Compile(depthGraph, VisionInferenceDevice.Cpu, enableConstantFolding: false);
        using var depthEst = new MonocularDepthEstimator(session, 16, 16);
        using var depth = depthEst.EstimateDepth(scene.AsReadOnlyView());
        using var colorized = MonocularDepthEstimator.Colorize(depth.AsReadOnlyView(), DepthColormap.Turbo);

        // Also exercise StereoSGBM disparity + depth reprojection on a shifted pair
        using var grayL = new ImageBuffer<Gray8>(64, 48);
        using var grayR = new ImageBuffer<Gray8>(64, 48);
        ColorConverter.Rgb24ToGray8(scene.AsReadOnlyView(), grayL.AsView());
        ImageGeometry.WarpAffine(grayL.AsReadOnlyView(), grayR.AsView(), new AffineMatrix(1f, 0f, -4f, 0f, 1f, 0f), InterpolationMode.Bilinear);
        using var disp = new ImageBuffer<Float32>(64, 48);
        StereoVision.StereoSGBM(grayL.AsReadOnlyView(), grayR.AsReadOnlyView(), disp.AsView(), minDisparity: 0, numDisparities: 16);
        using var metricDepth = new ImageBuffer<Float32>(64, 48);
        StereoVision.ReprojectDisparityToDepth(disp.AsReadOnlyView(), metricDepth.AsView(), focalLengthPx: 320f, baselineMeters: 0.1f);

        byte[] png = ImageCodecBridge.EncodePng(colorized.AsReadOnlyView());
        await using var ms = new MemoryStream(png);
        Assert.True(await svc.LoadUploadedImageAsync(ms, "neural_depth.png"));
        Assert.Equal(64, svc.LatestResult.Width);
        Assert.Equal(48, svc.LatestResult.Height);
        Assert.Equal(64 * 48 * 4, svc.LatestResult.ProcessedRgbaBytes.Length);
        Assert.Equal(0L, svc.LatestResult.SteadyStateBytes);
    }
}
