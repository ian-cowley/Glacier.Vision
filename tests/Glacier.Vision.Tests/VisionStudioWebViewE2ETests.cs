using System.Diagnostics;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using Microsoft.Playwright;
using Xunit;

namespace Glacier.Vision.Tests;

[Trait("Category", "E2E")]
public class VisionStudioWebViewE2ETests
{
    private static readonly string DefaultScreenshotDir = Path.Combine(Path.GetTempPath(), "glacier-vision-e2e");

    private static int GetFreeTcpPort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static string? FindBuiltAppExe()
    {
        string baseDir = AppContext.BaseDirectory;
        string repoRoot = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", ".."));
        string releaseExe = Path.Combine(repoRoot, "src", "Glacier.Vision.App", "bin", "Release", "net10.0", "Glacier.Vision.App.exe");
        if (File.Exists(releaseExe)) return releaseExe;
        string debugExe = Path.Combine(repoRoot, "src", "Glacier.Vision.App", "bin", "Debug", "net10.0", "Glacier.Vision.App.exe");
        return File.Exists(debugExe) ? debugExe : null;
    }

    private static string ResolveScreenshotDir()
    {
        string? overrideDir = Environment.GetEnvironmentVariable("GLACIER_E2E_SCREENSHOT_DIR");
        string dir = !string.IsNullOrWhiteSpace(overrideDir) ? overrideDir : DefaultScreenshotDir;
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static async Task WaitForCdpReadyAsync(int cdpPort, int maxAttempts = 60, int delayMs = 250)
    {
        using var handler = new HttpClientHandler { UseProxy = false };
        using var probe = new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(2) };

        for (int i = 0; i < maxAttempts; i++)
        {
            try
            {
                using var resp = await probe.GetAsync($"http://localhost:{cdpPort}/json/version");
                if (resp.IsSuccessStatusCode)
                    return;
            }
            catch
            {
                // WebView2 CDP endpoint still starting
            }
            await Task.Delay(delayMs);
        }

        throw new TimeoutException($"WebView2 CDP endpoint http://localhost:{cdpPort}/json/version did not respond.");
    }

    private static async Task<string?> CheckHorizontalOverflowOrClippedHeaderAsync(
        IPage page,
        ICDPSession? cdp = null,
        int? targetWidth = null,
        int? targetHeight = null)
    {
        if (targetWidth.HasValue && targetHeight.HasValue)
        {
            await page.SetViewportSizeAsync(targetWidth.Value, targetHeight.Value);
            await page.WaitForTimeoutAsync(200);
        }

        string? result = await page.EvaluateAsync<string?>(@"() => {
            const docEl = document.documentElement;
            if (docEl.scrollWidth > window.innerWidth + 1) {
                return `Horizontal overflow at ${window.innerWidth}x${window.innerHeight}: scrollWidth=${docEl.scrollWidth} > innerWidth=${window.innerWidth}`;
            }

            const hud = document.querySelector('.gv-hud');
            if (hud) {
                const hRect = hud.getBoundingClientRect();
                if (hRect.right > window.innerWidth + 1) {
                    return `HUD overflows viewport at ${window.innerWidth}x${window.innerHeight}: right=${hRect.right} > innerWidth=${window.innerWidth}`;
                }
                const controls = hud.querySelectorAll('button, .gv-telemetry-pill, .gv-brand-title');
                for (const el of controls) {
                    const style = window.getComputedStyle(el);
                    if (style.display === 'none' || style.visibility === 'hidden') continue;
                    const r = el.getBoundingClientRect();
                    if (r.width === 0 && r.height === 0) continue;
                    if (r.right > hRect.right + 1 || r.left < hRect.left - 1) {
                        return `HUD control clipped at ${window.innerWidth}x${window.innerHeight}: '${el.className || el.tagName}' rect=[${r.left.toFixed(1)}, ${r.right.toFixed(1)}] outside hud=[${hRect.left.toFixed(1)}, ${hRect.right.toFixed(1)}]`;
                    }
                }
            }
            return null;
        }");

        if (targetWidth.HasValue && targetHeight.HasValue && cdp != null)
        {
            await cdp.SendAsync("Emulation.clearDeviceMetricsOverride");
            await page.WaitForTimeoutAsync(150);
        }

        return result;
    }

    [Fact]
    public async Task DesktopApp_Playwright_WebView2_WalksPresetsViewsThemesAndHelpDrawer()
    {
        if (Environment.GetEnvironmentVariable("GLACIER_RUN_E2E") != "1")
            return;

        string? exePath = FindBuiltAppExe();
        Assert.False(string.IsNullOrEmpty(exePath), "Glacier.Vision.App.exe not found. Build Release or Debug first.");

        int cdpPort = GetFreeTcpPort();
        string userDataDir = Path.Combine(Path.GetTempPath(), "glacier_vision_wv2_e2e_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(userDataDir);

        string? prevNoProxy = Environment.GetEnvironmentVariable("NO_PROXY");
        string? prevLowerNoProxy = Environment.GetEnvironmentVariable("no_proxy");
        Environment.SetEnvironmentVariable("NO_PROXY", "localhost,127.0.0.1");
        Environment.SetEnvironmentVariable("no_proxy", "localhost,127.0.0.1");

        var psi = new ProcessStartInfo
        {
            FileName = exePath!,
            WorkingDirectory = Path.GetDirectoryName(exePath)!,
            UseShellExecute = false
        };
        psi.Environment["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = $"--remote-debugging-port={cdpPort}";
        psi.Environment["WEBVIEW2_USER_DATA_FOLDER"] = userDataDir;
        psi.Environment["NO_PROXY"] = "localhost,127.0.0.1";
        psi.Environment["no_proxy"] = "localhost,127.0.0.1";

        using var proc = Process.Start(psi);
        Assert.NotNull(proc);

        try
        {
            await WaitForCdpReadyAsync(cdpPort);

            using var playwright = await Playwright.CreateAsync();
            await using var browser = await playwright.Chromium.ConnectOverCDPAsync($"http://localhost:{cdpPort}");
            var page = browser.Contexts[0].Pages[0];
            await using var cdp = await page.Context.NewCDPSessionAsync(page);

            var consoleErrors = new List<string>();
            var pageErrors = new List<string>();
            page.Console += (_, msg) =>
            {
                if (msg.Type == "error") consoleErrors.Add(msg.Text);
            };
            page.PageError += (_, err) => pageErrors.Add(err);

            await page.WaitForSelectorAsync("[data-testid='vision-shell']");
            await page.WaitForSelectorAsync("[data-testid='empty-onboarding-card']");

            // Verify Matte Obsidian dark theme baseline (#0f1014 -> rgb(15, 16, 20))
            string darkBg = await page.EvaluateAsync<string>("() => getComputedStyle(document.querySelector('[data-testid=\"vision-shell\"]')).backgroundColor");
            Assert.Contains("15, 16, 20", darkBg);

            string screenshotDir = ResolveScreenshotDir();
            var layoutIssues = new List<string>();

            if (await CheckHorizontalOverflowOrClippedHeaderAsync(page) is { } issueNative)
                layoutIssues.Add(issueNative);
            if (await CheckHorizontalOverflowOrClippedHeaderAsync(page, cdp, 1280, 800) is { } issue1280)
                layoutIssues.Add(issue1280);
            if (await CheckHorizontalOverflowOrClippedHeaderAsync(page, cdp, 1480, 940) is { } issue1480)
                layoutIssues.Add(issue1480);

            await page.ScreenshotAsync(new PageScreenshotOptions
            {
                Path = Path.Combine(screenshotDir, "vision_initial_onboarding.png")
            });

            // 1. Verify zero Base64 regressions and live <canvas> RGBA rendering on initial view
            int base64ImgCount = await page.EvaluateAsync<int>("() => document.querySelectorAll('img[src^=\"data:image/\"]').length");
            Assert.Equal(0, base64ImgCount);

            // 2. Load Starter Preset -> Edge & Contour Inspector (Overlay mode)
            await page.ClickAsync("[data-testid='preset-edge-contour']");
            await page.WaitForSelectorAsync("[data-testid='canvas-overlay']");
            await Assertions.Expect(page.Locator("[data-testid='empty-onboarding-card']")).ToHaveCountAsync(0);
            bool overlayCanvasNonEmpty = await page.EvaluateAsync<bool>(@"() => {
                const c = document.getElementById('gv-canvas-overlay-proc');
                if (!c || c.width <= 0 || c.height <= 0) return false;
                const data = c.getContext('2d').getImageData(0, 0, Math.min(32, c.width), Math.min(32, c.height)).data;
                for (let i = 0; i < data.length; i += 4) {
                    if (data[i + 3] > 0) return true;
                }
                return false;
            }");
            Assert.True(overlayCanvasNonEmpty, "Overlay canvas did not receive non-empty RGBA pixel data.");
            await page.ScreenshotAsync(new PageScreenshotOptions
            {
                Path = Path.Combine(screenshotDir, "vision_overlay_contours.png")
            });

            // 3. Verify initial static frame has zero fake optical-flow lines, then test Corner preset + Video stream + real flow + v2 stages
            int staticFlowLines = await page.Locator("svg.gv-overlay-svg line").CountAsync();
            Assert.Equal(0, staticFlowLines);
            await page.ClickAsync("[data-testid='preset-corner-keypoint']");
            await page.WaitForSelectorAsync("[data-testid='canvas-overlay']");

            await page.ClickAsync("[data-testid='video-stream-btn']");
            await Assertions.Expect(page.Locator("[data-testid='hud-dimensions']")).ToContainTextAsync("480x360");
            await page.ClickAsync("[data-testid='video-step-btn']");
            await page.WaitForTimeoutAsync(150);

            await page.SelectOptionAsync("[data-testid='add-stage-select']", "CameraUndistort");
            await page.ClickAsync("[data-testid='add-stage-btn']");
            await page.SelectOptionAsync("[data-testid='add-stage-select']", "DepthColormap");
            await page.ClickAsync("[data-testid='add-stage-btn']");
            await Assertions.Expect(page.Locator("[data-testid='hud-steady-bytes']")).ToContainTextAsync("0 B");

            // Verify GPU backend selector exists and restores CPU AVX-512 cleanly
            await page.SelectOptionAsync("[data-testid='backend-select']", "CpuSimd");
            await Assertions.Expect(page.Locator("[data-testid='hud-backend']")).ToContainTextAsync("CPU (AVX-512 SIMD)");

            // 4. Switch to Side-by-Side & Split modes
            await page.ClickAsync("[data-testid='view-side-btn']");
            await page.WaitForSelectorAsync("[data-testid='canvas-side-by-side']");
            await page.ClickAsync("[data-testid='view-split-btn']");
            await page.WaitForSelectorAsync("[data-testid='canvas-split']");
            await page.ScreenshotAsync(new PageScreenshotOptions
            {
                Path = Path.Combine(screenshotDir, "vision_split_view.png")
            });

            // 5. Toggle Light Theme ([data-theme="light"]) and back to Dark
            await page.ClickAsync("[data-testid='theme-toggle-btn']");
            await Assertions.Expect(page.Locator("html")).ToHaveAttributeAsync("data-theme", "light");
            await Assertions.Expect(page.Locator("[data-testid='vision-shell']")).ToHaveAttributeAsync("data-theme", "light");
            await page.ScreenshotAsync(new PageScreenshotOptions
            {
                Path = Path.Combine(screenshotDir, "vision_light_theme.png")
            });
            await page.ClickAsync("[data-testid='theme-toggle-btn']");
            await Assertions.Expect(page.Locator("html")).ToHaveAttributeAsync("data-theme", "dark");

            // 6. Open HelpDrawer, search for Canny and Undistort, screenshot, and dismiss with Escape key
            await page.ClickAsync("[data-testid='help-toggle-btn']");
            await page.WaitForSelectorAsync("[data-testid='help-drawer'][role='dialog']");
            await page.FillAsync("[data-testid='help-search-input']", "Undistort");
            await page.WaitForSelectorAsync("[data-testid='help-algo-undistort']");
            await page.FillAsync("[data-testid='help-search-input']", "Canny");
            await page.WaitForSelectorAsync("[data-testid='help-algo-canny']");
            await page.ScreenshotAsync(new PageScreenshotOptions
            {
                Path = Path.Combine(screenshotDir, "vision_help_drawer.png")
            });
            await page.Keyboard.PressAsync("Escape");
            await Assertions.Expect(page.Locator("[data-testid='help-drawer']")).ToHaveCountAsync(0);

            int finalBase64Count = await page.EvaluateAsync<int>("() => document.querySelectorAll('img[src^=\"data:image/\"]').length");
            Assert.Equal(0, finalBase64Count);

            // 7. 110% CSS Zoom Containment check (zero horizontal/vertical overflow or clipped HUD controls)
            await page.EvaluateAsync("() => window.glacierVision.setZoom(110)");
            await page.WaitForTimeoutAsync(150);
            bool zoomContained = await page.EvaluateAsync<bool>(@"() => {
                const s = document.querySelector('[data-testid=""vision-shell""]');
                const hud = document.querySelector('.gv-hud');
                if (!s || !hud) return false;
                const sr = s.getBoundingClientRect();
                const hr = hud.getBoundingClientRect();
                return sr.right <= window.innerWidth + 2 && sr.bottom <= window.innerHeight + 2 && hr.right <= window.innerWidth + 2;
            }");
            Assert.True(zoomContained, "Setting 110% CSS zoom overflowed .gv-shell or .gv-hud outside viewport.");
            if (await CheckHorizontalOverflowOrClippedHeaderAsync(page) is { } issueZoom110)
                layoutIssues.Add(issueZoom110);
            await page.EvaluateAsync("() => window.glacierVision.setZoom(100)");
            await page.WaitForTimeoutAsync(100);

            Assert.Empty(consoleErrors);
            Assert.Empty(pageErrors);
            Assert.True(layoutIssues.Count == 0, string.Join(Environment.NewLine, layoutIssues));
        }
        finally
        {
            Environment.SetEnvironmentVariable("NO_PROXY", prevNoProxy);
            Environment.SetEnvironmentVariable("no_proxy", prevLowerNoProxy);
            try
            {
                if (!proc.HasExited)
                    proc.Kill(entireProcessTree: true);
            }
            catch { }
            try
            {
                if (Directory.Exists(userDataDir))
                    Directory.Delete(userDataDir, recursive: true);
            }
            catch { }
        }
    }
}
