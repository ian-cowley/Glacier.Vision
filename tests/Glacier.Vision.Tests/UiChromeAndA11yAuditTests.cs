using System.Text.RegularExpressions;
using Bunit;
using Glacier.Vision.App.Components;
using Glacier.Vision.App.Services;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Glacier.Vision.Tests;

public class UiChromeAndA11yAuditTests : TestContext
{
    private static readonly string[] BrokenPlaceholders =
    [
        "TODO",
        "TBD",
        "Placeholder",
        "???"
    ];

    private static readonly string[] MojibakeMarkers =
    [
        "âš¡",
        "ðŸ”Œ",
        "â†·",
        "â†“",
        "â†‘",
        "â– ",
        "â€¢",
        "Ã—"
    ];

    private static string FindAppSourceRoot()
    {
        string baseDir = AppContext.BaseDirectory;
        string repoRoot = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", ".."));
        return Path.Combine(repoRoot, "src", "Glacier.Vision.App");
    }

    [Fact]
    public void SourceFiles_ContainZeroBrokenPlaceholdersMojibakeTailwindBlueOrJsEval()
    {
        string appRoot = FindAppSourceRoot();
        Assert.True(Directory.Exists(appRoot), $"App source root not found: {appRoot}");

        string[] extensions = [".razor", ".css", ".js", ".html", ".cs"];
        List<string> files = Directory
            .EnumerateFiles(appRoot, "*.*", SearchOption.AllDirectories)
            .Where(f => !f.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}")
                     && !f.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}")
                     && extensions.Contains(Path.GetExtension(f), StringComparer.OrdinalIgnoreCase))
            .ToList();

        Assert.NotEmpty(files);

        var violations = new List<string>();
        foreach (string file in files)
        {
            string text = File.ReadAllText(file);
            string rel = Path.GetRelativePath(appRoot, file);

            foreach (string marker in BrokenPlaceholders)
            {
                if (Regex.IsMatch(text, $@"\b{Regex.Escape(marker)}\b") ||
                    text.Contains("PLACEHOLDER", StringComparison.Ordinal) ||
                    (marker == "???" && text.Contains("???", StringComparison.Ordinal)))
                {
                    violations.Add($"{rel}: contains placeholder '{marker}'");
                }
            }

            foreach (string mojibake in MojibakeMarkers)
            {
                if (text.Contains(mojibake, StringComparison.Ordinal))
                    violations.Add($"{rel}: contains UTF-8 mojibake '{mojibake}'");
            }

            if (text.Contains("#3b82f6", StringComparison.OrdinalIgnoreCase))
                violations.Add($"{rel}: contains forbidden Tailwind blue #3b82f6");

            if (Regex.IsMatch(text, @"\beval\s*\("))
                violations.Add($"{rel}: contains forbidden JS eval()");

            if (text.Contains("MarkupString", StringComparison.Ordinal))
                violations.Add($"{rel}: contains unreviewed MarkupString (Pillar 4 XSS check)");

            if (Regex.IsMatch(text, @"\binnerHTML\s*="))
                violations.Add($"{rel}: contains forbidden innerHTML assignment (Pillar 4 XSS check)");
        }

        Assert.True(violations.Count == 0, string.Join(Environment.NewLine, violations));
    }

    [Fact]
    public void RenderedDom_EnforcesAriaLabelsDialogRolesAndZeroBrokenPlaceholders()
    {
        JSInterop.Mode = JSRuntimeMode.Loose;
        Services.AddSingleton<VisionWorkbenchService>();

        var cut = RenderComponent<VisionStudioMain>();

        // Interactive header & builder controls carry accessible aria-labels
        Assert.NotNull(cut.Find("[aria-label='Canvas View Mode']"));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='theme-toggle-btn']").GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='help-toggle-btn']").GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='add-stage-select']").GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='add-stage-btn']").GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='split-slider']").GetAttribute("aria-label")));

        // Open HelpDrawer and verify dialog semantics & accessible controls
        cut.Find("[data-testid='help-toggle-btn']").Click();
        var drawer = cut.Find("[data-testid='help-drawer']");
        Assert.Equal("dialog", drawer.GetAttribute("role"));
        Assert.Equal("true", drawer.GetAttribute("aria-modal"));
        Assert.False(string.IsNullOrWhiteSpace(drawer.GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='help-search-input']").GetAttribute("aria-label")));
        Assert.False(string.IsNullOrWhiteSpace(cut.Find("[data-testid='help-close-btn']").GetAttribute("aria-label")));

        // Rendered markup has zero broken placeholders or mojibake
        foreach (string marker in BrokenPlaceholders)
            Assert.DoesNotContain(marker, cut.Markup, StringComparison.Ordinal);
        Assert.DoesNotContain("PLACEHOLDER", cut.Markup, StringComparison.Ordinal);
        foreach (string mojibake in MojibakeMarkers)
            Assert.DoesNotContain(mojibake, cut.Markup, StringComparison.Ordinal);
    }
}
