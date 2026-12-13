using Glacier.Vision.App.Services;
using Microsoft.Extensions.DependencyInjection;
using Photino.Blazor;

namespace Glacier.Vision.App;

public static class Program
{
    [STAThread]
    public static void Main(string[] args)
    {
        var appBuilder = PhotinoBlazorAppBuilder.CreateDefault(args);
        appBuilder.Services.AddSingleton<VisionWorkbenchService>();
        appBuilder.RootComponents.Add<App>("#app");

        var app = appBuilder.Build();

        app.MainWindow
            .SetTitle("Glacier Vision Studio")
            .SetUseOsDefaultSize(false)
            .SetSize(1440, 920)
            .SetMinSize(1040, 700)
            .Center();

        app.Run();
    }
}
