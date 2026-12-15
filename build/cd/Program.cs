using System.IO;
using System.Text.Json;
using DiscImageStudio.Cd;
using DiscImageStudio.Core;

if (args.Length != 3 || !(args[0] == "preview" || args[0] == "compute"))
    throw new ArgumentException("Expected preview|compute, request.json and a staging directory.");
var job = JsonDocument.Parse(File.ReadAllText(args[1])).RootElement;
var g = job.GetProperty("geometry");
var settings = job.GetProperty("parameters");
var folder = args[2];
var outer = g.GetProperty("outer_mm").GetDouble();
var geo = new CdDiscParameters(g.GetProperty("inner_mm").GetDouble(), outer,
    g.GetProperty("total_sectors").GetInt64(),
    g.GetProperty("linear_velocity_mm_s").GetDouble(), ImageOuterRadiusMm: outer,
    PitchLinear: g.GetProperty("pitch_linear").GetDouble(), PitchQuadratic: g.GetProperty("pitch_quadratic").GetDouble(),
    PitchCubic: g.GetProperty("pitch_cubic").GetDouble(),
    UsableSectors: g.TryGetProperty("usable_sectors", out var usable) ? usable.GetInt64() : null,
    SourceImageOuterRadiusMm: outer);
var tone = new ToneProfile(settings.GetProperty("dither_strength").GetDouble(), ToneProfile.TwoLevels,
    settings.GetProperty("brightness").GetDouble(), settings.GetProperty("srgb_linearization").GetBoolean());
var empty = Directory.CreateDirectory(Path.Combine(folder, "empty")).FullName;
var plan = CdDataImageGenerator.PrepareLayout(empty, geo);
var input = Path.Combine(folder, "canvas.png");
Console.WriteLine("@progress 0.05 Simulating cooked Mode 1 picture");
CdDataImageGenerator.PreviewWarp(input, Path.Combine(folder, "simulated.png"), geo, geo, 512, 8, tone, plan);
if (args[0] == "compute")
{
    var last = -1;
    CdDataImageGenerator.Generate(input, Path.Combine(folder, "disc.iso"), geo, plan, p =>
    {
        int percent = (int)(100 * p.CompletedBytes / Math.Max(1L, p.TotalBytes));
        if (percent > last)
        {
            Console.WriteLine(FormattableString.Invariant($"@progress {0.1 + 0.85 * percent / 100:F3} Writing Mode 1 sectors"));
            last = percent;
        }
    }, tone: tone);
}
