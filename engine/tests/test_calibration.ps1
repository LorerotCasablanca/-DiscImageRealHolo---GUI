$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$work = Join-Path ([IO.Path]::GetTempPath()) ("DiscImageCalibrationTest-" + [guid]::NewGuid().ToString("N"))
$probe = Join-Path $work "probe"
$oldProbe = $env:DISCPROBE_DIR
$oldResults = $env:DISCPROBE_RESULTS

if (Test-Path -LiteralPath $work) { throw "Test directory already exists: $work" }
try {
    foreach ($dir in @("scripts", "data", "probe\python", "probe\src\discprobe", "out\new", "out\old")) {
        New-Item -ItemType Directory -Path (Join-Path $work $dir) -Force | Out-Null
    }
    Copy-Item (Join-Path $root "scripts\calibration.ps1") (Join-Path $work "scripts\calibration.ps1")
    Copy-Item (Join-Path $root "scripts\burn_wizard.ps1") (Join-Path $work "scripts\burn_wizard.ps1")
    $table = Get-Content -Raw -Encoding UTF8 (Join-Path $root "data\calibrations.json") | ConvertFrom-Json
    $table.discprobe = @()
    $competing = [pscustomobject]@{
        calibration = "old-table-preset"; disc = "Old disc"; media = "dvd-r"; mids = @("MCC 03RG20")
        recorders = @("CONFLICT DRIVE"); note = "test fixture"
    }
    $other = [pscustomobject]@{
        calibration = "other-table-preset"; disc = "Other disc"; media = "dvd-r"; mids = @("OTHER MID")
        recorders = @("OTHER DRIVE"); note = "test fixture"
    }
    $otherType = [pscustomobject]@{
        calibration = "rewritable-preset"; disc = "Rewritable"; media = "dvd-rw"; mids = @("MCC 03RG20")
        recorders = @("REWRITABLE DRIVE"); note = "test fixture"
    }
    $table.calibrations = @($competing) + @($table.calibrations) + @($other, $otherType)
    $table | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 (Join-Path $work "data\calibrations.json")

    $fakeProbe = @'
using System;
public static class FakeDiscProbe {
    public static void Main(string[] args) {
        string mid = "";
        for (int i = 0; i + 1 < args.Length; i++)
            if (args[i] == "--mid") mid = args[i + 1];
        mid = String.Join(" ", mid.ToUpperInvariant().Split((char[])null, StringSplitOptions.RemoveEmptyEntries));
        if (mid == "MCC 03RG20" || mid == "OTHER MID") {
            Console.WriteLine("{\"found\":true,\"same_drive\":true,\"id\":\"old-probe-preset\","
                + "\"preset\":\"old-probe-preset.json\",\"geo\":\"C:\\\\fake\\\\summary.json\","
                + "\"drive\":\"TEST DRIVE\",\"quality\":\"good\",\"sigma_deg\":0.1,"
                + "\"span_mm\":[25,57],\"correction_kind\":\"constant\",\"runs\":[]}");
        } else {
            Console.WriteLine("{\"found\":false,\"runs\":[]}");
        }
    }
}
'@
    Add-Type -TypeDefinition $fakeProbe -OutputAssembly (Join-Path $probe "python\python.exe") -OutputType ConsoleApplication
    $env:DISCPROBE_DIR = $probe
    $env:DISCPROBE_RESULTS = ""

    function Check-Choice($mid, $recorder, $expected, $source, $match, $kind = "dvd-r", $disc = "") {
        $json = & (Join-Path $work "scripts\calibration.ps1") -Mid $mid -Kind $kind -Recorder $recorder -Json
        $choice = $json | ConvertFrom-Json
        if ($choice.Calibration -ne $expected -or $choice.Source -ne $source -or $choice.Match -ne $match -or
            ($disc -and $choice.Disc -ne $disc)) {
            throw "Unexpected choice for '$mid' / '$recorder': $json"
        }
        Write-Host "[ok] $mid / $recorder -> $($choice.Calibration)"
    }

    Check-Choice "MCC 03RG20" "HL-DT-ST DVDRAM GT50N" "verbatim-dvd-r-azo-43533" "table" "this burner" "dvd-r" "Verbatim DVD-R AZO"
    Check-Choice "MCC 03RG20" "HL-DT-ST DVD+-RW GT50N" "verbatim-dvd-r-azo-43533" "table" "another burner" "dvd-r" "Verbatim DVD-R AZO"
    Check-Choice "  mcc  03rg20  " "ANOTHER DRIVE" "verbatim-dvd-r-azo-43533" "table" "another burner" "dvd-r" "Verbatim DVD-R AZO"
    Check-Choice "MCC 03RG20" "CONFLICT DRIVE" "verbatim-dvd-r-azo-43533" "table" "another burner" "dvd-r" "Verbatim DVD-R AZO"
    Check-Choice "MCC 03RG20" "ANOTHER DRIVE" "verbatim-dvd-r-azo-43533" "table" "another burner" "" "Verbatim DVD-R AZO"
    Check-Choice "MCC 03RG20" "REWRITABLE DRIVE" "rewritable-preset" "table" "this burner" "dvd-rw" "Rewritable"
    Check-Choice "OTHER MID" "OTHER DRIVE" "other-table-preset" "table" "this burner"
    Check-Choice "OTHER MID" "ANOTHER DRIVE" "old-probe-preset" "disc-probe" "this burner"
    Check-Choice "UNKNOWN MID" "ANOTHER DRIVE" $null "" ""

    Move-Item (Join-Path $work "scripts\calibration.ps1") (Join-Path $work "scripts\calibration_real.ps1")
    @'
& (Join-Path $PSScriptRoot "calibration_real.ps1") -Mid "MCC 03RG20" -Kind "dvd-r" -Recorder "HL-DT-ST DVD+-RW GT50N"
'@ | Set-Content -Encoding UTF8 (Join-Path $work "scripts\calibration.ps1")
    @'
param([string]$Iso, [string]$ExpectedSha256, [string]$SpeedX, [string]$LogDir, [string]$Media, [switch]$Overwrite)
Write-Host "FAKE PREFLIGHT: $Iso"
exit 1
'@ | Set-Content -Encoding UTF8 (Join-Path $work "scripts\burn_iso.ps1")
    foreach ($image in @(
        @{ folder = "new"; id = "verbatim-dvd-r-azo-43533"; created = "2026-11-30 13:21:56"; text = "NEW TARGET" },
        @{ folder = "old"; id = "old-probe-preset"; created = "2026-11-30 23:21:56"; text = "OLD TARGET" }
    )) {
        $iso = Join-Path $work ("out\" + $image.folder + "\image.iso")
        [IO.File]::WriteAllText($iso, "")
        @{
            geometry = @{ id = $image.id }; media = "dvd-r"; media_ids = @("MCC 03RG20")
            sha256 = "fixture"; created = $image.created; target_text = $image.text
        } | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 "$iso.json"
    }
    $output = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $work "scripts\burn_wizard.ps1") 2>&1
    $text = $output -join "`n"
    if ($LASTEXITCODE -ne 1 -or $text -notmatch "Image for this calibration: NEW TARGET" -or
        $text -notmatch "FAKE PREFLIGHT:" -or $text -match "Compute it now") {
        throw "Unexpected image selection or preflight result:`n$text"
    }
    Write-Host "[ok] burn_wizard reuses the image for the preferred calibration"

    $iso = Join-Path $work "out\old\newer-image.iso"
    [IO.File]::WriteAllText($iso, "")
    @{
        geometry = @{ id = "verbatim-dvd-r-azo-43533" }; media = "dvd-r"; media_ids = @("MCC 03RG20")
        sha256 = "fixture"; created = "2026-12-01 13:21:56"; target_text = "NEWER TARGET"
    } | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 "$iso.json"
    $scriptPath = Join-Path $work "scripts\burn_wizard.ps1"
    $command = 'function global:Read-Host { param([string]$Prompt) "2" }; & "' + $scriptPath + '"'
    $output = & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command $command 2>&1
    $text = $output -join "`n"
    if ($LASTEXITCODE -ne 1 -or $text -notmatch "1\) NEWER TARGET" -or
        $text -notmatch "2\) NEW TARGET" -or $text -notmatch "Image for this calibration: NEW TARGET" -or
        $text -notmatch "FAKE PREFLIGHT:.*out\\new\\image\.iso") {
        throw "Unexpected interactive image selection:`n$text"
    }
    Write-Host "[ok] burn_wizard lets the user choose a compatible image"
    $command = 'function global:Read-Host { param([string]$Prompt) "0" }; & "' + $scriptPath + '"'
    $output = & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command $command 2>&1
    $text = $output -join "`n"
    if ($LASTEXITCODE -ne 0 -or $text -notmatch "Cancelled: nothing was written" -or
        $text -match "FAKE PREFLIGHT:") {
        throw "Unexpected image selection cancellation:`n$text"
    }
    Write-Host "[ok] cancelling image selection does not start burning"
} finally {
    $env:DISCPROBE_DIR = $oldProbe
    $env:DISCPROBE_RESULTS = $oldResults
    if (Test-Path -LiteralPath $work) {
        $resolved = (Resolve-Path -LiteralPath $work).Path
        if ($resolved -ne $work) { throw "Unexpected test directory: $resolved" }
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
