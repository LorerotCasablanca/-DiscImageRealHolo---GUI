<#
.SYNOPSIS
Reads the disc and the burner and chooses the calibration to compute the hologram with, read-only.

.DESCRIPTION
The burner (vendor and model) comes from Windows IMAPI2; the type and the code of the disc (MID) are read by
scripts\media_id.ps1. Then, in this order:

  1. data\calibrations.json: a preferred calibration for this code and type, regardless of the burner;
  2. data\calibrations.json: a calibration for this code proven with this burner;
  3. disc-probe (HoloStudio3D): a measurement of the spiral of discs with this code made with this burner
     (scripts\discprobe_calibration.py finds it, checks its quality by disc-probe's rules, adds the pitch
     correction when needed and converts it into data\discprobe\<id>.json);
  4. data\calibrations.json: a calibration for this code proven with another burner, or with none in particular;
  5. disc-probe: a measurement of discs with this code made with another burner.

The spiral belongs to the disc, not to the burner: calibrations proven with another burner usually work, but nobody
has proven them with this one, and the script says so. If it finds nothing it explains how to measure the disc with
disc-probe.

Prints the disc, the burner and the chosen calibration and returns an object: Recorder, Firmware, Drive (letter),
Kind, Label, Mid, Sectors, Calibration (the id the image will carry), Preset (what make_cube_hologram.py --preset
takes), Media, Source (table, disc-probe or empty), Match (this burner, another burner, no burner in particular or
empty), Disc, Note. With -Json it prints the object as JSON on the last line. -Mid, -Kind, -Recorder and -Sectors
replace what would be read from the burner: they ask what would be chosen without the disc in the burner. disc-probe's
measurements are looked for in its results folders (src\results and results); DISCPROBE_RESULTS (folders separated
by ;) replaces them.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\calibration.ps1
powershell -ExecutionPolicy Bypass -File scripts\calibration.ps1 -Mid "MCC 03RG20"
#>
param(
    [switch]$Json,
    [string]$Mid,
    [ValidateSet("", "dvd-r", "dvd-rw", "dvd+rw")][string]$Kind = "",
    [string]$Recorder,
    [long]$Sectors = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$labels = @{ "dvd-r" = "DVD-R"; "dvd-rw" = "DVD-RW"; "dvd+rw" = "DVD+RW" }
$table = Get-Content -Raw -Encoding UTF8 (Join-Path $root "data\calibrations.json") | ConvertFrom-Json

function Norm([string]$text) { return (($text -replace '\s+', ' ').Trim()).ToUpperInvariant() }

# ---- the burner ---------------------------------------------------------------------------------
$firmware = ""
$drive = ""
$given = [bool]$Recorder
$master = New-Object -ComObject IMAPI2.MsftDiscMaster2
try {
    if ($master.IsSupportedEnvironment -and $master.Count -eq 1) {
        $rec = New-Object -ComObject IMAPI2.MsftDiscRecorder2
        $rec.InitializeDiscRecorder($master.Item(0))
        if (-not $given) {
            $Recorder = ($rec.VendorId.Trim() + " " + $rec.ProductId.Trim())
            $firmware = $rec.ProductRevision.Trim()
        }
        $drive = (@($rec.VolumePathNames) | Select-Object -First 1)
        if ($drive) { $drive = $drive.TrimEnd('\') }
        if (-not $Mid -and -not $Sectors) {
            # the capacity of a blank disc: what a calibration of this disc must be made for
            $format = New-Object -ComObject IMAPI2.MsftDiscFormat2Data
            try {
                $format.Recorder = $rec
                if ($format.IsCurrentMediaSupported($rec) -and $format.MediaPhysicallyBlank) { $Sectors = [long]$format.TotalSectorsOnMedia }
            } catch { }
            [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($format)
        }
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($rec)
    } elseif (-not $Recorder) {
        throw "exactly one IMAPI2 burner is needed (found: $($master.Count))"
    }
} finally {
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($master)
}
Write-Host "Burner: $Recorder$(if ($firmware) { " (firmware $firmware)" })$(if ($drive) { ", drive $drive" })"
$here = @($table.calibrations | Where-Object { @($_.recorders | ForEach-Object { Norm $_ }) -contains (Norm $Recorder) })

# ---- the disc -----------------------------------------------------------------------------------
if (-not $Mid) {
    try {
        $disc = & (Join-Path $PSScriptRoot "media_id.ps1") -Detail -Quiet | Select-Object -Last 1
    } catch {
        if ($here.Count) {
            Write-Host ("With this burner there are calibrations for: " +
                        (($here | ForEach-Object { "$($_.disc) ($(@($_.mids) -join ', '))" } | Select-Object -Unique) -join "; "))
        }
        throw
    }
    $Mid = $disc.Mid
    if (-not $Kind) { $Kind = $disc.Kind }
}
$known = @($table.calibrations | Where-Object { @($_.mids | ForEach-Object { Norm $_ }) -contains (Norm $Mid) -and (-not $Kind -or $_.media -eq $Kind) })
$preferred = $known | Where-Object { $_.preferred -eq $true } | Select-Object -First 1
$defaultEntry = if ($preferred) { $preferred } else { $known | Select-Object -First 1 }
# Kind stays what the drive said (or -Kind); a drive that lists no profile, or -Mid alone, leaves it open, and the
# calibration is then looked for as the table's kind, otherwise a DVD-R
$media = if ($Kind) { $Kind } elseif ($defaultEntry) { $defaultEntry.media } else { "dvd-r" }
$label = $labels[$media]
$name = $defaultEntry.disc
Write-Host ("Disc: $label, code $Mid" + $(if ($name) { " ($name)" }) + $(if ($Sectors) { ", $Sectors sectors" }))

# ---- disc-probe ---------------------------------------------------------------------------------
$probed = $null
function Get-Measurement {
    $dirs = @()
    if ($env:DISCPROBE_DIR) { $dirs += $env:DISCPROBE_DIR }
    $dirs += @($table.discprobe | ForEach-Object { Join-Path $root $_ })
    $dp = $dirs | Where-Object { $_ -and (Test-Path (Join-Path $_ "python\python.exe")) -and (Test-Path (Join-Path $_ "src\discprobe")) } | Select-Object -First 1
    if (-not $dp) { return [pscustomobject]@{ found = $false; missing = $true; runs = @() } }
    $dp = (Resolve-Path $dp).Path
    $extra = @($env:DISCPROBE_RESULTS -split ';' | Where-Object { $_ } | ForEach-Object { "--results"; $_ })
    $lines = & (Join-Path $dp "python\python.exe") (Join-Path $PSScriptRoot "discprobe_calibration.py") --discprobe $dp `
        --mid $Mid --drive $Recorder --sectors $Sectors --out-dir (Join-Path $root "data\discprobe") @extra 2>&1 | ForEach-Object { "$_" }
    $last = $lines | Where-Object { $_.StartsWith("{") } | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0 -or -not $last) {
        Write-Host "disc-probe: could not read the measurements: $(($lines | Select-Object -Last 1))"
        return [pscustomobject]@{ found = $false; missing = $false; runs = @(); dir = $dp }
    }
    $m = $last | ConvertFrom-Json
    $m | Add-Member -NotePropertyName dir -NotePropertyValue $dp
    $m | Add-Member -NotePropertyName missing -NotePropertyValue $false
    return $m
}

$choice = [ordered]@{ Recorder = $Recorder; Firmware = $firmware; Drive = $drive; Kind = $Kind; Label = $label; Mid = $Mid
                      Sectors = $Sectors; Calibration = $null; Preset = $null; Media = $media
                      Source = ""; Match = ""; Disc = $name; Note = "" }
function Use-Table($entry, $match) {
    $choice.Calibration = $entry.calibration; $choice.Preset = $entry.calibration; $choice.Media = $entry.media
    $choice.Source = "table"; $choice.Match = $match; $choice.Note = $entry.note
}
function Use-Measurement($m) {
    $choice.Calibration = $m.id; $choice.Preset = $m.preset; $choice.Source = "disc-probe"
    $choice.Match = $(if ($m.same_drive) { "this burner" } else { "another burner" })
    $ratio = if ($m.chi2) { " (chi2/dof {0:N1} -> {1:N1})" -f $m.chi2[0], $m.chi2[1] } else { "" }
    $how = switch ($m.correction_kind) {
        "existing"   { "the one made from this measurement with tools\geo_polyfit.py" }
        "written"    { "quadratic pitch, computed now$ratio" }
        "constant"   { "none, the constant-pitch fit does not exceed the threshold for a correction" }
        "not-better" { "none, a varying pitch does not improve the fit enough$ratio" }
        default      { "none, the pitch models could not be compared" }
    }
    $choice.Note = ("measurement $(Split-Path $m.geo -Leaf) ($($m.drive)), quality $($m.quality), " +
                    "uncertainty {0:N2} degrees over {1}-{2} mm; pitch correction: {3}" -f $m.sigma_deg, $m.span_mm[0], $m.span_mm[1], $how)
}

$mine = $known | Where-Object { @($_.recorders | ForEach-Object { Norm $_ }) -contains (Norm $Recorder) } | Select-Object -First 1
if ($preferred) {
    $match = if (@($preferred.recorders | ForEach-Object { Norm $_ }) -contains (Norm $Recorder)) {
        "this burner"
    } elseif (@($preferred.recorders).Count) {
        "another burner"
    } else {
        "no burner in particular"
    }
    Use-Table $preferred $match
} elseif ($mine) {
    Use-Table $mine "this burner"
} else {
    $probed = Get-Measurement
    if ($probed.found -and $probed.same_drive) { Use-Measurement $probed }
    elseif ($known.Count) {
        $entry = $known[0]
        Use-Table $entry $(if (@($entry.recorders).Count) { "another burner" } else { "no burner in particular" })
    }
    elseif ($probed.found) { Use-Measurement $probed }
}

# ---- what was chosen ----------------------------------------------------------------------------
if ($choice.Calibration) {
    Write-Host "Calibration: $($choice.Calibration)"
    Write-Host "  WARNING: the MID code and the burner do not identify the pack and do not verify the spiral."
    Write-Host "  Check that the disc comes from the pack used for this calibration."
    switch ($choice.Match) {
        "this burner" {
            if ($choice.Source -eq "table") { Write-Host "  proven with this burner: $($choice.Note)" }
            else { Write-Host "  measured with this burner by disc-probe: $($choice.Note)" }
        }
        "another burner" {
            $who = if ($choice.Source -eq "table") {
                $selected = $known | Where-Object { $_.calibration -eq $choice.Calibration } | Select-Object -First 1
                @($selected.recorders) -join ", "
            } else { $probed.drive }
            Write-Host "  WARNING: proven with another burner ($who), not with this one. The spiral belongs to the disc and"
            Write-Host "  it usually works all the same, but this is not verified. $($choice.Note)"
        }
        default { Write-Host "  not tied to a burner: $($choice.Note)" }
    }
    if ($choice.Source -eq "disc-probe") {
        Write-Host "  preset: $($choice.Preset)"
        if ($probed.span_mm -and $probed.span_mm[1] -lt 56.5) {
            Write-Host ("  beyond {0} mm the spiral is extrapolated (the hologram reaches about 57 mm)" -f $probed.span_mm[1])
        }
    }
} else {
    Write-Host "No calibration for a $label '$Mid' with this burner."
    if (-not $probed) { $probed = Get-Measurement }
    if ($probed.missing) {
        Write-Host "disc-probe (HoloStudio3D) is not in the folders of data\calibrations.json (key discprobe) nor in DISCPROBE_DIR."
    } else {
        $refused = @($probed.runs | Where-Object { $_.disc -and (Norm $_.disc) -eq (Norm $Mid) -and $_.refused })
        foreach ($r in $refused) { Write-Host "  measurement $(Split-Path $r.path -Leaf) ($($r.drive)) rejected: $($r.refused)" }
        $py = "..\python\python.exe -m discprobe"
        $letter = if ($drive) { $drive } else { "D:" }
        Write-Host "To measure it with disc-probe you need two discs from this pack (one is sacrificed for the measurement):"
        Write-Host "  cd `"$(Join-Path $probed.dir 'src')`""
        Write-Host "  $py random --output iso\random.iso      then burn iso\random.iso (File Explorer: Burn disc image)"
        Write-Host "  $py timing --drive $letter                  (1-3 minutes: it must say CAV, with little jitter)"
        Write-Host "  $py geo --drive $letter                     (about 5 minutes)"
        Write-Host "Then run this again: the measurement is found, corrected and converted by itself."
    }
}
$result = [pscustomobject]$choice
if ($Json) { Write-Output ($result | ConvertTo-Json -Compress) } else { return $result }
