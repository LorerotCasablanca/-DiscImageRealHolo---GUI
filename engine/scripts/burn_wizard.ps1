<#
.SYNOPSIS
Burns the hologram: reads the disc and the burner, chooses the calibration and the right image, checks (writes
nothing), asks for confirmation, writes.

.DESCRIPTION
0. scripts\calibration.ps1 reads the burner and the disc (type and code) and chooses the calibration: the preferred
   one for the type and code, one proven with the burner, or a disc-probe (HoloStudio3D) measurement, and prints
   which one and why. Without -Iso it looks in out\ for the image computed with that calibration for discs with that
   code (if there is more than one it offers them, newest first); if there is none it offers to compute it
   (scripts\make_cube_hologram.py, 4-5 minutes, needs the GPU and
   the project's Python, .venv). With -Iso it uses that image and only says whether the calibration is a different one.
1. scripts\burn_iso.ps1 (Windows IMAPI2, as in DiscImageStudio) checks the burner, the disc and the image (SHA-256
   from the sidecar) without writing.
2. It asks you to type YES and only then writes, once.

The image is never written to a disc of a type or code other than those it was computed for. To burn an image that
is already computed, Windows with a DVD burner is enough: no Python.

A used rewritable disc is not refused: the script says so and, instead of YES, asks you to type ERASE. Only then does
it erase the DVD-RW (quick erase; with -FullErase the full one, much longer) or overwrite the DVD+RW, and then write
the image. Whatever was on the disc is lost.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\burn_wizard.ps1
powershell -ExecutionPolicy Bypass -File scripts\burn_wizard.ps1 -SpeedX 8
powershell -ExecutionPolicy Bypass -File scripts\burn_wizard.ps1 -Iso out\other\disc.iso
#>
param(
    [string]$Iso,
    [double]$SpeedX = 4.0,
    [switch]$FullErase
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$labels = @{ "dvd-r" = "DVD-R"; "dvd-rw" = "DVD-RW"; "dvd+rw" = "DVD+RW" }

# the images in out\ made with a calibration for discs with a code, newest first
function Find-Image([string]$calibration, [string]$mid, [string]$media) {
    $found = foreach ($s in Get-ChildItem (Join-Path $root "out") -Recurse -Filter "*.iso.json" -ErrorAction SilentlyContinue) {
        try { $m = Get-Content -Raw -Encoding UTF8 $s.FullName | ConvertFrom-Json } catch { continue }
        $path = $s.FullName.Substring(0, $s.FullName.Length - 5)
        $kind = if ($m.media) { [string]$m.media } else { "dvd-r" }
        if ($m.geometry.id -eq $calibration -and @($m.media_ids) -contains $mid -and $kind -eq $media -and $m.sha256 -and (Test-Path $path)) {
            [pscustomobject]@{ Iso = $path; Created = [string]$m.created; Text = [string]$m.target_text }
        }
    }
    return @($found | Sort-Object Created -Descending)
}

function Select-Image($images) {
    if ($images.Count -eq 1) { return $images[0] }

    Write-Host "Images compatible with this calibration and this disc (newest first):"
    for ($i = 0; $i -lt $images.Count; $i++) {
        $image = $images[$i]
        $text = if ($image.Text) { $image.Text } else { Split-Path $image.Iso -Leaf }
        Write-Host ("  {0}) {1} (computed on {2})" -f ($i + 1), $text, $image.Created)
        Write-Host ("     {0}" -f $image.Iso)
    }

    while ($true) {
        $answer = Read-Host "Choose the number of the image to burn (0 to cancel)"
        $selection = 0
        if (-not [int]::TryParse($answer, [ref]$selection) -or $selection -lt 0 -or $selection -gt $images.Count) {
            Write-Host "Invalid choice."
            continue
        }
        if ($selection -eq 0) {
            Write-Host "Cancelled: nothing was written."
            exit 0
        }
        return $images[$selection - 1]
    }
}

Write-Host "=== 0/2  Disc, burner and calibration (read-only) ==="
try {
    $disc = & (Join-Path $PSScriptRoot "calibration.ps1") | Select-Object -Last 1
} catch {
    Write-Host "Cannot read the disc: $($_.Exception.Message)"
    Write-Host "Nothing was written."
    exit 1
}
$mid = $disc.Mid
Write-Host ""
if (-not $Iso) {
    if (-not $disc.Calibration) {
        Write-Host "Without a calibration for this disc there is no way to know which image to write. Nothing was written."
        exit 1
    }
    $found = @(Find-Image $disc.Calibration $mid $disc.Media)
    if (-not $found.Count) {
        $outDir = "out\cubes_" + (($disc.Calibration -replace '[^A-Za-z0-9.-]+', '_').Trim('_'))
        $py = Join-Path $root ".venv\Scripts\python.exe"
        $make = "scripts\make_cube_hologram.py --out $outDir --preset `"$($disc.Preset)`" --media $($disc.Media) --media-id `"$mid`""
        Write-Host "There is no image in out\ computed with the calibration $($disc.Calibration) for discs '$mid'."
        if (-not (Test-Path $py)) {
            Write-Host "Computing it needs the project's Python (README, Usage), then:  .venv\Scripts\python.exe $make"
            Write-Host "Nothing was written."
            exit 1
        }
        $answer = Read-Host "Compute it now in $outDir (4-5 minutes, needs the NVIDIA graphics card)? Type YES and press Enter (anything else: cancel)"
        if ($answer -ne "YES") { Write-Host "Cancelled: nothing was computed or written."; exit 0 }
        & $py (Join-Path $root "scripts\make_cube_hologram.py") --out (Join-Path $root $outDir) --preset $disc.Preset `
            --media $disc.Media --media-id $mid
        if ($LASTEXITCODE -ne 0) { Write-Host "Computing the image failed. Nothing was written."; exit 1 }
        $found = @(Find-Image $disc.Calibration $mid $disc.Media)
        if (-not $found.Count) { Write-Host "Cannot find the image just computed in $outDir. Nothing was written."; exit 1 }
        Write-Host ""
    }
    $selected = Select-Image $found
    $Iso = $selected.Iso
    Write-Host "Image for this calibration: $($selected.Text)"
}
if (-not (Test-Path $Iso)) { Write-Host "Cannot find the image: $Iso"; exit 1 }
$Iso = (Resolve-Path $Iso).Path
$sidecar = "$Iso.json"
if (-not (Test-Path $sidecar)) { Write-Host "Cannot find the sidecar with the SHA-256: $sidecar"; exit 1 }
$meta = Get-Content -Raw -Encoding UTF8 $sidecar | ConvertFrom-Json
$sha = $meta.sha256
if (-not $sha) { Write-Host "The sidecar does not contain the SHA-256 of the image"; exit 1 }
$media = if ($meta.media) { [string]$meta.media } else { "dvd-r" }       # older sidecars do not say: DVD-R
if (-not $labels.ContainsKey($media)) { Write-Host "The sidecar names a disc type this script does not know: $media"; exit 1 }
$label = $labels[$media]
$burn = Join-Path $PSScriptRoot "burn_iso.ps1"
$log = Join-Path (Split-Path $Iso -Parent) ("burn-log-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$speed = $SpeedX.ToString([Globalization.CultureInfo]::InvariantCulture)

Write-Host "Image: $Iso"
Write-Host "Expected SHA-256: $sha"
Write-Host "Calibration of the image: $($meta.geometry.id)"
if ($disc.Calibration -and $disc.Calibration -ne $meta.geometry.id) {
    Write-Host "  (for this disc and this burner the chosen calibration would be $($disc.Calibration))"
}
Write-Host "Disc type: $label"
Write-Host ""
$want = @($meta.media_ids | Where-Object { $_ })
if ($disc.Kind -and $disc.Kind -ne $media) {
    if ($want -contains $mid) {
        Write-Host "The disc code ($mid) is the calibration's, but the disc is a $($disc.Label) and the image is declared for a $label."
        Write-Host "Recompute the image with --media $($disc.Kind) (scripts\make_cube_hologram.py). Nothing was written."
    } else {
        Write-Host "WRONG DISC: the burner holds a $($disc.Label) '$mid', the image is computed for a $label$(if ($want.Count) { ' ' + ($want -join ', ') })."
        Write-Host "With another type of disc the spiral is different and the hologram comes out unreadable. Nothing was written."
    }
    exit 1
}
if ($want.Count -eq 0) {
    Write-Host "The image does not say which discs it is computed for (calibration $($meta.geometry.id))."
    $typed = Read-Host "If you are sure the calibration is for discs '$mid', retype exactly that code (anything else: cancel)"
    if ($typed -ne $mid) { Write-Host "Cancelled: nothing was written."; exit 1 }
} elseif ($want -notcontains $mid) {
    Write-Host "WRONG DISC: the burner holds a disc '$mid', the image is computed for $($want -join ', ')."
    Write-Host "With another type of disc the spiral is different and the hologram comes out unreadable. Nothing was written."
    exit 1
} else {
    Write-Host "OK: the disc code ($mid) is compatible with the image; the pack is not verified."
}
Write-Host ""
Write-Host "Log: $log"
Write-Host ""
Write-Host "=== 1/2  Check of burner, disc and image (writes nothing) ==="
$pf = Join-Path $log "preflight.json"
# -Overwrite erases nothing here (nothing is written without -Burn): it makes the check say what would happen to a used disc
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $burn -Iso $Iso -ExpectedSha256 $sha -SpeedX $speed -LogDir $log -Media $media -Overwrite
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Check NOT passed: nothing was written. The reason is in the message above."
    if (Test-Path $pf) {
        $p = Get-Content -Raw -Encoding UTF8 $pf | ConvertFrom-Json
        foreach ($problem in @($p.problems)) { Write-Host "  - $problem" }
        $offered = @($p.supportedSpeeds | ForEach-Object { [math]::Round($_.SectorsPerSecond / 676.37, 1) } | Sort-Object -Unique)
        if ($offered.Count) {
            Write-Host ("Speeds offered by this disc: " + (($offered | ForEach-Object { "$($_.ToString([Globalization.CultureInfo]::InvariantCulture))x" }) -join ", "))
            Write-Host "To use another one:  BURN.cmd <speed>  or  scripts\burn_wizard.ps1 -SpeedX <speed>   (the lowest is the best choice)"
        }
    }
    exit 1
}

Write-Host ""
# what the burn will do: "write" on a blank disc, "erase" (DVD-RW) or "overwrite" (DVD+RW) on a used one
$plan = "write"
if (Test-Path $pf) { $plan = [string](Get-Content -Raw -Encoding UTF8 $pf | ConvertFrom-Json).plan }
$allow = @()
if ($plan -eq "erase" -or $plan -eq "overwrite") {
    Write-Host "WARNING: the $label in the burner is NOT BLANK."
    if ($plan -eq "erase") {
        $how = if ($FullErase) { "full: it can take half an hour or more" } else { "quick: one or two minutes" }
        Write-Host "Before writing it will be ERASED (erase $how). Everything it contains is lost."
        $allow = @("-Overwrite")
        if ($FullErase) { $allow += "-FullErase" }
    } else {
        Write-Host "It will be OVERWRITTEN by the image. Everything it contains is lost."
        $allow = @("-Overwrite")
    }
    $answer = Read-Host "Check passed. To proceed and write at ${speed}x type ERASE and press Enter (anything else: cancel)"
    if ($answer -ne "ERASE") { Write-Host "Cancelled: nothing was written or erased."; exit 0 }
} else {
    $answer = Read-Host "Check passed. Write the disc at ${speed}x? Type YES and press Enter (anything else: cancel)"
    if ($answer -ne "YES") { Write-Host "Cancelled: nothing was written."; exit 0 }
}

Write-Host ""
Write-Host "=== 2/2  Writing: a single attempt, do not use the burner until it finishes ==="
$who = "burn_wizard.ps1, $env:USERNAME, " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $burn -Iso $Iso -ExpectedSha256 $sha -SpeedX $speed -LogDir $log -Media $media -Burn -Authorization $who @allow
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    if ($media -eq "dvd-r") {
        Write-Host "Writing FAILED: the details are in $log. Consider the disc lost."
    } else {
        Write-Host "Writing FAILED: the details are in $log. The $label can be reused: run the script again to retry."
    }
    exit 1
}
Write-Host ""
Write-Host "Done. Windows cannot read the disc: this is normal, there is no file system."
Write-Host "How to view it: VIEWING_KEY.md next to the image."
