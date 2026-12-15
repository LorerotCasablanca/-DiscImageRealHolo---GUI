<#
.SYNOPSIS
Reads the type and the manufacturer code (MID) of the disc in the burner, read-only.

.DESCRIPTION
Sends the burner only read commands, READ DISC STRUCTURE (ADh), through Windows IMAPI2
(IDiscRecorder2Ex::SendCommandGetDataFromDevice): no Python, no administrator rights.

  DVD-R, DVD-RW   format 0Eh (pre-recorded information): the MID is bytes 21-26 and 29-34 of the response.
                  Example: Verbatim DVD-R AZO = "MCC 03RG20".
  DVD+RW          format 11h (ADIP): manufacturer = bytes 23-30, media type = bytes 31-33, written
                  "MANUFACTURER/TYPE". Example: "RICOHJPN/W11".

(MMC-6, like dvd+rw-mediainfo and disc-probe.) The disc type is the burner's current profile.

Prints the type and the MID (not with -Quiet) and returns the MID as a string; with -Detail it returns an object with
Kind (dvd-r, dvd-rw, dvd+rw, or empty if the burner reports no profile), Label, Mid and Profiles. Fails if there is
not exactly one burner, or if the disc is not one of these types or reports no MID.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\media_id.ps1
#>
param([switch]$Detail, [switch]$Quiet)

$ErrorActionPreference = "Stop"

if (-not ("HoloDiscStructure" -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

[ComImport, Guid("27354132-7F64-5B0F-8F00-5D77AFBE261E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IHoloRecorderEx
{
    [PreserveSig] int SendCommandNoData(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout);
    [PreserveSig] int SendCommandSendDataToDevice(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout, IntPtr buffer, uint bufferSize);
    [PreserveSig] int SendCommandGetDataFromDevice(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout,
                                                   IntPtr buffer, uint bufferSize, out uint fetched);
}

public static class HoloDiscStructure
{
    // READ DISC STRUCTURE (ADh), media type 0 (DVD): the first `length` bytes of a format, or null
    private static byte[] Read(object recorder, byte format, int length, int needed, out string detail)
    {
        var ex = (IHoloRecorderEx)recorder;
        byte[] cdb = new byte[12];
        cdb[0] = 0xAD; cdb[7] = format; cdb[8] = (byte)(length >> 8); cdb[9] = (byte)(length & 0xFF);
        byte[] sense = new byte[18];
        byte[] data = new byte[length];
        uint fetched = 0;
        int hr;
        IntPtr pc = Marshal.AllocHGlobal(16), ps = Marshal.AllocHGlobal(32), pd = Marshal.AllocHGlobal(4096);
        try {
            Marshal.Copy(cdb, 0, pc, cdb.Length);
            Marshal.Copy(new byte[32], 0, ps, 32);
            hr = ex.SendCommandGetDataFromDevice(pc, (uint)cdb.Length, ps, 20, pd, (uint)length, out fetched);
            Marshal.Copy(ps, sense, 0, sense.Length);
            Marshal.Copy(pd, data, 0, length);
        } finally {
            Marshal.FreeHGlobal(pc); Marshal.FreeHGlobal(ps); Marshal.FreeHGlobal(pd);
        }
        detail = String.Format("format {0:X2}h: hr 0x{1:X8}, {2} bytes, sense key {3:X}/{4:X2}/{5:X2}", format, hr, fetched,
                               sense[2] & 0x0F, sense[12], sense[13]);
        if (hr != 0 || fetched < needed) return null;     // 0x00AA0200: the command returned sense data
        return data;
    }

    private static string Text(byte[] data, int offset, int count)
    {
        return System.Text.Encoding.ASCII.GetString(data, offset, count).Replace('\0', ' ').Trim();
    }

    // format 0Eh: pre-recorded information in the lead-in of a DVD-R / DVD-RW
    public static string ReadDashMid(object recorder, out string detail)
    {
        byte[] data = Read(recorder, 0x0E, 2052, 35, out detail);
        if (data == null) return null;
        byte[] mid = new byte[12];
        Array.Copy(data, 21, mid, 0, 6);
        Array.Copy(data, 29, mid, 6, 6);
        string s = Text(mid, 0, 12);
        return s.Length > 0 ? s : null;
    }

    // format 11h: ADIP information of a DVD+RW (4 bytes of header, then the physical format information: disc
    // manufacturer ID in its bytes 19..26, media type ID in 27..29)
    public static string ReadPlusMid(object recorder, out string detail)
    {
        byte[] data = Read(recorder, 0x11, 260, 34, out detail);
        if (data == null) return null;
        string maker = Text(data, 23, 8), type = Text(data, 31, 3);
        if (maker.Length == 0) return null;
        return type.Length > 0 ? maker + "/" + type : maker;
    }
}
'@
}

# MMC profiles of the discs an image can be made for, and where their MID is
$kinds = @(
    [pscustomobject]@{ Kind = "dvd-r";  Label = "DVD-R";  Profiles = @(0x11);       Plus = $false },
    [pscustomobject]@{ Kind = "dvd-rw"; Label = "DVD-RW"; Profiles = @(0x13, 0x14); Plus = $false },
    [pscustomobject]@{ Kind = "dvd+rw"; Label = "DVD+RW"; Profiles = @(0x1A);       Plus = $true })
$others = @{ 0x08 = "CD-ROM"; 0x09 = "CD-R"; 0x0A = "CD-RW"; 0x10 = "DVD-ROM"; 0x12 = "DVD-RAM"; 0x15 = "DVD-R DL"
             0x16 = "DVD-R DL"; 0x1B = "DVD+R"; 0x2A = "DVD+RW DL"; 0x2B = "DVD+R DL" }

$master = New-Object -ComObject IMAPI2.MsftDiscMaster2
if (-not $master.IsSupportedEnvironment -or $master.Count -lt 1) { throw "no IMAPI2 burner found" }
if ($master.Count -ne 1) { throw "there is more than one burner: this script handles only the case with one" }
$recorder = New-Object -ComObject IMAPI2.MsftDiscRecorder2
$recorder.InitializeDiscRecorder($master.Item(0))
$info = $null
$mid = $null
$kind = $null
try {
    $profiles = @($recorder.CurrentProfiles | ForEach-Object { [int]$_ })
    # some drives list no current profile for a moment after a disc goes in: ask a few more times
    for ($try = 0; $profiles.Count -eq 0 -and $try -lt 5; $try++) {
        Start-Sleep -Milliseconds 600
        $profiles = @($recorder.CurrentProfiles | ForEach-Object { [int]$_ })
    }
    $kind = $kinds | Where-Object { $k = $_; @($profiles | Where-Object { $k.Profiles -contains $_ }).Count -gt 0 } | Select-Object -First 1
    if ($kind) {
        $mid = if ($kind.Plus) { [HoloDiscStructure]::ReadPlusMid($recorder, [ref]$info) } else { [HoloDiscStructure]::ReadDashMid($recorder, [ref]$info) }
    } elseif ($profiles.Count -eq 0) {
        # no profile at all (some drives, now and then, for a blank disc): the structure that answers tells the family
        $mid = [HoloDiscStructure]::ReadDashMid($recorder, [ref]$info)
        if (-not $mid) { $first = $info; $mid = [HoloDiscStructure]::ReadPlusMid($recorder, [ref]$info); $info = "$first; $info" }
    }
} finally {
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($recorder)
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($master)
}
$listed = ($profiles | ForEach-Object { "0x{0:X2}" -f $_ }) -join ", "
if (-not $kind -and $profiles.Count -gt 0) {
    $name = ($profiles | Where-Object { $others.ContainsKey($_) } | ForEach-Object { $others[$_] } | Select-Object -First 1)
    if (-not $name) { $name = "disc of an unexpected type" }
    throw "the burner holds a $name (profile $listed): a DVD-R, a DVD-RW or a DVD+RW is needed"
}
if (-not $mid) { throw "the disc reports no MID (no disc, or it is not a DVD-R, DVD-RW or DVD+RW; $info)" }
if (-not $Quiet) {
    if ($kind) { Write-Host "Disc: $($kind.Label) (profile $listed)" } else { Write-Host "Disc: the burner does not report its type" }
    Write-Host "Disc MID: $mid"
}
if ($Detail) {
    return [pscustomobject]@{ Kind = $(if ($kind) { $kind.Kind } else { "" }); Label = $(if ($kind) { $kind.Label } else { "" })
                              Mid = $mid; Profiles = $profiles }
}
return $mid
