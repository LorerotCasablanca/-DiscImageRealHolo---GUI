<#
.SYNOPSIS
Report every optical recorder and the disc in it as one JSON document, read-only.

.DESCRIPTION
Uses Windows IMAPI2 (MsftDiscMaster2, MsftDiscRecorder2, MsftDiscFormat2Data) and only read commands sent through
IDiscRecorder2Ex::SendCommandGetDataFromDevice; nothing is written and no administrator rights are needed.

Per recorder: Id (IMAPI2 unique id, what scripts\burn_iso.ps1 -RecorderId takes), Vendor, Product, Revision,
Volumes, SupportedProfiles, and Medium:
  Present            false when the drive reports no disc (IMAPI2 E_IMAPI_RECORDER_MEDIA_NO_MEDIA)
  Profiles           current MMC profiles (0x09 CD-R, 0x0A CD-RW, 0x11 DVD-R, 0x13/0x14 DVD-RW, 0x1A DVD+RW, 0x1B DVD+R, ...)
  PhysicalMediaType  IMAPI_MEDIA_PHYSICAL_TYPE (2 CD-R, 3 CD-RW, 6 DVD+R, 7 DVD+RW, 9 DVD-R, 10 DVD-RW, ...)
  Status             IMAPI_FORMAT2_DATA_MEDIA_STATE flags (2 blank, 4 appendable, 0x4000 finalized, 0x8000 unsupported)
  PhysicallyBlank, FreeSectors, TotalSectors, NextWritable, Supported (IsCurrentMediaSupported for data writing)
  Speeds             SupportedWriteSpeedDescriptors: SectorsPerSecond, PureCav
  Mid                DVD-R/-RW: manufacturer ID from READ DISC STRUCTURE format 0Eh (bytes 21-26 and 29-34),
                     e.g. "MCC 03RG20"; DVD+R/+RW: format 11h ADIP "MAKER/TYPE"; CD-R/RW: ATIP lead-in start time
                     from READ TOC/PMA/ATIP format 4, written "ATIP mm:ss:ff" (identifies the dye manufacturer)
  MidDetail          how the MID command answered
  Errors             what could not be read, as {Field, HResult, Message}
A recorder that does not answer at all gets an Error instead of Medium.

Each step is written to stderr ("step: ...") before it runs, so a caller that gives up on a drive that does not
answer can tell which call did not return.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\drive_status.ps1
#>
param()

$ErrorActionPreference = "Stop"

function Step($text) { [Console]::Error.WriteLine("step: $text"); [Console]::Error.Flush() }

Step "load IMAPI2 command helper"
if (-not ("DriveStatusStructure" -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

[ComImport, Guid("27354132-7F64-5B0F-8F00-5D77AFBE261E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IDriveStatusRecorderEx
{
    [PreserveSig] int SendCommandNoData(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout);
    [PreserveSig] int SendCommandSendDataToDevice(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout, IntPtr buffer, uint bufferSize);
    [PreserveSig] int SendCommandGetDataFromDevice(IntPtr cdb, uint cdbSize, IntPtr sense, uint timeout,
                                                   IntPtr buffer, uint bufferSize, out uint fetched);
}

public static class DriveStatusStructure
{
    // a read command with a 10 or 12 byte CDB; the first `length` bytes of the answer, or null
    private static byte[] Get(object recorder, byte[] cdb, int length, int needed, string what, out string detail)
    {
        var ex = (IDriveStatusRecorderEx)recorder;
        byte[] sense = new byte[18];
        byte[] data = new byte[length];
        uint fetched = 0;
        int hr;
        IntPtr pc = Marshal.AllocHGlobal(16), ps = Marshal.AllocHGlobal(32), pd = Marshal.AllocHGlobal(Math.Max(length, 16));
        try {
            Marshal.Copy(new byte[16], 0, pc, 16);
            Marshal.Copy(cdb, 0, pc, cdb.Length);
            Marshal.Copy(new byte[32], 0, ps, 32);
            hr = ex.SendCommandGetDataFromDevice(pc, (uint)cdb.Length, ps, 20, pd, (uint)length, out fetched);
            Marshal.Copy(ps, sense, 0, sense.Length);
            Marshal.Copy(pd, data, 0, length);
        } finally {
            Marshal.FreeHGlobal(pc); Marshal.FreeHGlobal(ps); Marshal.FreeHGlobal(pd);
        }
        detail = String.Format("{0}: hr 0x{1:X8}, {2} bytes, sense key {3:X}/{4:X2}/{5:X2}", what, hr, fetched,
                               sense[2] & 0x0F, sense[12], sense[13]);
        if (hr != 0 || fetched < needed) return null;     // 0x00AA0200: the command returned sense data
        return data;
    }

    private static byte[] DiscStructure(object recorder, byte format, int length, int needed, out string detail)
    {
        byte[] cdb = new byte[12];
        cdb[0] = 0xAD; cdb[7] = format; cdb[8] = (byte)(length >> 8); cdb[9] = (byte)(length & 0xFF);
        return Get(recorder, cdb, length, needed, String.Format("READ DISC STRUCTURE format {0:X2}h", format), out detail);
    }

    private static string Text(byte[] data, int offset, int count)
    {
        return System.Text.Encoding.ASCII.GetString(data, offset, count).Replace('\0', ' ').Trim();
    }

    // format 0Eh: pre-recorded information in the lead-in of a DVD-R / DVD-RW
    public static string ReadDashMid(object recorder, out string detail)
    {
        byte[] data = DiscStructure(recorder, 0x0E, 2052, 35, out detail);
        if (data == null) return null;
        byte[] mid = new byte[12];
        Array.Copy(data, 21, mid, 0, 6);
        Array.Copy(data, 29, mid, 6, 6);
        string s = Text(mid, 0, 12);
        return s.Length > 0 ? s : null;
    }

    // format 11h: ADIP information of a DVD+R / DVD+RW (disc manufacturer ID, media type ID)
    public static string ReadPlusMid(object recorder, out string detail)
    {
        byte[] data = DiscStructure(recorder, 0x11, 260, 34, out detail);
        if (data == null) return null;
        string maker = Text(data, 23, 8), type = Text(data, 31, 3);
        if (maker.Length == 0) return null;
        return type.Length > 0 ? maker + "/" + type : maker;
    }

    // READ TOC/PMA/ATIP (43h) format 4: the ATIP of a CD-R / CD-RW; its start time of the lead-in names the dye maker
    public static string ReadAtip(object recorder, out string detail)
    {
        byte[] cdb = new byte[10];
        cdb[0] = 0x43; cdb[2] = 0x04; cdb[8] = 28;
        byte[] data = Get(recorder, cdb, 28, 15, "READ TOC/PMA/ATIP format 4", out detail);
        if (data == null) return null;
        int m = data[8], s = data[9], f = data[10];
        if (m == 0 && s == 0 && f == 0) return null;
        return String.Format("ATIP {0:D2}:{1:D2}:{2:D2}", m, s, f);
    }
}
'@
}

function Get-Error($e, $field) {
    $x = $e.Exception
    while ($x.InnerException -and -not ($x -is [Runtime.InteropServices.COMException])) { $x = $x.InnerException }
    [pscustomobject]@{ Field = $field; HResult = ("0x{0:X8}" -f $x.HResult); Message = ($x.Message -replace "\s+", " ").Trim() }
}

function Get-Medium($recorder, $errors) {
    $format = New-Object -ComObject IMAPI2.MsftDiscFormat2Data
    $m = [ordered]@{ Present = $null; Profiles = @(); PhysicalMediaType = $null; Status = $null; PhysicallyBlank = $null
                     FreeSectors = $null; TotalSectors = $null; NextWritable = $null; Supported = $null; Speeds = @()
                     Mid = $null; MidDetail = $null }
    try {
        Step "format: attach recorder"
        $format.Recorder = $recorder
        $format.ClientName = "DiscImageRealHolo"
        Step "format: IsCurrentMediaSupported"
        try { $m.Supported = [bool]$format.IsCurrentMediaSupported($recorder) } catch { $errors.Add((Get-Error $_ "Supported")) }
        Step "recorder: CurrentProfiles"
        $profiles = @()
        for ($try = 0; $try -lt 4; $try++) {
            try { $profiles = @($recorder.CurrentProfiles | ForEach-Object { [int]$_ }) } catch { $profiles = @() }
            if ($profiles.Count) { break }
            Start-Sleep -Milliseconds 500
        }
        $m.Profiles = $profiles
        Step "format: CurrentPhysicalMediaType"
        try {
            $m.PhysicalMediaType = [int]$format.CurrentPhysicalMediaType
            $m.Present = $true
        } catch {
            $err = Get-Error $_ "PhysicalMediaType"
            if ($err.HResult -eq "0xC0AA0202") { $m.Present = $false } else { $errors.Add($err) }
        }
        if ($m.Present -ne $false) {
            foreach ($field in "Status", "PhysicallyBlank", "FreeSectors", "TotalSectors", "NextWritable") {
                Step "format: $field"
                try {
                    switch ($field) {
                        "Status"          { $m.Status = [int]$format.CurrentMediaStatus }
                        "PhysicallyBlank" { $m.PhysicallyBlank = [bool]$format.MediaPhysicallyBlank }
                        "FreeSectors"     { $m.FreeSectors = [long]$format.FreeSectorsOnMedia }
                        "TotalSectors"    { $m.TotalSectors = [long]$format.TotalSectorsOnMedia }
                        "NextWritable"    { $m.NextWritable = [long]$format.NextWritableAddress }
                    }
                } catch { $errors.Add((Get-Error $_ $field)) }
            }
            Step "format: SupportedWriteSpeedDescriptors"
            try {
                $m.Speeds = @($format.SupportedWriteSpeedDescriptors | ForEach-Object {
                    [pscustomobject]@{ SectorsPerSecond = [int]$_.WriteSpeed; PureCav = [bool]$_.RotationTypeIsPureCAV } })
            } catch { $errors.Add((Get-Error $_ "Speeds")) }
            Step "recorder: read MID"
            $info = $null
            try {
                $type = $m.PhysicalMediaType
                $isCd = ($type -in 2, 3) -or (@($profiles | Where-Object { $_ -in 0x09, 0x0A }).Count -gt 0)
                $isPlus = ($type -in 6, 7, 8, 13) -or (@($profiles | Where-Object { $_ -in 0x1A, 0x1B, 0x2A, 0x2B }).Count -gt 0)
                if ($isCd) { $m.Mid = [DriveStatusStructure]::ReadAtip($recorder, [ref]$info) }
                elseif ($isPlus) { $m.Mid = [DriveStatusStructure]::ReadPlusMid($recorder, [ref]$info) }
                else {
                    $m.Mid = [DriveStatusStructure]::ReadDashMid($recorder, [ref]$info)
                    if (-not $m.Mid -and -not $profiles.Count) {
                        $first = $info
                        $m.Mid = [DriveStatusStructure]::ReadPlusMid($recorder, [ref]$info)
                        $info = "$first; $info"
                    }
                }
                $m.MidDetail = $info
            } catch { $errors.Add((Get-Error $_ "Mid")) }
        }
    } finally {
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($format)
    }
    return [pscustomobject]$m
}

$report = [ordered]@{ Time = (Get-Date).ToString("o"); SupportedEnvironment = $null; Recorders = @(); Error = $null }
$master = $null
try {
    Step "DiscMaster2: create"
    $master = New-Object -ComObject IMAPI2.MsftDiscMaster2
    Step "DiscMaster2: IsSupportedEnvironment"
    $report.SupportedEnvironment = [bool]$master.IsSupportedEnvironment
    Step "DiscMaster2: Count"
    $count = $master.Count
    $list = @()
    for ($i = 0; $i -lt $count; $i++) {
        Step "DiscMaster2: Item($i)"
        $id = $master.Item($i)
        $errors = New-Object System.Collections.Generic.List[object]
        $entry = [ordered]@{ Id = $id; Vendor = $null; Product = $null; Revision = $null; Volumes = @(); SupportedProfiles = @()
                             Medium = $null; Error = $null; Errors = $null }
        $recorder = $null
        try {
            Step "recorder ${id}: initialize"
            $recorder = New-Object -ComObject IMAPI2.MsftDiscRecorder2
            $recorder.InitializeDiscRecorder($id)
            Step "recorder: identity"
            $entry.Vendor = "$($recorder.VendorId)".Trim()
            $entry.Product = "$($recorder.ProductId)".Trim()
            $entry.Revision = "$($recorder.ProductRevision)".Trim()
            Step "recorder: VolumePathNames"
            try { $entry.Volumes = @($recorder.VolumePathNames) } catch { $errors.Add((Get-Error $_ "Volumes")) }
            Step "recorder: SupportedProfiles"
            try { $entry.SupportedProfiles = @($recorder.SupportedProfiles | ForEach-Object { [int]$_ }) } catch { $errors.Add((Get-Error $_ "SupportedProfiles")) }
            $entry.Medium = Get-Medium $recorder $errors
        } catch {
            $entry.Error = Get-Error $_ "Recorder"
        } finally {
            if ($recorder) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($recorder) }
        }
        # Windows PowerShell 5.1 can throw "Argument types do not match" for @($errors).
        $entry.Errors = $errors.ToArray()
        $list += [pscustomobject]$entry
    }
    $report.Recorders = $list
} catch {
    $report.Error = Get-Error $_ "DiscMaster"
} finally {
    if ($master) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($master) }
}
Step "done"
[pscustomobject]$report | ConvertTo-Json -Depth 6 -Compress
