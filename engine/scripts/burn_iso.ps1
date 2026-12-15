<#
.SYNOPSIS
Burn an ISO to a DVD-R, DVD-RW or DVD+RW through Windows IMAPI2, the same way DiscImageStudio 1.4.0 does.

.DESCRIPTION
Without -Burn this only inspects the recorder and the disc and hashes the image (nothing is written).
With -Burn it writes the image once, at the requested speed, and closes the disc. One attempt per log
directory; there is no automatic retry.

The IMAPI2 calls and settings mirror DiscImageStudio's WindowsImapiBurner.BurnData:
MsftDiscFormat2Data, BufferUnderrunFreeDisabled = false,
ForceMediaToBeClosed = true, ForceOverwrite = false, SetWriteSpeed(descriptor), Write(IStream).
The image is handed over as a seekable file stream (SHCreateStreamOnFileEx).

-Media names the kind of disc the image is made for (default dvd-r); any other disc is refused, and so is a
disc without room for the image. A DVD-R must be blank. A rewritable disc that is not blank is refused too, unless
-Overwrite allows to destroy what is on it:
  dvd-rw   the disc is erased first (MsftDiscFormat2Erase; quick, or the whole surface with -FullErase), checked
           again as a blank disc, and then written exactly like a DVD-R;
  dvd+rw   the disc is written over in place, from sector 0 (ForceOverwrite = true).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\burn_iso.ps1 -Iso output\my_disc.iso -ExpectedSha256 DED9...
powershell -ExecutionPolicy Bypass -File scripts\burn_iso.ps1 -Iso output\my_disc.iso -ExpectedSha256 DED9... -Burn -Authorization "who asked, when"
powershell -ExecutionPolicy Bypass -File scripts\burn_iso.ps1 -Iso output\my_disc.iso -ExpectedSha256 DED9... -Media dvd-rw -Overwrite -Burn -Authorization "who asked, when"

-RecorderId selects one recorder (its IMAPI2 unique id, as listed by scripts\drive_status.ps1) when several are
present; without it the script refuses a machine with more than one recorder. -SectorsPerSecond selects the write speed
exactly as the drive offers it (one of its SupportedWriteSpeedDescriptors) instead of the nearest -SpeedX.
#>
param(
    [Parameter(Mandatory = $true)][string]$Iso,
    [Parameter(Mandatory = $true)][string]$ExpectedSha256,
    [double]$SpeedX = 4.0,
    [int]$SectorsPerSecond = 0,
    [string]$RecorderId,
    [ValidateSet("dvd-r", "dvd-rw", "dvd+rw", "cd-r")][string]$Media = "dvd-r",
    [string]$LogDir,
    [switch]$Burn,
    [switch]$Overwrite,
    [switch]$FullErase,
    [string]$Authorization
)

$ErrorActionPreference = "Stop"
# IMAPI_MEDIA_PHYSICAL_TYPE and MMC profiles of the media an image can be made for, and what becomes of a used disc
$kinds = @{
    "dvd-r"  = @{ Label = "DVD-R";  Type = 9;  Profiles = @(0x11);       Used = "refuse" }
    "cd-r"   = @{ Label = "CD-R";   Type = 2;  Profiles = @(0x09);       Used = "refuse" }
    "dvd-rw" = @{ Label = "DVD-RW"; Type = 10; Profiles = @(0x13, 0x14); Used = "erase" }        # restricted overwrite, sequential
    "dvd+rw" = @{ Label = "DVD+RW"; Type = 7;  Profiles = @(0x1A);       Used = "overwrite" }
}
$kind = $kinds[$Media]
$Iso = (Resolve-Path $Iso).Path
if (-not $LogDir) { $LogDir = Join-Path (Split-Path $Iso -Parent) ("burn-log-" + [IO.Path]::GetFileNameWithoutExtension($Iso)) }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogDir = (Resolve-Path $LogDir).Path

function Save-Json($name, $value) {
    $path = Join-Path $LogDir $name
    $value | ConvertTo-Json -Depth 6 | Out-File -FilePath $path -Encoding utf8
}

Add-Type -ReferencedAssemblies "Microsoft.CSharp", "System.Core" -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Threading;

public sealed class HoloBurnResult
{
    public bool Success;
    public string Stage;
    public string Error;
    public int HResult;
    public string Detail;
    public double ElapsedSeconds;
    public long ImageSectors;
    public long SectorsReportedWritten;
    public int LastAction;
    public double LastEventSeconds;
    public int RequestedSpeed;
    public bool RequestedPureCav;
    public int ActualSpeed;
    public bool ActualPureCav;
    public int MediaType;
    public int MediaStatusBefore;
    public long FreeSectorsBefore;
    public long TotalSectorsBefore;
    public bool ForceOverwrite;
    public bool EventsSubscribed;
}

public sealed class HoloEraseResult
{
    public bool Success;
    public string Stage;
    public string Error;
    public int HResult;
    public string Detail;
    public double ElapsedSeconds;
    public bool FullErase;
    public int MediaType;
}

public static class HoloBurn
{
    [DllImport("shlwapi.dll", CharSet = CharSet.Unicode)]
    private static extern int SHCreateStreamOnFileEx(string pszFile, uint grfMode, uint dwAttributes,
        bool fCreate, IStream pstmTemplate, out IStream ppstm);

    [DllImport("kernel32.dll")]
    private static extern uint SetThreadExecutionState(uint esFlags);

    private const uint StgmReadShareDenyWrite = 0x20;      // STGM_READ | STGM_SHARE_DENY_WRITE
    private const uint FileAttributeNormal = 0x80;

    // Opens the image the way the burn will and reads its first and last sector through the COM stream.
    public static string ProbeStream(string isoPath)
    {
        IStream stream;
        int hr = SHCreateStreamOnFileEx(isoPath, StgmReadShareDenyWrite, FileAttributeNormal, false, null, out stream);
        if (hr != 0) Marshal.ThrowExceptionForHR(hr);
        try
        {
            System.Runtime.InteropServices.ComTypes.STATSTG stat;
            stream.Stat(out stat, 1);
            byte[] first = new byte[2048], last = new byte[2048];
            IntPtr got = Marshal.AllocHGlobal(8);
            try
            {
                stream.Seek(0, 0, IntPtr.Zero);
                stream.Read(first, 2048, got);
                int n1 = Marshal.ReadInt32(got);
                stream.Seek(stat.cbSize - 2048, 0, IntPtr.Zero);
                stream.Read(last, 2048, got);
                int n2 = Marshal.ReadInt32(got);
                return stat.cbSize.ToString(CultureInfo.InvariantCulture) + " bytes; first sector " + n1 + " bytes read, starts "
                    + BitConverter.ToString(first, 0, 8) + "; last sector " + n2 + " bytes read, starts " + BitConverter.ToString(last, 0, 8);
            }
            finally { Marshal.FreeHGlobal(got); }
        }
        finally { Marshal.FinalReleaseComObject(stream); }
    }

    private static readonly object LogLock = new object();

    // logging is only an observer: it must never interrupt a physical write or erase
    private static Action<string> Logger(string progressPath, Stopwatch watch)
    {
        return delegate(string line)
        {
            try
            {
                string row = DateTimeOffset.Now.ToString("yyyy-MM-ddTHH:mm:sszzz", CultureInfo.InvariantCulture) + "\t"
                    + watch.Elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture) + "\t" + line;
                lock (LogLock)
                {
                    File.AppendAllText(progressPath, row + "\r\n");
                    Console.WriteLine(row);
                }
            }
            catch { }
        };
    }

    // Erases a rewritable disc (IDiscFormat2Erase): quick, or the whole surface with fullErase.
    public static HoloEraseResult RunErase(string recorderId, int mediaType, bool fullErase, string progressPath, string clientName)
    {
        HoloEraseResult result = null;
        Thread thread = new Thread(delegate() { result = Erase(recorderId, mediaType, fullErase, progressPath, clientName); });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Name = "dvd-hologram.IMAPI2.erase";
        thread.Start();
        thread.Join();
        return result;
    }

    private static HoloEraseResult Erase(string recorderId, int mediaType, bool fullErase, string progressPath, string clientName)
    {
        HoloEraseResult r = new HoloEraseResult();
        Stopwatch watch = Stopwatch.StartNew();
        object recorderObject = null, eraseObject = null;
        r.Stage = "init";
        r.FullErase = fullErase;
        Action<string> log = Logger(progressPath, watch);
        try
        {
            r.Stage = "recorder";
            recorderObject = Activator.CreateInstance(Type.GetTypeFromProgID("IMAPI2.MsftDiscRecorder2", true));
            dynamic recorder = recorderObject;
            recorder.InitializeDiscRecorder(recorderId);
            eraseObject = Activator.CreateInstance(Type.GetTypeFromProgID("IMAPI2.MsftDiscFormat2Erase", true));
            dynamic erase = eraseObject;
            erase.Recorder = recorder;
            erase.ClientName = clientName;

            r.Stage = "media check";
            if (!(bool)erase.IsRecorderSupported(recorder)) throw new InvalidOperationException("the recorder cannot erase discs");
            if (!(bool)erase.IsCurrentMediaSupported(recorder)) throw new InvalidOperationException("the loaded disc cannot be erased");
            r.MediaType = Convert.ToInt32(erase.CurrentPhysicalMediaType);
            if (r.MediaType != mediaType) throw new InvalidOperationException("the disc is not the kind that was checked; nothing was erased");

            r.Stage = "configure";
            erase.FullErase = fullErase;

            SetThreadExecutionState(0x80000001);            // keep the system awake while erasing
            r.Stage = "erase";
            log("ERASE START\t" + (fullErase ? "full" : "quick"));
            // EraseMedia is synchronous and its events are not subscribed to: a timer says that it is still at work
            Timer ticker = new Timer(delegate(object state) { log("erasing"); }, null, 30000, 30000);
            try { erase.EraseMedia(); }
            finally
            {
                ticker.Dispose();
                SetThreadExecutionState(0x80000000);
            }
            r.Stage = "complete";
            r.Success = true;
            log("ERASE RETURNED SUCCESS");
        }
        catch (Exception e)
        {
            r.Success = false;
            r.Error = e.Message;
            r.HResult = e.HResult;
            r.Detail = e.ToString();
            log("ERASE FAILED in stage '" + r.Stage + "': 0x" + e.HResult.ToString("X8") + " " + e.Message.Replace("\r", " ").Replace("\n", " "));
        }
        finally
        {
            r.ElapsedSeconds = watch.Elapsed.TotalSeconds;
            try { if (eraseObject != null) Marshal.FinalReleaseComObject(eraseObject); } catch { }
            try { if (recorderObject != null) Marshal.FinalReleaseComObject(recorderObject); } catch { }
        }
        return r;
    }

    // mediaType / mediaProfiles / mediaLabel: the kind of disc the image is made for. forceOverwrite: write over a
    // rewritable disc that is not blank, in place (DVD+RW).
    public static HoloBurnResult Run(string recorderId, string isoPath, int sectorsPerSecond, bool pureCav,
        string progressPath, string clientName, int mediaType, int[] mediaProfiles, string mediaLabel, bool forceOverwrite)
    {
        HoloBurnResult result = null;
        Thread thread = new Thread(delegate() { result = Burn(recorderId, isoPath, sectorsPerSecond, pureCav, progressPath, clientName,
                                                               mediaType, mediaProfiles, mediaLabel, forceOverwrite); });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Name = "dvd-hologram.IMAPI2";
        thread.Start();
        thread.Join();
        return result;
    }

    private static HoloBurnResult Burn(string recorderId, string isoPath, int sectorsPerSecond, bool pureCav,
        string progressPath, string clientName, int mediaType, int[] mediaProfiles, string mediaLabel, bool forceOverwrite)
    {
        HoloBurnResult r = new HoloBurnResult();
        Stopwatch watch = Stopwatch.StartNew();
        object recorderObject = null, formatObject = null;
        IStream stream = null;
        r.Stage = "init";
        r.RequestedSpeed = sectorsPerSecond;
        r.RequestedPureCav = pureCav;
        r.ForceOverwrite = forceOverwrite;
        r.LastAction = -1;
        double lastLogged = -1000.0;
        int lastLoggedAction = -1;
        Action<string> log = Logger(progressPath, watch);
        try
        {
            long length = new FileInfo(isoPath).Length;
            if (length <= 0 || length % 2048 != 0) throw new InvalidDataException("the image is not a whole number of 2048-byte sectors");
            long sectors = length / 2048;
            r.ImageSectors = sectors;

            r.Stage = "recorder";
            recorderObject = Activator.CreateInstance(Type.GetTypeFromProgID("IMAPI2.MsftDiscRecorder2", true));
            dynamic recorder = recorderObject;
            recorder.InitializeDiscRecorder(recorderId);
            formatObject = Activator.CreateInstance(Type.GetTypeFromProgID("IMAPI2.MsftDiscFormat2Data", true));
            dynamic format = formatObject;
            format.Recorder = recorder;
            format.ClientName = clientName;

            r.Stage = "media check";
            if (!(bool)format.IsRecorderSupported(recorder)) throw new InvalidOperationException("the recorder is not supported by the IMAPI2 data format");
            if (!(bool)format.IsCurrentMediaSupported(recorder)) throw new InvalidOperationException("the loaded disc is not supported");
            // the drive's current profiles must name the medium when it lists any; some drives now and then list
            // none for a blank disc, and then the media type alone decides
            bool rightProfile = false, anyProfile = false;
            foreach (object p in (Array)recorder.CurrentProfiles) { anyProfile = true; if (Array.IndexOf(mediaProfiles, Convert.ToInt32(p)) >= 0) rightProfile = true; }
            r.MediaType = Convert.ToInt32(format.CurrentPhysicalMediaType);
            r.MediaStatusBefore = Convert.ToInt32(format.CurrentMediaStatus);
            r.FreeSectorsBefore = Convert.ToInt64(format.FreeSectorsOnMedia);
            r.TotalSectorsBefore = Convert.ToInt64(format.TotalSectorsOnMedia);
            if (r.MediaType != mediaType || (anyProfile && !rightProfile)) throw new InvalidOperationException("a single-layer " + mediaLabel + " is required");
            if ((r.MediaStatusBefore & 2) == 0 && !forceOverwrite) throw new InvalidOperationException("the disc is not blank; nothing was written");
            long room = forceOverwrite ? r.TotalSectorsBefore : r.FreeSectorsBefore;
            if (room < sectors) throw new InvalidOperationException("the disc has " + room + " sectors for the image, which needs " + sectors);

            r.Stage = "configure";
            format.BufferUnderrunFreeDisabled = false;
            format.ForceMediaToBeClosed = true;
            format.ForceOverwrite = forceOverwrite;
            format.SetWriteSpeed(sectorsPerSecond, pureCav);
            r.ActualSpeed = Convert.ToInt32(format.CurrentWriteSpeed);
            r.ActualPureCav = Convert.ToBoolean(format.CurrentRotationTypeIsPureCAV);

            r.Stage = "open image";
            int hr = SHCreateStreamOnFileEx(isoPath, StgmReadShareDenyWrite, FileAttributeNormal, false, null, out stream);
            if (hr != 0) Marshal.ThrowExceptionForHR(hr);

            // DDiscFormat2DataEvents.Update: the recorder's own account of what has been written
            Guid events = new Guid("2735413C-7F64-5B0F-8F00-5D77AFBE261E");
            Action<object, object> update = delegate(object sender, object args)
            {
                try
                {
                    dynamic a = args;
                    int action = Convert.ToInt32(a.CurrentAction);
                    long start = Convert.ToInt64(a.StartLba), last = Convert.ToInt64(a.LastWrittenLba);
                    long written = Math.Max(0, Math.Min(sectors, last - start));
                    r.LastAction = action;
                    r.LastEventSeconds = watch.Elapsed.TotalSeconds;
                    if (action == 4) r.SectorsReportedWritten = written;
                    double now = watch.Elapsed.TotalSeconds;
                    if (action != lastLoggedAction || now - lastLogged >= 10.0)
                    {
                        lastLogged = now;
                        lastLoggedAction = action;
                        log("action=" + action + "\twritten=" + r.SectorsReportedWritten + "/" + sectors
                            + "\t" + (100.0 * r.SectorsReportedWritten / sectors).ToString("F1", CultureInfo.InvariantCulture) + "%");
                    }
                }
                catch { }
            };
            try { ComEventsHelper.Combine(formatObject, events, 0x200, update); r.EventsSubscribed = true; }
            catch (Exception) { r.EventsSubscribed = false; }

            SetThreadExecutionState(0x80000001);            // keep the system awake while writing
            r.Stage = "write";
            log("WRITE START\tspeed=" + r.ActualSpeed + " sectors/s\tsectors=" + sectors);
            try { format.Write(stream); }
            finally
            {
                if (r.EventsSubscribed) { try { ComEventsHelper.Remove(formatObject, events, 0x200, update); } catch { } }
                SetThreadExecutionState(0x80000000);
            }
            r.Stage = "complete";
            r.Success = true;
            log("WRITE RETURNED SUCCESS");
        }
        catch (Exception e)
        {
            r.Success = false;
            r.Error = e.Message;
            r.HResult = e.HResult;
            r.Detail = e.ToString();
            log("FAILED in stage '" + r.Stage + "': 0x" + e.HResult.ToString("X8") + " " + e.Message.Replace("\r", " ").Replace("\n", " "));
        }
        finally
        {
            r.ElapsedSeconds = watch.Elapsed.TotalSeconds;
            try { if (stream != null) Marshal.FinalReleaseComObject(stream); } catch { }
            try { if (formatObject != null) Marshal.FinalReleaseComObject(formatObject); } catch { }
            try { if (recorderObject != null) Marshal.FinalReleaseComObject(recorderObject); } catch { }
        }
        return r;
    }
}
'@

# ---- recorder and disc (read-only queries) -----------------------------------------------------
function Get-DiscState {
    $master = New-Object -ComObject IMAPI2.MsftDiscMaster2
    if (-not $master.IsSupportedEnvironment -or $master.Count -lt 1) { throw "no IMAPI2 recorder found" }
    if ($RecorderId) {
        $ids = @(for ($i = 0; $i -lt $master.Count; $i++) { $master.Item($i) })
        if ($ids -notcontains $RecorderId) { throw "recorder $RecorderId is not present (present: $($ids -join ', '))" }
        $recorderId = $RecorderId
    } else {
        if ($master.Count -ne 1) { throw "more than one recorder is present; name one with -RecorderId" }
        $recorderId = $master.Item(0)
    }
    $recorder = New-Object -ComObject IMAPI2.MsftDiscRecorder2
    [void]$recorder.InitializeDiscRecorder($recorderId)
    $format = New-Object -ComObject IMAPI2.MsftDiscFormat2Data
    $format.Recorder = $recorder
    $format.ClientName = "dvd-hologram"
    $profiles = @($recorder.CurrentProfiles | ForEach-Object { [int]$_ })
    # some drives list no current profile for a moment after a disc goes in: ask a few more times
    for ($try = 0; $profiles.Count -eq 0 -and $try -lt 5; $try++) {
        Start-Sleep -Milliseconds 600
        $profiles = @($recorder.CurrentProfiles | ForEach-Object { [int]$_ })
    }
    $speeds = @($format.SupportedWriteSpeedDescriptors | ForEach-Object { [pscustomobject]@{ SectorsPerSecond = [int]$_.WriteSpeed; PureCav = [bool]$_.RotationTypeIsPureCAV } })
    $medium = [pscustomobject]@{
        PhysicalMediaType = [int]$format.CurrentPhysicalMediaType
        Profiles          = $profiles
        Status            = [int]$format.CurrentMediaStatus
        PhysicallyBlank   = [bool]$format.MediaPhysicallyBlank
        FreeSectors       = [long]$format.FreeSectorsOnMedia
        TotalSectors      = [long]$format.TotalSectorsOnMedia
        NextWritable      = [long]$format.NextWritableAddress
    }
    $device = [pscustomobject]@{
        Id = $recorderId; Vendor = $recorder.VendorId.Trim(); Product = $recorder.ProductId.Trim()
        Revision = $recorder.ProductRevision.Trim(); Volumes = @($recorder.VolumePathNames)
    }
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($format)
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($recorder)
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($master)
    return [pscustomobject]@{ RecorderId = $recorderId; Device = $device; Medium = $medium; Speeds = $speeds }
}

# What is wrong with the disc for this image, and the plan for it: "write" a blank disc, "erase" a used DVD-RW and
# then write it, "overwrite" a used DVD+RW. A used rewritable disc is a problem unless -Overwrite was given.
function Test-Disc($state) {
    $m = $state.Medium
    $problems = @()
    $plan = "write"
    # the media type must be the image's; the profiles, when the drive lists any, must say so too (none listed: the type decides)
    $rightKind = $m.PhysicalMediaType -eq $kind.Type -and ($m.Profiles.Count -eq 0 -or @($m.Profiles | Where-Object { $kind.Profiles -contains $_ }).Count -gt 0)
    if (-not $rightKind) { $problems += "the disc is not a $($kind.Label)" }
    $blank = ($m.Status -band 2) -ne 0 -and $m.PhysicallyBlank -and $m.NextWritable -eq 0
    if (-not $blank) {
        if ($kind.Used -eq "refuse") { $problems += "the disc is not blank" }
        else {
            $plan = $kind.Used
            if (-not $Overwrite) { $problems += "the disc is not blank (a $($kind.Label) can be used again: -Overwrite allows to $plan it)" }
        }
    }
    # a disc to be erased tells its room, and now and then its speeds, only once it is blank: checked again after the erase
    $room = if ($plan -eq "overwrite") { $m.TotalSectors } else { $m.FreeSectors }
    if ($plan -ne "erase" -and $room -lt $sectors) { $problems += "the disc has $room free sectors, the image needs $sectors" }
    if ($SectorsPerSecond -gt 0) {
        $speed = $state.Speeds | Where-Object { $_.SectorsPerSecond -eq $SectorsPerSecond } | Select-Object -First 1
        $asked = "$SectorsPerSecond sectors/s"
    } else {
        $oneX = if ($Media -eq "cd-r") { 75.0 } else { 676.37 }
        $speed = $state.Speeds | Where-Object { [math]::Abs($_.SectorsPerSecond / $oneX - $SpeedX) -lt 0.05 } | Select-Object -First 1
        $asked = "$SpeedX x"
    }
    $listed = @($state.Speeds | Where-Object { $_.SectorsPerSecond -gt 0 }).Count
    if (-not $speed -and ($plan -ne "erase" -or $listed -gt 0)) { $problems += "the disc does not offer a $asked write speed" }
    return [pscustomobject]@{ Plan = $plan; RightKind = $rightKind; Blank = $blank; Speed = $speed; Problems = $problems }
}

$bytes = (Get-Item $Iso).Length
$sectors = $bytes / 2048
$state = Get-DiscState
$check = Test-Disc $state
$problems = @()
if ($bytes -le 0 -or $bytes % 2048 -ne 0) { $problems += "image must contain complete 2048-byte data sectors" }
elseif ($Media -ne "cd-r" -and $sectors % 16 -ne 0) { $problems += "image is not a whole number of ECC blocks" }
$problems += $check.Problems

Write-Host "hashing $Iso ..."
$sha = (Get-FileHash $Iso -Algorithm SHA256).Hash
if ($sha -ne $ExpectedSha256.ToUpper()) { $problems += "SHA-256 of the image is $sha, expected $ExpectedSha256" }
$probe = [HoloBurn]::ProbeStream($Iso)

$preflight = [pscustomobject]@{
    time = (Get-Date).ToString("o"); hardwareWritten = $false
    backend = "Windows IMAPI2 MsftDiscFormat2Data.Write with a seekable file IStream; settings as in DiscImageStudio 1.4.0 WindowsImapiBurner.BurnData"
    media = $Media; plan = $check.Plan
    device = $state.Device; medium = $state.Medium; supportedSpeeds = $state.Speeds; selectedSpeed = $check.Speed
    image = $Iso; bytes = $bytes; sectors = $sectors; sha256 = $sha; streamProbe = $probe
    fullCapacityImage = ($sectors -eq $state.Medium.TotalSectors); problems = $problems
}
Save-Json "preflight.json" $preflight
$preflight | ConvertTo-Json -Depth 6
if ($problems.Count) { throw ("preflight failed: " + ($problems -join "; ")) }
if (-not $Burn) {
    if ($check.Plan -eq "write") { Write-Host "PREFLIGHT OK. Nothing was written (run again with -Burn to write)." }
    else { Write-Host "PREFLIGHT OK. Nothing was written. The disc is NOT blank: -Burn -Overwrite will $($check.Plan) it." }
    return
}

# ---- the one physical attempt --------------------------------------------------------------------
if ([string]::IsNullOrWhiteSpace($Authorization)) { throw "-Burn needs -Authorization: record who asked for this burn" }
$attemptPath = Join-Path $LogDir "burn-attempt.json"
if (Test-Path $attemptPath) { throw "this log directory already records a burn attempt; there is no automatic retry" }
[pscustomobject]@{ time = (Get-Date).ToString("o"); authorization = $Authorization; image = $Iso; sha256 = $sha
    sectors = $sectors; media = $Media; plan = $check.Plan; speed = $check.Speed
    device = $state.Device.Id } | ConvertTo-Json -Depth 4 | Out-File -FilePath $attemptPath -Encoding utf8
$progress = Join-Path $LogDir "progress.log"

if ($check.Plan -eq "erase") {
    $mode = if ($FullErase) { "full" } else { "quick" }
    Write-Host "ERASE START: the $($kind.Label) is not blank ($mode erase)"
    $erase = [HoloBurn]::RunErase($state.RecorderId, [int]$kind.Type, [bool]$FullErase, $progress, "dvd-hologram")
    Save-Json "erase-result.json" ([pscustomobject]@{ time = (Get-Date).ToString("o"); result = $erase })
    if (-not $erase.Success) {
        Write-Host ("ERASE FAILED in stage '{0}' after {1:N0} s: {2}" -f $erase.Stage, $erase.ElapsedSeconds, $erase.Error)
        Write-Host "The image was not written."
        exit 1
    }
    Write-Host ("ERASE COMPLETE in {0:N0} s." -f $erase.ElapsedSeconds)
    # the drive takes a while to see the erased disc: ask until it is a blank disc of the right kind, two minutes at most
    for ($try = 0; $try -lt 60; $try++) {
        Start-Sleep -Seconds 2
        $state = Get-DiscState
        $check = Test-Disc $state
        if ($check.RightKind -and $check.Blank) { break }
    }
    $after = @($check.Problems)
    if ($check.Plan -ne "write") { $after = @("the disc still does not report itself blank") }
    Save-Json "preflight-after-erase.json" ([pscustomobject]@{ time = (Get-Date).ToString("o"); medium = $state.Medium
        supportedSpeeds = $state.Speeds; selectedSpeed = $check.Speed; problems = $after })
    if ($after.Count) {
        Write-Host ("The disc was erased but the image was NOT written: " + ($after -join "; "))
        exit 1
    }
}

$speed = $check.Speed
$over = ($check.Plan -eq "overwrite")
Write-Host ("BURN START: one attempt, $($speed.SectorsPerSecond) sectors/s" + $(if ($over) { ", over what is on the disc" }))
$result = [HoloBurn]::Run($state.RecorderId, $Iso, $speed.SectorsPerSecond, $speed.PureCav, $progress, "dvd-hologram",
                          [int]$kind.Type, [int[]]$kind.Profiles, $kind.Label, $over)
$record = [pscustomobject]@{ time = (Get-Date).ToString("o"); media = $Media; result = $result; sha256 = $sha
    automaticRetry = $false; readbackVerified = $false; opticalResultVerified = $false }
if ($result.Success) {
    Save-Json "burn-result.json" $record
    Write-Host ("BURN COMPLETE in {0:N0} s: IMAPI2 returned success after closing the session." -f $result.ElapsedSeconds)
} else {
    Save-Json "failure.json" $record
    Write-Host ("BURN FAILED in stage '{0}' after {1:N0} s: {2}" -f $result.Stage, $result.ElapsedSeconds, $result.Error)
    exit 1
}
