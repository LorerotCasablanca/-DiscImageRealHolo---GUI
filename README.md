# DiscImageRealHolo

Extract the **entire** `DiscImageRealHolo-Windows-x64.zip` to a local folder, then open
`DiscImageRealHolo.exe`. Do not run it inside the ZIP or move the EXE away from its companion folders.
No Python installation, virtual environment, separate .NET runtime or administrator-level installer is required.

Target: **Windows 10 22H2 or Windows 11, x64**. Computing holograms requires a CUDA 13-capable NVIDIA
GPU and a compatible installed display driver (R580 or later; a newer driver can be required by the
runtime or hardware). The 3D editor requires working OpenGL. The driver is not distributed.
On the first GPU job, NVIDIA's NVRTC library unpacks its own matching compiler headers into the user cache.
This does not require the Internet, the CUDA SDK or writing into the extracted app folder.
Classic image computation is CPU-based. The supported DDS picture effects can also run on the CPU.
Set `DDSTUDIO_GPU=0` to explicitly use the DDS CPU engine; this does not enable CPU hologram computation.
Burning uses Windows PowerShell, IMAPI2 and a recorder that advertises the chosen blank medium and a supported
write speed. Organizational policies may deny drive access or PowerShell compilation. Work offline by choosing
a calibration manually; `DiscImageRealHolo.exe --no-probe` skips the initial drive scan.

- [User guide](docs/USER_GUIDE.md): modes, controls, previews, preflight and limitations.
- Optional help chat and image generator panels: not included, they need Ollama and image models that you
  install yourself. See the last section of the user guide.
- [Job format](docs/JOB_FORMAT.md): move results between computers or burn without recomputation.
- [Third-party notices](docs/THIRD_PARTY_NOTICES.md) and [license](LICENSE).

## What was verified

The packaged app opened on the build PC with the developer tools removed from `PATH`. It ran a fresh
CUDA kernel using device headers from the packaged NVRTC library. The packaged workers produced a
Classic DVD preview, a lenticular stereo preview, and complete Classic CD and Color DVD images.
Both full images were reopened with their sidecars and their SHA-256 hashes independently verified.
The hologram engine, reconstruction and scene transforms were tested from source; the packaged scene
editor and Mitsuba CUDA backend were checked separately. A packaged run with a hidden window computed
6 mm cubes with the default wire GS method on a DVD-R calibration, reported progress within each pass,
and used **Finish now** during the second pass. The passes took 15.5 and 5.4 seconds on the test machine
(not a performance guarantee for larger targets). It wrote a 2,540,994,560-byte image, independently
verified its SHA-256 through the job loader, and automatically generated stereo and three eye-view
images in about 29 seconds. Wheel tests covered focused number fields, their text editors and a
drop-down list. The packaged 3D view rendered an actual OpenGL framebuffer with GLB and PLY models,
not merely a successful import.

No physical write or optical result was tested. The connected recorder did not respond successfully;
the app blocked writing. Startup on a clean Windows installation without Python remains unverified.

## Developer build

From this directory in Windows PowerShell, with x64 CPython 3.11 and the .NET 10 SDK:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\build\requirements-lock.txt
& .\build\build.ps1
```

The CD build uses the included DIS source subset in `build\cd\upstream`, or `-Reference` pointing to an
unmodified DiscImageStudio 1.5.0 source tree to populate it the first time. `-Dotnet` can identify a local SDK
executable. NuGet access is needed for the Windows x64 runtime packs on first build. PyInstaller freezes the
GUI launcher, Qt and the Python standard library. The builder copies scientific wheels as loose files because
the CUDA, Mitsuba and OpenGL loaders locate native modules, plugins and data at runtime. The two versions of
`dvdgrating` are intentionally **not** frozen into the launcher: each worker runs in a new process with its
own engine directory first. The result is `dist\DiscImageRealHolo-Windows-x64.zip`.

From source: `& .\.venv\Scripts\python.exe .\app\run_gui.py --no-probe`. To enable CD generation
from source, run `.\build\build-cd.ps1` first. Do not copy developer caches, venvs or generated ISO files
into the distributed folder.
