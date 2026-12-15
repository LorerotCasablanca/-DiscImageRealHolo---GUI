# Third-party notices and distribution

The application and modified disc engines are provided under GPL-3.0-or-later. See [LICENSE](../LICENSE),
[hologram engine provenance](../engine/NOTICE.md) and [Classic provenance](../engine/classic/NOTICE.md).
The portable folder includes the application/engine sources and build scripts. External libraries remain
under their own terms; the application license does not relicense NVIDIA, Qt, Microsoft or other libraries.

- **DiscImageStudio 1.5.0**, JiaFeiMiao-K-Cat and contributors, GPL-3.0-or-later:
  <https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio>. Python DVD writer and CD preset numbers derived from DIS.
  The CD helper compiles DIS's CD, Core, ISO and ImageIO sources with a new command entry point; no upstream
  hardware-writing code is called. Source included under `build/cd`.
- **Disc Diffraction Studio**, Neo-626 and contributors, GPL-3.0-or-later:
  <https://github.com/Neo-626/DiscDiffractStudio>. DDS picture workers use revision `d17a172`; the separate
  hologram engine snapshot is listed in its own notice. See [DDS modifications](../engine/dds/VENDORED.md).
- **Python** (PSF license), **PyInstaller** (GPL with bootloader exception), **Qt and PySide6/Shiboken**
  (open-source Qt licenses, including LGPLv3); the Qt libraries are dynamically loaded and replaceable.
  Preserve the notices. Qt sources: <https://download.qt.io/archive/qt/> and
  <https://download.qt.io/official_releases/QtForPython/>. The release builder must provide the matching
  source or a compliant source offer to recipients, including for LGPL libraries.
- **NumPy, SciPy, Mitsuba 3, Dr.Jit, CuPy, trimesh, pyqtgraph, Colorama, Pillow, PyOpenGL, packaging, cuda-pathfinder**
  and their included components: see the exact wheel versions in `build/requirements-lock.txt` and the
  license files in `_internal/runtime/*.dist-info` and `licenses/` of the portable folder.
- **Microsoft .NET / Windows Desktop runtime**: the self-contained Windows x64 CD helper is built from Microsoft
  runtime packs; retain their LICENSE and THIRD-PARTY-NOTICES files. Source: <https://github.com/dotnet/runtime>
  and <https://github.com/dotnet/wpf>.
- **NVIDIA CUDA 13**: selected unmodified runtime DLLs are separate NVIDIA components, not GPL source.
  The build selects versioned Windows redistributable DLLs from the runtime, NVRTC, BLAS, FFT, sparse, solver,
  RNG and JIT-link packages and retains their license texts. It does not redistribute the display driver or the
  proprietary toolkit headers. NVIDIA terms: <https://docs.nvidia.com/cuda/eula/>.
- **Optional AI panels (not distributed with this package)**: the help chat talks to the user's own
  **Ollama** (MIT, <https://github.com/ollama/ollama>) and a chat model the user pulls, for example Qwen3.5
  (Apache-2.0). The image generator runs the user's own download of **stable-diffusion.cpp** (MIT,
  <https://github.com/leejet/stable-diffusion.cpp>, release `master-1247-bb5af6a`) with **FLUX.2 klein 4B**
  (Apache-2.0, GGUF conversion by leejet), the **Qwen3-4B** text encoder (Apache-2.0, GGUF by unsloth) and the
  FLUX.2 VAE (Apache-2.0, Comfy-Org). Nothing from these projects is bundled or relicensed; the user downloads
  them directly and each remains under its own terms. Check a model's licence before using its pictures
  commercially.

This package is not an upstream release or a certification of optical performance. Before public redistribution,
check the applicable GPL corresponding-source, Qt, NVIDIA SDK distribution and runtime terms for your distribution
channel and exact binaries; preserve all third-party notices and supply required corresponding sources.
