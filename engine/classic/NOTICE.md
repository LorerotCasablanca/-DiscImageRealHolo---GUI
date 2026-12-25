# Provenance and licence

`engine/classic/` is a Python port of the DVD "classic picture" generator of **DiscImageStudio**
(DIS) version **1.5.0**, <https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio>, by JiaFeiMiao-K-Cat and
contributors, licensed under the **GNU General Public License v3.0 or later** (GPL-3.0-or-later).

As a derivative work this folder is licensed under GPL-3.0-or-later as well (full text: `../LICENSE`).
Every Python module carries an `SPDX-License-Identifier: GPL-3.0-or-later` line. The port was written
from the DIS 1.5.0 source release; no DIS binaries or data files are copied, and the constants the port
needs (scrambled bytes 0xA5 / 0x92, EFMPlus channel offsets, scrambler seeds, the read-compatibility
recipe) are re-derived in code from the same algorithms. The output was checked to be byte-identical to
DIS 1.5.0 (see `WORKER.md`, "Fidelity").

Local performance changes (2026-12-25): `dis_classic/compose.py`, `raster.py` and `preview.py` reduce
pixel copies, reuse geometry buffers, accumulate only occupied samples and render large previews in strips.
The recording geometry, tone mapping and output resolution are unchanged.

## Module provenance

| Python module | Derived from (DIS 1.5.0, paths under `src/`) |
|---|---|
| `dis_classic/geometry.py` | `DiscImageStudio.Core/DvdTrackGeometry.cs` (spiral with pitch polynomial, arc length ↔ radius/angle) |
| `dis_classic/tone.py` | `DiscImageStudio.Core/ToneProfile.cs` (`ToneProfile`, `ToneDither.Phase`), `DvdImageSolver/Solver/DvdToneMapping.cs`, `DvdImageSolver/Solver/DvdGrayscalePalette.cs`, `DiscImageStudio.Core/BinaryGrayscale.cs` |
| `dis_classic/layout.py` | `DvdImageSolver/Encoding/DvdEccBlockEncoder.cs` (payload channel offsets, recording frame index), `DvdImageSolver/Encoding/DvdDataFrameBuilder.cs` (scrambler masks), `DvdImageSolver/Solver/DvdReadCompatibilityGuard.cs`, `DiscImageStudio.Core/DvdReadCompatibilityModes.cs` |
| `dis_classic/raster.py` | `DvdImageSolver/Solver/RasterImage.cs` (disc sampling: nearest / alpha-weighted bilinear), `DiscImageStudio.ImageIO/WindowsRasterCodec.cs` (decode to straight BGRA) |
| `dis_classic/writer.py` | `DiscImageStudio.Dvd/DvdStreamingGenerator.cs` (`DvdStreamingOptions`, `CreateSolveOptions`), `DiscImageStudio.Dvd/DvdImageGenerator.cs`, `DvdImageSolver/Solver/FastDispersionImageWriter.cs` (`GenerateBlock`, `PayloadImageSampler`), `DvdImageSolver/Solver/FastDvdImageFileWriter.cs` (`.iso.json` metadata), `DvdImageSolver/Solver/ImageTargetMapper.cs`, `DvdImageSolver/IsoImageWriter.cs` (`TryMarkSparse`) |
| `dis_classic/dotnet_random.py` | behaviour of .NET's seeded `System.Random` (`Net5CompatSeedImpl` / `CompatPrng`, MIT-licensed .NET runtime), which DIS uses for the filler bytes; written from the published algorithm |
| `dis_classic/preview.py` | `DiscImageStudio.Dvd/DvdTonePreview.cs`, `DvdImageSolver/Solver/CalibrationPreviewRenderer.cs` (`simulated.png`); `target.png` / `layout.png` are new |
| `dis_classic/compose.py` | `DiscImageStudio.App/Services/DesignComposer.cs`, `DiscImageStudio.App/ViewModels/DesignLayerViewModel.cs` (canvas size, contain/cover fit); resampling uses Pillow instead of WPF |
| `dis_classic/dither.py` | `DiscImageStudio.Imaging/GrayscaleDither.cs`, `DiscImageStudio.Imaging/FourLevelDither.cs` (not used by the DVD path; kept for DIS's dither test vectors and a later CD port) |
| `dis_classic/numerics.py`, `dis_classic/parallel.py` | new (numerical-consistency check, multi-process writer) |
| `classic_worker.py` | new (job/describe/preview front end); parameter names, defaults, ranges and tooltips follow `DiscImageStudio.App` (`Localization/Catalogs/Xaml.json`, `Controls/TonePanel.xaml`, `Controls/DvdReadCompatibilityToggle.xaml`, `Views/DesignView.xaml`, `ViewModels/*`) and `DiscImageStudio.Dvd/DvdDiscPreset.cs` |
| `tests/scalar_reference.py` | scalar transcription of the C# paths above, used as a test oracle |
| `tests/test_classic.py` | new; the dither and tone vectors come from DIS's `tests/DiscImageStudio.ArchitectureTests/*DitherTests.cs` and tone tests |

DIS's own notices (`LICENSE`, `LICENSE-NOTICE.md`, `THIRD-PARTY-NOTICES.txt`) apply to the upstream code.
