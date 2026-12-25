# Provenance and licence

This folder is licensed under the GNU General Public License v3.0 or later (`LICENSE`), because it contains
code copied from GPL-3.0-or-later projects.

## Copied unchanged from Disc Diffraction Studio

<https://github.com/Neo-626/DiscDiffractStudio>, commit `adef045fd0cb4b9dff7ffdeea58ddd0bc8aab8c1` (2026-11-28),
GPL-3.0-or-later:

| File | Contents |
|---|---|
| `dvdgrating/__init__.py` | channel constants (T = 133.3 nm, 1488-bit sync frames) |
| `dvdgrating/tables.py`, `data/efmplus_tables.json` | EFMPlus tables of ECMA-267 Annex G (values from DiscImageStudio) |
| `dvdgrating/efmplus.py` | EFMPlus modulator with DSV control (port of DiscImageStudio's encoder) |
| `dvdgrating/dvd_chain.py` | data frame, EDC, scrambler, RS-PC ECC block, interleaving |
| `dvdgrating/geometry.py` | spiral geometry and DiscImageStudio calibration presets / `.discproj` reader |
| `dvdgrating/holo/pieces.py` | sync frames crossing a box, turn by turn |
| `dvdgrating/holo/po.py` | PO parity steering (GF(256) solve) |

## Copied from Disc Diffraction Studio and changed here

Same repository and commit, GPL-3.0-or-later:

| File | Contents | Changes |
|---|---|---|
| `scripts/burn_iso.ps1` | IMAPI2 burner (as DiscImageStudio 1.4.0) | 2026-11-30: `-Media`: besides a blank DVD-R it takes a DVD-RW or a DVD+RW; `-Overwrite` / `-FullErase`: a used rewritable disc is erased (`MsftDiscFormat2Erase`) or written over (`ForceOverwrite`); the disc is queried again after an erase. For a DVD-R the IMAPI2 calls and settings are the same |
| `dvdgrating/holo/rows.py` | row plan of the PO parity steering | 2026-12-25: `plan` reuses the 0.2 mm mask for `near` (`DARK_MARGIN_MM` equals the second `RESERVE_MM`) instead of computing it twice; the plan is the same |
| `dvdgrating/holo/channel.py` | FastEfm, frame layout | 2026-12-25: encode a frame in one CUDA lane; use the existing 16-level tables and word parity on the CPU |
| `dvdgrating/holo/cprime.py` | safe-byte tables, Viterbi search and lit decision | 2026-12-25: accept the field kernel's frame geometry and count the lit samples of each byte with an integer sum |

Disc Diffraction Studio itself builds on DiscImageStudio (<https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio>,
GPL-3.0-or-later): EFMPlus tables, the DSV strategy and the calibration format come from there.

## Written for this project

`realholo/` (point-cloud engine, wire engine, kernels, ECC chain on the GPU, eye simulation, target fitting, image
writer, report, media, calibration choice, scene targets, binary SGD), `scripts/make_cube_hologram.py`,
`scripts/simulate_eye.py`, `scripts/verify_iso.py`, `scripts/write_key.py`, `scripts/burn_wizard.ps1`,
`scripts/media_id.ps1`, `scripts/calibration.ps1`, `scripts/discprobe_calibration.py`,
`scripts/wireframe_amplitude_check.py`, `data/calibrations.json`, `tests/`.

`realholo/scene.py` and `realholo/sgd.py` port the author's own Binary Path Tracing / HoloPathTracer code: the
coherent segment and the incoherent amplitude of `binpath/tracer.py` (Mitsuba 3, BSD-3-Clause, is only called), and
the straight-through binary SGD, closed-form scale and sequential compensation of `binpath/binarize.py`,
`binpath/recon.py` and `binpath/sequential.py`, rewritten for the disc (the EFMPlus Viterbi search as the
binarisation, CuPy instead of PyTorch).

`scripts/discprobe_calibration.py` runs with the Python of disc-probe (HoloStudio3D, by Ashley-QwQ,
<https://github.com/Ashley-QwQ/disc-probe>, GPL-3.0-or-later) and calls its modules where they are installed
(`guide` to judge and identify geo results, `disexport` to convert them, `tools/geo_polyfit.py` for the
varying-pitch correction). None of its code is copied here.

The line primitive of `realholo/wire.py` and the test of `scripts/wireframe_amplitude_check.py` follow
M. Astarita, A. Bassi, P. Pozzi, "Wireframe holography as a method for augmented reality projections",
Opt. Express 33(14), 30162 (2025), and the authors' wireframe code (line sets as input, one lens per line, weighted
Gerchberg-Saxton over the lines). No code of theirs is copied: on a disc the lens survives only along the track,
one zone plate per sync frame, and the weights become shares of lit turns (see the module's text).
The eye model and the binary-hologram reasoning follow the HoloPathTracer notes (`ch06_binary_amplitude`).
