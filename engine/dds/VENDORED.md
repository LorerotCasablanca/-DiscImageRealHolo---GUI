# DDS picture engine

Source: [Disc Diffraction Studio](https://github.com/Neo-626/DiscDiffractStudio), revision `d17a172`,
GPL-3.0-or-later. `data/` contains the EFMPlus tables and precomputed string carriers from that revision.
The GUI worker calls its project validation, optical preview and native export, with one calibrated object.

Changes to the copy: English UI-facing messages and comments, English-only language shim, lazy 3D model
imports, and an external writable `DDS_STRINGS_CACHE` for newly synthesized carriers. The worker also points
`viewing.PSD_FILE` at the same user folder, so the channel spectrum is computed once. The desktop/server,
burn backend, depth/cutout modules and 3D pipeline are not part of this picture engine. The omitted model
effect raises an error, and the worker only admits the documented presets. Holograms run in a separate worker
using a different `dvdgrating` snapshot; do not merge the two packages on the Python import path.

Local performance changes (2026-12-25):

- `dds_worker.py`, `dvdgrating/project.py`, `export.py`: reuse validation and the export's fresh picture
  build for simulation, before overlap masking. Share viewing tables, not white levels, across pictures.
  The private Mixed intermediate skips standalone layout, archive, preview and checksum work; the public
  export still hashes the image and records source fingerprints.
- `frames.py`, `viewing.py`, `multiview.py`, `strings.py`: reuse colour conversions and limit carrier
  lookups to the variants and stretches needed.
- `holo/channel.py`, `holo/cprime.py`, `holo/post.py`, `holo/rows.py`: look up channel levels per word,
  count lit samples as integers, batch verification and reuse equal-margin masks.
