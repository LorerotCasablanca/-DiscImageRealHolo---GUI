# DDS picture engine

Source: [Disc Diffraction Studio](https://github.com/Neo-626/DiscDiffractStudio), revision `d17a172`,
GPL-3.0-or-later. `data/` contains the EFMPlus tables and precomputed string carriers from that revision.
The GUI worker calls its project validation, optical preview and native export, with one calibrated object.

Changes to the copy: English UI-facing messages and comments, English-only language shim, lazy 3D model
imports, and an external writable `DDS_STRINGS_CACHE` for newly synthesized carriers. The desktop/server,
burn backend, depth/cutout modules and 3D pipeline are not part of this picture engine. The omitted model
effect raises an error, and the worker only admits the documented presets. Holograms run in a separate worker
using a different `dvdgrating` snapshot; do not merge the two packages on the Python import path.
