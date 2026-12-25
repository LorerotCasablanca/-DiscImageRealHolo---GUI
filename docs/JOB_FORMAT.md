# Job files and worker protocol

This document defines what the **Computation** workspace produces and what the **Burning/Printing**
workspace accepts. An arbitrary picture or ISO is never burnable on its own: the burner needs the
calibration, the media and the checksum the image was computed for, and those live in the sidecar.

## 1. Files of a computed job

A job is written into one output folder:

| File | Required | Content |
|---|---|---|
| `<name>.iso` | yes | Raw user data written from LBA 0 in one session (DVD-R, disc-at-once): `image_sectors` sectors of 2048 bytes (the whole disc, `geometry.total_sectors`, unless the sidecar says otherwise). |
| `<name>.iso.json` | yes | The sidecar (UTF-8 JSON, described below). It is written **last**, after the image has been verified, so its presence means "finished". |
| `<name>.previews/*.png` | no | Previews referenced from `previews` in the sidecar. |
| anything else | no | Engine reports (`design.json`, `gs_history.json`, `setup.png`, `VIEWING_KEY.md`, ...). The burner ignores them. |

Workers write the image under a temporary name (for example `<name>.iso.part`) and rename it only when it is complete.
A cancelled or killed worker therefore never leaves a sidecar next to a partial image.

## 2. The sidecar

```jsonc
{
  "app_job": {
    "format": "discimagerealholo-job",  // fixed
    "version": 1,                        // this document
    "mode": "hologram",                  // hologram | classic | lenticular | color | mixed
    "effect": "window",                  // mode-specific sub-type, e.g. stereo, bw_animation, color_flip, patch, window
    "engine": "realholo",                // realholo | dds | classic
    "engine_version": "...",             // free text (commit, version)
    "created": "2026-12-03T10:00:00+01:00",
    "name": "my job"
  },
  "media": "dvd-r",                      // dvd-r | cd-r (absent in legacy files: dvd-r)
  "media_ids": ["MCC 03RG20"],           // disc manufacturer IDs the calibration belongs to ([] = not tied to a disc)
  "calibration": "verbatim-dvd-r-azo-43533",
  "geometry": {
    "id": "verbatim-dvd-r-azo-43533",
    "inner_mm": 23.99146, "outer_mm": 57.96489, "total_sectors": 2297888,
    "channel_bit_nm": 133.3,
    "pitch_linear": 0.0, "pitch_quadratic": 0.0, "pitch_cubic": 0.0,
    "psn_offset": 196608, "twist_deg_per_mm": 0.0
  },
  "size_bytes": 4706074624,              // = image_sectors * 2048
  "image_sectors": 2297888,              // optional; default geometry.total_sectors. Holograms that end before the
                                         // outer edge write fewer sectors (whole ECC blocks of 16); LBA 0 stays at
                                         // the inner radius, so positions on the disc do not change
  "sha256": "<64 hex digits of the .iso>",
  "previews": {                          // paths relative to the sidecar's folder
    "layout": "my job.previews/layout.png",
    "target": "my job.previews/target.png",
    "simulated": "my job.previews/simulated.png"
  },
  "placement": { },                      // mode-specific: where the content sits on the disc (mm, degrees)
  "parameters": { }                      // mode-specific: the settings that produced the image
}
```

Field rules:

- `sha256` is required for burning. Engine trial runs write `trial_sha256` instead; they are shown but never burnable.
- `geometry` uses millimetres. Positions on the disc (`placement`, `box_canvas_mm`) are millimetres from the centre,
  x to the right and y up, **as seen from the data (recorded) side**, the side the images and holograms are viewed
  from (the convention of Disc Diffraction Studio's `dvdgrating` and of `realholo`). Angles are degrees, clockwise
  from 12 o'clock on that view, unless a mode documents otherwise in `placement`.
- `media_ids` can be a string (legacy) or a list.
- Hologram sidecars may include extra engine fields (`design`, `gs_history`, `method`, `optimizer`, `u_band`,
  `depth_mm`, `po_steering`, `kind`, `target_text`, ...). Readers ignore fields they do not know. `optimizer` is
  `wgs`, `sgd` or `mpgs` (the experimental multi-plane Gerchberg-Saxton); an `mpgs` sidecar also has `multiplane`
  (`layers`, `depth_mm` of every layer, `points` per layer, sweep `order`), and its `gs_history` records carry the
  per-layer figures (`layers`, `cv_layers`, `next_layer`).
- The scene editor's Classic background with one hologram is a `hologram` / `patch` job. `parameters.classic_mix` holds `priority` and an ordered
  `photos` list (`file`, `x_mm`, `y_mm`, `width_mm`, `height_mm`, `rotation_deg`; last photo on top).
  `reserved_box_mm` is `[x_min, x_max, y_min, y_max]` in the same disc coordinates. Photo textures are sampled
  on the **hologram's** spiral outside that box, before inserting the hologram frames and solving PO parity.
  Necessary parity rows in shared ECC blocks may introduce fine marks outside the patch. The SHA-256 covers
  the final combined bytes. The burner does not need the original photos or models.
- Mixed exports can include `previews.preview`, a combined geometric view in `<name>.previews/preview.png`.
  This optional PNG can travel with the ISO and sidecar without the sources. Older jobs can rebuild the view
  from the exported `previews.layout` and the original photo files without changing the ISO or sidecar.
- A patch hologram written away from 12 o'clock has `design.angle_deg` (degrees clockwise from 12 o'clock).
  Its `design.center_mm` and `box_canvas_mm` stay in the patch's own frame, as if it were at 12 o'clock. Turn
  them clockwise by `angle_deg` for disc coordinates; `placement` carries `angle_deg` and `clock`, too.
- **Several holograms on one disc** are still one `hologram` / `patch` job with one ISO and SHA-256. The sidecar
  has `target_kind: "multi"` and a `patches` list, one entry per hologram in writing order. Each entry has
  `label`, `angle_deg`, `clock` (for example `"4:30"`), `folder`, `design`, `box_canvas_mm` (its own frame),
  `patch_lba`, `frames` and that hologram's engine fields. `folder` is relative to the sidecar's folder:
  `<name>.holograms/NN` holds that hologram's `patch.json` and reports. The top-level `patch_lba` spans every
  patch, and `frames`, `points` and `pairs` are totals. `placement.holograms` and `parameters.holograms` hold
  the panel's settings for each hologram. `parameters.hologram_priority` defaults to `false` (reject overlap).
  When `true`, the first patch claiming a sync frame keeps it; subsequent patches exclude it before pairing
  points or wires with frames. Each patch's `frames` counts retained frames and `clipped_frames` counts
  those lost to earlier patches. The saved `frames.npy` arrays are disjoint. Keep them with `patch.json`:
  the simulator uses the retained frame numbers for clipped patches.
- **Mixed** jobs (`app_job.mode: "mixed"`) have a full DVD-R image. The patch worker request adds `pictures`
  (each picture's mode, effect, ordered inputs, optional input transforms, placement and parameters) to an
  optional `patches` list. DDS prepares its objects together in a separate process. Classic photos share
  a tone profile. `placement.pictures`, `parameters.pictures` and `picture_boxes_mm` follow input order.
  The writer reserves whole frames around these boxes, including a guard margin; neither patches nor parity
  adjustments can use these data frames. `picture_sha256` covers their payload bytes in disc order before
  inserting patches. A single read of the final ISO after parity steering checks these bytes against
  `picture_sha256` and computes `sha256` over the entire image. Only this final image has a burnable
  sidecar. `previews.layout` is geometric; `previews.simulated` shows the DDS eyes only.

**Legacy files.** Sidecars written by the command-line hologram engine before this format have no `app_job`. A sidecar
whose `kind` starts with `realholo` is read as `mode = hologram`, `engine = realholo`; a missing `media` means `dvd-r`;
their `sectors` field is read as `image_sectors`.

## 3. Burn validation

| Check | Result if it fails |
|---|---|
| Sidecar present and readable | **block** |
| `sha256` present (not a trial run) | **block** |
| Image size = `image_sectors` x 2048 = `size_bytes`, a whole number of ECC blocks, at most `total_sectors` | **block** |
| SHA-256 of the image = `sha256` | **block** |
| Exactly one recorder selected, and it answers | **block** |
| Media inserted, of the sidecar's `media` type | **block** |
| Media blank (DVD-R / CD-R are write-once) | **block** |
| Disc MID in `media_ids` | **block** if `media_ids` lists codes and the MID differs. **Warn** if `media_ids` is empty or the MID cannot be read |
| Calibration proven with this burner | **warn** |
| Write speed offered by the drive for this disc | **block** (choose another speed) |

Before writing, the user types a confirmation. Cancelling during the write ruins the disc.

## 4. Worker protocol

Computation runs in a separate process: `python <script> ...` from source, or `DiscImageRealHolo.exe --worker <script> ...`
in the packaged application. Workers:

- write UTF-8 to stdout, one line per message, flushing every line;
- report progress with `@progress <fraction 0..1> <short text>` lines; for example `@progress 0.42 Writing sectors`;
- report the outcome with one final `@result <json>` line, for example
  `@result {"iso": "...", "sidecar": "...", "previews": {...}}`;
- report a failure meant for the user with `@error <message>` and exit with a non-zero code;
- treat every other line as log text.

To cancel, the GUI ends the whole process tree. If a worker supports "finish now" (keep the best result so far), it takes
`--stop-file <path>` and finishes cleanly when that file appears.

## 5. Picture requests and CD exception

The picture panels write `<name>.request.json`. It carries `name`, `output_dir`, `mode`, `effect`, an ordered
`inputs` array of absolute paths, `geometry`, `calibration`, `media`, `media_ids`, `placement` and `parameters`.
Run the matching worker with `--job <request>` to compute, or add `--preview` for preview only. The Classic DVD
worker documents its parameter ranges via `--describe`; DDS also supports `--describe` and `--validate`.
DDS placement uses `x_mm`, `y_mm`, `width_mm`, `height_mm`, `rotation_deg`; parameters include `cell_mm`,
`turn_deg` and `tilt_deg` (last two are preview-only). It rejects profiles requiring radial twist or a shortened
recordable area rather than silently ignoring them. Classic placement uses `fit`, `scale`, offsets and rotation.
In Classic, Lenticular, Color and Mixed, pictures can extend past the writable ring without being resized.
Only the visible portion within the ring is written. Mixed still checks for conflicting recording areas.
For Classic, `placement.layers` is used for collages and can also replace the transform for a single picture. It contains one entry per
`inputs` path, in the same order (last on top). Each entry provides `x_mm`, `y_mm`, `width_mm` and
`rotation_deg`; height follows the original aspect ratio. An entry may also set the booleans `flip_h` and
`flip_v` (default false) to mirror the picture about its own axes before it is rotated. The worker composites the first frame of each
source with transparency in disc coordinates before DVD or CD encoding. A layer may extend beyond the disc:
only the part inside the written annulus is recorded, without changing the placement or scale. The sidecar
retains the order and placements; burning the ISO does not need the original pictures.

The hologram panel's request for `engine/scripts/holo_job.py --request <file>` carries `engine`, `out`, `name`,
`preview`, `passes`, `calibration`, the engine's `args`, `app_job`, `placement` and `parameters`. For several
holograms on one disc it has `engine: "patch"` and a `patches` list instead of `args`. Each entry holds `id`,
`label`, `angle_deg`, `args` (that hologram's engine options) and `passes`. The worker computes every patch into
`<out>/<name>.holograms/NN` and then writes one ISO. With `preview: true` it only builds them, and its result has
`patches` (each with `box_canvas_mm`, `fitted`, `design` and `in_band`) and `overlaps`, a list of messages.
Each patch reports `frame_count` before clipping and `shared`, a map from earlier 1-based row numbers
(JSON string keys) to conflicting frame counts. A frame shared by three or more rows is counted against
its first owner only. In priority mode, `covered: true` means no frames or no visible target pairs would
remain; the preview reports it but computation rejects it. The GUI checks an unverified multi-patch layout
with a preview request before starting optimisation.

A Classic CD-R sidecar must also declare `"cd_format": "mode1-2048"`. For CD only, alignment is **one
2048-byte data sector**, not a 16-sector DVD ECC block. CD geometry includes `linear_velocity_mm_s` and an
optional `usable_sectors`; `dis` preserves the upstream generator's filesystem/drawing extents. A WAV,
raw 2352-byte image, or isolated DIS sidecar is not interchangeable with this format.
