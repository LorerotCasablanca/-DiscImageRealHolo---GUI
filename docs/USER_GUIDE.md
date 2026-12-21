# User guide

For an offline walkthrough, click **Tutorial** under **2 · Output mode**:
[Hologram](tutorials/hologram.md), [Classic](tutorials/classic.md), [Lenticular](tutorials/lenticular.md)
[Color](tutorials/color.md) and [Mixed](tutorials/mixed.md).

Use [Tutorial: 3D models](tutorials/3d-models.md) above **Add models...** to practise editing a scene.
Use [Tutorial: preview tabs](tutorials/preview-tabs.md) below the preview on the right to
choose the right view and understand what it can (and cannot) tell you.

## Put Classic photos and a hologram on one DVD-R

Choose **Hologram > Patch: 3D scene (path tracing)**. Drop models and photos in **3D scene**.
Drag only the item selected in the lists on the right, even through overlaps. Drag a photo corner to
resize or the blue dot to rotate. Photos appear in colour but Classic records grey tones.

All models share one patch. **Drag tool > Move patch** moves its centre along the 12 o'clock radius.
With **Largest that fits**, the dashed estimate follows the model boxes; **Preview target** measures
the recording area. Both views mark overlaps in red, including transparent borders of rotated photos.
Move photos clear or enable **Give hologram priority** for a reversible cutout.
**Compute** creates one ISO and sidecar. Allow space for a full DVD up to the calibrated sector limit.
Whole-disc window holograms, CD media and radial-twist corrections are not supported for mixed jobs.
See the [photo frame exercise](tutorials/3d-models.md).

In **Burning/Printing**, open a mixed job and select **Preview** beside **Layout** and **Target**.
It shows the hologram in red and the grayscale photos on the same disc, clipped around the reserved
patch. It illustrates the composition, not the reflected light or the 3D effect. New jobs save this
preview alongside the ISO. For older jobs, the tab can rebuild it from the exported Layout image and
the current source photos. Missing source files prevent that preview, not burning.

## Compute a picture

1. In **Computation**, select the mode and choose **From the disc in the drive** or **Choose**.
   The latter works without a drive. Select the medium before the profile. A nominal preset is not a
   measurement of your disc. For example, nominal CD-80 and measured Verbatim CD-R are distinct choices.
2. Add images with **Add images...**, or drop image files from File Explorer onto the input list.
   In Classic, add as many pictures as you want to place in the same disc design. Select a row or click a
   photo on the disc to edit that photo only. Last row is on top; drag rows to change overlap. **Arrange
   around ring** resets the collage to evenly spaced positions, and **Distribute radially uniformly** does
   the same with every picture's bottom turned toward the hub. With two or more pictures selected, both act
   on the selection only. Adding a file keeps previous edits.
   For a sequence, drag the rows into viewing order; select a row to inspect that input.
   Drag the image on the disc to move it, drag a corner to resize it with the opposite corner fixed, or drag
   the round blue handle above it to rotate it. Scrolling scales it; Shift + scroll rotates it.
   Classic editing works like a slide editor: Ctrl + click on the disc (or Shift/Ctrl + click in the list)
   selects several pictures, and a group moves, nudges and flips together. Hold Shift while dragging to
   keep the move on a horizontal or vertical rail. The arrow keys nudge by 0.2 mm (Shift 2 mm, Ctrl 0.05 mm).
   While the rotation handle is held, guide lines mark 0, 45, 90 ... degrees and the angle snaps to them
   (Shift snaps every 15 degrees, Alt turns snapping off). Resizing from a corner snaps to the edges of
   neighbouring pictures and shows a pink guide line. Right-click a picture for the layer order, flips,
   90 degree turns, Centre on disc, Fit to ring, Duplicate (Ctrl + D) and Delete. Ctrl + Z undoes and
   Ctrl + Y (or Ctrl + Shift + Z) redoes the last edits; Ctrl + A selects every picture.
   The numerical fields use millimetres from the hub, X right, Y up, clockwise rotation, viewed from the
   recorded side. The dashed circles show the calibrated writing ring. Content over the hole is not printed.
3. Use **Preview result** before computing. Choosing a different image, placement or setting invalidates the
   previous picture simulation. A preview never writes a disc. Select a writable output folder with room for
   the full image and any staging data. Typical DVD images are about 4.7 GB; choose NTFS or exFAT, not FAT32.
4. Choose **Compute**. The worker runs outside the GUI. Cancelling it stops the process tree; an interrupted
   job may leave staging files, **not** a completed ISO/sidecar pair. You can remove those files after exit.

| Mode | Inputs and output | What the preview predicts |
|---|---|---|
| Classic | One picture or an editable layered collage; color becomes luminance. Adjust dithering, brightness and sRGB linearization for the whole design. DVD-R or CD-R. | DIS tone texture on DVD or DIS cooked Mode 1 picture on CD. Dye color and drive performance are not modeled. |
| Lenticular | DVD-R: stereo (left first), flip or **Make views...** (2-255 grayscale views from 3D, GIF or video). | DDS simulates both eyes side by side; turn/tilt only change the preview. |
| Color | 1-6 color frames or a two-image color flip under white light. DVD-R only. | DDS diffracted color at the chosen pose, not the colors of ink on a printed label. Cell size controls spatial sampling. |
| Hologram | Cube pair, wire drawing, or path-traced 3D scene. DVD-R only; NVIDIA required. | Target views illustrate the intended geometry. **Simulate result** predicts what the eyes see from computed data at the design pose. It is not a photograph or a physical validation. |

Start DDS stereo or [multi-view](tutorials/multiview.md) at 12 o'clock, flips at 3. DDS rejects incompatible
orientations. Use **Add to Mixed disc** for each effect, **Hologram > Add to disc** for each patch,
then **Mixed > Preview mixed disc > Compute** for one DVD-R. No single-photo depth inference.
On CD the writer uses 2048-byte cooked Mode 1 sectors, not DVD EFMPlus, raw CD sectors or an audio WAV.
Only picture data is drawn; the generator preserves its ISO9660 filesystem extents.

## Hologram controls

- **Patch**: set size, radius, wavelength and viewing geometry, or fit footprint and lamp angle automatically.
  Use **Depth placement** for relief (negative depths). A whole-disc **window** uses its own geometry.
- For [several holograms on one DVD](tutorials/hologram.md#several-holograms-on-one-dvd), choose **Position
  on the disc** and **Add to disc** for each patch. Drag yellow corners to resize, try **Auto-fit without
  overlap** or set list priority.
- For scenes, the live editor accepts independent OBJ, PLY, STL and GLB meshes. Select a model to translate,
  rotate, scale or remove it. Work in millimetres: editor X points right, Y behind the disc and Z up. The eye is
  at `(0, -eye_distance, 0)`. Under **Selected model → Texture**, keep the imported diffuse maps, choose a
  PNG/JPEG for this model only, or use a solid colour. With no UVs, an external image uses a planar projection.
  Both the editor and the exported scene use these maps; the selected hologram colour channel sets brightness.
  Editor appearance is not an optical simulation. Other material properties, transparency and animation are not imported.
  Supply a compatible Mitsuba scene file directly when you need its authored optical materials.
- Point/wire **3D weighted GS** and the **experimental depth-layer GS** are distinct. The latter groups points
  into slabs without flattening their depths. Each pass projects the entire target onto writable frames, measures
  all points and updates one layer, sweeping near-to-far then far-to-near. More layers mean fewer updates per
  layer for the same budget. It is not a grid-based FFT propagation method or a proven quality improvement.
  The GUI defaults to at most 1,000 updates; fewer are allowed. Early stopping is based on improvement, not an
  assurance of image quality. There is also an initial random-superposition pass, so 1,000 updates appear as
  at most 1,001 passes. Early stopping may end the computation sooner. Patch GS progress reports frames within
  each pass; the time depends on the frame count, target and GPU. The first pass may include kernel compilation.
  **Finish now** waits for the current pass, then writes and checks the result: it is not an immediate abort.
  GS wires retains the completed pass; point GS retains its best measured pass. Export and simulation take
  additional time. **Cancel** aborts the active task; cancelling a simulation does not delete the completed ISO.
- **Simulate the result automatically after computing** (default) runs after Compute or Finish now.
  Simulation can take minutes per hologram. Cancel it without losing the ISO.
- Number fields and drop-down lists ignore the mouse wheel, which scrolls the settings instead. Click a field
  and type, or use its arrows.
- Path-traced settings control sampling, lighting and viewing geometry. Simulating stereo views after export
  costs additional compute time. Never look into a laser beam or its mirror-like reflection from a disc.

## Burn an existing result

Copy the ISO **and its matching `.iso.json`** together. Keep relative preview paths if you want the pictures
in the Burn workspace. Open either file there; the target images and the computation engine are not needed.
Verify the image hash, refresh the chosen recorder, check its medium and capacity, and run the read-only
preflight. Burning is a separate, explicit action with typed confirmation. A mismatch or failed preflight
blocks writing. Do not change the disc after preflight. Never disconnect a recorder or power down during
writing. Successful IMAPI completion means only that the drive accepted the data, not that the image is visible.
The progress bar includes closing and verification, so 100% of sectors in the log does not mean the burn
succeeded. If the burn fails, the outcome shows the last reported IMAPI2 phase and the Windows error code
when available.

Only blank **DVD-R** (all modes) and **CD-R** (Classic Mode 1 only) are accepted in the GUI. Rewritable,
audio, raw CD, Blu-ray and label-etching operations are not supported. An unresponsive USB drive, a drive that
does not report usable speeds, or denied hardware access cannot be fixed by recomputing. Reconnect the drive
and refresh. If the recorder scan fails, note the Windows error or the step that timed out; a failed scan
does not mean the drive is missing or the disc is incompatible. If the media code is unknown, identify the
pack and select its measured profile manually.

## Calibrations and portability

Use **Calibrations** to import DiscImageStudio presets/projects or existing disc-probe JSON; the app does not
run disc-probe. Duplicate a bundled profile before editing. A manufacturer code (MID) plus recorder can suggest
a profile but does not identify a production lot. No CD ATIP-to-preset match is assumed. The user's calibration
table and logs are stored under `%LOCALAPPDATA%\DiscImageRealHolo`; jobs go in the chosen output folder.
Moving the ZIP does not move preferences or jobs.

In the Studio layout, the top tabs switch between **Computation**, **Burning/Printing** and **Calibrations**.
A step bar at the top ticks what is done and says what to do next; click a step to see where. F1 lists the
shortcuts. In Computation, scroll the settings on the left; drag the divider to give the disc preview more
room. The **4–5 · Check and compute** bar stays below both columns: set the folder and job name, then choose
**Preview result** (**Preview target** for holograms) or **Compute**. Progress estimates time left once
enough reports arrive. **Cancel** stops the task; **Finish now** is optional. Compute never burns a disc.

## Optional: help chat and image generator

Two side panels are optional. They are **not included** in the app: the models are several gigabytes, so you
install them yourself. Without them everything else works as before, and opening a panel shows a window with
the same steps as below. Open the panels from the **View** menu (**Help chat**, Ctrl+Shift+H; **Image
generator**, Ctrl+Shift+I) or with the purple **AI: Help chat** and **AI: Image generator** buttons at the top
right of the window. Drag a panel's title bar to
move or float it, drag its edge to resize it, and use its close button to hide it. Both run on this computer;
nothing is sent over the internet except the one-time downloads below.

**Help chat.** Answers questions about the app in English or Italian, using this guide. It needs
[Ollama](https://ollama.com/download) and a chat model. After installing Ollama, run in PowerShell:

```
ollama pull qwen3.5:4b
```

qwen3.5:4b (3.3 GB) is the recommended model. llama3.1:8b is acceptable. The old llama3 often answers in the
wrong language and wrongly says the guide does not cover something, so avoid it. If Ollama is installed but not
running, press **Start Ollama** in the panel. Answers can still be wrong: check important steps in this guide.
Recent chats appear in the list and can be clicked to reopen. Unpinned chats stay available until the application
closes. Select a chat and click the pin icon to keep it between launches; pinned conversations are stored locally
in `%LOCALAPPDATA%\DiscImageRealHolo\assistant.json`. **New chat** starts a separate conversation without
deleting the old one. The model is unloaded from the GPU when a computation starts.

**Image generator.** Makes pictures from an English description with the FLUX.2 klein 4B model running on
stable-diffusion.cpp. (Ollama cannot generate images on Windows.) It needs a program and three model files,
about 5 GB in total: the FLUX.2 klein picture model, the Qwen3-4B text encoder that reads the description (it is
part of the image generator, not the chat model), and the FLUX.2 VAE that turns the result into pixels. Run in PowerShell:

```
$d = "$env:LOCALAPPDATA\DiscImageRealHolo\imagegen"
New-Item -ItemType Directory -Force "$d\bin", "$d\models" | Out-Null
curl.exe -L --fail -o "$d\sd.zip" https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1247-bb5af6a/sd-master-bb5af6a-bin-win-vulkan-x64.zip
Expand-Archive "$d\sd.zip" "$d\bin" -Force
Remove-Item "$d\sd.zip"
curl.exe -L --fail -C - -o "$d\models\flux-2-klein-4b-Q4_0.gguf" https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf
curl.exe -L --fail -C - -o "$d\models\Qwen3-4B-Q4_K_M.gguf" https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
curl.exe -L --fail -C - -o "$d\models\flux2-vae.safetensors" https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors
```

A 512 x 512 picture takes about 10 to 30 seconds on a 6 GB graphics card. Pictures are saved in
`%LOCALAPPDATA%\DiscImageRealHolo\generated`; **Use in Computation** imports the picture into the selected
Computation editor without changing modes. In the built-in 3D scene with Classic photos, it adds a photo layer,
not a 3D model. If the selected mode cannot import pictures, the app tells you rather than switching to Classic.
The generator uses the same GPU as the computation, so generate pictures before
computing. Starting a computation cancels a picture that is still being made.

**Shape** makes a picture for a part of the disc instead of a plain rectangle: **Whole disc** (the ring with the
hole), a **half** (top, bottom, left or right) or a **quarter**. The panel sends FLUX a visual guide based on the
current calibration before generation. For example, **Top half** marks the hole at the bottom center and the two
top corners as areas to keep clear of subjects, with placement markers on either side of the hole. You do not
need to describe the shape in the prompt. The guide
helps with composition but the model can still put details across an edge. **Adjust framing...** shows the
original with the areas to be cut dimmed. Move or scale the picture and apply to save an adjusted PNG without
generating again. Moving or shrinking too far may leave some of the band transparent.

The saved picture is cut to the writable ring; the hole and outer corners are always transparent.
Classic and the 3D scene's Classic photo layers use that disc placement. Other picture modes import the PNG as
an input image, without the collage placement or background layering. **Fill empty spaces** skips the guide and
makes a background for the whole disc:
it is added under all the other pictures, so it shows only where nothing else is drawn. In a mixed hologram
(3D scene with Classic photos) it is added under the photos and **Give hologram priority** is turned on, so the
hologram's patch stays clear.
