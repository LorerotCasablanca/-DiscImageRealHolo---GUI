# Mixed: several effects on one DVD-R

Use **Mixed** for one image, not successive burns. Choose the calibration of the actual blank DVD-R. It must allow the entire disc and have no radial twist. Allow at least 10 GB plus space for the holograms and source images.

1. In **Hologram**, choose a **Patch**, set its position and size, then **Add to disc**. Repeat for each hologram. **Mixed** follows the saved list, not the draft. Whole-disc windows and the Classic layers inside the scene editor are separate workflows.
2. In **Lenticular**, use **Make views...** on a model, scene, video or GIF. Try 32 views. Press **Add to Mixed disc**. The list of inputs is now one independent picture. Go back to Lenticular and **Clear inputs** for another animation, stereo pair or flip. A video shows motion, not necessarily depth.
3. Use **Color** or **Classic** the same way. Classic adds one row per photo; use the same tone controls for all Classic photos. Keep the original files and generated frames where they are.
4. In **Mixed**, select a picture. Drag it, resize it from a corner, or pick **Move to...** for a clock position. This moves the centre without rotating the image. Ctrl+Z / Ctrl+Y undo and redo. To change a picture, prepare new inputs in its original mode, switch back to Mixed without adding another copy, select the row and press **Replace**. This keeps the centre, angle and width. **Remove** removes the row, not the files. **Include saved holograms** can be turned off for a pictures-only DVD.
5. Keep the complete recording rectangles inside the green ring and apart, even the empty corners around a rotated picture. Priority only applies between holograms. **Preview mixed disc** checks actual patch frames, including a guard around pictures. **Mixed layout** shows positions and first frames, **Target** shows hologram targets, and **Simulated result** shows DDS eye pairs, not a simulation of the entire disc under one lamp.
6. Give the job a new name. **Compute** in **Mixed** makes the combined image. Computing in a source mode only makes that mode. In **Burning/Printing**, check **Layout**, **Verify image** and **Preflight** before deciding whether to burn.

Mixed photo rendering uses the NVIDIA GPU when CUDA is available and enough graphics memory is free.
Otherwise it uses CPU threads, with the worker count and batch size adjusted to available memory and
processor count. Both produce byte-identical images: the few GPU samples that last-bit rounding could
change are recomputed on the CPU. The progress line shows the renderer, for example
*Writing photos and patch (GPU)* or *Writing the disc image (GPU)*. The environment variable `DDSTUDIO_GPU=0`, which also turns off the
other optional GPU paths, forces the CPU.

## How to look

Clock positions are seen from the recorded side. Try an upright multi-view at 12 with a small white light to the right, an upright flip at 3 and an animation at 9 with light above. Tilt gently for the side pictures. For each hologram, rotate that patch to 12 and use its own designed lamp and distance. A small red LED is useful for testing relief. Placement and checksums cannot guarantee optical separation or brightness on the physical disc.
