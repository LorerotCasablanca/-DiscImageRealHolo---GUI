# Which tab should I use?

**Short version:** use **Layout on the disc** for *where*, **Target** for *what you asked for*, and **Simulated result** for *what the model predicts*. Opening a tab does not start a computation or write a disc.

## Layout on the disc: will it fit?

This is the recorded side, with the hub at the centre and 12 o'clock at the top. The dashed circles mark the writable ring. In picture modes, drag the artwork to move it, a corner to resize it and the blue handle to rotate it. In Classic, hover over the preview for the shortcuts (Ctrl-click, Shift rails, arrow keys, undo) and right-click a picture for more tools.

**Example:** if a face in your collage crosses the centre hole, move that layer outward or shrink it. Raising brightness cannot recover an area that is not written.

## 3D scene: where are my models?

Available for 3D scene hologram effects. Arrange the meshes relative to the disc and the eye. Use **Viewer** for the front and **Side** for depth. For controls and a practice scene, open **Tutorial: 3D models** above **Add models...**.

**Watch out:** zooming the camera does not enlarge the object. Edit **Size** instead.

## Target: is the input correct?

In picture modes, select a row to inspect a scaled preview. The worker reads the original files for export. For a hologram, use **Preview target** to generate the intended views or target map.

**Example:** in a stereo pair, select the first row and confirm it is the left-eye photo. If it is the right-eye photo, reorder the list rather than rotating the disc.

## Set-up: how are the lamp, disc and eyes arranged?

This hologram tab shows the engine's set-up drawing when the chosen effect provides one. Start with **Preview target** on a patch. Read the lamp direction and viewer position together; a whole-disc window preview may supply a target map without a set-up drawing.

**Do not** treat the diagram as a live measurement, a calibration or a reason to look into a laser or its reflection.

## Simulated result: what might I see?

For pictures, press **Preview result**. For holograms, compute first: leave automatic simulation enabled, or use **Simulate result...** with a completed job. Left/right images are predicted views, not two designs to print.

The simulator shares each batch of encoded frames across eye positions and wavelengths. For whole-disc simulations, progress covers all eyes together. Each eye's `seconds` in the report is the shared rendering time, not a separate duration to add to the others.

**Example:** a cube can look sharp in **Target** yet dim in **Simulated result**. Check the light settings and viewing position before increasing the iteration count. After editing a design, generate a fresh result; an older job does not change.

## Log: what happened?

Open **Log** for worker messages, warnings and errors. Start with the failed stage and its error message. Use **Save log...** before **Clear** if you need help diagnosing it.

**Do not burn based on a preview or a “Finished” message alone.** In **Burning/Printing**, verify the ISO with its matching `.iso.json`, then preflight the recorder and blank media. Do not ignore a blocked check or disconnect the drive while writing.
