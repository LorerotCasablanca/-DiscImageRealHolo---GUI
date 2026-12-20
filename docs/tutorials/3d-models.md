# Edit a 3D model

**First goal:** place one model behind the disc and check it from two angles. Editing the scene changes the design, not your original model file.

## 1. Import an upright model

Choose **Add models...**, or drop an OBJ, PLY, STL or GLB onto **3D scene**. Select the model in the list. If it lies on its side, check **Up axis** first: GLB usually needs **Y up**.

On import, **Texture → Model texture** uses the diffuse images supplied with the mesh (including a GLB's embedded base-colour image). If none is available, the model starts in **Solid colour**. To add or replace a texture, select just that model and choose **Texture → Choose image...**, then select a PNG or JPEG. The image follows the model's UV coordinates; where none are available, the editor projects it onto the two widest axes. This simple projection is not a custom unwrap: for a precise livery, use a model with matching UVs and artwork.

Switch back to **Model texture** to restore the original maps, or **Solid colour** to use **Colour** instead. The editor and the exported scene both use the same diffuse images. Transparency, metallic/roughness maps, animation and rig controls are not imported.

## 2. Change the model, not the camera

- **Move:** left-drag the model. Enter **Centre X** (right), **Centre Y** (up) and **Depth** (positive behind, negative in front) in mm. A whole-disc window preserves absolute depth. A **patch** fits the models together: **Depth** positions them relative to one another, **Depth placement** positions the group against the disc. Choose **Out of the disc (relief)** for a floating object.
- **Change depth:** Shift + left-drag on the model. Check the result using **Side** or **Top**.
- **Turn:** Ctrl + left-drag, or type **Yaw** (turn left/right), **Pitch** (tip up/down) or **Roll** (tilt sideways).
- **Resize:** Shift + wheel in the view changes the selected model's **Size**. Size is the longest side of its box before rotation, not its distance from the eye. With **Largest that fits**, the dashed patch estimate follows all the model boxes together. This does not set the recorded width. Use **Preview target** for the measured outline or turn off **Largest that fits** to specify **Scene width**.

Use **Ctrl+Z** to undo and **Ctrl+Y** to redo model and lighting edits, including adding or removing models. A model drag counts as one edit. Opening a saved arrangement starts a new history.

To move **only the camera**, left-drag empty space to orbit, right-drag to pan or use the wheel to zoom. **Viewer** restores the viewing direction; **Fit** brings the scene back into view without resizing the models.

## 3. Try two depths

1. Import a bunny. Set **Size = 15 mm**, **Centre X = -10 mm**, **Centre Y = 40 mm**, **Depth = 25 mm**.
2. Add another model. Set **Centre X = 10 mm**, **Centre Y = 40 mm**, **Depth = 40 mm**.
3. Click **Viewer** to check the left/right separation. Click **Side**: the second centre should be 15 mm farther behind the disc. If the objects overlap from the front, adjust **Centre X**, not the zoom.

These are practice values, not a calibration. A **patch** refits the arrangement: relative positions matter, but the final dimensions need not match the editor. A whole-disc **window** keeps true scale; the subject must be visible through the writable ring from the eye, not through the hub.

## 4. Check light and save

Start with **Ambient = 0.12** (fill light) and **Key light = 2.5** (directional light). These light the virtual models. They do **not** set the real lamp's angle or color: the hologram uses the lamp's color, and the selected scene channel becomes brightness. Check **Preview target** after changing the scene.

Use **Save arrangement...** to keep model paths, texture choices, placement and lighting. Keep the original meshes and any external texture images where the arrangement can find them. Older arrangements reopen in **Solid colour** to preserve their look. **Remove** or **Delete** removes the selected model from the arrangement only.

**Avoid:** do not move a model into the viewer's eye, ignore a clipping warning or assume that a nice editor view guarantees an optical result. Compute the job and inspect **Simulated result** before deciding whether to write a disc.

## Try it: a photo frame around a hologram

1. Select **Patch: 3D scene (path tracing)**, open **3D scene** and click **Viewer**. Drop a model and a photo from Explorer. The model goes into the hologram; the photo becomes monochrome artwork on the DVD surface.
2. Choose the photo in the right-hand list beside the models. Only the selected item moves, even if a model or another photo is in front. Photos keep their colours in the editor, not on the DVD. Drag the photo over the patch outline. Drag a yellow corner to resize around the opposite corner or the blue dot to rotate. Shift rotates in 15-degree steps; Alt disables snapping to angles or neighbouring photo edges. Right-click the selected photo or open **Photo tools...** to flip, duplicate, reorder, centre or fit it. A red fill marks overlap with the patch; even a transparent photo border counts.

   **Photo tools...** also arranges all photos around the writing ring. **Edit photo layout...** opens the flat
   disc editor with the same resize handles, rotation guides and snapping as Classic. Ctrl-click to move
   several photos together. Use **Ctrl+Z** / **Ctrl+Y** to undo and redo. Shift-drag constrains motion to one
   axis; arrow keys nudge the selected photo. The photo controls and the 3D view in **Move photos on disc** mode
   use the separate photo history.
3. Click **Give hologram priority**. Only the part inside the patch disappears. If the photo extends around all four sides it becomes a frame. Use **Move patch (12 o'clock)** and drag the outline up or down: the photo reappears where the patch used to be. Select a model in the other list to edit it again.
4. A dashed outline is an **estimate**. **Preview target** measures the area required by the actual recording frames. Both **3D scene** and **Layout on the disc** show the cut. **Compute** checks the actual area again before writing the combined ISO.

**Keep the originals:** the arrangement references both the meshes and the photos. Neither the crop nor the rotation changes the original files. The optical simulation shows the hologram, not a prediction of reflections from the photos.
