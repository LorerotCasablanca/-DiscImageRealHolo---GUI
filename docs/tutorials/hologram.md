# Hologram: make a first pair of cubes

**What you get:** a recorded pattern designed to reconstruct a 3D target for a particular lamp and viewer. You need a compatible NVIDIA GPU and driver for computation. You do not need a disc to try a design.

## Try it: a small wireframe hologram

1. Click **Choose**, select **DVD-R** and choose the matching calibration. Select the cube patch and **3D weighted Gerchberg-Saxton, wires**.
2. For a short trial, turn off **Largest that fits**, set the outer cube to **6 mm**, **Reference square** to **0** and **Passes (at most)** to **3**. Leave the fitted centre and automatic lamp angle on.
3. Click **Preview target**. Check the cube views in **Target**, its footprint in **Layout on the disc** and the light geometry in **Set-up**. If it does not fit, shrink the target or try automatic sizing instead of forcing the angle.
4. Leave automatic simulation on and click **Compute**. When the job and simulation finish, compare the left and right eye views in **Simulated result**. Three updates are a short test, not a quality preset.

## Shape and illumination

- **Inner / outer** changes the second cube's size relative to the first. **Yaw** turns sideways and **Pitch** tips up or down. **Nearest depth** sets how far the nearest point is from the disc; it does not enlarge the cube.
- **Depth placement** chooses where the patch floats: **Behind the disc (depth)** or **Out of the disc (relief)**. Negative **Nearest depth** brings the target towards you. With **3D weighted Gerchberg-Saxton, wires** the drawing must stay on one side, so its size is limited by the nearest depth.
- For a path-traced patch, moving a single model in the editor does not set its final depth: the engine fits the scene as a group. Try **Nearest depth** -15 mm and **Deepest point** -6 mm. The latter is a limit, not a promise to stretch the scene. **Through the disc (half out, half in)** centres the visible depth range on the surface (up to 12 mm either way). **Preview target** shows the resulting depths below these fields. Relative to the rim, points in front move against your head and points behind follow it.
- Start with the **650 nm red** preset: lamp **800 mm**, viewer **400 mm**, viewing zone **100 mm**. **Auto** chooses an angle the spiral can encode.
- A broader LED spectrum can blur depth. Use the optional LED simulation to compare. **Never look into a laser beam or its reflection from the disc.**

## Which method should I choose?

**Line drawing:** start with wire GS. Point GS represents the target as sampled points instead. Experimental multi-plane GS updates one depth layer per pass; adding layers does not guarantee a better image.

**Shaded model:** choose a 3D scene with path tracing. Start with a patch. A whole-disc window preserves true scale and takes more work. Open **Tutorial: 3D models** in the scene tab for import and positioning. More eye positions sample more viewing directions; more samples per point reduce noise but cost time.

**Photo and hologram on the same DVD:** use the path-traced **patch**, then drop photos and meshes in **3D scene**. Choose **Give hologram priority** to cut photos around the recording area. The 3D tutorial includes a worked photo-frame example.

## Several holograms on one DVD

Set up each patch, choose **Position on the disc** and press **Add to disc**. Pick 12, 1:30, 3, 4:30, 6, 7:30, 9 or 10:30, or **Other angle** (degrees clockwise from 12 on the recorded side). **Holograms on this disc** keeps each scene across restarts. Double-click to rename. **Edit** loads a row; **Replace** saves panel changes. No Classic photos or whole-disc windows here.

**Preview target** checks the panel only. **Preview the whole disc** measures all recording footprints (dashes are estimates). A footprint includes the viewing zone and may be larger than the target. **Compute** checks an unverified list for shared DVD frames before optimisation, then writes the list, not the panel, into one ISO. Path tracing can take minutes.

- For 12 and 1:30, try **Auto-fit without overlap**. Only conflicting targets shrink; angles and radii stay fixed. Sizes are saved only after a successful frame check. If they cannot fit, move them farther apart.
- Drag a yellow corner in **Layout on the disc**. Release saves that row without **Replace**. Preview the whole disc first if corners are missing. Reference squares shrink with drawings. For a precise width, use **Edit**, untick **Largest that fits**, set the size and press **Replace**.
- Overlaps block computation by default. **Use list priority on overlap (top wins)** turns red overlaps amber. Use **Higher priority** or **Lower priority** to put the most important row first. Each shared frame goes to the first row that needs it. Preview and confirmation show the percentage of frames lost below it. Clipping may dim or hide detail. Move or resize fully covered rows.

Turn each hologram to 12 o'clock. The simulation shows it alone, not potential ghosts from opposite patches.

## When can I stop?

The usual GS limit is **1,000 updates plus one initial pass**. Early stopping checks whether improvement exceeds a threshold (default **0.005**, patience **3**). A pass works on many frames, so the counter need not change every second.

**Finish now** completes the current pass, then writes and checks the ISO. **Cancel** aborts the active task instead. If automatic simulation is off, use **Simulate result...** with the completed job.

**Before burning:** the simulation is a prediction, not a physical test. Keep the ISO and matching `.iso.json` together and verify them in **Burning/Printing** before preflighting a blank DVD-R.
