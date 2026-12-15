# Hologram: make a first pair of cubes

**What you get:** a recorded pattern designed to reconstruct a 3D target for a particular lamp and viewer. You need a compatible NVIDIA GPU and driver for computation. You do not need a disc to try a design.

## Try it: a small wireframe hologram

1. Click **Choose**, select **DVD-R** and choose the matching calibration. Select the cube patch and **3D weighted Gerchberg-Saxton, wires**.
2. For a short trial, turn off **Largest that fits**, set the outer cube to **6 mm**, **Reference square** to **0** and **Passes (at most)** to **3**. Leave the fitted centre and automatic lamp angle on.
3. Click **Preview target**. Check the cube views in **Target**, its footprint in **Layout on the disc** and the light geometry in **Set-up**. If it does not fit, shrink the target or try automatic sizing instead of forcing the angle.
4. Leave automatic simulation on and click **Compute**. When the job and simulation finish, compare the left and right eye views in **Simulated result**. Three updates are a short test, not a quality preset.

## Shape and illumination

- **Inner / outer** changes the second cube's size relative to the first. **Yaw** turns sideways and **Pitch** tips up or down. **Nearest depth** moves the nearest point behind the disc; it does not enlarge the cube.
- Start with the **650 nm red** preset: lamp **800 mm**, viewer **400 mm**, viewing zone **100 mm**. **Auto** chooses an angle the spiral can encode.
- A broader LED spectrum can blur depth. Use the optional LED simulation to compare. **Never look into a laser beam or its reflection from the disc.**

## Which method should I choose?

**Line drawing:** start with wire GS. Point GS represents the target as sampled points instead. Experimental multi-plane GS updates one depth layer per pass; adding layers does not guarantee a better image.

**Shaded model:** choose a 3D scene with path tracing. Start with a patch. A whole-disc window preserves true scale and takes more work. Open **Tutorial: 3D models** in the scene tab for import and positioning. More eye positions sample more viewing directions; more samples per point reduce noise but cost time.

**Photo and hologram on the same DVD:** use the path-traced **patch**, then drop photos and meshes in **3D scene**. Choose **Give hologram priority** to cut photos around the recording area. The 3D tutorial includes a worked photo-frame example.

## When can I stop?

The usual GS limit is **1,000 updates plus one initial pass**. Early stopping checks whether improvement exceeds a threshold (default **0.005**, patience **3**). A pass works on many frames, so the counter need not change every second.

**Finish now** completes the current pass, then writes and checks the ISO. **Cancel** aborts the active task instead. If automatic simulation is off, use **Simulate result...** with the completed job.

**Before burning:** the simulation is a prediction, not a physical test. Keep the ISO and matching `.iso.json` together and verify them in **Burning/Printing** before preflighting a blank DVD-R.
