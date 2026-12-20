# Multi-view: a scene you look around, from a 3D model, a video or a GIF

**B&W animation** plays as you move your head sideways in white light. A 3D scene gives each eye a different perspective. A video supplies motion, not necessarily depth.

## Make the views

1. **Lenticular**: place at **12 o'clock** or 6 for depth. At 3 or 9, both eyes see the same frame; tilt to advance.
2. **Make views...** > **From the scene editor** uses **Hologram > 3D scene** and its lights. Or **Browse...** for XML, a model (OBJ, PLY, STL, GLB, GLTF, OFF), video or animated GIF, WebP or PNG.
3. Set **Views** (2-255). **Make views** replaces the list and saves the frames in `Documents\DiscImageRealHolo\views`. **Ctrl+Z** restores the list, effect, size and position.
4. **Preview result**, then **Compute**.

## 3D scene settings

- **Depth**: nearest to farthest. Start at **3 mm**. Beyond about 5 mm, expect more coloured fringes.
- **Depth placement**: **Out of the disc (relief)**, **Through the disc (half out, half in)** or **Behind the disc (depth)**. Through reduces the maximum distance from the surface.
- **Picture width** sets the size on the disc. A bare model gets default lights; XML uses its camera and lights.

## How many views

Start at **32**. From 8 views up, cameras are evenly spaced over about **11 cm** at 50 cm. More views smooth the motion but do not widen it. Above **64**, fine lines can show up close. **255** is the format limit. Neighbouring views overlap in white light, so they are not all independently visible.

## Video and GIF

**From** to **To**: equal time steps, limited by available frames. The worker uses image durations or video frame rate (approximate for variable-rate video). For turntable depth, try about 13 degrees of rotation.

## Full parallax: DVD-R versus BD-R

The DVD engine controls diffraction along tracks, not independent vertical views. The [BD-R experiment](https://cartelet0423.github.io/BD_Full_Parallax/) also controls phase across tracks. Sections 10-11 need 0.7683 cycles/um at 556 nm. At radius 40.9874 mm the Verbatim AZO 43533 preset gives pitch 0.73814 um, hence radial limit 1/(2p) = 0.6774 cycles/um versus 1.5625 on BD-R.

This rules out a direct baseband copy, not every DVD experiment. At 12 o'clock, with the viewer 530 mm away, moving the axial source from 109.68 to 300 mm reduces the required green frequency to 0.4749 cycles/um even at the worse vertical edge of +/-3 degrees. This checks sampling only. Track registration, stray orders, brightness and white-light separation need a new 2D encoder and measured tests. The app does not write BD-R.
