# Multi-view: a scene you look around, from a 3D model, a video or a GIF

**What you get:** a **B&W animation** whose frames are views of one scene. Moving your head left and right plays them, under ordinary white light. Made from a 3D scene, the two eyes see different views, so the scene has depth and can come out of the disc.

## Make the views

1. Select **Lenticular**. Put the picture where it will stay: **12 o'clock** (or 6) for depth. At 3 or 9 o'clock both eyes see the same frame, and the frames only play as the disc is tilted.
2. Click **Make views...** and choose a **Source**: **From the scene editor** takes the models placed in **Hologram > 3D scene**, with its lights. **Browse...** takes a scene `.xml`, a model (`.obj`, `.ply`, `.stl`, `.glb`, `.gltf`, `.off`), a video (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`...) or an animated GIF, WebP or PNG.
3. Choose **Views**, 2 to 255. Click **Make views**. The frames replace the list (one **Ctrl+Z** brings the old list back), the effect becomes **B&W animation**, and they are saved in `Documents\DiscImageRealHolo\views`.
4. Click **Preview result**, then **Compute** as usual.

## 3D scene settings

- **Depth:** from the scene's nearest point to its farthest, on the disc. Start with **3 mm**. Under white light each eye also sees its neighbouring views in other colours, so deeper scenes get coloured fringes (beyond about 5 mm).
- **Depth placement:** **Out of the disc (relief)**, **Through the disc (half out, half in)** or **Behind the disc (depth)**. Through the disc looks deepest for a given sharpness.
- **Picture width** sets the size on the disc. The scene is fitted so that it stays inside the picture in every view.
- A scene from the editor or an `.xml` uses its own camera and lights. A bare model gets a default light and a soft fill.

## How many views

More views spread the same head movement over finer steps: they make the motion smoother, not wider. The two eyes are about **4 of 7 steps** of the sequence apart, and the whole sequence plays over about **11 cm** of head movement at 50 cm. Up to **64 views** stay clean. More show fine lines from close by. **255** is the limit of the format. Only about 3 to 5 views look truly different under white light, so 16 to 32 are a good choice. A red LED or a laser pointer shows them sharper.

## Video and GIF

Frames are taken at equal steps of time between **From** and **To**. If the stretch is shorter than the views you asked for, you get one view per frame. For a turntable video to look 3D, use about 13 degrees of rotation; a longer stretch plays as motion.
