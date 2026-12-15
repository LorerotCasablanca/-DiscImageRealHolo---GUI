# Classic: design a photo disc

**What you get:** a monochrome picture made of light and dark recorded textures. Color photos work, but their colors become shades of grey.

## Try it: a photo with a logo

1. Under **Disc and calibration**, click **Choose**, select DVD-R or CD-R and choose a profile for your media. You can design without a disc in the drive.
2. Drop a photo and a transparent logo onto the input list, or Ctrl-select both in **Add images...**. In **Layout on the disc**, move the logo over the photo.
3. If the logo disappears behind the photo, drag its row to the **bottom** of the list. The last row is drawn on top.
4. Click **Preview result**. You should see both pictures in one simulated disc. If the hub cuts through the logo, move the logo outward and preview again.

## Place one picture at a time

- **Select:** click a picture or its row. Use the row if another layer covers it. **Remove** affects only the selected layer. Ctrl-click pictures on the disc (or Shift/Ctrl-click rows) to select several; they then move together.
- **Edit:** drag to move, use a yellow corner to resize without stretching, or drag the blue round handle to rotate; while you hold it, guide lines mark 0°, 45°, 90°… and the angle snaps to them. Hold **Shift** while dragging to stay on a horizontal or vertical rail, and use the arrow keys for fine steps (Shift = 2 mm, Ctrl = 0.05 mm). A pink line shows when a resized edge meets a neighbour's edge.
- **Right-click a picture** for bring forward/back, flip horizontally/vertically, rotate 90°, centre on the disc, fit to the ring, **Duplicate** and **Delete**. **Ctrl+Z** and **Ctrl+Y** undo and redo.
- **Be precise:** X moves right, Y moves up, and width is in millimetres. Rotation is clockwise. The hub is at (0, 0).
- **Start over with the layout:** **Arrange around ring** spaces the photos apart; **Distribute radially uniformly** does the same with every photo's bottom toward the hub. Use them **before** fine adjustments: they reset the placement of the selected photos (all of them if fewer than two are selected).

## Tune the grey levels

Start with **Dithering = 0.75**, **Brightness = 0** and **Linearize sRGB** off. These controls affect the whole collage.

**Example:** if a logo needs a sharp black/white boundary, try lower dithering. For a photograph with lost shadow detail, try a little more brightness. Change one setting, then preview again.

## Before writing

**Target** is the selected source; **Layout on the disc** shows all layers. Only the area between the dashed circles is written. Do not place important lettering in the hub.

Choose a job name and output folder, then **Compute**. To write the physical disc, open the ISO with its matching `.iso.json` in **Burning/Printing**, verify the checksum and preflight a matching blank disc.
