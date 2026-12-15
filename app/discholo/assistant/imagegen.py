"""Text-to-image through stable-diffusion.cpp running FLUX.2 klein 4B, installed by the user (see the user guide).

Ollama cannot generate images on Windows, so this uses a separate command line program. The release is pinned
because the command line options change between builds.
"""
import os
import re
import shutil
import time
from pathlib import Path

from .. import paths

SD_VERSION = "master-1247-bb5af6a"
SD_ZIP_URL = ("https://github.com/leejet/stable-diffusion.cpp/releases/download/"
              f"{SD_VERSION}/sd-master-bb5af6a-bin-win-vulkan-x64.zip")
MODEL_FILES = (
    ("flux-2-klein-4b-Q4_0.gguf",
     "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf", "2.3 GB"),
    ("Qwen3-4B-Q4_K_M.gguf",
     "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf", "2.3 GB"),
    ("flux2-vae.safetensors",
     "https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors", "0.3 GB"),
)
DIFFUSION, TEXT_ENCODER, VAE = (name for name, _, _ in MODEL_FILES)
RELEASE_PAGE = f"https://github.com/leejet/stable-diffusion.cpp/releases/tag/{SD_VERSION}"
SIZES = ((512, 512), (768, 512), (512, 768), (768, 768), (1024, 1024))
DEFAULT_STEPS = 4


def imagegen_dir():
    """Where the generator lives: bin/ for the program, models/ for the three model files."""
    override = os.environ.get("DISCHOLO_IMAGEGEN_DIR")
    return Path(override) if override else paths.user_dir() / "imagegen"


def install_commands():
    """The PowerShell lines that install the generator; docs/USER_GUIDE.md shows the same lines."""
    custom = os.environ.get("DISCHOLO_IMAGEGEN_DIR") or os.environ.get("DISCHOLO_USER_DIR")
    folder = str(imagegen_dir()) if custom else r"$env:LOCALAPPDATA\DiscImageRealHolo\imagegen"
    lines = [f'$d = "{folder}"',
             r'New-Item -ItemType Directory -Force "$d\bin", "$d\models" | Out-Null',
             f'curl.exe -L --fail -o "$d\\sd.zip" {SD_ZIP_URL}',
             r'Expand-Archive "$d\sd.zip" "$d\bin" -Force',
             r'Remove-Item "$d\sd.zip"']
    lines += [f'curl.exe -L --fail -C - -o "$d\\models\\{name}" {url}' for name, url, _ in MODEL_FILES]
    return "\n".join(lines)


def generated_dir():
    return paths.user_dir() / "generated"


def sd_cli():
    """The sd-cli program, or None when it is not installed."""
    own = imagegen_dir() / "bin" / "sd-cli.exe"
    if own.is_file():
        return own
    found = shutil.which("sd-cli")
    return Path(found) if found else None


def model_path(name):
    return imagegen_dir() / "models" / name


def missing():
    """Human-readable names of what still has to be installed; empty when generation can run."""
    out = []
    if sd_cli() is None:
        out.append("sd-cli.exe (stable-diffusion.cpp)")
    out.extend(name for name, _, _ in MODEL_FILES if not model_path(name).is_file())
    return out


def build_command(prompt, size, steps, seed, output, reference=None):
    """The sd-cli command line. size is (width, height), both multiples of 16."""
    width, height = size
    command = [str(sd_cli()), "--diffusion-model", str(model_path(DIFFUSION)), "--vae", str(model_path(VAE)),
            "--llm", str(model_path(TEXT_ENCODER)), "-p", prompt, "--cfg-scale", "1.0", "--steps", str(int(steps)),
            "-W", str(int(width)), "-H", str(int(height)), "--offload-to-cpu", "--seed", str(int(seed)),
            "-o", str(output)]
    if reference is not None:
        command.extend(("--ref-image", str(reference)))
    return command


def new_output(seed):
    folder = generated_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"


# Disc shapes: key -> (label, region of the disc as (x0, x1, y0, y1) in outer radii with y up).
# The reference guides composition; a separate alpha mask guarantees the exported geometry.
SHAPES = {
    "rect": ("Rectangle (as generated)", None),
    "disc": ("Whole disc (ring with hole)", (-1, 1, -1, 1)),
    "top": ("Top half", (-1, 1, 0, 1)),
    "bottom": ("Bottom half", (-1, 1, -1, 0)),
    "left": ("Left half", (-1, 0, -1, 1)),
    "right": ("Right half", (0, 1, -1, 1)),
    "top_left": ("Top-left quarter", (-1, 0, 0, 1)),
    "top_right": ("Top-right quarter", (0, 1, 0, 1)),
    "bottom_left": ("Bottom-left quarter", (-1, 0, -1, 0)),
    "bottom_right": ("Bottom-right quarter", (0, 1, -1, 0)),
}
FULL_BLEED = "full-bleed artwork filling the entire image edge to edge, no border, no frame, no white background"
BACKGROUND_HINT = "seamless background pattern evenly covering the whole image, no main subject, no text"
GUIDE_HINT = "Use image 1 as a layout map, not as artwork."
SAFE_AREA_HINT = ("Compose small complete subjects entirely inside the light area, with space around them. "
                  "Keep the dark center notch or hole and dark outer corners empty of subjects. "
                  "No visible outline, disc, frame or gray stencil.")
HALF_LAYOUT = {
    "top": ((-1, -1), (1, -1), "primary subject left of the bottom-center notch, secondary objects right of it"),
    "bottom": ((-1, 1), (1, 1), "primary subject left of the top-center notch, secondary objects right of it"),
    "left": ((-1, -1), (-1, 1), "primary subject above the center-right notch, secondary objects below it"),
    "right": ((1, -1), (1, 1), "primary subject above the center-left notch, secondary objects below it"),
}


def shaped_prompt(prompt, shape, background=False):
    """The description with the composition hints for the chosen shape."""
    prompt = prompt.rstrip(". ")
    if background:
        return ". ".join((prompt, FULL_BLEED, BACKGROUND_HINT))
    if not SHAPES[shape][1]:
        return prompt
    half = HALF_LAYOUT.get(shape)
    markers = f" Replace the two gray ovals with the subjects: {half[2]}." if half else ""
    return f"{GUIDE_HINT}{markers} {SAFE_AREA_HINT} Scene: {prompt}."


def shaped_size(shape, size):
    """The size to generate for a shape: the region's proportions, its long side the chosen size's long side."""
    region = SHAPES[shape][1]
    if region is None:
        return tuple(size)
    x0, x1, y0, y1 = region
    long = max(size)
    short = long * min(x1 - x0, y1 - y0) // max(x1 - x0, y1 - y0) // 16 * 16
    return (long, short) if x1 - x0 > y1 - y0 else (short, long) if x1 - x0 < y1 - y0 else (long, long)


def _ring_geometry(size, shape):
    x0, x1, y0, y1 = SHAPES[shape][1]
    w, h = size
    rx, ry = w / (x1 - x0), h / (y1 - y0)
    return -x0 * rx, y1 * ry, rx, ry


def _ring_path(size, shape, inner_ratio):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainterPath

    cx, cy, rx, ry = _ring_geometry(size, shape)
    centre = QPointF(cx, cy)
    ring = QPainterPath()
    ring.setFillRule(Qt.OddEvenFill)
    ring.addEllipse(centre, rx, ry)
    ring.addEllipse(centre, rx * inner_ratio, ry * inner_ratio)
    return ring


def write_guide(target, size, shape, inner_ratio):
    """Save the light writable band and dark exclusions as a FLUX reference image."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter

    guide = QImage(*size, QImage.Format_RGB32)
    guide.fill(QColor("#2b2b2b"))
    painter = QPainter(guide)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.fillPath(_ring_path(size, shape, inner_ratio), QColor("#d2d2d2"))
    half = HALF_LAYOUT.get(shape)
    if half:
        cx, cy, rx, ry = _ring_geometry(size, shape)
        diagonal = (1 + inner_ratio) / (2 * 2 ** 0.5)
        radius = (1 - inner_ratio) / 3
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#878787"))
        for dx, dy in half[:2]:
            painter.drawEllipse(QPointF(cx + dx * rx * diagonal, cy + dy * ry * diagonal),
                                rx * radius, ry * radius)
    painter.end()
    return guide.save(str(target), "PNG")


def render_shape(picture, shape, inner_ratio, framing=(0, 0, 100), *, preview=False):
    """Move/scale the artwork behind the fixed mask; optionally dim the excluded area instead of hiding it."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath

    w, h = picture.width(), picture.height()
    x, y, percent = framing
    scale = percent / 100
    target = QRectF(w * ((1 - scale) / 2 + x / 100), h * ((1 - scale) / 2 + y / 100), w * scale, h * scale)
    out = QImage(w, h, QImage.Format_ARGB32)
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    ring = _ring_path((w, h), shape, inner_ratio)
    if preview:
        painter.drawImage(target, picture)
        outside = QPainterPath()
        outside.addRect(QRectF(out.rect()))
        painter.fillPath(outside.subtracted(ring), QColor(13, 11, 18, 205))
    else:
        painter.setClipPath(ring)
        painter.drawImage(target, picture)
    painter.end()
    return out


def placement(shape, outer_mm):
    """Where a shaped picture goes on the disc: centre and size in millimetres, as the Classic collage takes them."""
    x0, x1, y0, y1 = SHAPES[shape][1]
    return {"x_mm": (x0 + x1) / 2 * outer_mm, "y_mm": (y0 + y1) / 2 * outer_mm,
            "width_mm": (x1 - x0) * outer_mm, "height_mm": (y1 - y0) * outer_mm, "rotation_deg": 0.0}


_LOADING = re.compile(r"\|[#=> -]*\|\s*(\d+)/(\d+)\s+-\s+[\d.]+\s*[KMGT]?B/s")
_SAMPLING = re.compile(r"\|[#=> -]*\|\s*(\d+)/(\d+)\s+-\s+[\d.]+\s*(?:it/s|s/it)")

# Rough share of the whole run spent in each stage, only to make the bar move at a believable pace.
_LOAD_SHARE, _TEXT_END, _SAMPLE_END = 0.25, 0.30, 0.90


def parse_progress(line):
    """(fraction 0..1, stage text) for a line of sd-cli output, or None when the line says nothing about progress."""
    m = _SAMPLING.search(line)
    if m:
        done, total = int(m.group(1)), max(int(m.group(2)), 1)
        return _TEXT_END + (_SAMPLE_END - _TEXT_END) * done / total, f"Drawing, step {done} of {total}"
    m = _LOADING.search(line)
    if m:
        done, total = int(m.group(1)), max(int(m.group(2)), 1)
        return _LOAD_SHARE * done / total, "Loading the model"
    if "encode_prompt" in line:
        return _TEXT_END, "Reading the prompt"
    if "sample completed" in line or "vae_decode" in line:
        return _SAMPLE_END + 0.05, "Finishing the picture"
    if "images saved" in line:
        return 1.0, "Done"
    return None
