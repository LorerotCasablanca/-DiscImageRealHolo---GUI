"""Classic photo background on the hologram spiral, before patch frames, PO steering and hashing."""
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from dvdgrating import BITS_PER_SECTOR, dvd_chain
from dvdgrating.holo.channel import FRAME_BITS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from discholo.mixed_geometry import overlaps
from classic.dis_classic.compose import GENERATION_CANVAS_PX, collage_layers, compose_collage
from classic.dis_classic.layout import PAYLOAD_CHANNEL_CENTRES
from classic.dis_classic.raster import RasterImage, SampleWorkspace
from classic.dis_classic.tone import BLACK_SCRAMBLED_BYTE, WHITE_SCRAMBLED_BYTE, PHOTO, ToneMapper, ToneProfile
from classic.dis_classic.writer import ensure_free_space
import mixed_gpu

MIN_SAMPLE_BATCH_SECTORS = 32
MAX_SAMPLE_BATCH_SECTORS = 256
SAMPLE_BATCH_MEMORY_BYTES = 4 * 1024 * 1024
MAX_SAMPLE_WORKERS = 8
WORKER_MEMORY_BYTES = 128 * 1024 * 1024


def available_memory():
    """Return currently available physical memory in bytes, or None if unavailable."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("avail_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended_virtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.avail_phys)
            return None
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, AttributeError):
        return None


def processing_plan(memory_bytes=None, cpu_count=None):
    """Bound concurrent photo sampling by available RAM and the logical processor count."""
    memory_bytes = available_memory() if memory_bytes is None else memory_bytes
    processors = os.cpu_count() if cpu_count is None else cpu_count
    processors = max(1, (processors or 1) - 1)
    if memory_bytes is None:
        return 1, MIN_SAMPLE_BATCH_SECTORS

    workers = min(MAX_SAMPLE_WORKERS, processors,
                  max(1, int(memory_bytes) // WORKER_MEMORY_BYTES))
    sectors = int(memory_bytes) // (SAMPLE_BATCH_MEMORY_BYTES * workers)
    sectors = max(MIN_SAMPLE_BATCH_SECTORS, min(MAX_SAMPLE_BATCH_SECTORS,
                                                 sectors // MIN_SAMPLE_BATCH_SECTORS * MIN_SAMPLE_BATCH_SECTORS))
    return workers, sectors


def reserved_box(eng):
    # Pieces expands each turn by 0.16 mm and snaps each end to a complete sync frame.
    # Include the actual frame envelope too, rather than relying on a nominal target size.
    box = list(map(float, eng.box))
    for i in range(0, len(eng.r), 65536):
        r, th = eng.r[i:i+65536], eng.th[i:i+65536]
        for dt in (0, FRAME_BITS / 2, FRAME_BITS):
            phi = th + dt * eng.t_mm / r
            x, y = r * np.sin(phi), r * np.cos(phi)
            box = [min(box[0], float(x.min())), max(box[1], float(x.max())),
                   min(box[2], float(y.min())), max(box[3], float(y.max()))]
    # Outward rounding also covers sub-frame curvature and the tiny radial advance within a frame.
    return [(math.floor(v * 100) - 1) / 100 if i % 2 == 0 else (math.ceil(v * 100) + 1) / 100
            for i, v in enumerate(box)]


class MixedPicture:
    def __init__(self, spec, eng, usable, *, canvas_px=GENERATION_CANVAS_PX, reserve_patch=True):
        self.layers = spec["photos"]
        paths = [p["file"] for p in self.layers]
        collage_layers({"layers": self.layers}, len(paths))
        self.box = reserved_box(eng) if reserve_patch else None
        self.bounds = []
        for path, p in zip(paths, self.layers):
            with Image.open(path) as im:
                h = p["width_mm"] * im.height / im.width
            if not math.isclose(h, p["height_mm"], abs_tol=0.002):
                raise ValueError(f"{path}: image dimensions changed; import it again.")
            if self.box is not None and overlaps(p, self.box) and spec["priority"] is not True:
                raise ValueError(f"{Path(path).name} overlaps the measured hologram area. Move the photo or enable "
                                 "'Give hologram priority'.")
            t = math.radians(p["rotation_deg"])
            w, h = p["width_mm"] / 2, h / 2
            a, b = abs(w * math.cos(t)) + abs(h * math.sin(t)), abs(w * math.sin(t)) + abs(h * math.cos(t))
            self.bounds.append((p["x_mm"] - a, p["x_mm"] + a, p["y_mm"] - b, p["y_mm"] + b))
        self.raster = RasterImage(compose_collage(paths, self.layers, eng.preset.outer_mm, canvas_px))
        profile = ToneProfile(**spec["tone"]) if "tone" in spec else PHOTO
        profile.validate()
        self.tone = ToneMapper(profile)
        self.usable = usable
        self.painted = 0
        self.workers, self.batch_sectors = processing_plan()
        self._workspaces = threading.local()
        self._executor = None
        self._gpu = None
        self._try_gpu = False

    @property
    def renderer(self):
        if self._gpu is not None:
            return "GPU"
        return f"CPU, {self.workers} thread{'s' if self.workers > 1 else ''}"

    @contextmanager
    def writer_context(self):
        """Render on the CUDA card when one is usable, otherwise on CPU threads, until the block exits."""
        self._try_gpu = True
        try:
            if self.workers == 1:
                yield
                return
            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="mixed-picture") as executor:
                self._executor = executor
                try:
                    yield
                finally:
                    self._executor = None
        finally:
            self._try_gpu = False
            self._release_gpu()

    def output_sectors(self, eng, patch_total):
        total = (self.usable or eng.preset.total_sectors) // 16 * 16
        if not patch_total <= total <= eng.preset.total_sectors:
            raise ValueError("The hologram does not fit the usable sectors of the selected DVD.")
        return total

    def paint(self, buf, s0, eng):
        spiral = eng.spiral
        sectors = np.arange(s0, s0 + len(buf), dtype=np.int64)
        mid_r, mid_th = spiral.locate((sectors + 0.5) * spiral.sector_mm)
        sx, sy = mid_r * np.sin(mid_th), mid_r * np.cos(mid_th)
        margin = spiral.sector_mm / 2 + 2 * eng.preset.outer_mm / self.raster.width
        candidate = np.zeros(len(buf), dtype=bool)
        for x0, x1, y0, y1 in self.bounds:
            candidate |= (sx >= x0-margin) & (sx <= x1+margin) & (sy >= y0-margin) & (sy <= y1+margin)
        active = sectors[candidate]
        if active.size and self._paint_gpu(buf, s0, active, eng):
            return
        self.painted += self._paint_cpu(buf, s0, active, eng)

    def _paint_cpu(self, buf, s0, active, eng):
        offsets = PAYLOAD_CHANNEL_CENTRES[:2048]
        batches = (active[start:start + self.batch_sectors]
                   for start in range(0, len(active), self.batch_sectors))
        if self._executor is None:
            return sum(self._paint_batch(lba, s0, buf, eng, offsets) for lba in batches)
        return sum(self._executor.map(lambda lba: self._paint_batch(lba, s0, buf, eng, offsets), batches))

    def _paint_gpu(self, buf, s0, active, eng):
        """Paint ``active`` on the card; False leaves the whole chunk to the CPU path."""
        if self._gpu is None:
            if not self._try_gpu:
                return False
            self._try_gpu = False
            cp = mixed_gpu.cupy_module()
            if cp is None:
                return False
            try:
                self._gpu = mixed_gpu.GpuPainter(cp, self, eng)
            except Exception as exc:
                self._release_gpu()
                print(f"Photo rendering stays on the CPU: {type(exc).__name__}: {exc}", flush=True)
                return False
        painted = 0
        try:
            for start in range(0, active.size, self._gpu.batch_sectors):
                part = active[start:start + self._gpu.batch_sectors]
                count, uncertain = self._gpu.paint(buf, s0, part)
                if uncertain is None:
                    painted += self._paint_cpu(buf, s0, part, eng)
                else:
                    painted += count + self._paint_samples(buf, s0, part, uncertain, eng)
        except Exception as exc:
            self._release_gpu()
            print(f"Photo rendering continues on the CPU: {type(exc).__name__}: {exc}", flush=True)
            return False
        self.painted += painted
        return True

    def _release_gpu(self):
        if self._gpu is not None:
            cp = self._gpu.cp
            self._gpu = None
            cp.get_default_memory_pool().free_all_blocks()

    def _paint_samples(self, buf, s0, lba, flat, eng):
        """Exact CPU decision for individual samples (``flat`` = sector index * 2048 + column)."""
        if not flat.size:
            return 0
        lba, col = lba[flat // 2048], flat % 2048
        lum, mask = self._sample(lba * BITS_PER_SECTOR + PAYLOAD_CHANNEL_CENTRES[col], eng)
        lba, col = lba[mask], col[mask]
        buf[lba - s0, col] = self._scrambled(lba, col, lum[mask], eng)
        return int(lba.size)

    def _paint_batch(self, lba, s0, buf, eng, offsets):
        workspace = getattr(self._workspaces, "sample", None)
        if workspace is None:
            workspace = SampleWorkspace(self.batch_sectors * 2048)
            self._workspaces.sample = workspace
        bits = lba[:, None] * BITS_PER_SECTOR + offsets
        lum, mask = self._sample(bits.ravel(), eng, workspace)
        row, col = np.nonzero(mask.reshape(-1, 2048))
        selected = lba[row]
        # Each batch owns distinct sector rows in buf, so workers never write the same bytes.
        buf[selected - s0, col] = self._scrambled(selected, col, lum[mask], eng)
        return int(row.size)

    def _sample(self, bits, eng, workspace=None):
        r, phi = eng.spiral.locate(bits * eng.t_mm)
        x, y = r * np.sin(phi), r * np.cos(phi)
        lum, alpha = self.raster.sample_disc(x, y, eng.preset.outer_mm, workspace=workspace)
        mask = alpha > 0
        if self.box is not None:
            x0, x1, y0, y1 = self.box
            mask &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
        return lum, mask

    def _scrambled(self, lba, col, lum, eng):
        white = self.tone.white_for_writer(lum, lba * 2048 + col)
        q = np.where(white, WHITE_SCRAMBLED_BYTE, BLACK_SCRAMBLED_BYTE).astype(np.uint8)
        return q ^ dvd_chain.SCRAMBLER_MASKS[((lba + eng.preset.psn_offset) >> 4) & 15, col]
