# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DiscImageStudio.Dvd/DvdStreamingGenerator.cs (DvdStreamingOptions,
# CreateSolveOptions), src/DiscImageStudio.Dvd/DvdImageGenerator.cs,
# src/DvdImageSolver/Solver/FastDispersionImageWriter.cs (GenerateBlock, PayloadImageSampler),
# src/DvdImageSolver/Solver/FastDvdImageFileWriter.cs (metadata) and
# src/DvdImageSolver/Solver/ImageTargetMapper.cs (ImageMappingOptions)
# (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio, GPL-3.0-or-later).
"""DVD "classic picture" image writer: one user byte per 16-channel-bit codeword, chosen so the
scrambled byte Q is 0xA5 (dark texture) or 0x92 (bright texture) at the codeword's position on
the spiral. Bytes outside the picture keep DIS's seeded pseudo-random filler.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import layout
from .dotnet_random import next_bytes_many
from .geometry import CHANNEL_BITS_PER_SECTOR, DvdTrackGeometry, validate_pitch_coefficients
from .raster import RasterImage, SampleWorkspace
from .tone import BLACK_SCRAMBLED_BYTE, WHITE_SCRAMBLED_BYTE, ToneMapper, ToneProfile

STANDARD_CHANNEL_BIT_LENGTH_NM = 133.3
DEFAULT_RANDOM_SEED = 1
BLOCK_BYTES = layout.PAYLOAD_BYTES_PER_BLOCK


class StopRequested(Exception):
    """Raised when the caller's stop callback asks the writer to abandon the image."""


@dataclass(frozen=True)
class DvdStreamingOptions:
    """Port of ``DiscImageStudio.Dvd.DvdStreamingOptions`` (parallelism/sample reuse are
    implementation details that do not change the output and are omitted)."""
    total_sectors: int
    inner_radius_mm: float
    outer_radius_mm: float
    channel_bit_length_nm: float = STANDARD_CHANNEL_BIT_LENGTH_NM
    start_angle_degrees: float = 0.0
    luminance_threshold: int = 128
    alpha_threshold: int = 1
    random_seed: int = DEFAULT_RANDOM_SEED
    pitch_linear: float = 0.0
    pitch_quadratic: float = 0.0
    pitch_cubic: float = 0.0
    tone: ToneProfile | None = None
    read_compatibility: bool = False
    usable_sectors: int | None = None
    source_image_outer_radius_mm: float | None = None
    read_compatibility_mode: str = layout.READ_COMPAT_CURRENT
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def output_sectors(self) -> int:
        return self.total_sectors if self.usable_sectors is None else int(self.usable_sectors)

    @property
    def content_length(self) -> int:
        return self.output_sectors * layout.PAYLOAD_BYTES_PER_SECTOR

    def options_track_length_mm(self) -> float:
        # DvdStreamingOptions / CalibrationPreviewRenderer operand order.
        return self.total_sectors * float(CHANNEL_BITS_PER_SECTOR) * self.channel_bit_length_nm * 1e-6

    def sampler_track_length_mm(self) -> float:
        # PayloadImageSampler operand order (used for the ISO bytes).
        return self.total_sectors * float(CHANNEL_BITS_PER_SECTOR) * (self.channel_bit_length_nm * 1e-6)

    def options_geometry(self) -> DvdTrackGeometry:
        if "options_geometry" not in self._cache:
            self._cache["options_geometry"] = DvdTrackGeometry(
                self.inner_radius_mm, self.outer_radius_mm, self.options_track_length_mm(),
                self.pitch_linear, self.pitch_quadratic, self.pitch_cubic)
        return self._cache["options_geometry"]

    def sampler_geometry(self) -> DvdTrackGeometry:
        if "sampler_geometry" not in self._cache:
            self._cache["sampler_geometry"] = DvdTrackGeometry(
                self.inner_radius_mm, self.outer_radius_mm, self.sampler_track_length_mm(),
                self.pitch_linear, self.pitch_quadratic, self.pitch_cubic)
        return self._cache["sampler_geometry"]

    @property
    def output_outer_radius_mm(self) -> float:
        if self.output_sectors == self.total_sectors:
            return self.outer_radius_mm
        arc = self.output_sectors * float(CHANNEL_BITS_PER_SECTOR) * self.channel_bit_length_nm * 1e-6
        return self.options_geometry().radius_at_arc_length(arc)

    @property
    def sampling_image_outer_radius_mm(self) -> float:
        """``DvdStreamingOptions.SamplingImageOuterRadiusMm`` (used by the tone preview)."""
        if self.source_image_outer_radius_mm is not None:
            return float(self.source_image_outer_radius_mm)
        return self.output_outer_radius_mm

    @property
    def image_outer_radius_mm(self) -> float | None:
        """``ImageMappingOptions.ImageOuterRadiusMm`` as built by ``CreateSolveOptions``."""
        if self.source_image_outer_radius_mm is not None:
            return float(self.source_image_outer_radius_mm)
        return self.output_outer_radius_mm if self.usable_sectors is not None else None

    @property
    def sampling_outer_radius_mm(self) -> float:
        """``ImageMappingOptions.SamplingOuterRadiusMm`` (used by the ISO writer)."""
        value = self.image_outer_radius_mm
        return self.outer_radius_mm if value is None else value

    def validate(self) -> None:
        if self.read_compatibility and self.read_compatibility_mode != layout.READ_COMPAT_PERIODIC:
            if self.read_compatibility_mode == layout.READ_COMPAT_LEGACY_BRIDGE:
                raise ValueError("The legacy bridge-9b-v1 read compatibility recipe is only used to replay old "
                                 "calibration targets and is not part of this port.")
            raise ValueError("Unsupported DVD read compatibility recipe.")
        validate_pitch_coefficients(self.pitch_linear, self.pitch_quadratic, self.pitch_cubic)
        if self.tone is not None:
            self.tone.validate()
            if not self.tone.is_dvd_compatible:
                raise ValueError("DVD dispersion uses two textures; tone levels must be 2.")
        total, output = int(self.total_sectors), self.output_sectors
        if (total <= 0 or output <= 0 or output > total or output % layout.SECTOR_COUNT != 0
                or total > 0xFFFFFFFF):
            raise ValueError("DVD streaming sector count must be a positive multiple of 16.")
        if (not math.isfinite(self.inner_radius_mm) or not math.isfinite(self.outer_radius_mm)
                or self.inner_radius_mm <= 0 or self.outer_radius_mm <= self.inner_radius_mm):
            raise ValueError("DVD outer radius must be greater than its positive inner radius.")
        if not math.isfinite(self.channel_bit_length_nm) or self.channel_bit_length_nm <= 0:
            raise ValueError("DVD channel-bit length must be positive.")
        if not math.isfinite(self.start_angle_degrees):
            raise ValueError("Start angle must be finite.")
        if not 0 <= int(self.luminance_threshold) <= 255:
            raise ValueError("Luminance threshold must be 0..255.")
        if not 1 <= int(self.alpha_threshold) <= 255:
            raise ValueError("Alpha threshold must be 1..255.")
        if not -2**31 <= int(self.random_seed) < 2**31:
            raise ValueError("Random seed must be a 32-bit signed integer.")
        if self.source_image_outer_radius_mm is not None and (
                not math.isfinite(self.source_image_outer_radius_mm) or self.source_image_outer_radius_mm <= 0):
            raise ValueError("Source image radius must be positive and finite.")
        if output + layout.PSN_OFFSET > 0x00FFFFFF + 1:
            raise ValueError("The output exceeds the 24-bit PSN range.")
        self.options_geometry()
        self.sampler_geometry()

    _FIELDS = ("total_sectors", "inner_radius_mm", "outer_radius_mm", "channel_bit_length_nm",
               "start_angle_degrees", "luminance_threshold", "alpha_threshold", "random_seed", "pitch_linear",
               "pitch_quadratic", "pitch_cubic", "read_compatibility", "usable_sectors",
               "source_image_outer_radius_mm", "read_compatibility_mode")

    def to_dict(self) -> dict:
        """Lossless JSON form (used to hand the options to shard processes)."""
        data = {name: getattr(self, name) for name in self._FIELDS}
        tone = self.tone
        data["tone"] = None if tone is None else [tone.dither_strength, tone.levels, tone.brightness,
                                                  tone.srgb_linearization]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "DvdStreamingOptions":
        values = {name: data[name] for name in cls._FIELDS}
        tone = data.get("tone")
        values["tone"] = None if tone is None else ToneProfile(float(tone[0]), int(tone[1]), float(tone[2]),
                                                                bool(tone[3]))
        return cls(**values)

    # ----------------------------------------------------------------- DIS metadata
    def image_mapping_json(self, sample_every_channel_bits: int = 64) -> dict:
        return {
            "totalSectors": int(self.total_sectors),
            "innerRadiusMm": self.inner_radius_mm,
            "outerRadiusMm": self.outer_radius_mm,
            "channelBitLengthNm": self.channel_bit_length_nm,
            "startAngleDegrees": self.start_angle_degrees,
            "clockwise": True,
            "luminanceThreshold": int(self.luminance_threshold),
            "alphaThreshold": int(self.alpha_threshold),
            "sampleEveryChannelBits": sample_every_channel_bits,
            "pitchLinear": self.pitch_linear,
            "pitchQuadratic": self.pitch_quadratic,
            "pitchCubic": self.pitch_cubic,
            "tone": None if self.tone is None else self.tone.to_dis_json(),
            "usableSectors": None if self.usable_sectors is None else int(self.usable_sectors),
            "imageOuterRadiusMm": self.image_outer_radius_mm,
            "outputSectors": self.output_sectors,
            "samplingOuterRadiusMm": self.sampling_outer_radius_mm,
        }

    def pitch_polynomial_json(self) -> dict:
        scale = self.options_geometry().track_pitch_mm * 1000
        return {
            "variable": "x=(radiusMm-innerRadiusMm)/(outerRadiusMm-innerRadiusMm)",
            "unit": "micrometres",
            "constant": scale,
            "linear": scale * self.pitch_linear,
            "quadratic": scale * self.pitch_quadratic,
            "cubic": scale * self.pitch_cubic,
        }


def dispersion_pool_json() -> dict:
    return {
        "domain": "scrambled-main-data-byte-at-efmplus-input",
        "blackByte": "0xA5",
        "whiteByte": "0x92",
        "blackTransitionsPerCodeword": 5,
        "whiteTransitionsPerCodeword": 2,
        "luminanceCalibration": "nominal-black-white-not-photometric-measurement",
        "rasterSampling": "nearest-for-opaque-binary-grayscale-otherwise-alpha-weighted-bilinear",
        "levels": [
            {"inputMinimum": 0, "inputMaximum": 127, "previewLuminance": 0, "scrambledByte": "0xA5",
             "transitionsPerCodeword": 5},
            {"inputMinimum": 128, "inputMaximum": 255, "previewLuminance": 255, "scrambledByte": "0x92",
             "transitionsPerCodeword": 2},
        ],
    }


@dataclass
class WriteResult:
    path: str
    sectors: int
    blocks: int
    size_bytes: int
    sha256: str
    controlled_words: int
    compatibility_changes: int
    elapsed_seconds: float
    workers: int
    sparse_file: bool = False


def try_mark_sparse(file_obj) -> bool:
    """Marks an open file sparse (FSCTL_SET_SPARSE) as DIS's `IsoImageWriter.TryMarkSparse` does."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        returned = wintypes.DWORD()
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(file_obj.fileno()))
        return bool(ctypes.windll.kernel32.DeviceIoControl(handle, 0x000900C4, None, 0, None, 0,
                                                           ctypes.byref(returned), None))
    except (OSError, AttributeError, ValueError):
        return False


def ensure_free_space(path: str, size: int, margin: int = 64 * 1024 * 1024) -> None:
    """Fails early when the output volume cannot hold the image (sparse files reserve nothing)."""
    folder = os.path.dirname(os.path.abspath(path))
    free = shutil.disk_usage(folder).free
    if free < size + margin:
        raise OSError(f"Not enough free space in {folder}: {size:,} bytes needed, {free:,} available.")


class BlockGenerator:
    """Generates ECC blocks exactly as ``FastDispersionImageWriter.GenerateBlock`` (StartLba 0)."""

    def __init__(self, image: RasterImage, options: DvdStreamingOptions, start_lba: int = 0,
                 slice_size: int = 8192):
        options.validate()
        self.slice_size = max(1, min(int(slice_size), BLOCK_BYTES))
        self.image = image
        self.options = options
        self.start_lba = int(start_lba)
        self.geometry = options.sampler_geometry()
        self.bit_length_mm = options.channel_bit_length_nm * 1e-6
        self.start_angle_radians = options.start_angle_degrees * math.pi / 180.0
        self.sampling_radius = options.sampling_outer_radius_mm
        self.tone = ToneMapper(options.tone, options.luminance_threshold)
        self.alpha_threshold = int(options.alpha_threshold)
        self.read_compatibility = bool(options.read_compatibility)
        self.total_blocks = options.output_sectors // layout.SECTOR_COUNT
        self._local = threading.local()

    def block_lba(self, block_index: int) -> int:
        return self.start_lba + block_index * layout.SECTOR_COUNT

    def _workspace(self) -> "_BlockWorkspace":
        workspace = getattr(self._local, "workspace", None)
        if workspace is None:
            workspace = _BlockWorkspace(self.slice_size)
            self._local.workspace = workspace
        return workspace

    def _sample_slice(self, lba: int, lo: int, hi: int, ws: "_BlockWorkspace", q_out: np.ndarray,
                      owned_out: np.ndarray) -> bool:
        """Scrambled bytes Q and ownership for payload indices ``lo:hi`` of the block at ``lba``."""
        n = hi - lo
        arc, radius, angle, polar, x, y = (a[:n] for a in ws.main)
        work = tuple(a[:n] for a in ws.geometry_work)
        # arc = (double)(lba * 38688 + centre) * (nm * 1e-6); the integer sum is exact in float64.
        np.add(_CENTRES_F64[lo:hi], float(lba * CHANNEL_BITS_PER_SECTOR), out=arc)
        arc *= self.bit_length_mm
        self.geometry.at_arc_length_fast_into(arc, radius, angle, work)
        # polar = startRadians + (-1.0 * trackAngle)
        np.negative(angle, out=polar)
        if self.start_angle_radians != 0.0:
            np.add(polar, self.start_angle_radians, out=polar)
        np.cos(polar, out=x)
        x *= radius
        np.sin(polar, out=y)
        y *= radius
        luminance, alpha = self.image.sample_disc(x, y, self.sampling_radius, True, ws.sample)
        np.greater_equal(alpha, self.alpha_threshold, out=owned_out)
        white = ws.white[:n]
        self.tone.white_into(luminance, lba * layout.PAYLOAD_BYTES_PER_SECTOR + lo, _OFFSETS_U32[:n], white,
                             tuple(a[:n] for a in ws.u32), tuple(a[:n] for a in ws.f64), writer=True)
        np.multiply(white, np.uint8(WHITE_SCRAMBLED_BYTE ^ BLACK_SCRAMBLED_BYTE), out=q_out)
        q_out ^= np.uint8(BLACK_SCRAMBLED_BYTE)
        return bool(owned_out.all())

    def generate(self, first_block: int, count: int, out: np.ndarray | None = None):
        """Payload bytes for ``count`` consecutive blocks: (uint8 array (count, 32768), controlled, changes)."""
        ws = self._workspace()
        payload = np.empty((count, BLOCK_BYTES), dtype=np.uint8) if out is None else out[:count]
        partial: list[tuple[int, np.ndarray]] = []
        controlled = 0
        changes = 0
        step = self.slice_size
        owned = ws.owned
        for i in range(count):
            block = first_block + i
            lba = self.block_lba(block)
            row = payload[i]
            all_owned = True
            for lo in range(0, BLOCK_BYTES, step):
                hi = min(lo + step, BLOCK_BYTES)
                all_owned &= self._sample_slice(lba, lo, hi, ws, row[lo:hi], owned[lo:hi])
            mask = layout.block_scrambler_mask(lba + layout.PSN_OFFSET)
            row ^= mask
            if all_owned:
                controlled += BLOCK_BYTES
            else:
                controlled += int(np.count_nonzero(owned))
                partial.append((i, owned.copy()))
            if self.read_compatibility:
                changes += layout.apply_periodic_read_compatibility(row, mask, owned)
        if partial:
            blocks = np.array([first_block + i for i, _ in partial], dtype=np.int64)
            seeds = int(self.options.random_seed) + blocks * 1_000_003
            filler = next_bytes_many(seeds, BLOCK_BYTES)
            for row_index, (i, block_owned) in enumerate(partial):
                np.copyto(payload[i], filler[row_index], where=~block_owned)
        return payload, controlled, changes


_CENTRES_F64 = layout.PAYLOAD_CHANNEL_CENTRES.astype(np.float64)
_CENTRES_F64.setflags(write=False)
_OFFSETS_U32 = np.arange(BLOCK_BYTES, dtype=np.uint32)
_OFFSETS_U32.setflags(write=False)


class _BlockWorkspace:
    def __init__(self, size: int):
        f = lambda: np.empty(size, dtype=np.float64)  # noqa: E731
        self.main = tuple(f() for _ in range(6))  # arc, radius, angle, polar, x, y
        self.geometry_work = tuple(f() for _ in range(5))
        self.f64 = (f(), f())
        self.u32 = (np.empty(size, dtype=np.uint32), np.empty(size, dtype=np.uint32))
        self.white = np.empty(size, dtype=bool)
        self.owned = np.empty(BLOCK_BYTES, dtype=bool)
        self.sample = SampleWorkspace(size)


def write_iso(image: RasterImage, options: DvdStreamingOptions, output_path: str,
              progress: Callable[[float, str], None] | None = None,
              should_stop: Callable[[], bool] | None = None,
              workers: int | None = None, chunk_blocks: int = 32, verify: bool = True) -> WriteResult:
    """Streams the ISO to ``output_path + '.part'`` then renames it to ``output_path``.

    The SHA-256 is computed while writing; with ``verify`` the finished file is read back and
    hashed again before the rename.
    """
    generator = BlockGenerator(image, options, slice_size=BLOCK_BYTES)
    total_blocks = generator.total_blocks
    workers = max(1, min(64, workers or os.cpu_count() or 1))
    part_path = output_path + ".part"
    sha = hashlib.sha256()
    controlled = 0
    changes = 0
    started = time.perf_counter()
    sparse = False
    chunks = [(b, min(chunk_blocks, total_blocks - b)) for b in range(0, total_blocks, chunk_blocks)]
    window = max(2, workers * 2)
    last_report = 0.0
    stop_event = threading.Event()

    def job(first: int, count: int):
        if stop_event.is_set():
            return None
        return generator.generate(first, count)

    try:
        ensure_free_space(output_path, options.content_length)
        with open(part_path, "wb") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
            sparse = try_mark_sparse(handle)
            pending: deque = deque()
            next_chunk = 0
            done_blocks = 0
            while pending or next_chunk < len(chunks):
                while next_chunk < len(chunks) and len(pending) < window:
                    pending.append(pool.submit(job, *chunks[next_chunk]))
                    next_chunk += 1
                future = pending.popleft()
                result = future.result()
                if result is None:
                    raise StopRequested()
                data, chunk_controlled, chunk_changes = result
                buffer = memoryview(data).cast("B")
                handle.write(buffer)
                sha.update(buffer)
                controlled += chunk_controlled
                changes += chunk_changes
                done_blocks += data.shape[0]
                now = time.perf_counter()
                if should_stop is not None and should_stop():
                    stop_event.set()
                    for item in pending:
                        item.cancel()
                    raise StopRequested()
                if progress is not None and (now - last_report >= 0.5 or done_blocks == total_blocks):
                    last_report = now
                    progress(done_blocks / total_blocks,
                             f"Writing sectors {done_blocks * 16:,}/{total_blocks * 16:,}")
        digest = sha.hexdigest()
        size = os.path.getsize(part_path)
        if size != options.content_length:
            raise IOError(f"Image size {size} differs from the expected {options.content_length} bytes.")
        if verify:
            check = hashlib.sha256()
            read = 0
            with open(part_path, "rb", buffering=0) as handle:
                buffer = bytearray(16 * 1024 * 1024)
                view = memoryview(buffer)
                while True:
                    if should_stop is not None and should_stop():
                        raise StopRequested()
                    n = handle.readinto(buffer)
                    if not n:
                        break
                    check.update(view[:n])
                    read += n
                    now = time.perf_counter()
                    if progress is not None and now - last_report >= 0.5:
                        last_report = now
                        progress(read / size, "Verifying image")
            if check.hexdigest() != digest:
                raise IOError("The image read back from disk does not match the written data.")
        os.replace(part_path, output_path)
    except BaseException:
        stop_event.set()
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass
        raise
    return WriteResult(output_path, options.output_sectors, total_blocks, options.content_length, digest,
                       controlled, changes, time.perf_counter() - started, workers, sparse)


def dis_metadata(options: DvdStreamingOptions, source_image: str | None, iso_output: str, result: WriteResult) -> dict:
    """The ``.iso.json`` sidecar that DIS's ``FastDvdImageFileWriter`` writes (camelCase)."""
    compat = options.read_compatibility
    return {
        "format": "dvd-nrzi-disc-fill-v2",
        "sourceImage": os.path.abspath(source_image) if source_image else None,
        "isoOutput": os.path.abspath(iso_output),
        "startLba": 0,
        "filesAtOuterRing": False,
        "fillSectors": options.output_sectors,
        "totalSectors": int(options.total_sectors),
        "psnOffset": f"0x{layout.PSN_OFFSET:X}",
        "blockCount": result.blocks,
        "algorithm": "dispersion",
        "fastOutput": True,
        "readCompatibility": options.read_compatibility_mode if compat else layout.READ_COMPAT_OFF,
        "compatibilityChanges": result.compatibility_changes,
        "fastParallelism": result.workers,
        "exactEccEfmReplay": False,
        "finalBoundary": None,
        "dispersionPool": dispersion_pool_json(),
        "constraintStep": 64,
        "constraintStepUsed": False,
        "totalScore": None if compat else 0,
        "totalScoreMaximum": result.controlled_words,
        "scoreMetric": "payload-transition-class-error",
        "normalizedScore": None if compat else 0.0,
        "elapsedSeconds": result.elapsed_seconds,
        "imageMapping": options.image_mapping_json(64),
        "pitchPolynomial": options.pitch_polynomial_json(),
        "iso": {
            "mode": "raw-sector-image",
            "logicalSectorBytes": 2048,
            "imageSectors": options.output_sectors,
            "sparseFile": bool(result.sparse_file),
            "mountableFilesystem": False,
            "hybrid": None,
        },
    }
