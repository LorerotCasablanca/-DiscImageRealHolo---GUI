# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DvdImageSolver/Encoding/DvdEccBlockEncoder.cs
# (PayloadDirectChannelOffset, RecordingFrameIndex), src/DvdImageSolver/Encoding/DvdDataFrameBuilder.cs
# (payload scrambler masks), src/DvdImageSolver/Solver/DvdReadCompatibilityGuard.cs and
# src/DiscImageStudio.Core/DvdReadCompatibilityModes.cs (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio).
"""DVD ECC-block layout facts used by the byte writer.

A user byte (payload index p in a 16-sector ECC block) is recorded as a 16-channel-bit EFMPlus
codeword at a fixed channel-bit offset inside the block. The writer samples the picture at the
centre of that codeword. The disc applies a per-sector scrambler (XOR mask) before EFMPlus, so
the user byte P = Q XOR mask, where Q is the desired scrambled byte (0xA5 dark, 0x92 bright).
"""
from __future__ import annotations

import numpy as np

SECTOR_COUNT = 16
PAYLOAD_BYTES_PER_SECTOR = 2048
PAYLOAD_BYTES_PER_BLOCK = SECTOR_COUNT * PAYLOAD_BYTES_PER_SECTOR
CHANNEL_BITS_PER_SECTOR = 38688
CHANNEL_BITS_PER_BLOCK = SECTOR_COUNT * CHANNEL_BITS_PER_SECTOR
PSN_OFFSET = 0x30000
_DATA_ROWS = 192
_DATA_COLUMNS = 172
_ECC_COLUMNS = 182
_BYTES_PER_SYNC_FRAME = 91
_BITS_PER_SYNC_FRAME = 1488

SCRAMBLER_PRESETS = (
    0x0001, 0x5500, 0x0002, 0x2A00,
    0x0004, 0x5400, 0x0008, 0x2800,
    0x0010, 0x5000, 0x0020, 0x2001,
    0x0040, 0x4002, 0x0080, 0x0005,
)

READ_COMPAT_OFF = "off"
READ_COMPAT_LEGACY_BRIDGE = "bridge-9b-v1"
READ_COMPAT_PERIODIC = "periodic-9b-16-v1"
READ_COMPAT_CURRENT = READ_COMPAT_PERIODIC


def payload_direct_channel_offset(payload_index: int) -> int:
    sector = payload_index // PAYLOAD_BYTES_PER_SECTOR
    frame_index = 12 + payload_index % PAYLOAD_BYTES_PER_SECTOR
    ecc_row = sector * 12 + frame_index // _DATA_COLUMNS
    ecc_column = frame_index % _DATA_COLUMNS
    recording_row = ecc_row + ecc_row // 12 if ecc_row < _DATA_ROWS else 13 * (ecc_row - 191) - 1
    recording_index = recording_row * _ECC_COLUMNS + ecc_column
    sync_frame = recording_index // _BYTES_PER_SYNC_FRAME
    byte_in_sync_frame = recording_index % _BYTES_PER_SYNC_FRAME
    return sync_frame * _BITS_PER_SYNC_FRAME + 32 + byte_in_sync_frame * 16


def _build_payload_channel_centres() -> np.ndarray:
    p = np.arange(PAYLOAD_BYTES_PER_BLOCK, dtype=np.int64)
    sector = p // PAYLOAD_BYTES_PER_SECTOR
    frame_index = 12 + p % PAYLOAD_BYTES_PER_SECTOR
    ecc_row = sector * 12 + frame_index // _DATA_COLUMNS
    ecc_column = frame_index % _DATA_COLUMNS
    recording_row = np.where(ecc_row < _DATA_ROWS, ecc_row + ecc_row // 12, 13 * (ecc_row - 191) - 1)
    recording_index = recording_row * _ECC_COLUMNS + ecc_column
    offsets = ((recording_index // _BYTES_PER_SYNC_FRAME) * _BITS_PER_SYNC_FRAME + 32
               + (recording_index % _BYTES_PER_SYNC_FRAME) * 16)
    return offsets + 8


PAYLOAD_CHANNEL_CENTRES = _build_payload_channel_centres()
PAYLOAD_CHANNEL_CENTRES.setflags(write=False)


def _build_scrambler_masks() -> np.ndarray:
    masks = np.empty((len(SCRAMBLER_PRESETS), PAYLOAD_BYTES_PER_SECTOR), dtype=np.uint8)
    for preset_index, preset in enumerate(SCRAMBLER_PRESETS):
        scrambler = preset
        for index in range(PAYLOAD_BYTES_PER_SECTOR):
            masks[preset_index, index] = scrambler & 0xFF
            for _ in range(8):
                feedback = ((scrambler >> 14) ^ (scrambler >> 10)) & 1
                scrambler = ((scrambler << 1) | feedback) & 0x7FFF
    return masks


SCRAMBLER_MASKS = _build_scrambler_masks()
SCRAMBLER_MASKS.setflags(write=False)
_BLOCK_MASKS = np.tile(SCRAMBLER_MASKS, (1, SECTOR_COUNT))  # (16, 32768) per mask index
_BLOCK_MASKS.setflags(write=False)


def payload_scrambler_mask(physical_sector_number: int) -> np.ndarray:
    return SCRAMBLER_MASKS[(physical_sector_number >> 4) & 0xF]


def block_scrambler_mask(first_psn: int) -> np.ndarray:
    """Mask for the 32768 payload bytes of an ECC block whose first PSN is 16-aligned."""
    if first_psn & 0xF:
        raise ValueError("ECC block PSN must be aligned to 16 sectors")
    return _BLOCK_MASKS[(first_psn >> 4) & 0xF]


def apply_periodic_read_compatibility(payload: np.ndarray, mask: np.ndarray, owned: np.ndarray) -> int:
    """``DvdReadCompatibilityGuard.ApplySector`` for whole blocks at once.

    ``payload``/``mask``/``owned`` have a trailing dimension that is a multiple of 2048; every 16th
    byte (sector offset 0, 16, ...) that is owned and whose scrambled value is neither 0xA5 nor
    0x9B becomes 0x9B. Returns the number of changes.
    """
    p = payload[..., ::16]
    m = mask[..., ::16]
    q = p ^ m
    change = owned[..., ::16] & (q != 0xA5) & (q != 0x9B)
    count = int(np.count_nonzero(change))
    if count:
        payload[..., ::16] = np.where(change, m ^ np.uint8(0x9B), p)
    return count
