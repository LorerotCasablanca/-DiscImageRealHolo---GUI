"""Bytes -> channel levels for many sync frames at once (numpy or cupy).

Follows the EFMPlus main table from state 1 after each SYNC code, which is exactly what the recorder writes for the
picture's bytes (the engine only uses bytes and strings that leave the recorder no choice there). Where the recorder
does choose (bytes 0..87 and some state-1/4 bytes of the uncontrolled header/parity bytes, and which SYNC variant),
this takes the main table and the primary SYNC: those bytes are random data either way. Each frame's starting level
(land or pit) is given by the caller: on a real disc it is the recorder's DSV decision, unknown, so the simulation
draws it at random.

Frame layout (dvd_chain): frame k of a sector (0..25) is row k // 2, half k % 2. Controlled (payload) bytes:
row 12 (PO parity): none; half 0: all 91 except the 12 header bytes of row 0; half 1: bytes 0..80 except bytes
77..80 of row 11 (EDC); bytes 81..90 of half 1 are PI parity.
"""
import numpy as np

from .. import CHANNEL_BIT_NM
from ..efmplus import FIRST_SYNC_CATEGORIES, SECOND_SYNC_CATEGORIES
from ..tables import default_tables

FRAMES_PER_SECTOR = 26
FRAME_BITS = 1488                       # channel bits of a sync frame (32 of SYNC, 91 bytes of 16)
T_MM = CHANNEL_BIT_NM * 1e-6           # a channel bit along the track


def frame_layout():
    """(26, 91) payload index of each byte of each frame of a sector, -1 where the byte is not ours; (26,) category."""
    pay = np.full((FRAMES_PER_SECTOR, 91), -1, dtype=np.int32)
    cat = np.zeros(FRAMES_PER_SECTOR, dtype=np.int32)
    for k in range(FRAMES_PER_SECTOR):
        row, half = divmod(k, 2)
        cat[k] = (FIRST_SYNC_CATEGORIES if half == 0 else SECOND_SYNC_CATEGORIES)[row]
        if row == 12:
            continue
        for i in range(91):
            col = half * 91 + i
            if col >= 172:                     # PI
                continue
            fb = row * 172 + col
            p = fb - 12
            if 0 <= p < 2048:
                pay[k, i] = p
    return pay, cat


PAYLOAD_OF, CATEGORY_OF = frame_layout()

_ENCODE = r'''
// One lane follows a frame's state machine. Each table entry is 16 signed levels.
extern "C" __global__ void encode_frames(const unsigned char* data, const unsigned int* sync,
        const unsigned char* land, const int* words, const int* next_state, const uint4* levels,
        int frames, uint4* out) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= frames) return;
    unsigned int sw = sync[f];
    int state = 0, start = land[f];
    for (int i = 0; i < 93; ++i) {
        int word;
        if (i < 2) {
            word = i ? (sw & 65535) : (sw >> 16);
        } else {
            int key = 4 * data[91 * f + i - 2] + state;
            word = words[key];
            state = next_state[key];
        }
        uint4 v = levels[65536 * start + word];
        out[93 * f + i] = v;
        start = (v.w >> 24) == 1;
    }
}
'''


class FastEfm:
    def __init__(self, xp=np):
        T = default_tables()
        self.xp = xp
        self.main_word = xp.asarray(T.main_word.astype(np.int32))
        self.main_next = xp.asarray(T.main_next.astype(np.int32) - 1)
        self.sync = xp.asarray(T.sync[0, 0])
        if xp is np:
            self.toggles = T.levels_from_pit
        else:
            levels = np.stack((T.levels_from_pit, T.levels_from_land)).astype(np.int8)
            self.levels = xp.asarray(levels * 2 - 1)
            self._encode = xp.RawKernel(_ENCODE, "encode_frames")

    def encode(self, data, category, start_land):
        """data (F, 91) uint8, category (F,) int, start_land (F,) bool -> (F, 1488) int8, +1 land, -1 pit."""
        xp = self.xp
        data = xp.asarray(data, dtype=xp.uint8, order="C")
        F = data.shape[0]
        category = xp.asarray(category, dtype=xp.int32)
        land = xp.asarray(start_land, dtype=xp.bool_, order="C")
        if data.shape != (F, 91) or category.shape != (F,) or land.shape != (F,):
            raise ValueError("Expected 91 bytes, one sync category and one starting level per frame.")
        if xp is not np:
            out = xp.empty((F, FRAME_BITS), dtype=xp.int8)
            if F:
                self._encode(((F + 127) // 128,), (128,), (data, self.sync[category], land, self.main_word,
                                                           self.main_next, self.levels, np.int32(F), out))
            return out
        sw = self.sync[category]
        words = xp.empty((F, 93), dtype=xp.int32)
        words[:, 0] = (sw >> 16) & 0xFFFF
        words[:, 1] = sw & 0xFFFF
        state = xp.zeros(F, dtype=xp.int32)
        d = data.astype(xp.int32)
        for i in range(91):
            b = d[:, i]
            words[:, 2 + i] = self.main_word[b, state]
            state = self.main_next[b, state]
        toggles = self.toggles[words]
        starts = np.empty_like(words, dtype=np.uint8)
        starts[:, 0] = land
        starts[:, 1:] = toggles[:, :-1, -1]
        np.bitwise_xor.accumulate(starts, axis=1, out=starts)
        toggles ^= starts[:, :, None]
        return toggles.reshape(F, FRAME_BITS).view(np.int8) * 2 - 1


def check_against_engine(n=200, seed=3):
    """Encode frames of real string carriers and filler both ways; returns the share of frames whose user part
    agrees bit for bit (up to the starting level)."""
    from .. import strings
    from ..efmplus import Boundary, EfmPlusEncoder
    rng = np.random.default_rng(seed)
    enc, fast = EfmPlusEncoder(), FastEfm(np)
    periods = [16.0, 14.2, 12.0, 11.09, 10.0, 9.0, 8.5]
    frames = []
    for k in range(n):
        s = strings.get(periods[k % len(periods)], save=False)
        cut = int(rng.integers(0, 92))
        frames.append(np.concatenate([np.asarray(s.data[:cut], dtype=np.uint8), np.full(91 - cut, 0xA5, np.uint8)]))
    frames = np.stack(frames)
    ours = fast.encode(frames, np.zeros(n, dtype=np.int32), np.ones(n, dtype=bool))
    same = 0
    for k in range(n):
        lv, _, _ = enc.encode_sync_frame(frames[k], 0, Boundary(1, 0, True))
        ref = lv[32:].astype(np.int8) * 2 - 1
        a = ours[k, 32:]
        same += int(np.array_equal(a, ref) or np.array_equal(a, -ref))
    return same / n
