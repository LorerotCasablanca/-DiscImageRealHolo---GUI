"""The DVD recording chain for many ECC blocks at once on the graphics card (ID, IED, EDC, scrambler, RS-PC PO/PI,
row interleaving), the same arithmetic as dvdgrating.dvd_chain (ECMA-267), plus channel levels with FastEfm.

Used to simulate what the burner will actually write from an image: user data -> the 26 x 91 bytes of every sync
frame (header, EDC, PI and PO included) -> channel levels. Bytes 0..87 and the DSV choices of the recorder are
taken from the main table with a random starting level per frame (the recorder's choices, unknowable here: random
data either way); the hologram's own bytes are all "safe", written exactly as planned up to the frame's sign.

dvd_chain writes 0x00 as the first byte of every sector's ID, which is a DVD-R. The rewritable media carry another
value there (realholo.media), and with it another IED, EDC and parity: sector_info below.
"""
import numpy as np

from dvdgrating import dvd_chain as dc
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm, FRAME_BITS, FRAMES_PER_SECTOR

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None

_SRC = r'''
__device__ __forceinline__ int gmul(const int* EXP, const int* LOG, int a, int b) {
    return (a == 0 || b == 0) ? 0 : EXP[LOG[a] + LOG[b]];
}
// systematic RS parity of ncw codewords; codeword c: bytes at base + r * s_byte (r < nbytes), parity written at
// base + (nbytes + i) * s_byte; base = (c / n_inner) * s_outer + (c % n_inner) * s_inner
extern "C" __global__ void rs_enc(unsigned char* d, long long ncw, long long n_inner, long long s_outer,
                                  long long s_inner, long long s_byte, int nbytes, const int* gen, int npar,
                                  const int* EXP, const int* LOG) {
    __shared__ int sEXP[512], sLOG[256], sgen[17];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sEXP[i] = EXP[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sLOG[i] = LOG[i];
    for (int i = threadIdx.x; i <= npar; i += blockDim.x) sgen[i] = gen[i];
    __syncthreads();
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncw) return;
    long long base = (c / n_inner) * s_outer + (c % n_inner) * s_inner;
    int p[16];
    for (int i = 0; i < 16; i++) p[i] = 0;
    for (int r = 0; r < nbytes; r++) {
        int fb = d[base + r * s_byte] ^ p[0];
        for (int i = 0; i < npar - 1; i++) p[i] = p[i + 1] ^ gmul(sEXP, sLOG, fb, sgen[i + 1]);
        p[npar - 1] = gmul(sEXP, sLOG, fb, sgen[npar]);
    }
    for (int i = 0; i < npar; i++) d[base + (nbytes + i) * s_byte] = (unsigned char)p[i];
}
// EDC over bytes 0..2059 of every 2064-byte data frame, written big-endian into bytes 2060..2063
extern "C" __global__ void edc(unsigned char* fr, long long n, const unsigned int* tbl) {
    __shared__ unsigned int t[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) t[i] = tbl[i];
    __syncthreads();
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    unsigned char* f = fr + k * 2064;
    unsigned int r = 0;
    for (int i = 0; i < 2060; i++) r = t[((r >> 24) ^ f[i]) & 0xFF] ^ (r << 8);
    f[2060] = (unsigned char)(r >> 24); f[2061] = (unsigned char)(r >> 16);
    f[2062] = (unsigned char)(r >> 8); f[2063] = (unsigned char)r;
}
'''
_MOD = None
_CONST = None


def _mod():
    global _MOD, _CONST
    if _MOD is None:
        _MOD = cp.RawModule(code=_SRC)
        _CONST = {"EXP": cp.asarray(dc._EXP.astype(np.int32)), "LOG": cp.asarray(dc._LOG.astype(np.int32)),
                  "TBL": cp.asarray(dc._EDC_TABLE.astype(np.uint32)),
                  "MASKS": cp.asarray(dc.SCRAMBLER_MASKS),
                  "GEN": {k: cp.asarray(np.asarray(v, dtype=np.int32)) for k, v in dc._GEN.items()}}
    return _MOD, _CONST


def _rs(d, ncw, n_inner, s_outer, s_inner, s_byte, nbytes, npar):
    mod, c = _mod()
    mod.get_function("rs_enc")(((ncw + 127) // 128,), (128,),
                               (d, np.int64(ncw), np.int64(n_inner), np.int64(s_outer), np.int64(s_inner),
                                np.int64(s_byte), np.int32(nbytes), c["GEN"][npar], np.int32(npar), c["EXP"], c["LOG"]))


def exact_recording_frames(payloads, first_psn, sector_info=0x00):
    """dvd_chain.build_recording_frames (plain numpy, the reference) for a medium whose sectors carry sector_info
    as the first byte of their ID: 16 x 2048 bytes of user data -> the block's 208 x 182 bytes as recorded."""
    payloads = np.asarray(payloads, dtype=np.uint8).reshape(dc.SECTORS_PER_BLOCK, dc.PAYLOAD_BYTES)
    if first_psn & 0xF:
        raise ValueError("ECC block must start on a 16-sector boundary")
    ecc = np.zeros((dc.ECC_ROWS, dc.ECC_COLUMNS), dtype=np.uint8)
    for s in range(dc.SECTORS_PER_BLOCK):
        frame = dc.build_data_frame(payloads[s], first_psn + s)
        frame[0] = sector_info
        frame[4:6] = dc.rs_parity(frame[0:4], 2)[:, 0]
        edc = dc.compute_edc(frame[:2060].tobytes())
        frame[2060:2064] = [(edc >> 24) & 0xFF, (edc >> 16) & 0xFF, (edc >> 8) & 0xFF, edc & 0xFF]
        frame[12:12 + dc.PAYLOAD_BYTES] ^= dc.scrambler_mask(first_psn + s)
        ecc[s * 12:(s + 1) * 12, :dc.DATA_COLUMNS] = frame.reshape(12, dc.DATA_COLUMNS)
    ecc[dc.DATA_ROWS:, :dc.DATA_COLUMNS] = dc.rs_parity(ecc[:dc.DATA_ROWS, :dc.DATA_COLUMNS], 16)
    ecc[:, dc.DATA_COLUMNS:] = dc.rs_parity(ecc[:, :dc.DATA_COLUMNS].T, 10).T
    return dc.interleave_recording_frames(ecc)


def recording_frames(payload, psn0, sector_info=0x00):
    """payload (B, 16, 2048) uint8 user data (as in the image, unscrambled), psn0 (B,) PSN of every block's first
    sector -> (B, 416, 91) uint8 bytes of the block's sync frames (16 sectors x 26 frames) as the modulator gets them."""
    mod, c = _mod()
    pay = cp.asarray(payload, dtype=cp.uint8)
    B = pay.shape[0]
    psn0 = cp.asarray(np.asarray(psn0, dtype=np.int64))
    psn = (psn0[:, None] + cp.arange(16, dtype=cp.int64)[None, :]).reshape(-1)
    n = B * 16
    fr = cp.zeros((n, 2064), dtype=cp.uint8)
    fr[:, 0] = sector_info
    fr[:, 1] = ((psn >> 16) & 0xFF).astype(cp.uint8)
    fr[:, 2] = ((psn >> 8) & 0xFF).astype(cp.uint8)
    fr[:, 3] = (psn & 0xFF).astype(cp.uint8)
    _rs(fr, n, 1, 2064, 0, 1, 4, 2)                                       # IED
    fr[:, 12:2060] = pay.reshape(n, 2048)
    mod.get_function("edc")(((n + 127) // 128,), (128,), (fr, np.int64(n), c["TBL"]))
    fr[:, 12:2060] ^= c["MASKS"][((psn >> 4) & 0xF)]
    ecc = cp.zeros((B, 208, 182), dtype=cp.uint8)
    ecc[:, :192, :172] = fr.reshape(B, 192, 172)
    _rs(ecc, B * 172, 172, 208 * 182, 1, 182, 192, 16)                    # PO, per column
    _rs(ecc, B * 208, 208, 208 * 182, 182, 1, 172, 10)                    # PI, per row (PO rows too)
    rec = cp.empty_like(ecc)
    src = np.arange(192)
    rec[:, src + src // 12] = ecc[:, :192]
    rec[:, 13 * np.arange(16) + 12] = ecc[:, 192:]
    return rec.reshape(B, 16 * 13 * 2, 91)


def controlled_bytes(kind):
    """(first, end) of the bytes of a sync frame of this kind (0..25) that the image decides: not the sector header
    and the three bytes after it (frame 0; the same columns of the PO row, frame 24), not PI (the last 10 bytes of
    odd frames), not EDC and its parity (bytes 77..80 of frames 23 and 25)."""
    return (15 if kind in (0, 24) else 0), (77 if kind in (23, 25) else 81 if kind % 2 else 91)


def frame_levels(frames_bytes, kinds, start_land):
    """(n, 91) bytes, frame kinds (n,), starting levels (n,) bool -> (n, 1488) int8 +-1 (cupy)."""
    efm = _efm()
    return efm.encode(frames_bytes, CATEGORY_OF[np.asarray(kinds) % FRAMES_PER_SECTOR], np.asarray(start_land, dtype=bool))


_EFM = None


def _efm():
    global _EFM
    if _EFM is None:
        _EFM = FastEfm(cp)
    return _EFM


class IsoReader:
    """User data of whole ECC blocks read from an image (sectors past its end read as the background)."""

    def __init__(self, path, psn_offset=dc.DEFAULT_PSN_OFFSET, background_q=None, sector_info=0x00):
        self.path, self.psn_offset, self.sector_info = path, psn_offset, sector_info
        import os
        self.n_sectors = os.path.getsize(path) // dc.PAYLOAD_BYTES
        self.bg = background_q

    def blocks(self, block_ids):
        b = np.asarray(block_ids, dtype=np.int64)
        out = np.zeros((b.size, 16, dc.PAYLOAD_BYTES), dtype=np.uint8)
        with open(self.path, "rb") as fh:
            for i, k in enumerate(b):
                lba = int(k) * 16
                n = max(0, min(16, self.n_sectors - lba))
                if n:
                    fh.seek(lba * dc.PAYLOAD_BYTES)
                    fh.readinto(memoryview(out[i, :n]).cast("B"))
                if n < 16 and self.bg is not None:
                    for s in range(n, 16):
                        out[i, s] = self.bg ^ dc.scrambler_mask(lba + s + self.psn_offset)
        return out


def levels_of_frames(reader, f, seed=7, *, selected=None):
    """Channel levels (n, 1488) int8 on the card of global sync frames f (increasing), as the burner writes them
    (up to the recorder's own choices: random start level per frame, main table for unsafe bytes)."""
    f = np.asarray(f, dtype=np.int64)
    # Draw before filtering: skipping turns must not change any retained frame's starting sign.
    rng = np.random.default_rng([seed, int(f[0]) if f.size else 0])
    land = rng.random(f.size) < 0.5
    if selected is not None:
        f, land = f[selected], land[selected]
    if not f.size:
        return cp.empty((0, FRAME_BITS), dtype=cp.int8)
    blk = f // (16 * FRAMES_PER_SECTOR)
    ub, inv = np.unique(blk, return_inverse=True)
    pay = reader.blocks(ub)
    rec = recording_frames(pay, ub * 16 + reader.psn_offset, reader.sector_info)   # (nb, 416, 91)
    fb = rec[cp.asarray(inv), cp.asarray(f - blk * 16 * FRAMES_PER_SECTOR)]
    return frame_levels(fb, f % FRAMES_PER_SECTOR, land)
