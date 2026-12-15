import time, math, numpy as np
from dis_classic.geometry import DvdTrackGeometry
from dis_classic import layout
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
L = G['T']*38688.0*(G['nm']*1e-6)
t0=time.perf_counter()
g = DvdTrackGeometry(G['inner'], G['outer'], L, G['l'], G['q'], G['c'])
print("build", time.perf_counter()-t0, "segments", g.segment_count, "pitch", g.track_pitch_mm)
rng = np.random.default_rng(1)
arcs = np.concatenate([rng.uniform(0, L, 20000), [0.0, -1.0, L, L*1.1, 1e-9]])
r, a = g.at_arc_length_fast_array(arcs)
bad = 0
for i, s in enumerate(arcs):
    rs, as_ = g.at_arc_length_fast(float(s))
    if rs != r[i] or as_ != a[i]: bad += 1
print("cubic mismatches", bad)
gc = DvdTrackGeometry(24.0, 58.0, 1024*38688.0*(133.3e-6)*100)
arcs2 = rng.uniform(0, gc.track_length_mm, 20000)
r2, a2 = gc.at_arc_length_fast_array(arcs2)
bad = sum(1 for i,s in enumerate(arcs2) if gc.at_arc_length_fast(float(s)) != (r2[i], a2[i]))
print("const mismatches", bad, gc.track_pitch_mm)
print("centres", layout.PAYLOAD_CHANNEL_CENTRES[:3], layout.payload_direct_channel_offset(0)+8, bool(np.all(np.diff(layout.PAYLOAD_CHANNEL_CENTRES)>0)))
print("centres max", layout.PAYLOAD_CHANNEL_CENTRES.max(), 16*38688)
ok = all(layout.payload_direct_channel_offset(p)+8 == layout.PAYLOAD_CHANNEL_CENTRES[p] for p in range(0,32768,7))
print("centres scalar ok", ok)
