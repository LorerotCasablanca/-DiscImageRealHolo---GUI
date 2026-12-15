import time, numpy as np
from concurrent.futures import ThreadPoolExecutor
def make(N, iters):
    def inplace(_):
        a = np.random.default_rng(0).random(N); b = np.empty(N); c = np.empty(N)
        for _ in range(iters):
            np.multiply(a, 1.0001, out=b)
            np.add(b, a, out=c)
            np.multiply(c, 0.5, out=a)
            np.cos(a, out=b)
        return a[0]
    return inplace
for N in (32768, 131072, 524288):
    f = make(N, int(2000*32768/N))
    base = None
    for w in (1, 8, 16):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(w) as ex: list(ex.map(f, range(w)))
        dt = time.perf_counter() - t0
        if base is None: base = dt
        print(N, w, f"{dt:.3f}s speedup {w*base/dt:.2f}")
