import time, numpy as np
from concurrent.futures import ThreadPoolExecutor
N = 32768
def fresh(_):
    a = np.random.default_rng(0).random(N)
    for _ in range(2000):
        b = a * 1.0001
        c = b + a
        a = c * 0.5
    return a[0]
def inplace(_):
    a = np.random.default_rng(0).random(N); b = np.empty(N); c = np.empty(N)
    for _ in range(2000):
        np.multiply(a, 1.0001, out=b)
        np.add(b, a, out=c)
        np.multiply(c, 0.5, out=a)
    return a[0]
for f in (fresh, inplace):
    for w in (1, 4, 8, 16):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(w) as ex: list(ex.map(f, range(w)))
        dt = time.perf_counter() - t0
        print(f.__name__, w, f"{dt:.3f}s", f"throughput x{w*0+1:.0f}", f"per-task {dt/1:.3f}", f"speedup {w*(base if w>1 else dt)/dt if w>1 else 1:.2f}" if (w==1 and not globals().update(base=dt)) or True else "")
