"""The time left of a running job, from the progress fractions it reports.

The rate is measured over the recent reports only (the last WINDOW_S seconds, or the last half of the run when that is
longer), so a fast first stage does not make a slow second one look short. Between reports the estimate counts down;
when it runs out before the next report, or before enough progress has been seen, there is no estimate. A fraction
that goes back (a new job, a new phase) starts the measurement over.
"""
import math
import time

WINDOW_S = 45.0
MIN_SECONDS = 20.0        # of reports before a first estimate
MIN_PROGRESS = 0.01


class Eta:
    def __init__(self, clock=time.monotonic, min_seconds=MIN_SECONDS):
        self.clock = clock
        self.min_seconds = min_seconds
        self.reset()

    def reset(self):
        self.samples = []         # (time, fraction), fractions increasing
        self.estimate = None      # (time of the estimate, seconds left then)

    def update(self, fraction):
        """A progress report; a negative or None fraction (unknown) changes nothing."""
        if fraction is None or fraction < 0:
            return
        now = self.clock()
        fraction = min(float(fraction), 1.0)
        if self.samples and fraction < self.samples[-1][1] - 1e-3:
            self.reset()
        if self.samples and fraction <= self.samples[-1][1]:
            return
        self.samples.append((now, fraction))
        t0, f0 = self.samples[0]
        if now - t0 < self.min_seconds or fraction - f0 < MIN_PROGRESS:
            self.estimate = None
            return
        start = now - max(WINDOW_S, 0.5 * (now - t0))
        ref = next(i for i, (t, _) in enumerate(self.samples) if t >= start)
        tr, fr = self.samples[min(ref, len(self.samples) - 2)]
        self.estimate = (now, (1.0 - fraction) * (now - tr) / (fraction - fr))

    def seconds_left(self):
        if self.estimate is None:
            return None
        if self.samples and self.samples[-1][1] >= 1.0:
            return 0.0
        left = self.estimate[1] - (self.clock() - self.estimate[0])
        return left if left > 0 else None

    def text(self):
        """'about 4 min left', 'estimating the time left' (running, no estimate yet) or '' (finished)."""
        if self.samples and self.samples[-1][1] >= 1.0:
            return ""
        left = self.seconds_left()
        return "estimating the time left" if left is None else f"about {format_duration(left)} left"


def format_duration(seconds):
    """A rounded duration: '40 s', '3 min', '1 h 20 min'."""
    s = max(0.0, float(seconds))
    if s < 55:
        return f"{max(10, int(math.ceil(s / 10.0)) * 10)} s"
    m = int(math.ceil(s / 60.0))
    if m < 60:
        return f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if m else f"{h} h"
