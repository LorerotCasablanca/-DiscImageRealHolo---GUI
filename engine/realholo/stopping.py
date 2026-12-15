"""Early stopping for the iterative optimisers (weighted GS, amplitude passes).

The binarisation of the disc (the EFMPlus Viterbi projection) makes the figures of merit plateau after a few passes
and then wander: running a fixed large number of passes mostly costs time. EarlyStop ends a loop once its figure of
merit (lower is better) has not improved by more than `tol` (relative to the best value so far) for `patience`
consecutive passes. tol <= 0 never stops early, which keeps the historical fixed-iteration behaviour.

A file named STOP next to the run's output (stop_file) also ends the loop after the current pass: the GUI uses it for
"finish now and keep the best pass", as opposed to cancelling, which kills the process.
"""
import math
import os


class EarlyStop:
    def __init__(self, tol=0.0, patience=3, stop_file=None, say=print):
        self.tol = float(tol or 0.0)
        self.patience = max(int(patience or 1), 1)
        self.stop_file = stop_file
        self.say = say
        self.best = math.inf
        self.since = 0
        self.reason = None

    def update(self, value):
        """Record the figure of merit of a finished pass; True when the loop should stop now."""
        if self.stop_file and os.path.isfile(self.stop_file):
            self.reason = "stopped on request"
            self.say("early stop: stopped on request (the best pass so far is kept)")
            return True
        if value is None or not math.isfinite(value):
            return False
        if value < self.best * (1.0 - self.tol) or self.best == math.inf:
            self.best = value
            self.since = 0
            return False
        self.since += 1
        if self.tol > 0 and self.since >= self.patience:
            self.reason = f"converged (no relative improvement above {self.tol:g} in {self.patience} passes)"
            self.say(f"early stop: {self.reason}")
            return True
        return False

    def summary(self):
        return {"tolerance": self.tol, "patience": self.patience, "stopped": self.reason}


def from_env(say=print):
    """EarlyStop configured by the environment (REALHOLO_EARLY_STOP_TOL, REALHOLO_EARLY_STOP_PATIENCE,
    REALHOLO_STOP_FILE), for loops whose callers do not pass one explicitly."""
    tol = float(os.environ.get("REALHOLO_EARLY_STOP_TOL", "0") or 0)
    patience = int(os.environ.get("REALHOLO_EARLY_STOP_PATIENCE", "3") or 3)
    return EarlyStop(tol, patience, os.environ.get("REALHOLO_STOP_FILE") or None, say=say)
