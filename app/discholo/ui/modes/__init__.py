"""The output modes, in the order their buttons appear."""
from .hologram import HologramPanel
from .mixed import MixedPanel
from .pictures import ClassicPanel, ColorPanel, LenticularPanel

MODE_PANELS = [HologramPanel, ClassicPanel, LenticularPanel, ColorPanel, MixedPanel]
