"""The single-layer DVD media an image can be made for: write-once DVD-R, rewritable DVD-RW and DVD+RW.

The medium does not change the bytes of an image; the spiral does, and every disc type needs its own calibration.
What the medium decides:

  sector_information  the first byte of the ID of every sector of the data zone, which the recorder writes: 0x00 on a
                      DVD-R (ECMA-359 16.1), 0x20 on a DVD-RW (ECMA-338 17.1: reflectivity of 40 % at most), 0x62 on
                      a DVD+RW (ECMA-337 13.1.1: groove tracking, reflectivity of 40 % at most, rewritable data);
                      values as in DiscImageStudio's docs/PHYSICAL_MODEL_AUDIT.md. IED, EDC and the PO / PI parity
                      over those bytes follow from it. They all sit where the image decides nothing
                      (chain.controlled_bytes), and tests/selftest.py and scripts/verify_iso.py check for each
                      medium that the frames the image does decide are written as planned.
  rewritable          a used disc can be erased (DVD-RW) or written over (DVD+RW): scripts/burn_iso.ps1.
  reflectivity        the range the standards ask of the unrecorded disc. Medium.light, the light expected in the
                      image relative to a DVD-R for the viewing key, is the ratio of the mid ranges: it assumes the
                      same modulation by the marks. An estimate, not a measurement.

Not here: DVD-RAM (zoned, 43152 channel bits per sector, land and groove) and the dual-layer media, whose track is not
the single spiral of this model.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Medium:
    id: str
    label: str
    sector_information: int
    rewritable: bool
    reflectivity: tuple

    @property
    def light(self):
        return sum(self.reflectivity) / sum(MEDIA[DEFAULT].reflectivity)


MEDIA = {m.id: m for m in (Medium("dvd-r", "DVD-R", 0x00, False, (0.45, 0.85)),
                           Medium("dvd-rw", "DVD-RW", 0x20, True, (0.18, 0.30)),
                           Medium("dvd+rw", "DVD+RW", 0x62, True, (0.18, 0.30)))}
DEFAULT = "dvd-r"


def medium_of(meta):
    """The medium an image's sidecar names; images made before the sidecar named one are DVD-R."""
    return MEDIA[(meta or {}).get("media") or DEFAULT]
