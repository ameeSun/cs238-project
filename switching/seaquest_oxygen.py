"""Versioned, read-only oxygen-bar validation including its dark warning phase."""

from typing import Any, Dict


PIXEL_RULE = "seaquest-row172-x49:112-known-palette-contiguous-remaining-width-v2"


def pixel_check(screen: Any, raw: int) -> Dict[str, Any]:
    import numpy as np
    strip = screen[172,49:112]
    white = (strip == [214,214,214]).all(axis=-1)
    brown = (strip == [163,57,21]).all(axis=-1)
    dark = (strip == [0,0,0]).all(axis=-1)
    remaining = white | dark
    width = int(remaining.sum())
    known = bool((white | brown | dark).all())
    contiguous = bool(np.array_equal(remaining,np.arange(63)<width))
    return dict(rule=PIXEL_RULE,oxygen_raw=raw,pixel_width=width,
        expected_width=min(raw,63),known_palette=known,contiguous=contiguous,
        dark_warning_pixels=int(dark.sum()),
        matches=known and contiguous and 0<=raw<=64 and width==min(raw,63))
