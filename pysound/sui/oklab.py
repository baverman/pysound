from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .styles import Color

type RGB = tuple[float, float, float]
type OKLCH = tuple[float, float, float]


def _linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _srgb(channel: float) -> float:
    return 12.92 * channel if channel <= 0.0031308 else 1.055 * channel ** (1 / 2.4) - 0.055


def srgb_to_oklch(rgb: RGB) -> OKLCH:
    """Convert sRGB channels in [0, 1] to OKLCH with hue in degrees."""
    r, g, b = map(_linear, rgb)
    l = math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)

    lightness = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    chroma = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a)) % 360
    return (lightness, 0.0, 0.0) if chroma < 1e-7 else (lightness, chroma, hue)


def _linear_rgb(lightness: float, chroma: float, cos_hue: float, sin_hue: float) -> RGB:
    a, b = chroma * cos_hue, chroma * sin_hue
    l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )


def _in_gamut(rgb: RGB) -> bool:
    return all(-1e-7 <= channel <= 1 + 1e-7 for channel in rgb)


def oklch_to_srgb(oklch: OKLCH) -> RGB:
    """Convert OKLCH to sRGB, reducing chroma if the color is outside sRGB."""
    lightness, chroma, hue = oklch
    if lightness <= 0:
        return 0.0, 0.0, 0.0
    if lightness >= 1:
        return 1.0, 1.0, 1.0
    angle = math.radians(hue)
    cos_hue, sin_hue = math.cos(angle), math.sin(angle)
    rgb = _linear_rgb(lightness, chroma, cos_hue, sin_hue)
    if not _in_gamut(rgb):
        low, high = 0.0, chroma
        for _ in range(24):
            mid = (low + high) / 2
            if _in_gamut(_linear_rgb(lightness, mid, cos_hue, sin_hue)):
                low = mid
            else:
                high = mid
        rgb = _linear_rgb(lightness, low, cos_hue, sin_hue)
    r, g, b = rgb
    return _srgb(_clamp(r)), _srgb(_clamp(g)), _srgb(_clamp(b))


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def shift_lightness(color: Color, delta: float) -> Color:
    """Change OKLCH lightness by delta and keep the original alpha."""
    r, g, b, alpha = color
    lightness, chroma, hue = srgb_to_oklch((r, g, b))
    return (*oklch_to_srgb((lightness + delta, chroma, hue)), alpha)
