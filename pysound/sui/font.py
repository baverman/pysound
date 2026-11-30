from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cairo

from ._fix_stdlib import cache


@dataclass(frozen=True)
class FontStyle:
    family: str
    size: int
    weight: int


@cache
def get_font_face(family: str, weight: cairo.FontWeight) -> cairo.ToyFontFace:
    return cairo.ToyFontFace(family, cairo.FONT_SLANT_NORMAL, weight)


class Font:
    def __init__(self, style: FontStyle) -> None:
        self.size = float(style.size)
        weight = cairo.FONT_WEIGHT_BOLD if style.weight >= 600 else cairo.FONT_WEIGHT_NORMAL
        self.face = get_font_face(style.family, weight)
        matrix = cairo.Matrix(xx=self.size, yy=self.size)
        self.options = cairo.FontOptions()
        self.options.set_hint_metrics(cairo.HINT_METRICS_OFF)
        self.scaled = cairo.ScaledFont(self.face, matrix, cairo.Matrix(), self.options)

    def text_size(self, text: str) -> tuple[float, float]:
        return self.text_width(text), self.line_height()

    def text_width(self, text: str) -> float:
        extents = self.scaled.text_extents(text)
        return max(extents.width, extents.x_advance)

    def text_advance(self, text: str) -> float:
        return self.scaled.text_extents(text).x_advance

    def line_height(self) -> float:
        ascent, descent, *_ = self.scaled.extents()
        return ascent + descent

    def baseline(self, height: float) -> float:
        ascent, descent, *_ = self.scaled.extents()
        return (height - (ascent + descent)) / 2 + ascent

    def apply(self, context: cairo.Context[Any]) -> None:
        context.set_font_face(self.face)
        context.set_font_size(self.size)
        context.set_font_options(self.options)


@cache
def get_font(style: FontStyle) -> Font:
    """Return a shared font. Callers must not modify it."""
    return Font(style)
