from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import cairo

from ..styles import WaveformStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import SizeDef, Widget, resolve_size


class Waveform(Widget):
    """Draw one trace from samples in the range [-1, 1]."""

    style_name = 'waveform'
    style: WaveformStyle

    def __init__(
        self,
        samples: Iterable[float] = (),
        *,
        size: SizeDef = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self._size = size
        self._samples = tuple(samples)

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, WaveformStyle, patches={self.style_name: self._style_overrides}
        )

    def content_size(self) -> Size:
        return resolve_size(self._size, self.style.size)

    def set_samples(self, samples: Iterable[float]) -> None:
        self._samples = tuple(samples)
        self.invalidate_paint()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        super().draw(context, damage)
        bounds = self.content_bounds()
        if min(bounds.width, bounds.height) < 2:
            return
        center = bounds.y + bounds.height / 2
        context.set_line_width(1)
        context.set_source_rgba(*self.style.axis)
        context.move_to(bounds.x, center)
        context.line_to(bounds.x + bounds.width, center)
        context.stroke()
        if len(self._samples) < 2:
            return
        context.set_source_rgba(*self.style.trace)
        for index, value in enumerate(self._samples):
            x = bounds.x + index * (bounds.width - 1) / (len(self._samples) - 1)
            y = center - max(-1.0, min(1.0, value)) * (bounds.height / 2 - 1)
            if index == 0:
                context.move_to(x, y)
            else:
                context.line_to(x, y)
        context.stroke()
