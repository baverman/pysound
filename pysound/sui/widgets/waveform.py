from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cairo

from ..styles import Color
from ..types import Rect, Size
from . import Widget


@dataclass(frozen=True)
class _WaveformStyle:
    size: Size
    bg: Color
    axis: Color
    trace: Color


class Waveform(Widget):
    """Draw one trace from samples in the range [-1, 1]."""

    style_name = 'waveform'
    style: _WaveformStyle

    def __init__(self, samples: Iterable[float] = (), *, size: Size | None = None) -> None:
        super().__init__()
        self._size = size
        self._samples = tuple(samples)

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(self.style_name, _WaveformStyle)

    @property
    def size(self) -> Size:
        return self.style.size if self._size is None else self._size

    def set_samples(self, samples: Iterable[float]) -> None:
        self._samples = tuple(samples)
        self.invalidate_paint()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        if min(self.bounds.width, self.bounds.height) < 2:
            return
        width, height = self.bounds.width, self.bounds.height
        center = height / 2
        context.set_source_rgba(*self.style.bg)
        context.rectangle(0, 0, width, height)
        context.fill()
        context.set_line_width(1)
        context.set_source_rgba(*self.style.axis)
        context.move_to(0, center)
        context.line_to(width, center)
        context.stroke()
        if len(self._samples) < 2:
            return
        context.set_source_rgba(*self.style.trace)
        for index, value in enumerate(self._samples):
            x = index * (width - 1) / (len(self._samples) - 1)
            y = center - max(-1.0, min(1.0, value)) * (center - 1)
            if index == 0:
                context.move_to(x, y)
            else:
                context.line_to(x, y)
        context.stroke()
