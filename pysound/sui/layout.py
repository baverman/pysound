from __future__ import annotations

from enum import Enum

from .types import Rect, Size


class Align(Enum):
    START = 'start'
    CENTER = 'center'
    END = 'end'
    STRETCH = 'stretch'


type AlignDef = Align | tuple[Align | None, Align | None] | None


def resolve_align(value: AlignDef) -> tuple[Align, Align]:
    if value is None:
        return Align.START, Align.START
    if isinstance(value, Align):
        return value, Align.START
    horizontal, vertical = value
    return horizontal or Align.START, vertical or Align.START


def align(rect: Rect, child: Size, alignment: tuple[Align, Align]) -> Rect:
    x, width = _align_axis(rect.x, rect.width, child[0], alignment[0])
    y, height = _align_axis(rect.y, rect.height, child[1], alignment[1])
    return Rect(x, y, width, height)


def _align_axis(
    start: float, extent: float, preferred: float, alignment: Align
) -> tuple[float, float]:
    if alignment is Align.STRETCH:
        return start, max(preferred, extent)
    if preferred > extent or alignment is Align.START:
        return start, preferred
    if alignment is Align.CENTER:
        return start + (extent - preferred) / 2, preferred
    return start + extent - preferred, preferred


__all__ = ['Align', 'AlignDef', 'align', 'resolve_align']
