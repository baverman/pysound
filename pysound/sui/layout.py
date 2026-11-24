from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from .types import Padding, Rect, Size


@dataclass(frozen=True)
class Fixed:
    size: float

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError('fixed track size must not be negative')


@dataclass(frozen=True)
class Auto:
    pass


@dataclass(frozen=True)
class Dynamic:
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError('dynamic track weight must be positive')


Track = Fixed | Auto | Dynamic


class Align(Enum):
    START = 'start'
    CENTER = 'center'
    END = 'end'
    STRETCH = 'stretch'


@dataclass(frozen=True)
class CellPlacement:
    row: int = 0
    column: int = 0
    row_span: int = 1
    column_span: int = 1
    horizontal: Align = Align.STRETCH
    vertical: Align = Align.STRETCH


type MeasuredCell = tuple[CellPlacement, Size]


@dataclass(frozen=True)
class GridLayout:
    columns: tuple[Track, ...]
    rows: tuple[Track, ...]
    column_gap: float = 0.0
    row_gap: float = 0.0
    padding: Padding = Padding()

    def __post_init__(self) -> None:
        if not self.columns or not self.rows:
            raise ValueError('grid must have at least one row and one column')

    def validate(self, cell: CellPlacement) -> None:
        if cell.row < 0 or cell.column < 0 or cell.row_span < 1 or cell.column_span < 1:
            raise ValueError('invalid grid cell placement')
        if cell.row + cell.row_span > len(self.rows) or cell.column + cell.column_span > len(
            self.columns
        ):
            raise ValueError('grid cell placement exceeds track count')

    def measure(self, cells: Sequence[MeasuredCell]) -> Size:
        columns = self._natural_tracks(cells, horizontal=True, preferred=True)
        rows = self._natural_tracks(cells, horizontal=False, preferred=True)
        return (
            math.ceil(_extent(columns, self.column_gap) + self.padding.left + self.padding.right),
            math.ceil(_extent(rows, self.row_gap) + self.padding.top + self.padding.bottom),
        )

    def arrange(
        self, cells: Sequence[MeasuredCell], width: float, height: float
    ) -> tuple[list[Rect], Size]:
        inner_width = max(0.0, width - self.padding.left - self.padding.right)
        inner_height = max(0.0, height - self.padding.top - self.padding.bottom)
        columns = _allocate(
            self.columns,
            self._natural_tracks(cells, horizontal=True, preferred=False),
            inner_width,
            self.column_gap,
        )
        rows = _allocate(
            self.rows,
            self._natural_tracks(cells, horizontal=False, preferred=False),
            inner_height,
            self.row_gap,
        )
        column_offsets = _offsets(columns, self.column_gap, self.padding.left)
        row_offsets = _offsets(rows, self.row_gap, self.padding.top)
        overflow = (
            math.ceil(max(0.0, _extent(columns, self.column_gap) - inner_width)),
            math.ceil(max(0.0, _extent(rows, self.row_gap) - inner_height)),
        )

        rects = []
        for cell, (child_width, child_height) in cells:
            cell_width = _extent(
                columns[cell.column : cell.column + cell.column_span], self.column_gap
            )
            cell_height = _extent(rows[cell.row : cell.row + cell.row_span], self.row_gap)
            x, w = _align(column_offsets[cell.column], cell_width, child_width, cell.horizontal)
            y, h = _align(row_offsets[cell.row], cell_height, child_height, cell.vertical)
            rects.append(Rect(x, y, w, h))
        return rects, overflow

    def _natural_tracks(
        self, cells: Sequence[MeasuredCell], *, horizontal: bool, preferred: bool
    ) -> list[float]:
        tracks = self.columns if horizontal else self.rows
        gap = self.column_gap if horizontal else self.row_gap
        sizes = [track.size if isinstance(track, Fixed) else 0.0 for track in tracks]
        sizable = [
            isinstance(track, Auto) or (preferred and isinstance(track, Dynamic))
            for track in tracks
        ]
        spans = []
        for cell, child_size in cells:
            start = cell.column if horizontal else cell.row
            span = cell.column_span if horizontal else cell.row_span
            desired = child_size[0 if horizontal else 1]
            if span == 1:
                if sizable[start]:
                    sizes[start] = max(sizes[start], desired)
            else:
                spans.append((start, span, desired))

        for start, span, desired in spans:
            candidates = [index for index in range(start, start + span) if sizable[index]]
            if candidates:
                extra = max(0.0, desired - _extent(sizes[start : start + span], gap))
                share = extra / len(candidates)
                for index in candidates:
                    sizes[index] += share
        return sizes


def _extent(sizes: list[float], gap: float) -> float:
    return sum(sizes) + gap * (len(sizes) - 1)


def _allocate(
    tracks: tuple[Track, ...], sizes: list[float], available: float, gap: float
) -> list[float]:
    remaining = max(0.0, available - gap * (len(tracks) - 1) - sum(sizes))
    dynamic_weight = sum(track.weight for track in tracks if isinstance(track, Dynamic))
    if dynamic_weight:
        for index, track in enumerate(tracks):
            if isinstance(track, Dynamic):
                sizes[index] = remaining * track.weight / dynamic_weight
    return sizes


def _offsets(sizes: list[float], gap: float, start: float) -> list[float]:
    result: list[float] = []
    current = start
    for size in sizes:
        result.append(current)
        current += size + gap
    return result


def _align(start: float, extent: float, desired: float, align: Align) -> tuple[float, float]:
    if align is Align.STRETCH:
        return start, extent
    if align is Align.CENTER:
        return start + (extent - desired) / 2, desired
    if align is Align.END:
        return start + extent - desired, desired
    return start, desired
