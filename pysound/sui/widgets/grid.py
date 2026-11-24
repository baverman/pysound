from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

from ..layout import Align, Auto, CellPlacement, GridLayout, MeasuredCell, Track
from ..styles import StyleOverrides, Theme
from ..types import Padding, Rect, Size
from . import Widget


@dataclass(frozen=True)
class Cell:
    widget: Widget
    row: int = 0
    column: int = 0
    row_span: int = 1
    column_span: int = 1
    horizontal: Align = Align.STRETCH
    vertical: Align = Align.STRETCH

    def _placement(self) -> CellPlacement:
        return CellPlacement(
            self.row, self.column, self.row_span, self.column_span, self.horizontal, self.vertical
        )


class Grid(Widget):
    def __init__(
        self,
        *children: Widget | Cell,
        columns: Sequence[Track],
        rows: Sequence[Track],
        gap: float | tuple[float, float] = 0.0,
        padding: float | tuple[float, ...] | Padding = 0.0,
        style: StyleOverrides | None = None,
        theme: Theme | None = None,
    ) -> None:
        super().__init__(style=style, theme=theme)
        column_gap, row_gap = gap if isinstance(gap, tuple) else (gap, gap)
        self._grid_layout = GridLayout(
            tuple(columns), tuple(rows), column_gap, row_gap, Padding.parse(padding)
        )
        self._cells: list[tuple[Widget, CellPlacement]] = []
        self.overflow: Size = (0, 0)
        for index, child in enumerate(children):
            if isinstance(child, Cell):
                widget, placement = child.widget, child._placement()
            else:
                widget = child
                row, column = divmod(index, len(self._grid_layout.columns))
                placement = CellPlacement(row, column)
            self._grid_layout.validate(placement)
            self._adopt(widget)
            self._cells.append((widget, placement))

    def iter_children(self) -> Iterator[Widget]:
        return (widget for widget, _ in self._cells)

    def _measure_cells(self) -> list[MeasuredCell]:
        return [(placement, widget.size) for widget, placement in self._cells]

    @cached_property
    def size(self) -> Size:
        return self._grid_layout.measure(self._measure_cells())

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        rects, self.overflow = self._grid_layout.arrange(
            self._measure_cells(), bounds.width, bounds.height
        )
        for (child, _), rect in zip(self._cells, rects, strict=True):
            child.layout(rect)


def HStack(
    *children: Widget | Cell,
    gap: float = 0.0,
    padding: float | tuple[float, ...] | Padding = 0.0,
    style: StyleOverrides | None = None,
    theme: Theme | None = None,
) -> Grid:
    if not children:
        raise ValueError('stack must have at least one child')
    cells = [_stack_cell(child, row=0, column=index) for index, child in enumerate(children)]
    return Grid(
        *cells,
        columns=[Auto() for _ in children],
        rows=[Auto()],
        gap=gap,
        padding=padding,
        style=style,
        theme=theme,
    )


def VStack(
    *children: Widget | Cell,
    gap: float = 0.0,
    padding: float | tuple[float, ...] | Padding = 0.0,
    style: StyleOverrides | None = None,
    theme: Theme | None = None,
) -> Grid:
    if not children:
        raise ValueError('stack must have at least one child')
    cells = [_stack_cell(child, row=index, column=0) for index, child in enumerate(children)]
    return Grid(
        *cells,
        columns=[Auto()],
        rows=[Auto() for _ in children],
        gap=gap,
        padding=padding,
        style=style,
        theme=theme,
    )


def _stack_cell(child: Widget | Cell, *, row: int, column: int) -> Cell:
    if isinstance(child, Cell):
        return Cell(child.widget, row, column, horizontal=child.horizontal, vertical=child.vertical)
    return Cell(child, row, column)
