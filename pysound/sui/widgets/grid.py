from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..layout import Align, AlignDef, align, resolve_align
from ..styles import BoxStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import SizeDef, Widget


@dataclass(frozen=True)
class Cell:
    widget: Widget
    row: int | None = None
    column: int | None = None
    row_span: int = 1
    column_span: int = 1
    align: AlignDef = None


@dataclass(frozen=True)
class _PlacedCell:
    widget: Widget
    row: int
    column: int
    row_span: int
    column_span: int
    alignment: tuple[Align, Align]


class Grid(Widget):
    style_name = 'body'
    style: BoxStyle

    def __init__(
        self,
        *children: Widget | Cell,
        rows: int | None = None,
        columns: int | None = None,
        gap: float | tuple[float, float] = 0.0,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self.rows = rows
        self.columns = columns
        self.column_gap, self.row_gap = gap if isinstance(gap, tuple) else (gap, gap)
        self._cells: list[_PlacedCell] = []
        self.overflow: Size = (0.0, 0.0)
        for child in children:
            self.append(child)

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, BoxStyle, patches={self.style_name: self._style_overrides}
        )

    def append(self, child: Widget | Cell) -> None:
        cell = child if isinstance(child, Cell) else Cell(child)
        row_span = min(cell.row_span, self.rows) if self.rows is not None else cell.row_span
        column_span = (
            min(cell.column_span, self.columns) if self.columns is not None else cell.column_span
        )
        auto_row, auto_column = self._next_position(row_span, column_span)
        row = auto_row if cell.row is None else cell.row
        column = auto_column if cell.column is None else cell.column
        placed = _PlacedCell(
            cell.widget,
            row,
            column,
            row_span,
            column_span,
            resolve_align(cell.align),
        )
        self._adopt(cell.widget)
        self._cells.append(placed)
        if 'theme' in self.__dict__:
            cell.widget.set_theme(self.theme)
        self.__dict__.pop('size', None)
        if 'parent' in self.__dict__:
            self.parent.invalidate_layout()

    def _next_position(self, row_span: int, column_span: int) -> tuple[int, int]:
        if not self._cells:
            return 0, 0
        previous = self._cells[-1]
        if self.columns is not None:
            row = previous.row
            column = previous.column + previous.column_span
            if column >= self.columns or column + column_span > self.columns:
                row += 1
                column = 0
            return row, column
        if self.rows is not None:
            row = previous.row + previous.row_span
            column = previous.column
            if row >= self.rows or row + row_span > self.rows:
                row = 0
                column += 1
            return row, column
        return previous.row, previous.column + previous.column_span

    def iter_children(self) -> Iterator[Widget]:
        return (cell.widget for cell in self._cells)

    def content_size(self) -> Size:
        cells, column_count, row_count = self._compact_cells()
        columns = self._natural_tracks(cells, column_count, horizontal=True)
        rows = self._natural_tracks(cells, row_count, horizontal=False)
        return _extent(columns, self.column_gap), _extent(rows, self.row_gap)

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        cells, column_count, row_count = self._compact_cells()
        natural_columns = self._natural_tracks(cells, column_count, horizontal=True)
        natural_rows = self._natural_tracks(cells, row_count, horizontal=False)
        flexible_columns = self._flexible_tracks(cells, column_count, horizontal=True)
        flexible_rows = self._flexible_tracks(cells, row_count, horizontal=False)
        content = self.content_bounds()
        columns = _arrange_tracks(natural_columns, flexible_columns, content.width, self.column_gap)
        rows = _arrange_tracks(natural_rows, flexible_rows, content.height, self.row_gap)
        column_offsets = _offsets(columns, self.column_gap, content.x)
        row_offsets = _offsets(rows, self.row_gap, content.y)
        self.overflow = (
            max(0.0, _extent(columns, self.column_gap) - content.width),
            max(0.0, _extent(rows, self.row_gap) - content.height),
        )
        for cell in cells:
            cell_rect = Rect(
                column_offsets[cell.column],
                row_offsets[cell.row],
                _extent(columns[cell.column : cell.column + cell.column_span], self.column_gap),
                _extent(rows[cell.row : cell.row + cell.row_span], self.row_gap),
            )
            cell.widget.layout(align(cell_rect, cell.widget.size, cell.alignment))

    def _compact_cells(self) -> tuple[list[_PlacedCell], int, int]:
        used_columns: set[int] = set()
        used_rows: set[int] = set()
        for cell in self._cells:
            used_columns.update(range(cell.column, cell.column + cell.column_span))
            used_rows.update(range(cell.row, cell.row + cell.row_span))
        columns = {value: index for index, value in enumerate(sorted(used_columns))}
        rows = {value: index for index, value in enumerate(sorted(used_rows))}
        compact = [
            _PlacedCell(
                cell.widget,
                rows[cell.row],
                columns[cell.column],
                sum(index in used_rows for index in range(cell.row, cell.row + cell.row_span)),
                sum(
                    index in used_columns
                    for index in range(cell.column, cell.column + cell.column_span)
                ),
                cell.alignment,
            )
            for cell in self._cells
        ]
        return compact, len(columns), len(rows)

    def _natural_tracks(
        self, cells: list[_PlacedCell], count: int, *, horizontal: bool
    ) -> list[float]:
        sizes = [0.0] * count
        gap = self.column_gap if horizontal else self.row_gap
        for cell in cells:
            start = cell.column if horizontal else cell.row
            span = cell.column_span if horizontal else cell.row_span
            preferred = cell.widget.size[0 if horizontal else 1]
            contribution = max(0.0, (preferred - gap * (span - 1)) / span)
            for index in range(start, start + span):
                sizes[index] = max(sizes[index], contribution)
        return sizes

    def _flexible_tracks(
        self, cells: list[_PlacedCell], count: int, *, horizontal: bool
    ) -> list[bool]:
        result = [False] * count
        axis = 0 if horizontal else 1
        for cell in cells:
            if cell.alignment[axis] is not Align.STRETCH:
                continue
            start = cell.column if horizontal else cell.row
            span = cell.column_span if horizontal else cell.row_span
            for index in range(start, start + span):
                result[index] = True
        return result


def _extent(sizes: list[float], gap: float) -> float:
    return sum(sizes) + gap * max(0, len(sizes) - 1)


def _arrange_tracks(
    natural: list[float], flexible: list[bool], extent: float, gap: float
) -> list[float]:
    count = sum(flexible)
    if not count:
        return natural.copy()
    fixed = sum(
        size for size, is_flexible in zip(natural, flexible, strict=True) if not is_flexible
    )
    available = max(0.0, extent - gap * max(0, len(natural) - 1) - fixed)
    natural_flexible = sum(
        size for size, is_flexible in zip(natural, flexible, strict=True) if is_flexible
    )
    result = natural.copy()
    for index, is_flexible in enumerate(flexible):
        if not is_flexible:
            continue
        proportional = (
            available / (2 * count)
            if natural_flexible == 0
            else natural[index] / natural_flexible * available / 2
        )
        result[index] = max(natural[index], available / (2 * count) + proportional)
    return result


def _offsets(sizes: list[float], gap: float, start: float) -> list[float]:
    result: list[float] = []
    current = start
    for size in sizes:
        result.append(current)
        current += size + gap
    return result


def HStack(
    *children: Widget | Cell,
    gap: float = 0.0,
    style: StyleOverrides | None = None,
    minsize: SizeDef = None,
) -> Grid:
    return Grid(*children, gap=gap, style=style, minsize=minsize)


def VStack(
    *children: Widget | Cell,
    gap: float = 0.0,
    style: StyleOverrides | None = None,
    minsize: SizeDef = None,
) -> Grid:
    return Grid(*children, columns=1, gap=gap, style=style, minsize=minsize)


__all__ = ['Cell', 'Grid', 'HStack', 'VStack']
