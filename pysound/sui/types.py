from __future__ import annotations

from dataclasses import dataclass

type Size = tuple[float, float]
type Position = tuple[int, int]


@dataclass(frozen=True)
class Padding:
    top: float = 0.0
    right: float = 0.0
    bottom: float = 0.0
    left: float = 0.0

    @staticmethod
    def parse(value: float | tuple[float, ...] | Padding) -> Padding:
        if isinstance(value, Padding):
            return value
        if not isinstance(value, tuple):
            value = float(value)
            return Padding(value, value, value, value)

        values = tuple(map(float, value))
        match values:
            case (all_sides,):
                return Padding(all_sides, all_sides, all_sides, all_sides)
            case (vertical, horizontal):
                return Padding(vertical, horizontal, vertical, horizontal)
            case (top, horizontal, bottom):
                return Padding(top, horizontal, bottom, horizontal)
            case (top, right, bottom, left):
                return Padding(top, right, bottom, left)
            case _:
                raise ValueError('padding requires one to four values')


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def translated(self, dx: float, dy: float) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.width, self.height)

    def intersection(self, other: Rect) -> Rect | None:
        x = max(self.x, other.x)
        y = max(self.y, other.y)
        right = min(self.x + self.width, other.x + other.width)
        bottom = min(self.y + self.height, other.y + other.height)
        if right <= x or bottom <= y:
            return None
        return Rect(x, y, right - x, bottom - y)
