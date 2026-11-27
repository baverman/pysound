from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import NotRequired, TypedDict, TypeGuard, cast, get_type_hints

from ._fix_stdlib import cache
from .font import Font, get_font
from .oklab import shift_lightness
from .types import Padding, Size

type Color = tuple[float, float, float, float]
type StyleOverrides = Mapping[str, object]


class StyleRef(TypedDict):
    ref: str
    pipe: NotRequired[list[Sequence[object]]]


@dataclass(frozen=True)
class FontStyle:
    family: str
    size: int
    weight: int


@dataclass(frozen=True)
class TextStyle:
    color: Color
    font: Font


@dataclass(frozen=True)
class LabelStyle:
    content: TextStyle


@dataclass(frozen=True)
class BorderStyle:
    radius: int
    width: int
    color: Color


@dataclass(frozen=True)
class ButtonStyle:
    padding: Padding
    bg: Color
    border: BorderStyle
    content: TextStyle


@dataclass(frozen=True)
class WindowStyle:
    bg: Color


@dataclass(frozen=True)
class FrameStyle:
    padding: Padding
    bg: Color
    border: BorderStyle
    content: TextStyle


@dataclass(frozen=True)
class SliderStyle:
    horizontal_size: Size
    vertical_size: Size
    thumb_radius: float
    track_width: float
    track: Color
    fill: Color
    indicator: Color


@dataclass(frozen=True)
class KnobStyle:
    size: int
    track: Color
    fill: Color
    indicator: Color
    content: TextStyle
    arc_span: float
    label_gap: float


@dataclass(frozen=True)
class Theme:
    styles: Mapping[str, StyleOverrides]

    def resolve[S](
        self, name: str, schema: type[S], *, patches: Mapping[str, StyleOverrides] | None = None
    ) -> S:
        """Resolve an entry and build a dataclass. Patches apply before inheritance."""
        patches = patches or {}
        declaration = self._expand_entry(name, patches, ())
        if name != 'root' and 'root' in self.styles:
            declaration = _merge(self._expand_entry('root', patches, ()), declaration)
        return cast(S, self._build(schema, _evaluate(declaration)))

    def _expand_entry(
        self, name: str, patches: Mapping[str, StyleOverrides], chain: tuple[str, ...]
    ) -> dict[str, object]:
        if name in chain:
            raise ValueError(f'cyclic style inheritance: {" -> ".join((*chain, name))}')
        return self._expand(
            _merge(self.styles[name], patches.get(name, {})), patches, (*chain, name)
        )

    def _expand(
        self,
        declaration: StyleOverrides,
        patches: Mapping[str, StyleOverrides],
        chain: tuple[str, ...],
    ) -> dict[str, object]:
        parents = cast(list[str], declaration.get('extends', []))
        result: dict[str, object] = {}
        for parent in parents:
            result = _merge(result, self._expand_entry(parent, patches, chain))
        own = {
            key: self._expand(value, patches, chain) if isinstance(value, Mapping) else value
            for key, value in declaration.items()
            if key != 'extends'
        }
        return _merge(result, own)

    def _build(self, schema: object, value: object) -> object:
        if schema is Color:
            return _as_color(value)
        if schema is Size and isinstance(value, list):
            return tuple(value)
        if schema is Font:
            return get_font(cast(FontStyle, self._build(FontStyle, value)))
        if schema is Padding:
            if isinstance(value, list):
                value = tuple(value)
            return Padding.parse(cast(float | tuple[float, ...] | Padding, value))

        if isinstance(schema, type) and is_dataclass(schema):
            values = cast(StyleOverrides, value)
            field_types = _style_field_types(schema)
            return schema(
                **{
                    key: self._build(field_type, values[key])
                    for key, field_type in field_types.items()
                    if key in values
                }
            )
        return value


@cache
def _style_field_types(schema: type) -> dict[str, object]:
    hints = get_type_hints(schema)
    return {field.name: hints[field.name] for field in fields(schema)}


def _lighter(value: object, percent: float) -> Color:
    return shift_lightness(_as_color(value), percent / 100)


def _darker(value: object, percent: float) -> Color:
    return shift_lightness(_as_color(value), -percent / 100)


_PIPE_OPERATIONS: Mapping[object, Callable[..., object]] = {
    'lighter': _lighter,
    'darker': _darker,
}


def _is_style_ref(value: object) -> TypeGuard[StyleRef]:
    return isinstance(value, Mapping) and 'ref' in value


def _evaluate(declaration: StyleOverrides) -> dict[str, object]:
    resolved: dict[str, object] = {}
    active: set[str] = set()

    def lookup(name: str) -> object:
        if name in resolved:
            return resolved[name]
        if name in active:
            raise ValueError(f'cyclic style reference: {name}')
        active.add(name)
        resolved[name] = evaluate(declaration[name])
        active.remove(name)
        return resolved[name]

    def evaluate(value: object) -> object:
        if _is_style_ref(value):
            result = lookup(value['ref'])
            for operation, *args in value.get('pipe', []):
                result = _PIPE_OPERATIONS[operation](result, *args)
            return result
        if isinstance(value, Mapping):
            return {key: evaluate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [evaluate(item) for item in value]
        return value

    return {name: lookup(name) for name in declaration}


def _as_color(value: object) -> Color:
    if isinstance(value, str):
        return hex_color(value)
    r, g, b, a = cast(Color, value)
    return float(r), float(g), float(b), float(a)


def _merge(base: StyleOverrides, patch: StyleOverrides) -> dict[str, object]:
    result = dict(base)
    for key, value in patch.items():
        current = result.get(key)
        result[key] = (
            _merge(current, value)
            if isinstance(current, Mapping)
            and isinstance(value, Mapping)
            and 'ref' not in current
            and 'ref' not in value
            else value
        )
    return result


def hex_color(value: str) -> Color:
    channels = bytes.fromhex(value.removeprefix('#'))
    if len(channels) == 3:
        r, g, b = channels
        a = 255
    else:
        r, g, b, a = channels
    return r / 255, g / 255, b / 255, a / 255


__all__ = [
    'BorderStyle',
    'ButtonStyle',
    'Color',
    'FontStyle',
    'FrameStyle',
    'KnobStyle',
    'LabelStyle',
    'SliderStyle',
    'StyleOverrides',
    'TextStyle',
    'Theme',
    'WindowStyle',
    'hex_color',
]
