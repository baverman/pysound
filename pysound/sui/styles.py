from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import cast, get_type_hints

from ._fix_stdlib import cache
from .font import Font, get_font
from .types import Padding

type Color = tuple[float, float, float, float]
type ColorRef = Color | str
type Palette = Mapping[str, Color]
type StyleOverrides = Mapping[str, object]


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
    track: Color
    fill: Color
    indicator: Color


@dataclass(frozen=True)
class KnobStyle:
    track: Color
    fill: Color
    indicator: Color


@dataclass(frozen=True)
class Theme:
    palette: Palette
    styles: Mapping[str, StyleOverrides]

    def __post_init__(self) -> None:
        for name in self.styles:
            self._expand_entry(name, {}, ())

    def resolve_color(self, value: ColorRef) -> Color:
        return self.palette[value] if isinstance(value, str) else value

    def resolve[S](
        self, name: str, schema: type[S], *, patches: Mapping[str, StyleOverrides] | None = None
    ) -> S:
        """Resolve an entry and build a dataclass. Patches apply before inheritance."""
        return cast(S, self._build(schema, self._expand_entry(name, patches or {}, ())))

    def _expand_entry(
        self, name: str, patches: Mapping[str, StyleOverrides], chain: tuple[str, ...]
    ) -> dict[str, object]:
        if name in chain:
            raise ValueError(f'cyclic style inheritance: {" -> ".join((*chain, name))}')
        if name not in self.styles:
            raise ValueError(f'unknown style: {name}')
        return self._expand(
            _merge(self.styles[name], patches.get(name, {})), patches, (*chain, name)
        )

    def _expand(
        self,
        declaration: StyleOverrides,
        patches: Mapping[str, StyleOverrides],
        chain: tuple[str, ...],
    ) -> dict[str, object]:
        parents = declaration.get('extends', [])
        if not isinstance(parents, list) or not all(isinstance(parent, str) for parent in parents):
            raise TypeError('extends must be a list of style names')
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
            return self.resolve_color(cast(ColorRef, value))
        if schema is Font:
            return get_font(cast(FontStyle, self._build(FontStyle, value)))
        if schema is Padding:
            return Padding.parse(cast(float | tuple[float, ...] | Padding, value))

        if isinstance(schema, type) and is_dataclass(schema):
            if not isinstance(value, Mapping):
                raise TypeError(f'{schema.__name__} requires a mapping')
            field_types = _style_field_types(schema)
            return schema(
                **{
                    key: self._build(field_type, value[key])
                    for key, field_type in field_types.items()
                    if key in value
                }
            )
        if isinstance(schema, type) and isinstance(value, schema):
            return value
        raise TypeError(f'expected {schema}, got {value!r}')


@cache
def _style_field_types(schema: type) -> dict[str, object]:
    hints = get_type_hints(schema)
    return {field.name: hints[field.name] for field in fields(schema)}


def _merge(base: StyleOverrides, patch: StyleOverrides) -> dict[str, object]:
    result = dict(base)
    for key, value in patch.items():
        current = result.get(key)
        result[key] = (
            _merge(current, value)
            if isinstance(current, Mapping) and isinstance(value, Mapping)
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
    'ColorRef',
    'FontStyle',
    'FrameStyle',
    'KnobStyle',
    'LabelStyle',
    'Palette',
    'SliderStyle',
    'StyleOverrides',
    'TextStyle',
    'Theme',
    'WindowStyle',
    'hex_color',
]
