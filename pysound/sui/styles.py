from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any

from .font import get_font
from .types import Padding

type Color = tuple[float, float, float, float]
type ColorRef = Color | str
type Palette = Mapping[str, Color]
type StyleOverrides = Mapping[str, Any]


@dataclass(frozen=True)
class FontStyle:
    family: str
    size: int
    weight: int


@dataclass(frozen=True)
class LabelStyle[C, F]:
    font: F
    fg: C


@dataclass(frozen=True)
class BorderStyle[C]:
    radius: int
    width: int
    color: C


@dataclass(frozen=True)
class ButtonStateStyle[C]:
    bg: C
    fg: C
    border: BorderStyle[C]


@dataclass(frozen=True)
class ButtonStyle[C, F]:
    font: F
    padding: Padding
    normal: ButtonStateStyle[C]
    hovered: ButtonStateStyle[C]
    pressed: ButtonStateStyle[C]
    disabled: ButtonStateStyle[C]


@dataclass(frozen=True)
class WindowStyle[C]:
    bg: C


@dataclass(frozen=True)
class FrameStyle[C, F]:
    font: F
    padding: Padding
    bg: C
    border: BorderStyle[C]
    fg: C


@dataclass(frozen=True)
class Theme:
    palette: Palette
    label: LabelStyle[ColorRef, FontStyle]
    button: ButtonStyle[ColorRef, FontStyle]
    window: WindowStyle[ColorRef]
    frame: FrameStyle[ColorRef, FontStyle]

    def resolve_color(self, value: ColorRef) -> Color:
        return self.palette[value] if isinstance(value, str) else value


def hex_color(value: str) -> Color:
    channels = bytes.fromhex(value.removeprefix('#'))
    if len(channels) == 3:
        r, g, b = channels
        a = 255
    else:
        r, g, b, a = channels
    return r / 255, g / 255, b / 255, a / 255


_COLOR_FIELDS = frozenset({'bg', 'color', 'fg'})


def merge_style(style: Any, overrides: StyleOverrides, theme: Theme) -> Any:
    if not is_dataclass(style) or isinstance(style, type):
        raise TypeError('style must be a dataclass instance')

    dataclass_fields = fields(style)
    field_names = {field.name for field in dataclass_fields}
    unknown = overrides.keys() - field_names
    if unknown:
        names = ', '.join(sorted(unknown))
        raise TypeError(f'unknown style properties: {names}')

    changes: dict[str, object] = {}
    for field in dataclass_fields:
        name = field.name
        current = getattr(style, name)
        has_override = name in overrides
        value = overrides[name] if has_override else current
        if name in _COLOR_FIELDS:
            changes[name] = theme.resolve_color(value)
        elif isinstance(current, Padding):
            changes[name] = Padding.parse(value)
        elif is_dataclass(current) and not isinstance(current, type):
            nested = value if isinstance(value, Mapping) else {}
            target = current if isinstance(value, Mapping) else value
            merged = merge_style(target, nested, theme)
            changes[name] = get_font(merged) if isinstance(current, FontStyle) else merged
        elif has_override:
            changes[name] = value
    return replace(style, **changes)


LIGHT_PALETTE: Palette = MappingProxyType(
    {
        'primary': hex_color('#2563eb'),
        'primary_hovered': hex_color('#1d4ed8'),
        'primary_pressed': hex_color('#1e40af'),
        'primary_content': hex_color('#ffffff'),
        'secondary': hex_color('#64748b'),
        'secondary_content': hex_color('#ffffff'),
        'accent': hex_color('#0891b2'),
        'accent_hovered': hex_color('#0e7490'),
        'accent_pressed': hex_color('#155e75'),
        'accent_content': hex_color('#ffffff'),
        'base': hex_color('#f8fafc'),
        'base_content': hex_color('#0f172a'),
        'surface': hex_color('#ffffff'),
        'border': hex_color('#cbd5e1'),
        'disabled': hex_color('#e2e8f0'),
        'disabled_content': hex_color('#94a3b8'),
    }
)

BODY_FONT = FontStyle(family='sans-serif', size=14, weight=400)
BUTTON_FG: ColorRef = 'accent_content'
BUTTON_BORDER: BorderStyle[ColorRef] = BorderStyle(radius=5, width=1, color='accent')

DEFAULT_LABEL_STYLE: LabelStyle[ColorRef, FontStyle] = LabelStyle(
    font=BODY_FONT,
    fg='base_content',
)

DEFAULT_BUTTON_STYLE: ButtonStyle[ColorRef, FontStyle] = ButtonStyle(
    font=BODY_FONT,
    padding=Padding(7, 12, 7, 12),
    normal=ButtonStateStyle(
        bg='accent',
        fg=BUTTON_FG,
        border=BUTTON_BORDER,
    ),
    hovered=ButtonStateStyle(
        bg='accent_hovered',
        fg=BUTTON_FG,
        border=replace(BUTTON_BORDER, color='accent_hovered'),
    ),
    pressed=ButtonStateStyle(
        bg='accent_pressed',
        fg=BUTTON_FG,
        border=replace(BUTTON_BORDER, color='accent_pressed'),
    ),
    disabled=ButtonStateStyle(
        bg='disabled',
        fg='disabled_content',
        border=replace(BUTTON_BORDER, color='border'),
    ),
)

DEFAULT_WINDOW_STYLE: WindowStyle[ColorRef] = WindowStyle(bg='base')

DEFAULT_FRAME_STYLE: FrameStyle[ColorRef, FontStyle] = FrameStyle(
    font=BODY_FONT,
    padding=Padding(12, 12, 12, 12),
    bg='surface',
    border=BorderStyle(radius=6, width=1, color='border'),
    fg='base_content',
)

LIGHT_THEME = Theme(
    palette=LIGHT_PALETTE,
    label=DEFAULT_LABEL_STYLE,
    button=DEFAULT_BUTTON_STYLE,
    window=DEFAULT_WINDOW_STYLE,
    frame=DEFAULT_FRAME_STYLE,
)


__all__ = [
    'LIGHT_PALETTE',
    'LIGHT_THEME',
    'BorderStyle',
    'ButtonStateStyle',
    'ButtonStyle',
    'Color',
    'ColorRef',
    'FontStyle',
    'FrameStyle',
    'LabelStyle',
    'Palette',
    'StyleOverrides',
    'Theme',
    'WindowStyle',
    'hex_color',
]
