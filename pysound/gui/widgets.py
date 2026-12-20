from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ..sui.layout import Align
from ..sui.widgets import Label, Widget
from ..sui.widgets.frame import Frame
from ..sui.widgets.grid import Cell, Grid, HStack, VStack
from ..sui.widgets.knob import Knob as SuiKnob
from ..sui.widgets.segmented import SegmentedSelector
from ..sui.widgets.slider import Slider
from .controls import (
    FieldInfo,
    Knob,
    Radio,
    Scale,
    VScale,
    _control_from_value,
    _control_range,
    _effective_resolution,
    _range_for,
    _value_from_control,
)

ChangeCallback = Callable[[float], None]
DEFAULT_GAP = 8.0
_CONTROL_GAP = 4.0
_SI_PREFIXES: dict[int, str] = dict(enumerate([*'qryzafpnµm', '', *'kMGTPEZYRQ'], -10))

@dataclass
class Control:
    widget: Widget
    set_value: Callable[[float], None]


@dataclass
class Container:
    widget: Widget
    content: Grid


def build_control(
    factory: Any,
    parent: Grid,
    info: FieldInfo,
    command: ChangeCallback,
) -> Control:
    """Build a SUI control for a scalar field."""

    if factory is Scale:
        return _build_slider(info, command, orientation='horizontal')
    if factory is VScale:
        return _build_slider(info, command, orientation='vertical')
    if factory is Radio:
        return _build_radio(info, command)
    if factory is Knob:
        return _build_knob(info, command)

    builder = getattr(factory, 'build', None)
    result = builder(parent, info, command) if builder else factory(parent, info, command)
    if isinstance(result, Control):
        return result
    raise TypeError(f'{_format_path(info.path)}: widget factory must return Control')


def build_container(
    factory: Any,
    parent: Grid,
    *args: Any,
    **options: Any,
) -> Container:
    builder = getattr(factory, 'build', None)
    if builder is None:
        raise TypeError(f'container factory must define build(): {factory!r}')
    result = builder(parent, *args, **options)
    if not isinstance(result, Container):
        raise TypeError('container factory must return Container')
    return result


def new_row(parent: Grid) -> Grid:
    row = HStack(gap=DEFAULT_GAP)
    parent.append(Cell(row, align=Align.STRETCH))
    return row


def pack(
    widget: Widget,
    parent: Grid,
    *,
    padding: float = 4,
    expand: bool = True,
) -> None:
    """Append a widget to a container.

    Cell margins are not part of SUI layout, so ``padding`` is accepted for
    app builder compatibility and ignored here.
    """

    del padding
    alignment = (Align.STRETCH, Align.STRETCH) if expand else None
    parent.append(Cell(widget, align=alignment))


def format_si(value: float) -> str:
    """Format a parameter with three significant digits and an SI prefix."""
    if value == 0:
        return '0'
    if not math.isfinite(value):
        return str(value)

    index = math.floor(math.log10(abs(value)) / 3)
    if index not in _SI_PREFIXES:
        return f'{value:.3g}'
    scaled = value / 1000**index
    text = f'{scaled:.3g}'
    # Rounding a magnitude of 999.5 or more produces 1e+03.
    if 'e' in text:
        index += 1
        if index not in _SI_PREFIXES:
            return f'{value:.3g}'
        text = '-1' if value < 0 else '1'
    return text + _SI_PREFIXES[index]


def _value_formatter(info: FieldInfo) -> Callable[[float], str]:
    minimum, maximum = _range_for(info)

    def format_value(control: float) -> str:
        value = _value_from_control(control, minimum, maximum, info.config.map)
        return format_si(value)

    return format_value


def _build_slider(
    info: FieldInfo,
    command: ChangeCallback,
    *,
    orientation: Literal['horizontal', 'vertical'],
) -> Control:
    config = info.config
    minimum, maximum = _range_for(info)
    control_minimum, control_maximum = _control_range(info)
    resolution = _effective_resolution(config)

    def changed(slider: Slider) -> None:
        command(_value_from_control(slider.value, minimum, maximum, config.map))

    slider = Slider(
        from_=control_minimum,
        to=control_maximum,
        step=resolution,
        orientation=orientation,
        action=changed,
        value_label=_value_formatter(info),
    )

    def set_value(value: float) -> None:
        slider.value = _control_from_value(value, minimum, maximum, config.map)

    content = _labeled_control(info.label, slider)
    return Control(content, set_value)


def _build_radio(info: FieldInfo, command: ChangeCallback) -> Control:
    labels = info.config.choices
    if not labels:
        raise ValueError(f'{_format_path(info.path)}: choices must not be empty')

    def changed(selector: SegmentedSelector) -> None:
        command(float(selector.selected))

    selector = SegmentedSelector(labels, orientation='vertical', action=changed)

    def set_value(value: float) -> None:
        selector.selected = int(value)

    content = _labeled_control(info.label, selector)
    return Control(content, set_value)


def _build_knob(info: FieldInfo, command: ChangeCallback) -> Control:
    config = info.config
    minimum, maximum = _range_for(info)
    control_minimum, control_maximum = _control_range(info)
    resolution = _effective_resolution(config)

    def changed(knob: SuiKnob) -> None:
        command(_value_from_control(knob.value, minimum, maximum, config.map))

    knob = SuiKnob(
        from_=control_minimum,
        to=control_maximum,
        step=resolution,
        action=changed,
        format_value=_value_formatter(info),
    )

    def set_value(value: float) -> None:
        knob.value = _control_from_value(value, minimum, maximum, config.map)

    content = _labeled_control(info.label, knob)
    return Control(content, set_value)


def _labeled_control(label: str, widget: Widget) -> Grid:
    return VStack(
        Cell(Label(label), align=Align.CENTER),
        Cell(widget, align=Align.CENTER),
        gap=_CONTROL_GAP,
    )


class Panel:
    """Default container for nested dataclasses and groups."""

    @classmethod
    def build(
        cls,
        parent: Grid,
        *,
        label: str | None = None,
        orientation: str = 'horizontal',
        padding: float | tuple[float, ...] | None = None,
        gap: float = DEFAULT_GAP,
        border_width: float | None = None,
        bg: Any | None = None,
        **kwargs: Any,
    ) -> Container:
        del parent
        if kwargs:
            names = ', '.join(sorted(kwargs))
            raise TypeError(f'Panel does not support options: {names}')
        style: dict[str, Any] = {}
        if padding is not None:
            style['padding'] = padding
        if border_width is not None:
            style['border'] = {'width': border_width}
        if bg is not None:
            style['bg'] = bg
        content: Grid = (
            HStack(gap=gap) if orientation == 'horizontal' else VStack(gap=gap)
        )
        frame = Frame(content, label=label or '', style=style or None)
        return Container(frame, content)


def _format_path(path: tuple[str, ...]) -> str:
    return '.'.join(path)


__all__ = [
    'DEFAULT_GAP',
    'Container',
    'Control',
    'Panel',
    'build_container',
    'build_control',
    'new_row',
    'pack',
]
