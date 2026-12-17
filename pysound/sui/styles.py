from __future__ import annotations

from dataclasses import dataclass

from .font import Font
from .theme import Color, StyleOverrides
from .types import Padding, Size


@dataclass(frozen=True)
class TextStyle:
    color: Color
    font: Font


@dataclass(frozen=True)
class BorderStyle:
    radius: int
    width: int
    color: Color


@dataclass(frozen=True)
class BoxStyle:
    bg: Color
    border: BorderStyle
    padding: Padding


@dataclass(frozen=True)
class LabelStyle(BoxStyle):
    content: TextStyle


@dataclass(frozen=True)
class TextEntryStyle(BoxStyle):
    content: TextStyle
    width: float
    selection: Color
    caret: Color


@dataclass(frozen=True)
class ButtonStyle(BoxStyle):
    content: TextStyle


@dataclass(frozen=True)
class WindowStyle:
    bg: Color


@dataclass(frozen=True)
class FrameStyle(BoxStyle):
    content: TextStyle
    gap: float


@dataclass(frozen=True)
class SliderStyle(BoxStyle):
    horizontal_size: Size
    vertical_size: Size
    thumb_radius: float
    track_width: float
    track: Color
    fill: Color
    indicator: Color


@dataclass(frozen=True)
class KnobStyle(BoxStyle):
    size: int
    track: Color
    fill: Color
    indicator: Color
    content: TextStyle
    arc_span: float
    label_gap: float


@dataclass(frozen=True)
class SegmentedSelectorStyle(BoxStyle):
    gap: float


@dataclass(frozen=True)
class WaveformStyle(BoxStyle):
    size: Size
    axis: Color
    trace: Color


LIGHT: dict[str, StyleOverrides] = {
    'root': {
        'color_accent': '#3b8ed0',
        'color_content': '#303030',
        'color_light_text': '#e9f1fb',
        'color_base': '#ebebeb',
        'color_base_1': '#939ba2',
        'color_surface': '#e3e3e3',
        'color_border': '#bdbdbd',
        'color_muted': '#bdbdbd',
        'color_gray': '#666666',
        'color_secondary': '#979da2',
        'color_secondary_light': '#b3b3b3',
        'radius_1': 4,
        'radius_2': 6,
        'transform_hovered': ['darker', 5],
        'transform_pressed': ['darker', 10],
        'button_border': {'ref': 'bg', 'pipe': [['darker', 3]]},
    },
    'body': {
        'bg': '#00000000',
        'border': {'radius': 0, 'width': 0, 'color': '#00000000'},
        'padding': 0,
        'content': {
            'color': {'ref': 'color_content'},
            'font': {'family': 'Roboto', 'size': 14, 'weight': 400},
        },
    },
    'window': {'bg': {'ref': 'color_base'}},
    'label': {'extends': ['body']},
    'value_label': {
        'extends': ['label'],
        'bg': {'ref': 'color_content'},
        'content': {'color': {'ref': 'color_light_text'}},
        'border': {'radius': {'ref': 'radius_1'}},
        'padding': 4,
    },
    'entry': {
        'extends': ['body'],
        'width': 160,
        'padding': [6, 8],
        'bg': '#ffffff',
        'border': {'radius': {'ref': 'radius_1'}, 'width': 1, 'color': {'ref': 'color_border'}},
        'selection': '#3b8ed066',
        'caret': {'ref': 'color_content'},
    },
    'entry:focused': {
        'extends': ['entry'],
        'border': {'color': {'ref': 'color_accent'}},
    },
    'frame': {
        'extends': ['body'],
        'padding': 12,
        'gap': 4,
        'bg': {'ref': 'color_surface'},
        'border': {
            'radius': {'ref': 'radius_2'},
            'width': 1,
            'color': {'ref': 'bg', 'pipe': [['darker', 10]]},
        },
    },
    'button': {
        'extends': ['body'],
        'padding': [7, 12],
        'bg': {'ref': 'color_accent'},
        'border': {
            'radius': {'ref': 'radius_1'},
            'width': 1,
            'color': {'ref': 'button_border'},
        },
        'content': {'color': {'ref': 'color_light_text'}},
    },
    'button:hovered': {
        'extends': ['button'],
        'bg': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_hovered'}]},
    },
    'button:pressed': {
        'extends': ['button'],
        'bg': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_pressed'}]},
    },
    'button:disabled': {
        'extends': ['button'],
        'content': {'color': {'ref': 'color_muted'}},
    },
    'slider': {
        'extends': ['body'],
        'horizontal_size': [160, 24],
        'vertical_size': [24, 120],
        'thumb_radius': 7.0,
        'track_width': 4.0,
        'track': {'ref': 'color_base_1'},
        'fill': {'ref': 'color_gray'},
        'indicator': {'ref': 'color_accent'},
    },
    'slider:hovered': {
        'extends': ['slider'],
        'indicator': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_hovered'}]},
    },
    'slider:pressed': {
        'extends': ['slider'],
        'indicator': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_pressed'}]},
    },
    'slider:disabled': {'extends': ['slider']},
    'knob': {
        'size': 64,
        'extends': ['slider', 'body'],
        'arc_span': 270,
        'label_gap': 4,
        'fill': {'ref': 'color_accent'},
        'indicator': {'ref': 'color_light_text'},
        'content': {'font': {'size': 12}},
    },
    'knob:hovered': {
        'extends': ['knob'],
        'fill': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_hovered'}]},
    },
    'knob:pressed': {
        'extends': ['knob'],
        'fill': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_pressed'}]},
    },
    'knob:disabled': {
        'extends': ['knob'],
        'fill': {'ref': 'color_muted'},
        'indicator': {'ref': 'color_muted'},
    },
    'segmented': {
        'extends': ['body'],
        'padding': 3,
        'gap': 3,
        'bg': {'ref': 'color_secondary'},
        'border': {'radius': {'ref': 'radius_2'}, 'width': 0, 'color': {'ref': 'bg'}},
    },
    'segment': {
        'extends': ['body'],
        'padding': [5, 12],
        'bg': '#00000000',
        'border': {'radius': {'ref': 'radius_1'}, 'width': 1, 'color': {'ref': 'button_border'}},
        'content': {'color': {'ref': 'color_light_text'}},
    },
    'segment:hovered': {
        'extends': ['segment'],
        'bg': {'ref': 'color_secondary_light'},
    },
    'segment:pressed': {'extends': ['segment:hovered']},
    'segment:disabled': {
        'extends': ['segment'],
        'content': {'color': {'ref': 'color_muted'}},
    },
    'segment:selected': {
        'extends': ['segment'],
        'bg': {'ref': 'color_accent'},
    },
    'segment:selected:hovered': {
        'extends': ['segment:selected'],
        'bg': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_hovered'}]},
    },
    'segment:selected:pressed': {
        'extends': ['segment:selected'],
        'bg': {'ref': 'color_accent', 'pipe': [{'ref': 'transform_pressed'}]},
    },
    'segment:selected:disabled': {
        'extends': ['segment:selected'],
        'content': {'color': {'ref': 'color_muted'}},
    },
    'waveform': {
        'extends': ['body'],
        'size': [360, 90],
        'bg': {'ref': 'color_base'},
        'axis': {'ref': 'color_border'},
        'trace': {'ref': 'color_accent'},
    },
}
