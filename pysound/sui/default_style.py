from types import MappingProxyType

from .styles import Palette, Theme, hex_color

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
        'base-1': hex_color('#cbd5e1'),
        'base_content': hex_color('#0f172a'),
        'surface': hex_color('#ffffff'),
        'border': hex_color('#cbd5e1'),
        'disabled': hex_color('#e2e8f0'),
        'disabled_content': hex_color('#94a3b8'),
    }
)

LIGHT_THEME = Theme(
    palette=LIGHT_PALETTE,
    styles={
        'body': {
            'content': {
                'color': 'base_content',
                'font': {'family': 'sans-serif', 'size': 14, 'weight': 400},
            },
        },
        'window': {'bg': 'base'},
        'label': {'extends': ['body']},
        'frame': {
            'extends': ['body'],
            'padding': 12,
            'bg': 'surface',
            'border': {'radius': 6, 'width': 1, 'color': 'border'},
        },
        'button': {
            'extends': ['body'],
            'padding': (7, 12),
            'bg': 'accent',
            'border': {'radius': 5, 'width': 1, 'color': 'accent'},
            'content': {'color': 'accent_content'},
        },
        'button:hovered': {
            'extends': ['button'],
            'bg': 'accent_hovered',
            'border': {'color': 'accent_hovered'},
        },
        'button:pressed': {
            'extends': ['button'],
            'bg': 'accent_pressed',
            'border': {'color': 'accent_pressed'},
        },
        'button:disabled': {
            'extends': ['button'],
            'bg': 'disabled',
            'border': {'color': 'border'},
            'content': {'color': 'disabled_content'},
        },
        'slider': {'track': 'base-1', 'fill': 'accent', 'indicator': 'accent'},
        'slider:hovered': {
            'extends': ['slider'],
            'fill': 'accent_hovered',
            'indicator': 'accent_hovered',
        },
        'slider:pressed': {
            'extends': ['slider'],
            'fill': 'accent_pressed',
            'indicator': 'accent_pressed',
        },
        'slider:disabled': {
            'extends': ['slider'],
            'fill': 'disabled',
            'indicator': 'disabled',
        },
        'knob': {'extends': ['slider'], 'indicator': 'accent_content'},
        'knob:hovered': {
            'extends': ['knob'],
            'fill': 'accent_hovered',
        },
        'knob:pressed': {
            'extends': ['knob'],
            'fill': 'accent_pressed',
        },
        'knob:disabled': {
            'extends': ['knob'],
            'fill': 'disabled',
            'indicator': 'disabled_content',
        },
    },
)
