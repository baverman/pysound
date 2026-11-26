from .styles import Theme

LIGHT_THEME = Theme(
    styles={
        'root': {
            'color_accent': '#3b8ed0',
            'color_content': '#1a1a1a',
            'color_light_text': '#dce4ee',
            'color_base': '#ebebeb',
            'color_base_1': '#939ba2',
            'color_surface': '#dbdbdb',
            'color_border': '#a6a6a6',
            'color_muted': '#bdbdbd',
            'color_gray': '#666666',
            'color_secondary': '#979da2',
            'color_secondary_light': '#b3b3b3',
        },
        'body': {
            'content': {
                'color': {'ref': 'color_content'},
                'font': {'family': 'Roboto', 'size': 14, 'weight': 400},
            },
        },
        'window': {'bg': {'ref': 'color_base'}},
        'label': {'extends': ['body']},
        'frame': {
            'extends': ['body'],
            'padding': 12,
            'bg': {'ref': 'color_surface'},
            'border': {'radius': 6, 'width': 1, 'color': {'ref': 'color_border'}},
        },
        'button': {
            'extends': ['body'],
            'padding': [7, 12],
            'bg': {'ref': 'color_accent'},
            'border': {
                'radius': 5,
                'width': 1,
                'color': {'ref': 'bg', 'pipe': [['darker', 3]]},
            },
            'content': {'color': {'ref': 'color_light_text'}},
        },
        'button:hovered': {
            'extends': ['button'],
            'bg': {'ref': 'color_accent', 'pipe': [['darker', 5]]},
        },
        'button:pressed': {
            'extends': ['button'],
            'bg': {'ref': 'color_accent', 'pipe': [['darker', 10]]},
        },
        'button:disabled': {
            'extends': ['button'],
            'content': {'color': {'ref': 'color_muted'}},
        },
        'slider': {
            'track': {'ref': 'color_base_1'},
            'fill': {'ref': 'color_gray'},
            'indicator': {'ref': 'color_accent'},
        },
        'slider:hovered': {
            'extends': ['slider'],
            'indicator': {'ref': 'color_accent', 'pipe': [['darker', 5]]},
        },
        'slider:pressed': {
            'extends': ['slider'],
            'indicator': {'ref': 'color_accent', 'pipe': [['darker', 10]]},
        },
        'slider:disabled': {'extends': ['slider']},
        'knob': {
            'extends': ['slider'],
            'fill': {'ref': 'color_accent'},
            'indicator': {'ref': 'color_light_text'},
        },
        'knob:hovered': {
            'extends': ['knob'],
            'fill': {'ref': 'color_accent', 'pipe': [['darker', 5]]},
        },
        'knob:pressed': {
            'extends': ['knob'],
            'fill': {'ref': 'color_accent', 'pipe': [['darker', 10]]},
        },
        'knob:disabled': {
            'extends': ['knob'],
            'fill': {'ref': 'color_muted'},
            'indicator': {'ref': 'color_muted'},
        },
        'segmented': {
            'bg': {'ref': 'color_secondary'},
            'unselected_hover': {'ref': 'color_secondary_light'},
            'unselected_text': {'ref': 'color_light_text'},
        },
        'waveform': {
            'bg': {'ref': 'color_base'},
            'axis': {'ref': 'color_border'},
            'trace': {'ref': 'color_accent'},
        },
    },
)
