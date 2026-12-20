from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from dataclasses import MISSING, Field, fields, is_dataclass
from pathlib import Path
from typing import Any, cast, get_type_hints

from ..core import InputState
from ..sui import Application, Window
from ..sui.events import EventType, KeyEvent
from ..sui.layout import Align
from ..sui.widgets import Widget
from ..sui.widgets.grid import Cell, Grid, VStack
from ..types import AnyBuf, AnyStream
from .controls import _FIELD_METADATA_KEY, FieldConfig, FieldInfo, Group, Knob, Radio
from .widgets import (
    DEFAULT_GAP,
    Container,
    Control,
    Panel,
    build_container,
    build_control,
    new_row,
    pack,
)


class App[T]:
    """Build and bind a SUI widget tree for a dataclass type."""

    def __init__(
        self,
        description: type[T],
        parent: Grid | None = None,
        *,
        title: str | None = None,
        padding: float = 8,
    ) -> None:
        if not isinstance(description, type) or not is_dataclass(description):
            raise TypeError('description must be a dataclass type')
        self.description = description
        self.parent = parent
        self.title = title or description.__name__
        self.padding = padding
        self.application: Application | None = None
        self.root: Grid | None = None
        self.window: Window | None = None
        self.widgets: dict[str, Widget] = {}
        self._controls: dict[tuple[str, ...], Control] = {}
        self._groups: dict[int, Container] = {}
        self._state: T | None = None
        self._syncing = False
        self._keyboard_started = False
        self._pressed_keys: set[int] = set()

    @property
    def state(self) -> T | None:
        return self._state

    def bind(self, state: T) -> None:
        if not isinstance(state, self.description):
            raise TypeError(f'state must be an instance of {self.description.__name__}')
        self._state = state
        if self.window is not None:
            self._load_state()
            self._start_keyboard()

    def build(self, parent: Grid | None = None) -> App[T]:
        if self.root is not None:
            return self
        target = parent if parent is not None else self.parent
        root: Grid = VStack(gap=DEFAULT_GAP, style={'padding': self.padding})
        self.root = root
        self._build_dataclass(self.description, root, ())
        if self._state is not None:
            self._load_state()
        if target is None:
            self.application = Application()
            self.window = self.application.create_window(self.title, root)
            self._start_keyboard()
        else:
            target.append(Cell(root, align=Align.STRETCH))
        return self

    def widget(self, path: str) -> Widget:
        return self.widgets[path]

    def play(self, generator: AnyStream | Callable[[], AnyBuf | None]) -> None:
        """Run a pysound generator while this app owns the main loop."""

        from ..core import play, scream

        self.build()
        if self._state is None:
            raise RuntimeError('no state is bound')
        self._restore_state()
        application = self._require_application()
        stop = threading.Event()
        worker = threading.Thread(
            target=scream(play),
            args=(self._state, generator),
            kwargs={'stop': stop},
            daemon=True,
        )
        worker.start()
        try:
            application.run()
        finally:
            stop.set()
            worker.join()
            self._save_state()

    def _require_application(self) -> Application:
        if self.application is None:
            raise RuntimeError('app has no window; build it without a parent container')
        return self.application

    def _start_keyboard(self) -> None:
        """Keep the bound state in sync with SDL keyboard events."""

        if self.window is None or not isinstance(self._state, InputState):
            return
        if not self._keyboard_started:
            self.window.add_key_listener(self._handle_key)
            self._keyboard_started = True
        self._sync_keyboard()

    def _handle_key(self, event: KeyEvent) -> None:
        before = len(self._pressed_keys)
        if event.type is EventType.KEY_DOWN:
            self._pressed_keys.add(event.scancode)
        else:
            self._pressed_keys.discard(event.scancode)
        if len(self._pressed_keys) != before:
            self._sync_keyboard()

    def _sync_keyboard(self) -> None:
        if isinstance(self._state, InputState):
            self._state.keys = tuple(sorted(self._pressed_keys))

    def _build_dataclass(
        self,
        model_type: type[Any],
        parent: Grid,
        path: tuple[str, ...],
    ) -> None:
        groups: dict[int, Container] = {}
        hints = get_type_hints(model_type)
        layout = VStack(gap=DEFAULT_GAP)
        parent.append(Cell(layout, align=Align.STRETCH))
        row = new_row(layout)
        new_line = False

        for model_field in fields(model_type):
            if model_field.metadata.get('pysound.ignore'):
                continue
            config = _config_for(model_field)
            if config.hidden:
                continue

            field_type = hints.get(model_field.name, model_field.type)
            field_path = (*path, model_field.name)
            default = _field_default(model_field)
            info = FieldInfo(model_field.name, field_path, field_type, default, config)

            if config.nl and config.group is not None:
                raise ValueError(f'{_format_path(field_path)} cannot use nl and group together')
            if new_line and config.group is None:
                row = new_row(layout)
                new_line = False

            if isinstance(default, Group):
                anonymous = model_field.name.startswith('_')
                options = dict(default.options)
                if anonymous:
                    options['label'] = None
                    options['padding'] = 0
                    options['border_width'] = 0
                    options['bg'] = '#00000000'
                else:
                    options.setdefault('label', info.label)
                container = build_container(
                    default.factory or Panel,
                    row,
                    *default.args,
                    **options,
                )
                pack(container.widget, row, padding=0 if anonymous else 4)
                groups[id(default)] = container
                self._groups[id(default)] = container
                self.widgets[_format_path(field_path)] = container.widget
            elif config.group is not None:
                target = groups.get(id(config.group))
                if target is None:
                    raise ValueError(
                        f'{_format_path(field_path)} refers to a group which must be '
                        'declared earlier in the same dataclass'
                    )
                if not _is_dataclass_type(field_type):
                    raise TypeError(
                        f'{_format_path(field_path)} must be a dataclass to use a group'
                    )
                container = build_container(Panel, target.content, label=info.label)
                pack(container.widget, target.content)
                self._build_dataclass(field_type, container.content, field_path)
            elif _is_dataclass_type(field_type):
                container = build_container(
                    config.widget or Panel,
                    row,
                    label=info.label,
                )
                pack(container.widget, row)
                self._build_dataclass(field_type, container.content, field_path)
            else:
                self._build_control(row, info)

            if config.nl or (isinstance(default, Group) and default.nl):
                new_line = True

    def _build_control(self, parent: Grid, info: FieldInfo) -> None:
        choices = info.config.choices
        convert: Any

        if choices is None:
            if info.type is not float:
                raise TypeError(
                    f'{_format_path(info.path)} has unsupported type {info.type!r}; '
                    'only float fields are currently supported'
                )
            convert = float
            factory = info.config.widget or Knob
        else:
            if info.type is not int:
                raise TypeError(f'{_format_path(info.path)} uses choices and must be an int field')
            convert = int
            factory = info.config.widget or Radio

        def changed(value: float) -> None:
            if self._syncing or self._state is None:
                return
            _set_path(self._state, info.path, convert(value))

        control = build_control(factory, parent, info, changed)
        pack(control.widget, parent, expand=False)
        self._controls[info.path] = control
        self.widgets[_format_path(info.path)] = control.widget

    def _load_state(self) -> None:
        if self._state is None:
            return
        self._syncing = True
        try:
            for path, control in self._controls.items():
                control.set_value(float(_get_path(self._state, path)))
        finally:
            self._syncing = False

    def _state_file(self) -> Path:
        name = Path(sys.argv[0]).stem or self.description.__name__.lower()
        return Path.home() / '.local' / 'state' / 'pysound' / f'{name}.json'

    def _restore_state(self) -> None:
        if self._state is None:
            return
        try:
            values = json.loads(self._state_file().read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(values, dict):
            return

        for path in self._controls:
            value = _get_mapping_path(values, path)
            if value is not MISSING:
                _set_path(self._state, path, value)
        self._load_state()

    def _save_state(self) -> None:
        if self._state is None:
            return
        values: dict[str, Any] = {}
        for control_path in self._controls:
            _set_mapping_path(values, control_path, _get_path(self._state, control_path))
        path = self._state_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(values, indent=2) + '\n')
        temporary.replace(path)


def build[T](
    description: type[T],
    parent: Grid | None = None,
    *,
    title: str | None = None,
    padding: float = 8,
) -> App[T]:
    """Build an app from a root dataclass type."""

    return App(description, parent, title=title, padding=padding).build()


def make[T](description: type[T]) -> T:
    """Recursively construct a dataclass state from annotations and defaults."""

    if not _is_dataclass_type(description):
        raise TypeError('description must be a dataclass type')

    hints = get_type_hints(description)
    values: dict[str, Any] = {}
    for model_field in fields(cast(Any, description)):
        if model_field.default is not MISSING or model_field.default_factory is not MISSING:
            continue
        field_type = hints.get(model_field.name, model_field.type)
        if not _is_dataclass_type(field_type):
            raise TypeError(
                f'{description.__name__}.{model_field.name} has no default and cannot be made'
            )
        values[model_field.name] = make(field_type)
    return description(**values)


def _config_for(model_field: Field[Any]) -> FieldConfig:
    value = model_field.metadata.get(_FIELD_METADATA_KEY)
    return value if isinstance(value, FieldConfig) else FieldConfig()


def _field_default(model_field: Field[Any]) -> Any:
    if model_field.default is not MISSING:
        return model_field.default
    if model_field.default_factory is not MISSING:
        return model_field.default_factory()
    return None


def _is_dataclass_type(value: Any) -> bool:
    return isinstance(value, type) and is_dataclass(value)


def _get_path(state: Any, path: tuple[str, ...]) -> Any:
    value = state
    for name in path:
        value = getattr(value, name)
    return value


def _set_path(state: Any, path: tuple[str, ...], value: Any) -> None:
    target = state
    for name in path[:-1]:
        target = getattr(target, name)
    setattr(target, path[-1], value)


def _get_mapping_path(values: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = values
    for name in path:
        if not isinstance(value, dict) or name not in value:
            return MISSING
        value = value[name]
    return value


def _set_mapping_path(values: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    target = values
    for name in path[:-1]:
        child = target.get(name)
        if not isinstance(child, dict):
            child = {}
            target[name] = child
        target = child
    target[path[-1]] = value


def _format_path(path: tuple[str, ...]) -> str:
    return '.'.join(path)


__all__ = ['App', 'build', 'make']
