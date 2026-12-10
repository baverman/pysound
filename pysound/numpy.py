from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, overload

import numpy as _np

if TYPE_CHECKING:
    from numpy import (  # noqa: I001
        add as add,
        array as array,
        arange as arange,
        asarray as asarray,
        clip as clip,
        copyto as copyto,
        divide as divide,
        dtype as dtype,
        fft as fft,
        flatnonzero as flatnonzero,
        float32 as float32,
        float64 as float64,
        floating as floating,
        hypot as hypot,
        int16 as int16,
        int32 as int32,
        integer as integer,
        isfinite as isfinite,
        logical_and as logical_and,
        logical_or as logical_or,
        max as max,
        mgrid as mgrid,
        min as min,
        minimum as minimum,
        multiply as multiply,
        ndarray as ndarray,
        pi as pi,
        random as random,
        sqrt as sqrt,
        subtract as subtract,
        tile as tile,
        where as where,
    )
else:
    from numpy import *  # noqa: F403

from .types import AudioBuf, SampleBuf


class _ArrayCreator(Protocol):
    @overload
    def __call__(
        self,
        shape: tuple[int, int],
        *args: Any,
        dtype: type[_np.float32],
        **kwargs: Any,
    ) -> AudioBuf: ...

    @overload
    def __call__(
        self,
        shape: int | tuple[int],
        *args: Any,
        dtype: type[_np.float32],
        **kwargs: Any,
    ) -> SampleBuf: ...

    @overload
    def __call__(self, shape: Any, *args: Any, **kwargs: Any) -> _np.ndarray[Any, Any]: ...


class _Unary(Protocol):
    @overload
    def __call__(self, value: SampleBuf, *args: Any, **kwargs: Any) -> SampleBuf: ...

    @overload
    def __call__(self, value: AudioBuf, *args: Any, **kwargs: Any) -> AudioBuf: ...

    @overload
    def __call__(self, value: Any, *args: Any, **kwargs: Any) -> Any: ...


class _Linspace(Protocol):
    @overload
    def __call__(
        self,
        start: Any,
        stop: Any,
        num: int = ...,
        endpoint: bool = ...,
        retstep: bool = ...,
        *,
        dtype: type[_np.float32],
        axis: int = ...,
        device: str | None = ...,
    ) -> SampleBuf: ...

    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


class _Concatenate(Protocol):
    @overload
    def __call__(
        self,
        arrays: Sequence[SampleBuf],
        axis: int | None = ...,
        out: None = ...,
        *,
        dtype: type[_np.float32] | None = ...,
        casting: str = ...,
    ) -> SampleBuf: ...

    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


class _Interp(Protocol):
    @overload
    def __call__(
        self,
        x: SampleBuf,
        xp: SampleBuf,
        fp: SampleBuf,
        left: float | None = ...,
        right: float | None = ...,
        period: float | None = ...,
    ) -> SampleBuf: ...

    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


empty: _ArrayCreator = _np.empty  # type: ignore[assignment]
zeros: _ArrayCreator = _np.zeros  # type: ignore[assignment]
full: _ArrayCreator = _np.full  # type: ignore[assignment]
sin: _Unary = _np.sin  # type: ignore[assignment]
absolute: _Unary = _np.absolute  # type: ignore[assignment]
abs: _Unary = _np.abs  # type: ignore[assignment]
linspace: _Linspace = _np.linspace  # type: ignore[assignment]
concatenate: _Concatenate = _np.concatenate  # type: ignore[assignment]
interp: _Interp = _np.interp  # type: ignore[assignment]
