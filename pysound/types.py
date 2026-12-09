from __future__ import annotations

from collections.abc import Iterator
from typing import Any, overload

import numpy as np

type Scalar = int | float | np.integer[Any] | np.floating[Any]


class SampleBuf(np.ndarray[tuple[int], np.dtype[np.float32]]):
    @overload  # type: ignore[override,no-overload-impl]
    def __getitem__(self, key: int) -> float: ...

    @overload
    def __getitem__(self, key: slice) -> SampleBuf: ...

    @overload  # type: ignore[override]
    def __add__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __add__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __add__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __radd__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __radd__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __radd__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __sub__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __sub__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __sub__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __rsub__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __rsub__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __rsub__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __mul__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __mul__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __mul__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __rmul__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __rmul__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __rmul__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __truediv__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __truediv__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __truediv__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def __rtruediv__(self, other: AudioBuf) -> AudioBuf: ...

    @overload
    def __rtruediv__(self, other: Scalar | SampleBuf) -> SampleBuf: ...

    def __rtruediv__(self, other: object) -> SampleBuf | AudioBuf:
        raise NotImplementedError

    def __pow__(self, other: Scalar | SampleBuf) -> SampleBuf:  # type: ignore[override]
        raise NotImplementedError

    def __rpow__(self, other: Scalar | SampleBuf) -> SampleBuf:  # type: ignore[override]
        raise NotImplementedError

    def __abs__(self) -> SampleBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def astype(self, dtype: type[np.float32], *args: Any, **kwargs: Any) -> SampleBuf: ...

    @overload
    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> np.ndarray[Any, Any]: ...

    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> SampleBuf | np.ndarray[Any, Any]:
        raise NotImplementedError


class AudioBuf(np.ndarray[tuple[int, int], np.dtype[np.float32]]):
    @overload  # type: ignore[override]
    def __getitem__(self, key: int) -> SampleBuf: ...

    @overload
    def __getitem__(self, key: slice) -> AudioBuf: ...

    @overload
    def __getitem__(self, key: object) -> Any: ...

    def __getitem__(self, key: object) -> Any:
        raise NotImplementedError

    def __add__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __radd__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __sub__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __rsub__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __mul__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __rmul__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __truediv__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __rtruediv__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __pow__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __rpow__(self, other: Scalar | SampleBuf | AudioBuf) -> AudioBuf:  # type: ignore[override]
        raise NotImplementedError

    def __abs__(self) -> AudioBuf:
        raise NotImplementedError

    @overload  # type: ignore[override]
    def astype(self, dtype: type[np.float32], *args: Any, **kwargs: Any) -> AudioBuf: ...

    @overload
    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> np.ndarray[Any, Any]: ...

    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> AudioBuf | np.ndarray[Any, Any]:
        raise NotImplementedError


type AnyBuf = SampleBuf | AudioBuf

type SampleStream = Iterator[SampleBuf]
type AudioStream = Iterator[AudioBuf]
type AnyStream = Iterator[AnyBuf]
