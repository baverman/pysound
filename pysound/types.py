import os
from collections.abc import Iterator
from typing import Any

import numpy as np

type SampleBuf = np.ndarray[
    tuple[int],
    np.dtype[np.float32],
]


type SampleStream = Iterator[SampleBuf]


if os.getenv('PYSOUND_DEBUG') == '1':

    def cast_sample_buf(
        value: np.ndarray[tuple[int], np.dtype[Any]],
    ) -> SampleBuf:
        if value.ndim != 1:
            raise TypeError(f'expected one-dimensional buffer, got {value.shape}')
        if value.dtype != np.float32:
            raise TypeError(f'expected float32 buffer, got {value.dtype}')
        if not value.flags.c_contiguous:
            raise TypeError('expected C-contiguous buffer')
        return value

else:

    def cast_sample_buf(
        value: np.ndarray[tuple[int], np.dtype[Any]],
    ) -> SampleBuf:
        return value


type AudioBuf = np.ndarray[
    tuple[int, int],
    np.dtype[np.float32],
]
