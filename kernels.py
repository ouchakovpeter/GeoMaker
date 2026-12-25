"""The Rust versions of the hottest loops (rust/src/lib.rs), when there is a build of them.

`call(name, *arrays_and_numbers)` runs one, or is None: every caller keeps its NumPy code for that.
In the browser the page's worker provides it from static/kernels.wasm. Run locally, it is the native
library that `python rust/build.py` makes; without one (no Rust installed) nothing changes."""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np


def _native():
    folder = Path(__file__).resolve().parent / "rust" / "target" / "release"
    for name in ("geomaker_kernels.dll", "libgeomaker_kernels.so", "libgeomaker_kernels.dylib"):
        if (folder / name).is_file():
            break
    else:
        return None
    library = ctypes.CDLL(str(folder / name))

    def pointer(a):
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            return ctypes.c_void_p(a.ctypes.data)
        return ctypes.c_double(a) if isinstance(a, float) else ctypes.c_size_t(a)

    return lambda name, *args: getattr(library, name)(*map(pointer, args))


try:
    from kernels_wasm import run as call      # the web version
except ImportError:
    call = None if sys.platform == "emscripten" or os.environ.get("GEOMAKER_NO_RUST") else _native()
