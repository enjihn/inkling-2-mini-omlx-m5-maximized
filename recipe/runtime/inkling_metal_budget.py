"""Set the Metal command-buffer limit for MLX operations encoded by this thread."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path


def _load_library():
    dyld = ctypes.CDLL(None)
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    paths = set()
    for i in range(dyld._dyld_image_count()):
        name = dyld._dyld_get_image_name(i)
        if name and name.endswith(b"/libmlx.dylib"):
            paths.add(Path(os.fsdecode(name)).resolve())
    expected = Path(__file__).resolve().parents[1] / ".scoped-mlx/lib/libmlx.dylib"
    if paths != {expected}:
        raise RuntimeError(f"Expected {expected} in this process. Loaded MLX libraries: {paths}")
    return expected, ctypes.CDLL(str(expected), mode=os.RTLD_NOLOAD)


library_path, _library = _load_library()
_set_limit = _library.inkling_set_buffer_override
_set_limit.argtypes = [ctypes.c_int]
_set_limit.restype = ctypes.c_int


@contextmanager
def prefill_budget():
    previous = _set_limit(50)
    try:
        yield
    finally:
        _set_limit(previous)
