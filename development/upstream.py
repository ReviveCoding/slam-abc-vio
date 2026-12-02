"""Origin checks for the five frozen upstream pins, without replacing modules."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys


def _origin(value, expected):
    if not value or Path(value).resolve() != expected:
        raise ImportError(f'Conflicting or missing module origin for {expected.name}')


def _cached(name, expected):
    if name in sys.modules:
        module = sys.modules[name]
        _origin(getattr(module, '__file__', None), expected)
        _origin(getattr(getattr(module, '__spec__', None), 'origin', None), expected)


def load_upstream(source, pins):
    """Use the frozen loader's PIN mapping; verify bytes on every call.

    This adapter is for a fresh, single-threaded worker, not concurrent imports.
    sys.path is restored exactly, including on failure.
    """
    source = Path(source).resolve()
    for filename, blob in pins.items():
        raw = (source / filename).read_bytes()
        digest = hashlib.sha1(f'blob {len(raw)}\0'.encode())
        digest.update(raw)
        if digest.hexdigest() != blob:
            raise ValueError(f'Upstream file mismatch: {filename}')
    expected = {Path(filename).stem: source / filename for filename in pins}
    for name, path in expected.items():
        _cached(name, path)
    original = sys.path[:]
    try:
        sys.path[:] = [str(source)] + [p for p in original if Path(p).resolve() != source]
        importlib.invalidate_caches()
        for name, path in expected.items():
            spec = importlib.util.find_spec(name)
            _origin(getattr(spec, 'origin', None), path)
        module = importlib.import_module('msckf')
        for name, path in expected.items():
            _cached(name, path)
        return module
    finally:
        sys.path[:] = original
