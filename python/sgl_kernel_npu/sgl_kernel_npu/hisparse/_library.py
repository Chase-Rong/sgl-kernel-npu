"""Load a HiSparse DSO once, including its host and compute registrations."""

import os
from pathlib import Path
from threading import RLock

import torch

_library_dir = Path(__file__).resolve().parents[1] / "lib"
_loaded = {}
_lock = RLock()


def load_ops(namespace, filename, variable):
    override = os.environ.get(variable)
    library = (
        Path(override).expanduser().absolute() if override else _library_dir / filename
    )
    with _lock:
        previous = _loaded.get(filename)
        if previous is None or library != previous[0]:
            path = library.resolve()
            if previous is not None and path != previous[1]:
                raise RuntimeError(f"{filename} is already loaded from {previous[1]}")
            if previous is None:
                if not path.is_file():
                    raise RuntimeError(
                        f"Missing HiSparse library {path}. Install a wheel built with "
                        f"--arch-version 3510 --with-hisparse, or set {variable}."
                    )
                torch.ops.load_library(str(path))
            _loaded[filename] = (library, path)
        return getattr(torch.ops, namespace)
