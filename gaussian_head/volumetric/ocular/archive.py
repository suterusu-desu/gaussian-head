"""MIT. Keep actor calibration in a single, relocatable numeric archive."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..context import file_sha256


class _Fields(dict):
    @property
    def files(self):
        return tuple(self)


@contextmanager
def arrays(source):
    if isinstance(source, Mapping):
        yield _Fields(source)
    else:
        with np.load(source, allow_pickle=False) as data:
            yield data


def save(path, rest_mesh, parts):
    output = {"version": np.int32(1), "rest_sha256": np.asarray(file_sha256(rest_mesh))}
    for name, part in parts.items():
        with arrays(part) as data:
            for key in data.files:
                value = data[key]
                if value.dtype.kind not in "iufb" or not np.isfinite(value).all():
                    raise ValueError("Expected finite numeric calibration")
                output[f"{name}.{key}"] = value
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **output)


def read(path, rest_mesh):
    groups = {}
    with np.load(path, allow_pickle=False) as data:
        if not {"version", "rest_sha256"}.issubset(data.files) or len(set(data.files)) != len(data.files):
            raise ValueError("Invalid ocular inventory")
        if data["version"].item() != 1:
            raise ValueError("Unsupported ocular calibration")
        if data["rest_sha256"].item() != file_sha256(rest_mesh):
            raise ValueError("Mismatched ocular rest mesh")
        for key in data.files:
            if key in {"version", "rest_sha256"}:
                continue
            name, dot, item = key.partition(".")
            if name not in {"tarsal", "corneal", "contact", "follow"} or not dot or not item:
                raise ValueError("Unexpected ocular data")
            groups.setdefault(name, {})[item] = data[key]
    if not {"tarsal", "corneal"}.issubset(groups) or ("follow" in groups and "contact" not in groups):
        raise ValueError("Incomplete ocular calibration")
    return groups
