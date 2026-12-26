# SPDX-License-Identifier: MIT
"""Deterministic evidence identities."""

import hashlib

import numpy as np


def array_hash(*items):
    h = hashlib.sha256()
    for x in items:
        v = np.ascontiguousarray(x)
        h.update(str((v.dtype.str, v.shape)).encode("ascii"))
        h.update(v)
    return h.hexdigest()


def ids(a):
    return a.detach().cpu().numpy()


def identity(X, F, v, tag, rigid, idx):
    return array_hash(X[idx], F, v, tag[idx].astype("i"), np.sort(rigid).astype("i8"))


def content_id(fields):
    """Identify a complete deployment payload independently of ZIP metadata."""
    return array_hash(*(value for name in sorted(fields) for value in (name, fields[name])))
