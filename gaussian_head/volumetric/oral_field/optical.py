# SPDX-License-Identifier: MIT
"""Bounded working sets for metric camera projection, anisotropic integration and its adjoint."""

import ctypes as C
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def ptr(a):
    if a is None:
        return None
    if not a.flags.c_contiguous or a.dtype not in (np.int32, np.float32):
        raise ValueError("Unexpected numeric layout")
    return a.ctypes.data


def project(x, cov, opacity, rgb, view, K, origin, eps):
    R = view[:3, :3]
    camera = x @ R.T + view[:3, 3]
    ray = camera[:, :2] / camera[:, 2:]
    focal = K.diagonal()[:2]
    center = ray * focal + K[:2, 2]
    J = (R[:2][None] - ray[:, :, None] * R[2][None, None]) * (focal / camera[:, 2:])[:, :, None]
    S = J @ cov @ J.transpose(0, 2, 1)
    return np.ascontiguousarray(
        np.column_stack(
            (
                center[:, 0] - int(origin[0]),
                center[:, 1] - int(origin[1]),
                S[:, 0, 0] + eps,
                S[:, 0, 1],
                S[:, 1, 1] + eps,
                camera[:, 2],
                opacity,
                rgb,
            )
        ),
        dtype="f",
    )


def projection_args(row):
    W = row["W"][:3, :3]
    K = row["K"]
    R = row["R"]
    frames = np.ascontiguousarray(np.stack([W, W @ R.T]), dtype="f")
    camera = np.array([K[0, 0], K[1, 1], K[0, 2] - row["box"][0], K[1, 2] - row["box"][1], row["eps"]], "f")
    return frames, camera, float(row["contact"]), float(row["opening"])


class Optical:
    def __init__(self, cache):
        source = Path(__file__).resolve().parent
        inputs = [source / "rays.cpp", source / "train.cpp"]
        token = hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()[:16]
        suffix = ".dll" if os.name == "nt" else ".so"
        library = Path(cache) / ("oral-" + token + suffix)
        if not library.is_file():
            cxx = shutil.which(os.environ.get("CXX", "g++"))
            if not cxx:
                raise FileNotFoundError("Set CXX to a local C++17 compiler")
            options = ["-static"] if os.name == "nt" else ["-fPIC"]
            command = [
                cxx,
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                *options,
                "-o",
                str(library),
                *[str(f) for f in inputs],
            ]
            subprocess.run(
                command,
                check=True,
                cwd=cache,
                env={**os.environ, "TEMP": str(cache), "TMP": str(cache), "TMPDIR": str(cache)},
            )
        dll = C.CDLL(str(library))
        p, i, f = C.c_void_p, C.c_int, C.c_float
        dll.integrate.argtypes = [i] * 3 + [p] * 6 + [i, p, i] + [p] * 4
        dll.integrate.restype = i
        dll.backward.argtypes = [i] * 3 + [p] * 6
        dll.backward.restype = None
        dll.transform.argtypes = [i] + [p] * 6 + [f, f] + [p] * 3
        dll.transform.restype = None
        self.dll = dll

    def integrate(self, G, bg, shape, labels=None, num=0, gradient=False):
        if (
            G.dtype != np.float32
            or G.shape != (len(G), 10)
            or not np.isfinite(G).all()
            or len(G) > np.iinfo(np.int32).max
            or np.any(G[:, [2, 4]] < 0)
            or np.max(abs(G[:, :5]), initial=0.0) > 1.0e8
        ):
            raise ValueError("Invalid ordered field")
        order = np.argsort(G[:, 5], kind="stable").astype("i")
        h, w = map(int, shape)
        if not (0 < h <= 720 and 0 < w <= 720):
            raise ValueError("Outside capture bounds")
        if labels is not None:
            labels = np.ascontiguousarray(labels, dtype="i")
            if labels.shape != (len(G),) or not 0 < num <= 12:
                raise ValueError("Invalid contribution labels")
        elif num:
            raise ValueError("Missing optical labels")
        bg = np.ascontiguousarray(bg, dtype="f")
        if bg.size != 3:
            raise ValueError("Invalid background")
        image = np.empty((h, w, 3), "f")
        trans = np.empty((h, w), "f")
        mixture = np.empty((h, w, num, 4), "f") if num else None
        capacity = h * w * 13 if gradient else 0
        hits = None
        while True:
            if capacity:
                if capacity > 15000000:
                    raise MemoryError("Excessive oral ray count")
                hits = np.empty((capacity, 4), "f")
            count = self.dll.integrate(
                len(G),
                w,
                h,
                ptr(G),
                ptr(order),
                ptr(bg),
                ptr(image),
                ptr(trans),
                ptr(labels),
                num,
                ptr(mixture),
                capacity,
                ptr(hits),
                None,
                None,
                None,
            )
            if count < 0:
                raise FloatingPointError("Invalid number of optical contributions")
            if count <= capacity:
                break
            capacity = count
        return image, mixture, hits[:count] if gradient else None

    def backward(self, G, bg, hits, derivative):
        derivative = np.ascontiguousarray(derivative, dtype="f")
        bg = np.ascontiguousarray(bg, dtype="f")
        out = np.zeros_like(G)
        tail = np.empty_like(derivative)
        h, w, c = derivative.shape
        if (
            bg.size != 3
            or c != 3
            or not (0 < h <= 720 and 0 < w <= 720)
            or G.shape != (len(G), 10)
            or G.dtype != np.float32
            or hits.shape != (len(hits), 4)
            or hits.dtype != np.float32
            or len(hits) > 15_000_000
        ):
            raise ValueError("Invalid adjoint shape")
        labels = hits[:, :2].view(np.int32)
        if (
            np.min(labels, initial=0) < 0
            or np.max(labels[:, 0], initial=-1) >= len(G)
            or np.max(labels[:, 1], initial=-1) >= w * h
        ):
            raise ValueError("Invalid adjoint index")
        self.dll.backward(len(hits), w, h, ptr(G), ptr(bg), ptr(hits), ptr(derivative), ptr(out), ptr(tail))
        return out

    def transform(self, row, D, G, meta, dG=None, gradient=None):
        F, B, contact, opening = meta
        if D.ndim != 2 or D.shape[1] != 10 or D.dtype != np.float32:
            raise ValueError("Invalid fitted field")
        if (
            G.shape != (len(G), 10)
            or row["G"].shape != G.shape
            or row["index"].shape != (len(G),)
            or row["tag"].shape != (len(G),)
            or F.shape != (2, 3, 3)
            or B.shape != (5,)
            or any(x.dtype != np.float32 for x in (row["G"], G, F, B))
            or any(x.dtype != np.int32 for x in (row["index"], row["tag"]))
            or not G.flags.writeable
        ):
            raise ValueError("Invalid carrier mapping")
        if np.max(row["index"], initial=-1) >= len(D) or np.min(row["index"], initial=-1) < -1:
            raise ValueError("Invalid carrier index")
        if dG is not None and (
            dG.shape != G.shape
            or gradient is None
            or gradient.shape != D.shape
            or dG.dtype != np.float32
            or gradient.dtype != np.float32
            or not gradient.flags.writeable
        ):
            raise ValueError("Invalid derivative mapping")
        self.dll.transform(
            len(G),
            ptr(row["G"]),
            ptr(row["index"]),
            ptr(row["tag"]),
            ptr(D),
            ptr(F),
            ptr(B),
            contact,
            opening,
            ptr(G),
            ptr(dG),
            ptr(gradient),
        )
