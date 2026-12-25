"""Review plate JSON/image helpers."""

from __future__ import annotations

import json
from pathlib import Path
import re

from PIL import ImageChops


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def absolute(a, b):
    """Pillow silently crops unequal images to their intersection. Reject that."""
    if a.size != b.size or a.mode != b.mode:
        raise ValueError("Mismatched review camera resolution")
    return ImageChops.difference(a, b)


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("Invalid batch name")
    return value
