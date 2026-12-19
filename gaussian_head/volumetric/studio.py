"""Interactive native Gaussian Studio with independent controls and matched motion."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from .context import AssetContext, file_sha256
from .studio_tracks import Captures, Track, independent


@dataclass(frozen=True)
class Settings:
    config: Path
    ctx: AssetContext
    tracks: list[Track]
    captures: Captures | None
    size: int
    out: Path
    test: bool
    accelerate: bool
    reuse: bool
    actor_record: dict
    whole_head: bool = False


def actor_record(path: Path, ctx: AssetContext) -> dict:
    """Record the configuration once, before a live asset can change on disk."""
    return {"actor": str(path), "actor_sha256": file_sha256(path),
            "assets_sha256": ctx.actor_hashes()}


def launch(
    config: str | Path,
    *,
    tracks: str | Path | None = None,
    size: int = 960,
    out: str | Path | None = None,
    test: bool = False,
    accelerate: bool = True,
    reuse: bool = True,
    whole_head: bool = False,
) -> int:
    """Start the desktop app on its own Qt main loop, optionally without a display."""
    if size not in (720, 800, 960, 1080, 1280, 1440, 1600, 1920):
        raise ValueError("Choose a supported studio size from 720 to 1920")
    path = Path(config).expanduser().resolve()
    ctx = AssetContext.from_json(path)
    captures = Captures(tracks) if tracks else None
    menu = independent(effort="joint_effort" in ctx.calibration)
    if captures:
        menu.extend(captures.tracks)
    target = Path(out).expanduser().resolve() if out else path.parent / ("studio-test" if test else "stills")
    opt = Settings(path, ctx, menu, captures, size, target, test, accelerate, accelerate and reuse,
                   actor_record(path, ctx), whole_head)
    if test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        target.mkdir(parents=True, exist_ok=True)
    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise RuntimeError("Gaussian Studio needs PySide6. Install the ui extra.") from exc
    from .studio_view import STYLE
    from .studio_window import Studio

    app = QApplication(sys.argv[:1])
    if test and os.name == "nt":
        from PySide6.QtGui import QFontDatabase

        for name in ("segoeui", "seguisb", "segoeuib", "consola"):
            filename = Path(os.environ["WINDIR"]) / "Fonts" / (name + ".ttf")
            if filename.is_file():
                QFontDatabase.addApplicationFont(str(filename))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Studio(opt)

    def fail(*args):
        traceback.print_exception(*args)
        window.failed = True
        if test:
            window.close()

    old_hook = sys.excepthook
    try:
        sys.excepthook = fail
        if test:
            QTimer.singleShot(180000, window.close)
        else:
            area = app.primaryScreen().availableGeometry()
            window.resize(min(1480, area.width() - 42), min(946, area.height() - 62))
        window.show()
        code = app.exec()
    finally:
        sys.excepthook = old_hook
        if window.worker.isRunning():
            window.worker.stop()
            window.worker.wait()
    if window.failed or (test and not window.test_pass):
        return 1
    print("Completed", window.num, "requests")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--tracks", type=Path)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--whole-head", action="store_true")
    parser.add_argument("--live", dest="accelerate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    return launch(**vars(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
