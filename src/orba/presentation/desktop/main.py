from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from orba.presentation.desktop.composition import (
    SAM_CLIENT_LOGGER_NAMES,
    RuntimePaths,
    compose_desktop,
)
from orba.presentation.desktop.runtime_options import parse_runtime_options


def main(argv: list[str] | None = None) -> int:
    if getattr(sys, "frozen", False):
        # Alembic loads bundled .py files using a filesystem source loader.
        sys.dont_write_bytecode = True
    options, qt_arguments = parse_runtime_options(sys.argv[1:] if argv is None else argv)
    application = QApplication.instance()

    if application is None:
        application = QApplication([sys.argv[0], *qt_arguments])

    application.setApplicationName("ORBA")
    application.setOrganizationName("DNA Origami Analysis")
    application.setQuitOnLastWindowClosed(True)

    paths = RuntimePaths.discover()
    composition = compose_desktop(
        application, runtime_paths=paths, database_path=options.database_path, artifact_root=options.artifact_root,
        sam_server_executable=options.sam_server_executable,
    )
    composition.window.show()
    QTimer.singleShot(0, composition.startup)

    sam_log = paths.user_log_directory / "sam" / "client.log"
    try:
        sam_log.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(sam_log, encoding="utf-8", delay=True)
    except OSError:
        return application.exec()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    loggers = [logging.getLogger(name) for name in SAM_CLIENT_LOGGER_NAMES]
    original_levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    try:
        return application.exec()
    finally:
        for logger, original_level in zip(loggers, original_levels, strict=True):
            logger.removeHandler(handler)
            logger.setLevel(original_level)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
