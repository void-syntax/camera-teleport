"""
Application entry point for INSTANT TRANSMISSION.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback

from PySide6.QtWidgets import QApplication, QMessageBox

from instant_transmission.config import APP_NAME, LOG_FILE, ensure_models, setup_logging
from instant_transmission.ui.interface import InstantTransmissionWindow


def main() -> int:
    debug_console = os.environ.get("IT_DEBUG_CONSOLE", "0") == "1"
    logger = setup_logging(debug_console=debug_console)
    logger.info("Starting %s", APP_NAME)

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)

    def _handle_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        err_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled exception:\n%s", err_text)
        QMessageBox.critical(
            None,
            f"{APP_NAME} — Unexpected Error",
            f"An unexpected error occurred:\n{exc_value}\n\nDetails logged to:\n{LOG_FILE}",
        )

    sys.excepthook = _handle_exception

    try:
        model_paths = ensure_models()
        logger.info("Models verified: %s", {k: str(v) for k, v in model_paths.items()})
    except Exception as exc:
        logger.exception("Model initialization failed")
        QMessageBox.critical(
            None,
            f"{APP_NAME} — Missing Resources",
            f"Failed to load required AI models:\n{exc}\n\nLog file:\n{LOG_FILE}",
        )
        return 1

    try:
        window = InstantTransmissionWindow(model_paths)
        window.show()
    except Exception as exc:
        logger.exception("Failed to initialize application window")
        QMessageBox.critical(
            None,
            f"{APP_NAME} — Startup Error",
            f"Failed to initialize application:\n{exc}\n\nLog file:\n{LOG_FILE}",
        )
        return 1

    exit_code = app.exec()
    logger.info("Exiting %s with code %d", APP_NAME, exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
