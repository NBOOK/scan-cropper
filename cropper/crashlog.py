"""Crash and error logging for the GUI.

The packaged build has no console, so anything printed to stderr is lost.
Everything worth keeping goes to ``.local/logs/scan_cropper.log`` under the
program directory instead:

* native crashes (access violations, aborts): ``faulthandler`` writes the
  Python stack of every thread at the moment of the crash;
* uncaught Python exceptions on any thread;
* Qt warnings and errors.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
import traceback
from pathlib import Path

LOG_FILENAME = "scan_cropper.log"
LOG_MAX_BYTES = 2 * 1024 * 1024

_log_file = None
_lock = threading.Lock()


def log_path(base_dir: Path) -> Path:
    return base_dir / "logs" / LOG_FILENAME


def write_log(text: str) -> None:
    if _log_file is None:
        return
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with _lock:
        try:
            _log_file.write(f"[{stamp}] {text.rstrip()}\n")
            _log_file.flush()
        except (OSError, ValueError):
            pass


def install(base_dir: Path, version: str) -> Path | None:
    """Start logging; returns the log path, or None if it cannot be opened."""
    global _log_file
    path = log_path(base_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_suffix(path.suffix + ".1"))
        # Line buffered and flushed after every entry: faulthandler writes
        # straight to the file descriptor while the process is dying, so
        # nothing of ours may still be sitting in a Python buffer then.
        _log_file = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None

    write_log(
        f"==== 启动 扫图裁切 {version} | Python {sys.version.split()[0]} "
        f"| {sys.platform} | pid {os.getpid()} ===="
    )
    faulthandler.enable(file=_log_file, all_threads=True)

    previous_hook = sys.excepthook

    def excepthook(exc_type, exc, tb):
        write_log(
            "未捕获的异常：\n"
            + "".join(traceback.format_exception(exc_type, exc, tb))
        )
        if previous_hook is not None and sys.stderr is not None:
            previous_hook(exc_type, exc, tb)

    def thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else "?"
        write_log(
            f"线程 {name} 中未捕获的异常：\n"
            + "".join(
                traceback.format_exception(
                    args.exc_type, args.exc_value, args.exc_traceback
                )
            )
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
    _install_qt_handler()
    return path


def _install_qt_handler() -> None:
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except ImportError:
        return
    levels = {
        QtMsgType.QtDebugMsg: None,
        QtMsgType.QtInfoMsg: None,
        QtMsgType.QtWarningMsg: "Qt 警告",
        QtMsgType.QtCriticalMsg: "Qt 错误",
        QtMsgType.QtFatalMsg: "Qt 致命错误",
    }

    def handler(mode, context, message):
        label = levels.get(mode, "Qt")
        if label is None:
            return
        where = ""
        if context is not None and context.file:
            where = f" ({context.file}:{context.line})"
        write_log(f"{label}{where}: {message}")

    qInstallMessageHandler(handler)


def log_shutdown() -> None:
    write_log("==== 正常退出 ====")
    try:
        faulthandler.disable()
    except Exception:
        pass
