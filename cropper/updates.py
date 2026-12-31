"""GitHub release checks and unattended updates for the Windows portable build."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest, QSslSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from cropper import crashlog
from cropper.installer import EXE, HELPER, MAX_DOWNLOAD, RELEASES


REPOSITORY = "NBOOK/scan-cropper"
LATEST_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
CHECK_INTERVAL = 24 * 60 * 60
IDLE_SECONDS = 10


def windows_asset(data: bytes, tag: str) -> tuple[int, str]:
    """Use the official release's file size and digest, never a supplied download URL."""
    name = f"ScanCropper-{tag.removeprefix('v')}-windows-x64.zip"
    assets = json.loads(data).get("assets")
    if isinstance(assets, list):
        for item in assets:
            if not isinstance(item, dict) or item.get("name") != name:
                continue
            size, digest = item.get("size"), item.get("digest")
            if (isinstance(size, int) and 0 < size <= MAX_DOWNLOAD
                    and isinstance(digest, str) and re.fullmatch("sha256:[0-9a-f]{64}", digest)):
                return size, digest[7:]
    raise ValueError("发布页尚无可校验的 Windows 安装包")


def update_folder() -> Path:
    return Path(sys.executable).resolve().parent / ".local" / "updates"


def cleanup_updates() -> None:
    folder = update_folder()
    for work in folder.glob("job-*"):
        if (re.fullmatch("job-[0-9a-f]{32}", work.name) and (work / "done").is_file()
                and not (work / "previous").exists() and work.resolve().parent == folder):
            shutil.rmtree(work, ignore_errors=True)


def version_number(tag: str) -> tuple[int, ...]:
    """The release workflow uses vMAJOR.MINOR.PATCH tags."""
    if not isinstance(tag, str) or not re.fullmatch(r"v?[0-9]{1,9}(?:\.[0-9]{1,9}){2}", tag):
        raise ValueError("无法识别版本号")
    return tuple(map(int, tag.removeprefix("v").split(".")))


def release_tag(data: bytes) -> str:
    release = json.loads(data)
    if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
        raise ValueError("没有可用的正式版")
    tag = release.get("tag_name")
    version_number(tag)
    return tag


class UpdateMenu(QObject):
    settings_changed = Signal()

    def __init__(self, window, version: str, menu=None):
        super().__init__(window)
        self.version = version
        self.latest = ""
        self.checked_at = 0
        self.network = None
        self.reply = None
        self.manual = False
        self.packaged = (sys.platform == "win32" and getattr(sys, "frozen", False)
                         and Path(sys.executable).name.lower() == EXE.lower())
        if self.packaged:
            QTimer.singleShot(3000, cleanup_updates)
        self.process = None
        self.work = None
        self.restart_at = None
        self.poll = QTimer(self)
        self.poll.setInterval(500)
        self.poll.timeout.connect(self._progress)
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self.cancel)

        bar = window.menuBar()
        if menu is None:
            menu = bar.addMenu("帮助")
        menu.addAction(f"当前版本 v{version}").setEnabled(False)
        self.check_action = menu.addAction("检查更新…")
        self.check_action.triggered.connect(self.check)
        self.automatic = menu.addAction(
            "自动下载更新并重启" if self.packaged else "启动时自动检查更新"
        )
        self.automatic.setCheckable(True)
        self.automatic.setChecked(True)
        self.automatic.toggled.connect(self._toggle)
        menu.addAction("GitHub 发布页").triggered.connect(lambda: self._open_releases())
        self.notice = bar.addAction("")
        self.notice.setVisible(False)
        self.notice.triggered.connect(self._notice_clicked)

    def restore(self, settings):
        if not isinstance(settings, dict):
            return
        self.automatic.setChecked(settings.get("enabled") is not False)
        tag = settings.get("latest")
        stamp = settings.get("checked_at")
        if isinstance(stamp, int) and 0 < stamp <= time.time():
            try:
                version_number(tag)
            except ValueError:
                return
            self.latest, self.checked_at = tag, stamp

    def settings(self):
        return dict(enabled=self.automatic.isChecked(), latest=self.latest,
                    checked_at=self.checked_at)

    def _toggle(self, enabled):
        if not enabled:
            self._cancel_download()
            self.notice.setVisible(False)
            if self.reply is not None and not self.manual:
                self.cancel()
        self.settings_changed.emit()

    def on_startup(self):
        if not self.automatic.isChecked():
            return
        if (self.latest and 0 <= time.time() - self.checked_at < CHECK_INTERVAL
                and not (self.packaged and version_number(self.latest) > version_number(self.version))):
            self._show_result(False)
        else:
            self.check(automatic=True)

    def check(self, *, automatic=False):
        if self.reply is not None or self.process is not None:
            return
        if self.network is None:
            # On Windows the OpenSSL DLLs loaded by NumPy can conflict with
            # Qt's OpenSSL backend. Use the OS TLS stack or skip the check.
            if sys.platform == "win32" and not QSslSocket.setActiveBackend("schannel"):
                if not automatic:
                    QMessageBox.warning(self.parent(), "检查更新失败",
                                        "无法启用 Windows 安全连接，请从帮助菜单打开 GitHub 发布页。")
                return
            self.network = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(LATEST_API))
        request.setRawHeader(b"User-Agent", f"ScanCropper/{self.version}".encode("ascii"))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        self.manual = not automatic
        self.check_action.setEnabled(False)
        self.check_action.setText("正在检查更新…")
        self.reply = self.network.get(request)
        self.reply.finished.connect(self._finished)
        self.timeout.start(10000)

    def cancel(self):
        if self.reply is not None:
            self.reply.abort()

    def close(self):
        self.manual = False
        self.cancel()
        self._cancel_download()

    def _finished(self):
        self.timeout.stop()
        reply, self.reply = self.reply, None
        reply.deleteLater()
        self.check_action.setText("检查更新…")
        self.check_action.setEnabled(True)
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                if reply.error() == QNetworkReply.NetworkError.OperationCanceledError:
                    raise ValueError("连接超时")
                raise ValueError(reply.errorString())
            data = bytes(reply.readAll())
            tag = release_tag(data)
        except ValueError as exc:
            if self.manual:
                QMessageBox.warning(self.parent(), "检查更新失败",
                                    f"无法获取 GitHub 正式版信息。\n{exc}\n\n可以稍后重试，或从帮助菜单打开 GitHub 发布页。")
            return
        self.latest, self.checked_at = tag, int(time.time())
        self.settings_changed.emit()
        if self.packaged and version_number(tag) > version_number(self.version):
            if self.manual and not self.automatic.isChecked():
                if QMessageBox.question(self.parent(), "发现新版本",
                                        f"下载 {tag} 并在空闲时自动重启吗？") != QMessageBox.StandardButton.Yes:
                    return
            try:
                self._start_download(*windows_asset(data, tag))
            except (ValueError, OSError) as exc:
                self._failed(str(exc))
            return
        self._show_result(self.manual)

    def _start_download(self, size: int, digest: str) -> None:
        self.work = update_folder() / ("job-" + uuid.uuid4().hex)
        self.work.mkdir(parents=True)
        helper = self.work / HELPER
        # Keep the running helper outside the application components it swaps.
        try:
            shutil.copyfile(Path(sys.executable).parent / "_internal" / HELPER, helper)
            self.process = subprocess.Popen(
                [str(helper), self.latest, str(size), digest, str(os.getpid())],
                stdin=subprocess.PIPE, cwd=self.work, creationflags=subprocess.CREATE_NO_WINDOW,
                env=dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1"),
            )
        except OSError:
            shutil.rmtree(self.work, ignore_errors=True)
            raise
        self.download_size = size
        self.check_action.setEnabled(False)
        self.notice.setText(f"正在下载 {self.latest}…")
        self.notice.setToolTip("点击取消本次更新")
        self.notice.setVisible(True)
        self.poll.start()

    def _notice_clicked(self):
        if self.process is None:
            self._open_latest()
        else:
            self._cancel_download()
            self.notice.setVisible(False)

    def _cancel_download(self):
        self.poll.stop()
        self.restart_at = None
        self.check_action.setEnabled(True)
        if self.process is not None:
            try:
                (self.work / "cancel").touch()
            except OSError:
                pass
            self.process.stdin.close()
            self.process = None

    def _failed(self, reason: str):
        self._cancel_download()
        crashlog.write_log(f"更新 {self.latest} 失败：{reason}")
        self.notice.setText("更新失败，查看发布页 ↗")
        self.notice.setToolTip(reason)
        self.notice.setVisible(True)
        if self.manual:
            QMessageBox.warning(self.parent(), "更新失败", reason)

    def activity(self):
        if self.restart_at is not None:
            self.restart_at = time.monotonic() + IDLE_SECONDS

    def _progress(self):
        if self.process is None:
            return
        try:
            if self.process.poll() is not None:
                reason = self.work / "error"
                self._failed(reason.read_text("utf-8") if reason.exists() else "更新程序意外退出")
                return
            if not (self.work / "ready").exists():
                archive = self.work / "update.zip"
                size = archive.stat().st_size if archive.exists() else 0
                percent = min(100, size * 100 // self.download_size)
                self.notice.setText(f"下载 {self.latest}  {percent}%" if percent < 100 else "正在校验并解压…")
                return
            window = self.parent()
            if (QApplication.activeModalWidget() or QApplication.activePopupWidget()
                    or QApplication.mouseButtons() or window.update_restart_blocked()):
                self.restart_at = None
                self.notice.setText("更新已就绪，空闲时重启")
                return
            if self.restart_at is None:
                self.restart_at = time.monotonic() + IDLE_SECONDS
            remaining = self.restart_at - time.monotonic()
            if remaining > 0:
                self.notice.setText(f"{self.latest} · {int(remaining) + 1} 秒后重启，点击取消")
                return
            resume = window.save_for_update()
            self.process.stdin.write(b"resume\n" if resume else b"install\n")
            self.process.stdin.flush()
        except Exception as exc:
            self._failed(str(exc))
            return
        self.poll.stop()
        self.process.stdin.close()
        self.process = None
        window.close()

    def _show_result(self, manual):
        newer = version_number(self.latest) > version_number(self.version)
        self.notice.setText(f"发现新版本 {self.latest} ↗")
        self.notice.setVisible(newer)
        if not manual:
            return
        if not newer:
            QMessageBox.information(self.parent(), "检查更新",
                                    f"当前版本 v{self.version}，没有更新的正式版。")
        elif QMessageBox.question(
            self.parent(), "发现新版本",
            f"当前版本 v{self.version}，最新正式版 {self.latest}。\n\n要打开 GitHub 发布页查看更新并下载吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            self._open_latest()

    def _open_latest(self):
        # Only build links from a validated version, never an API-provided URL.
        self._open_releases(f"/tag/{self.latest}")

    def _open_releases(self, suffix=""):
        if not QDesktopServices.openUrl(QUrl(RELEASES + suffix)):
            QMessageBox.warning(self.parent(), "无法打开浏览器", RELEASES + suffix)
