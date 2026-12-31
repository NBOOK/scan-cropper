"""Read-only GitHub release checks for the desktop app."""
from __future__ import annotations

import json
import re
import sys
import time

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest, QSslSocket
from PySide6.QtWidgets import QMessageBox


REPOSITORY = "NBOOK/scan-cropper"
LATEST_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
CHECK_INTERVAL = 24 * 60 * 60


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
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self.cancel)

        bar = window.menuBar()
        if menu is None:
            menu = bar.addMenu("帮助")
        menu.addAction(f"当前版本 v{version}").setEnabled(False)
        self.check_action = menu.addAction("检查更新…")
        self.check_action.triggered.connect(self.check)
        self.automatic = menu.addAction("启动时自动检查更新")
        self.automatic.setCheckable(True)
        self.automatic.setChecked(True)
        self.automatic.toggled.connect(self._toggle)
        menu.addAction("GitHub 发布页").triggered.connect(lambda: self._open_releases())
        self.notice = bar.addAction("")
        self.notice.setVisible(False)
        self.notice.triggered.connect(self._open_latest)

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
            self.notice.setVisible(False)
            if self.reply is not None and not self.manual:
                self.cancel()
        self.settings_changed.emit()

    def on_startup(self):
        if not self.automatic.isChecked():
            return
        if self.latest and 0 <= time.time() - self.checked_at < CHECK_INTERVAL:
            self._show_result(False)
        else:
            self.check(automatic=True)

    def check(self, *, automatic=False):
        if self.reply is not None:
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
            tag = release_tag(bytes(reply.readAll()))
        except ValueError as exc:
            if self.manual:
                QMessageBox.warning(self.parent(), "检查更新失败",
                                    f"无法获取 GitHub 正式版信息。\n{exc}\n\n可以稍后重试，或从帮助菜单打开 GitHub 发布页。")
            return
        self.latest, self.checked_at = tag, int(time.time())
        self.settings_changed.emit()
        self._show_result(self.manual)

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
