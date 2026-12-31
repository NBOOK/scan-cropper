"""Standalone Windows update helper. Built separately, without Qt or NumPy."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile


EXE = "ScanCropper.exe"
HELPER = "ScanCropperUpdater.exe"
ADAPTER = "scan_cropper_adapters.py"
COMPONENTS = ("_internal", "cursors", ADAPTER, "README.md", "LICENSE", EXE)
MAX_DOWNLOAD = 512 * 1024**2
RELEASES = "https://github.com/NBOOK/scan-cropper/releases"


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("下载地址必须使用 HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(work: Path, tag: str, size: int, digest: str) -> None:
    if not re.fullmatch(r"v\d{1,9}\.\d{1,9}\.\d{1,9}", tag, re.ASCII):
        raise ValueError("版本号无效")
    if not 0 < size <= MAX_DOWNLOAD or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("更新包校验信息无效")
    url = f"{RELEASES}/download/{tag}/ScanCropper-{tag[1:]}-windows-x64.zip"
    request = Request(url, headers={"User-Agent": "ScanCropper-Updater"})
    checksum = hashlib.sha256()
    deadline = time.monotonic() + 900
    with build_opener(SecureRedirect).open(request, timeout=30) as response, (
        work / "update.zip"
    ).open("xb") as output:
        while chunk := response.read(256 * 1024):
            if (work / "cancel").exists():
                raise InterruptedError("已取消下载")
            if time.monotonic() > deadline or output.tell() + len(chunk) > size:
                raise ValueError("下载超时或文件过大")
            checksum.update(chunk)
            output.write(chunk)
        if output.tell() != size or checksum.hexdigest() != digest:
            raise ValueError("下载文件大小或 SHA-256 校验不匹配")


def unpack(work: Path) -> None:
    """Extract only release components into a fresh directory on the same volume."""
    stage = work / "new"
    stage.mkdir()
    with ZipFile(work / "update.zip") as archive:
        if len(archive.filelist) > 10000 or sum(f.file_size for f in archive.filelist) > 2**30:
            raise ValueError("更新包过大")
        for item in archive.infolist():
            name = item.filename.replace("\\", "/")
            if name == "ScanCropper/":
                continue
            parts = name.removesuffix("/").split("/")
            if (len(parts) < 2 or parts[0] != "ScanCropper" or parts[1] not in COMPONENTS
                    or any(not p or p.endswith((" ", ".")) or ":" in p or Path(p).is_reserved()
                           for p in parts)
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError("更新包含有无效路径")
            destination = stage.joinpath(*parts[1:])
            if name.endswith("/"):
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
    for name in (EXE, ADAPTER, "README.md", "LICENSE", "cursors/default.svg", "_internal/" + HELPER):
        if not (stage / name).is_file():
            raise ValueError(f"更新包缺少 {name}")


def wait_for_exit(pid: int) -> None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        if ctypes.get_last_error() == 87:  # process has already exited
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if kernel.WaitForSingleObject(handle, 120000) != 0:
            raise TimeoutError("等待程序退出超时")
    finally:
        kernel.CloseHandle(handle)


def restart(root: Path, work: Path, resume: bool, failed=False) -> None:
    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1",
               SCAN_CROPPER_UPDATE=work.name,
               SCAN_CROPPER_RESUME="1" if resume else "0",
               SCAN_CROPPER_ROLLBACK="1" if failed else "0")
    process = subprocess.Popen([str(root / EXE)], cwd=root, env=env)
    if failed:
        return
    # Never move a live application's files, even on a very slow startup.
    while not (work / "started").is_file():
        if process.poll() is not None:
            raise RuntimeError("新版未能启动")
        time.sleep(0.25)


def install(root: Path, work: Path, resume: bool) -> None:
    """Swap just the shipped components. Leave .local and unrelated files alone."""
    old, new = work / "previous", work / "new"
    replaced = []
    try:
        old.mkdir()
        for name in COMPONENTS:
            target = root / name
            if name == ADAPTER and not target.exists():
                continue  # The optional refinement module was deliberately removed.
            if target.exists():
                target.rename(old / name)
            replaced.append(name)
            (new / name).rename(target)
        restart(root, work, resume)
    except Exception as exc:
        for name in reversed(replaced):
            target = root / name
            if target.exists():
                target.rename(new / name)
            if (old / name).exists():
                (old / name).rename(target)
        (work / "error").write_text(str(exc), encoding="utf-8")
        restart(root, work, resume, failed=True)
    shutil.rmtree(old, ignore_errors=True)


def main() -> int:
    work = Path(sys.executable).resolve().parent
    if (not getattr(sys, "frozen", False) or not re.fullmatch("job-[0-9a-f]{32}", work.name)
            or work.parent.name != "updates" or work.parent.parent.name != ".local"):
        return 1
    root = work.parents[2]
    try:
        tag, size, digest, pid = sys.argv[1:]
        download(work, tag, int(size), digest)
        unpack(work)
        (work / "ready").touch()
        # The GUI sends a single command only after saving its current batch.
        command = sys.stdin.buffer.readline()
        if command not in (b"install\n", b"resume\n"):
            return 0
        wait_for_exit(int(pid))
        install(root, work, command == b"resume\n")
        return 0
    except Exception as exc:
        (work / "error").write_text(str(exc), encoding="utf-8")
        return 1
    finally:
        (work / "update.zip").unlink(missing_ok=True)
        if not (work / "previous").exists():
            shutil.rmtree(work / "new", ignore_errors=True)
            (work / "done").touch()


if __name__ == "__main__":
    raise SystemExit(main())
