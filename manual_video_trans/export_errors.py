import os
from pathlib import Path


_OUTPUT_FILE_WRITE_BLOCKERS = (
    "permission denied",
    "access is denied",
    "sharing violation",
    "being used by another process",
    "used by another process",
    "winerror 32",
    "拒绝访问",
    "正在被其他进程使用",
    "进程无法访问文件",
)


def is_output_file_write_blocked(message: str) -> bool:
    normalized = message.casefold()
    return any(marker in normalized for marker in _OUTPUT_FILE_WRITE_BLOCKERS)


def output_file_write_blocker(path: str) -> str:
    if os.name != "nt" or not Path(path).is_file():
        return ""

    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        handle = create_file(
            str(Path(path).resolve()),
            0x40000000,
            0,
            None,
            3,
            0x80,
            None,
        )
        if handle == ctypes.c_void_p(-1).value:
            error = ctypes.get_last_error()
            if error == 32:
                return f"WinError 32: 文件正在被其他程序使用：{path}"
            if error == 33:
                return f"WinError 33: 文件写入被锁定：{path}"
            if error == 5:
                return f"拒绝访问：目标文件可能只读或没有写入权限：{path}"
            return ""

        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle(handle)
        return ""
    except (AttributeError, OSError):
        return ""
