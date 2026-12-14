"""Record the hardware and software of this machine."""
import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path


def total_ram_bytes():
    try:
        system = platform.system()
        if system == "Windows":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ext")]
            status = Status()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.total
        if system == "Darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=10))
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def nvidia_gpus():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def collect(root: Path) -> dict:
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": total_ram_bytes(),
        "free_disk_bytes": shutil.disk_usage(root).free,
        "nvidia_gpus": nvidia_gpus(),
    }
