"""Where the application, its engines and the user's data live, from source and when packaged."""
import os
import sys
from pathlib import Path

from . import APP_NAME


def frozen():
    return bool(getattr(sys, "frozen", False))


def app_root():
    """The folder holding `engine/`: next to the executable when packaged, the project folder from source."""
    if frozen():
        exe_dir = Path(sys.executable).resolve().parent
        for base in (exe_dir, Path(getattr(sys, "_MEIPASS", exe_dir))):
            if (base / "engine").is_dir():
                return base
        return exe_dir
    return Path(__file__).resolve().parents[2]


def engine_dir():
    return app_root() / "engine"


def engine_script(*parts):
    return engine_dir().joinpath(*parts)


def user_dir():
    """%LOCALAPPDATA%\\DiscImageRealHolo: the user's calibrations, imported presets, settings and logs."""
    override = os.environ.get("DISCHOLO_USER_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_presets_dir():
    path = user_dir() / "presets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir():
    path = user_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_jobs_dir():
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / APP_NAME


def worker_command(script, args=()):
    """The command line that runs an engine script in its own process."""
    script = str(script)
    if frozen():
        return [sys.executable, "--worker", script, *map(str, args)]
    return [sys.executable, "-u", script, *map(str, args)]


def worker_environment(script=None):
    """Environment for worker processes: unbuffered UTF-8 output, and the script's folder for multiprocessing
    children of the packaged application (they cannot be given a sys.path any other way)."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if script is not None:
        env["DISCHOLO_SYS_PATH"] = str(Path(script).resolve().parent)
    return env


def powershell():
    root = os.environ.get("SystemRoot", r"C:\Windows")
    exe = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(exe) if exe.is_file() else "powershell.exe"


def powershell_command(script, args=()):
    return [powershell(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
            *map(str, args)]
