"""DiscImageRealHolo entry point.

    DiscImageRealHolo.exe                         the application
    DiscImageRealHolo.exe --worker <script> ...   run an engine script (how the packaged application starts its
                                                  computation processes, since it ships no python.exe)
"""
import os
import sys


def _attach_stdio():
    """A windowed executable has no console: give a worker the pipes its parent passed, if any."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        import msvcrt
        import ctypes
        k32 = ctypes.windll.kernel32
        for std, name in ((-11, "stdout"), (-12, "stderr")):
            if getattr(sys, name) is None:
                h = k32.GetStdHandle(std)
                if h and h != -1:
                    fd = msvcrt.open_osfhandle(h, os.O_WRONLY)
                    setattr(sys, name, open(fd, "w", encoding="utf-8", errors="replace", buffering=1))
                else:
                    setattr(sys, name, open(os.devnull, "w"))
    except Exception:
        for name in ("stdout", "stderr"):
            if getattr(sys, name) is None:
                setattr(sys, name, open(os.devnull, "w"))


def _worker(argv):
    import runpy
    script = os.path.abspath(argv[0])
    folder = os.path.dirname(script)
    sys.argv = [script] + argv[1:]
    sys.path.insert(0, folder)
    os.environ["DISCHOLO_SYS_PATH"] = folder
    try:
        if os.path.basename(script) in ("holo_job.py", "dds_worker.py") and "--describe" not in argv:
            from discholo.cuda_runtime import prepare
            prepare(optional=os.path.basename(script) == "dds_worker.py")
        runpy.run_path(script, run_name="__main__")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"@error {exc}", flush=True)
        raise SystemExit(1) from exc


def main():
    if getattr(sys, "frozen", False):
        base = sys._MEIPASS
        runtime = os.path.join(base, "runtime")
        sys.path[:0] = [os.path.join(os.path.dirname(sys.executable), "app"), runtime]
        cuda_bin = os.path.join(runtime, "nvidia", "cu13", "bin", "x86_64")
        if os.path.isdir(cuda_bin):
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
            global _cuda_dll_directory
            _cuda_dll_directory = os.add_dll_directory(cuda_bin)
    extra = os.environ.get("DISCHOLO_SYS_PATH")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    if getattr(sys, "frozen", False):
        _attach_stdio()
    import multiprocessing
    multiprocessing.freeze_support()
    if sys.argv[1:3] == ["-m", "cuda.pathfinder._dynamic_libs.dynamic_lib_subprocess"]:
        import runpy
        module = sys.argv[2]
        sys.argv = sys.argv[2:]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2:])
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from discholo.app import run
    sys.exit(run(sys.argv))


if __name__ == "__main__":
    main()
