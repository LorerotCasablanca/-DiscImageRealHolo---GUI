"""Assemble loose worker packages and their licenses; run after PyInstaller and the CD helper build."""
import argparse
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy scipy pillow packaging pyqtgraph colorama PyOpenGL trimesh cupy-cuda13x cuda-pathfinder "
            "mitsuba drjit nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cublas nvidia-cufft "
            "nvidia-cusolver nvidia-cusparse nvidia-curand nvidia-nvjitlink").split()
CUDA_DLLS = ("cudart64_", "nvrtc64_", "nvrtc-builtins64_", "cublas64_", "cublasLt64_", "cufft64_",
             "cusolver64_", "cusparse64_", "curand64_", "nvJitLink_")


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def add_stdlib(out):
    # Dynamically imported stdlib submodules are not visible to the bootloader's static analysis.
    # For frozen packages, their __path__ points here (not into the scientific wheel directory).
    stdlib = Path(sys.base_prefix) / "Lib"
    for package in ("ctypes", "concurrent", "unittest", "xml", "xmlrpc", "multiprocessing",
                    "email", "encodings", "importlib", "html", "http", "urllib", "asyncio"):
        for src in (stdlib / package).rglob("*.py"):
            if not any(k in ("test", "tests") for k in src.relative_to(stdlib).parts):
                copy(src, out / "_internal" / src.relative_to(stdlib))


def assemble(out):
    add_stdlib(out)
    runtime = out / "_internal" / "runtime"
    for package in PACKAGES:
        dist = distribution(package)
        for entry in dist.files:
            p = Path(entry)
            if ".." in p.parts or "__pycache__" in p.parts or p.suffix in (".pyc", ".pdb", ".lib", ".exp"):
                continue
            if package.startswith("nvidia-") and p.parts[0] == "nvidia":
                if p.suffix != ".dll" or not p.name.startswith(CUDA_DLLS):
                    continue
            if p.parts[0] in ("tests",) or (len(p.parts) > 1 and p.parts[1] in ("examples", "cmake")):
                continue
            src = Path(dist.locate_file(entry))
            if src.is_file():
                copy(src, runtime / p)
    for package in ("PySide6", "PySide6_Essentials", "PySide6_Addons", "shiboken6", "pyinstaller"):
        dist = distribution(package)
        for entry in dist.files:
            if ".dist-info" in str(entry) and any(x in str(entry).lower() for x in ("license", "copying", "metadata")):
                copy(dist.locate_file(entry), out / "licenses" / Path(entry))
    copy(Path(sys.base_prefix) / "LICENSE.txt", out / "licenses" / "Python-LICENSE.txt")
    for name in ("app", "engine", "docs", "build"):
        excludes = ["__pycache__", "*.pyc", "_scratch", ".pytest_cache", ".tools", "obj", "bin"]
        if name == "engine":
            excludes.remove("bin")
        shutil.copytree(ROOT / name, out / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*excludes))
    for name in ("LICENSE", "README.md"):
        copy(ROOT / name, out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--zip-only", action="store_true")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    out = args.folder.resolve()
    if not (out / "DiscImageRealHolo.exe").is_file():
        ap.error("Build the onedir executable first.")
    if not args.zip_only:
        assemble(out)
    if not args.no_zip:
        path = out.parent / "DiscImageRealHolo-Windows-x64.zip"
        tmp = path.with_suffix(".zip.part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
            for f in out.rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts:
                    archive.write(f, f.relative_to(out.parent))
        tmp.replace(path)
        print(path)
