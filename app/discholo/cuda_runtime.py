"""Use the headers embedded in redistributable NVRTC rather than shipping a developer toolkit."""
import ctypes
from dataclasses import replace
import os
from pathlib import Path
import sys

from . import paths


def prepare(*, optional=False):
    if not paths.frozen():
        return
    if optional and os.environ.get("DDSTUDIO_GPU") == "0":
        return
    try:
        _prepare_headers()
    except (OSError, RuntimeError) as exc:
        if not optional:
            raise
        os.environ["DDSTUDIO_GPU"] = "0"
        print(f"CUDA unavailable; using the DDS CPU engine: {exc}", flush=True)


def _prepare_headers():
    try:
        ctypes.WinDLL("nvcuda.dll")
    except FileNotFoundError as exc:
        raise RuntimeError("The NVIDIA CUDA display driver was not found.") from exc
    prefix = paths.user_dir() / "cuda-13.5"
    prefix.mkdir(exist_ok=True)
    cuda_bin = Path(sys._MEIPASS) / "runtime" / "nvidia" / "cu13" / "bin" / "x86_64"
    # Bind the companion DLL from our own release before NVRTC searches for it by basename.
    builtins = ctypes.WinDLL(str(cuda_bin / "nvrtc-builtins64_135.dll"))
    if not hasattr(builtins, "getBundledHeadersArchive"):
        raise RuntimeError("The packaged NVRTC builtins DLL has no device header archive.")
    nvrtc = ctypes.WinDLL(str(cuda_bin / "nvrtc64_130_0.dll"))
    install = nvrtc.nvrtcInstallBundledHeaders
    install.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_char_p)]
    install.restype = ctypes.c_int
    detail = ctypes.c_char_p()
    status = install(str(prefix / "include").encode("utf-8"), 0, ctypes.byref(detail))
    if status:
        message = (detail.value or b"No details from NVRTC").decode("utf-8", "replace")
        raise RuntimeError(f"CUDA could not prepare its bundled headers ({status}): {message}")
    if not (prefix / "include" / "cuda_fp16.h").is_file():
        raise RuntimeError("NVRTC did not install its CUDA device headers.")
    os.environ["CUDA_PATH"] = str(prefix)
    # CuPy 14.2 asks pathfinder for the cudart include directory when compiling device kernels.
    # NVRTC ships device headers, not the host-side cuda_runtime.h that pathfinder normally looks for.
    # Select a real device header for this process only; never fabricate a toolkit header.
    from cuda.pathfinder._headers.header_descriptor import HEADER_DESCRIPTORS
    HEADER_DESCRIPTORS["cudart"] = replace(HEADER_DESCRIPTORS["cudart"], header_basename="cuda_fp16.h")
