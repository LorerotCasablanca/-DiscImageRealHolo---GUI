# SPDX-License-Identifier: GPL-3.0-or-later
# Part of the DiscImageStudio 1.5.0 DVD classic port (see NOTICE.md).
"""Multi-process ISO writer.

The block kernel is a long sequence of short numpy calls, so Python threads are limited by the
GIL. For full-size images the parent process therefore starts ``workers`` shard processes that
share the raster through a memory-mapped ``.npy`` file, generate the chunks the parent hands out
over stdin (in ascending order, so finished chunks form an almost contiguous prefix) and write
them straight into the preallocated ``.part`` file. The parent hashes the contiguous prefix by
reading the file back, so the SHA-256 always describes the bytes on disk.

Child protocol (one line each, UTF-8):
  parent -> child: ``<first_block> <block_count>`` | ``quit``
  child -> parent: ``@ready`` | ``@done <first_block> <block_count> <controlled> <changes>`` | ``@error <text>``
Children exit when stdin closes, so they also stop if the parent is killed.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Sequence

import numpy as np

from .raster import RasterImage
from .writer import (BLOCK_BYTES, BlockGenerator, DvdStreamingOptions, StopRequested, WriteResult,
                     ensure_free_space, try_mark_sparse)

_PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BOOTSTRAP = ("import sys; sys.path.insert(0, sys.argv[1]); "
              "from dis_classic.parallel import shard_main; raise SystemExit(shard_main(sys.argv[2:]))")
SHARD_FLAG = "--shard"


def default_child_command() -> list[str]:
    """Command prefix that starts a shard from a normal Python installation; the shard spec path
    is appended. Frozen applications must pass their own prefix (see ``classic_worker.py``)."""
    return [sys.executable, "-c", _BOOTSTRAP, _PACKAGE_PARENT, SHARD_FLAG]


def default_workers() -> int:
    return max(1, min(32, os.cpu_count() or 1))


def _child_environment() -> dict:
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def shard_main(argv: Sequence[str]) -> int:
    """Entry point of a shard process: ``--shard <spec.json>``."""
    args = list(argv)
    if args and args[0] == SHARD_FLAG:
        args = args[1:]
    if len(args) != 1:
        print("@error usage: --shard <spec.json>", flush=True)
        return 2
    out = sys.stdout
    try:
        with open(args[0], encoding="utf-8") as handle:
            spec = json.load(handle)
        options = DvdStreamingOptions.from_dict(spec["options"])
        rgba = np.load(spec["raster"], mmap_mode="r")
        image = RasterImage(rgba, spec.get("source_path"), spec.get("flags"))
        generator = BlockGenerator(image, options, slice_size=int(spec.get("slice_size", BLOCK_BYTES)))
        buffer = np.empty((int(spec["chunk_blocks"]), BLOCK_BYTES), dtype=np.uint8)
        with open(spec["part"], "r+b", buffering=0) as target:
            out.write("@ready\n")
            out.flush()
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                if line == "quit":
                    break
                first, count = (int(v) for v in line.split())
                payload, controlled, changes = generator.generate(first, count, out=buffer)
                target.seek(first * BLOCK_BYTES)
                view = memoryview(payload).cast("B")
                written = 0
                while written < len(view):
                    written += target.write(view[written:])
                out.write(f"@done {first} {count} {controlled} {changes}\n")
                out.flush()
        return 0
    except (BrokenPipeError, KeyboardInterrupt):
        return 1
    except BaseException as error:  # noqa: BLE001 - reported to the parent
        try:
            out.write(f"@error {type(error).__name__}: {error}\n".replace("\r", " "))
            out.flush()
        except OSError:
            pass
        return 1


class _Child:
    def __init__(self, index: int, process: subprocess.Popen):
        self.index = index
        self.process = process
        self.outstanding = 0
        self.ready = False


def write_iso_processes(image: RasterImage, options: DvdStreamingOptions, output_path: str,
                        progress: Callable[[float, str], None] | None = None,
                        should_stop: Callable[[], bool] | None = None,
                        workers: int | None = None, chunk_blocks: int = 64,
                        child_command: Sequence[str] | None = None, slice_size: int = 8192,
                        work_dir: str | None = None) -> WriteResult:
    """Same contract and output as ``writer.write_iso`` using ``workers`` shard processes."""
    options.validate()
    total_blocks = options.output_sectors // 16
    workers = max(1, min(int(workers or default_workers()), total_blocks))
    command = list(child_command or default_child_command())
    part_path = output_path + ".part"
    out_dir = os.path.dirname(os.path.abspath(output_path))
    scratch = tempfile.mkdtemp(prefix=".classic-shards-", dir=work_dir or out_dir)
    started = time.perf_counter()
    children: list[_Child] = []
    events: "queue.Queue[tuple[int, str | None]]" = queue.Queue()
    size = options.content_length
    try:
        raster_path = os.path.join(scratch, "raster.npy")
        np.save(raster_path, image.rgba)
        spec_path = os.path.join(scratch, "spec.json")
        with open(spec_path, "w", encoding="utf-8") as handle:
            json.dump({"options": options.to_dict(), "raster": raster_path, "source_path": image.source_path,
                       "flags": image.flags, "part": os.path.abspath(part_path), "chunk_blocks": chunk_blocks,
                       "slice_size": slice_size}, handle)
        ensure_free_space(output_path, size)
        with open(part_path, "wb") as handle:
            sparse = try_mark_sparse(handle)
            handle.truncate(size)

        creation = 0
        if os.name == "nt":
            creation = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        env = _child_environment()
        for index in range(workers):
            process = subprocess.Popen(command + [spec_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=None, env=env, creationflags=creation, encoding="utf-8",
                                       errors="replace", bufsize=1, close_fds=True)
            child = _Child(index, process)
            children.append(child)
            threading.Thread(target=_pump, args=(child, events), daemon=True).start()

        chunks = [(b, min(chunk_blocks, total_blocks - b)) for b in range(0, total_blocks, chunk_blocks)]
        next_chunk = 0
        finished: dict[int, tuple[int, int]] = {}
        hashed_chunk = 0
        sha = hashlib.sha256()
        controlled = 0
        changes = 0
        done_blocks = 0
        last_report = 0.0
        reader = open(part_path, "rb", buffering=0)
        read_buffer = bytearray(chunk_blocks * BLOCK_BYTES)
        try:
            def dispatch(child: _Child) -> None:
                nonlocal next_chunk
                while child.outstanding < 2 and next_chunk < len(chunks):
                    first, count = chunks[next_chunk]
                    child.process.stdin.write(f"{first} {count}\n")
                    child.process.stdin.flush()
                    child.outstanding += 1
                    next_chunk += 1

            while hashed_chunk < len(chunks):
                if should_stop is not None and should_stop():
                    raise StopRequested()
                try:
                    index, line = events.get(timeout=0.25)
                except queue.Empty:
                    continue
                child = children[index]
                if line is None:
                    code = child.process.wait()
                    raise RuntimeError(f"Shard process {index} exited unexpectedly (code {code}).")
                if line.startswith("@ready"):
                    child.ready = True
                    dispatch(child)
                elif line.startswith("@done "):
                    _, first, count, chunk_controlled, chunk_changes = line.split()
                    finished[int(first) // chunk_blocks] = (int(chunk_controlled), int(chunk_changes))
                    child.outstanding -= 1
                    done_blocks += int(count)
                    dispatch(child)
                    while hashed_chunk in finished:
                        chunk_controlled_i, chunk_changes_i = finished.pop(hashed_chunk)
                        controlled += chunk_controlled_i
                        changes += chunk_changes_i
                        first, count = chunks[hashed_chunk]
                        want = count * BLOCK_BYTES
                        reader.seek(first * BLOCK_BYTES)
                        view = memoryview(read_buffer)[:want]
                        got = 0
                        while got < want:
                            n = reader.readinto(view[got:])
                            if not n:
                                raise IOError("Unexpected end of the image file while hashing.")
                            got += n
                        sha.update(view)
                        hashed_chunk += 1
                    now = time.perf_counter()
                    if progress is not None and (now - last_report >= 0.5 or hashed_chunk == len(chunks)):
                        last_report = now
                        progress(done_blocks / total_blocks,
                                 f"Writing sectors {done_blocks * 16:,}/{total_blocks * 16:,}")
                elif line.startswith("@error"):
                    raise RuntimeError(f"Shard process {index}: {line[6:].strip()}")
            for child in children:
                try:
                    child.process.stdin.write("quit\n")
                    child.process.stdin.close()
                except OSError:
                    pass
            for child in children:
                if child.process.wait(timeout=60) != 0:
                    raise RuntimeError(f"Shard process {child.index} failed (code {child.process.returncode}).")
        finally:
            reader.close()
        digest = sha.hexdigest()
        if os.path.getsize(part_path) != size:
            raise IOError(f"Image size {os.path.getsize(part_path)} differs from the expected {size} bytes.")
        os.replace(part_path, output_path)
        return WriteResult(output_path, options.output_sectors, total_blocks, size, digest, controlled, changes,
                           time.perf_counter() - started, workers, sparse)
    except BaseException:
        _kill(children)
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass
        raise
    finally:
        _kill(children)
        shutil.rmtree(scratch, ignore_errors=True)


PROCESS_THRESHOLD_BLOCKS = 2048


def write_image(image: RasterImage, options: DvdStreamingOptions, output_path: str,
                progress: Callable[[float, str], None] | None = None,
                should_stop: Callable[[], bool] | None = None,
                workers: int | None = None, child_command: Sequence[str] | None = None,
                mode: str = "auto") -> WriteResult:
    """Writes the ISO with shard processes (``mode="processes"``, the default for large images)
    or in this process with threads (``mode="threads"``). Both produce identical bytes."""
    if mode not in ("auto", "processes", "threads"):
        raise ValueError("mode must be auto, processes or threads")
    workers = int(workers or default_workers())
    total_blocks = options.output_sectors // 16
    if mode == "auto":
        mode = "processes" if workers > 1 and total_blocks >= PROCESS_THRESHOLD_BLOCKS else "threads"
    if mode == "processes":
        return write_iso_processes(image, options, output_path, progress, should_stop, workers,
                                   child_command=child_command)
    from .writer import write_iso
    return write_iso(image, options, output_path, progress, should_stop, workers=min(workers, 4))

def _pump(child: _Child, events: "queue.Queue[tuple[int, str | None]]") -> None:
    try:
        for line in child.process.stdout:
            line = line.strip()
            if line.startswith("@"):
                events.put((child.index, line))
            elif line:
                print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
    events.put((child.index, None))


def _kill(children: list[_Child]) -> None:
    for child in children:
        if child.process.poll() is None:
            try:
                child.process.kill()
            except OSError:
                pass
    for child in children:
        try:
            child.process.wait(timeout=10)
        except (subprocess.TimeoutExpired, OSError):
            pass
        for stream in (child.process.stdin, child.process.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
