"""Crash-safe, local conversion journal. No executable or pickle state.

The journal is advanced only after the payload is flushed to disk. On resume,
uncommitted trailing bytes are truncated and the last complete tensor batch
is restored. The final checkpoint is still published atomically.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

JOURNAL_VERSION = 1


def fingerprint(src, records, settings, assets):
    files = {}
    for path, *_ in records:
        if path not in files:
            s = path.stat()
            files[path] = [str(path.resolve()), s.st_size, s.st_mtime_ns, s.st_ino, s.st_dev]
    # Include asset bytes and the HF index; these are small compared with weights.
    asset_hash = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for name, path in sorted(assets.items())}
    asset_hash["model.safetensors.index.json"] = hashlib.sha256(
        (src / "model.safetensors.index.json").read_bytes()).hexdigest()
    code = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("convert_w3a8.py", "bundle.py", "resume.py")}
    identity = {"source": str(src.resolve()), "files": list(files.values()),
                "assets": asset_hash, "settings": settings, "code": code,
                "records": [[str(p), base, name, meta, mode] for p, base, name, meta, mode in records]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def destination_lock(dst):
    """A persistent tiny lock file avoids stale locks after a killed process."""
    lock = dst.with_name("." + dst.name + ".lock")
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Conversion already running for {dst}") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Conversion already running for {dst}") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def stage_path(dst):
    return dst.with_name("." + dst.name + ".partial")


def save_journal(stage, writer, manifest, completed, identity):
    writer.f.flush()
    os.fsync(writer.f.fileno())
    state = {"version": JOURNAL_VERSION, "identity": identity,
             "completed": completed, "reserve": writer.reserve,
             "offset": writer.offset, "header": writer.header,
             "checksums": writer.checksums, "manifest": manifest}
    temp = stage / "journal.tmp"
    with temp.open("w", encoding="utf-8") as f:
        json.dump(state, f, separators=(",", ":"), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, stage / "journal.json")
    sync_directory(stage)


def load_journal(stage, identity, total):
    journal = stage / "journal.json"
    if not journal.exists():
        raise RuntimeError(f"Partial conversion has no valid journal: {stage}; use restart_partial to discard it")
    state = json.loads(journal.read_text("utf-8"))
    if state.get("version") != JOURNAL_VERSION or state.get("identity") != identity:
        raise RuntimeError("Partial checkpoint differs in source, options, converter code or backend; use restart_partial to start over")
    if type(state.get("completed")) is not int or not 0 <= state["completed"] <= total:
        raise ValueError("Invalid conversion progress journal")
    return state
