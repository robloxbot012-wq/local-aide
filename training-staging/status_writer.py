#!/usr/bin/env python3
"""
Cross-process locked atomic JSON writer for training pipeline.
Provides read_status, update_status, append_loss, append_log_line,
atomic_write_json, read_json, and a CLI patch shim for PowerShell callers.
All writes are atomic via temp file + fsync + os.replace with UTF-8 no BOM.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_STATUS_KEYS = [
    "state", "stage", "stageDetail", "stageIndex", "stageTotal",
    "startedUtc", "updatedUtc", "elapsedSec", "etaSec",
    "step", "totalSteps", "epoch", "totalEpochs", "progressPct",
    "loss", "startLoss", "bestLoss", "evalLoss", "learningRate", "gradNorm",
    "trainTokensPerSec", "samplesPerSec",
    "lossHistory", "lossStepIndices", "lossHistoryStartStep",
    "evalLossHistory", "testingLossHistory", "testingLossStepIndices",
    "datasetRows", "holdoutRows",
    "adapterVersion", "candidateVersion", "baseModelLabel", "loraConfigSummary",
    "downloadGb", "downloadTotalGb",
    "baselineScore", "lastScore", "lastResult", "activeVersion",
    "consecutiveRejections", "maxConsecutiveRejections", "pauseReason", "loopHealth",
    "aaSuiteHash", "aaProbeDelta", "diskWarnings",
    "pid", "logTail",
]


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


@contextlib.contextmanager
def file_lock(path: Path, timeout_sec: float = 5.0) -> Iterator[None]:
    """Acquire an advisory cross-process lock alongside path."""
    _ensure_parent(path)
    lock_path = path.with_suffix(path.suffix + ".lock")
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    fh = open(lock_path, "a+b")
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path} after {timeout_sec:.1f}s")
                time.sleep(0.02 + random.random() * 0.04)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _atomic_write(path: Path, data: str) -> None:
    """Write UTF-8 (no BOM, LF) atomically via temp file + fsync + os.replace with retry."""
    _ensure_parent(path)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp_path, str(path))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    _atomic_write(Path(path), json.dumps(data, ensure_ascii=False, indent=indent) + "\n")


def read_json(path: Path | str, default: Any = None, retries: int = 5) -> Any:
    """Read JSON with retry on transient PermissionError/JSONDecodeError.

    Returns `default` ONLY when the file does not exist. Raises on persistent errors
    so read-modify-write callers never silently wipe state to {}.
    """
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            with p.open("r", encoding="utf-8-sig") as f:
                return json.load(f)
        except FileNotFoundError:
            return {} if default is None else default
        except (PermissionError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.03 + random.random() * 0.05)
    assert last_exc is not None
    raise last_exc


def read_status(path: str) -> Dict[str, Any]:
    val = read_json(path, default={})
    return val if isinstance(val, dict) else {}


def update_status(path: str, **fields: Any) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        for k, v in fields.items():
            current[k] = v
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def patch_json_file(path: str | Path, patch: Dict[str, Any], touch_updated_utc: bool = True) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_json(p, default={})
        if not isinstance(current, dict):
            current = {}
        for k, v in patch.items():
            current[k] = v
        if touch_updated_utc:
            current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def append_loss(path: str, loss: float, eval_loss: Optional[float] = None) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        val = float(loss)
        history: List[float] = list(current.get("lossHistory") or [])
        history.append(val)
        if len(history) > 120:
            history = history[-120:]
        current["lossHistory"] = history
        current["loss"] = val
        if current.get("startLoss") is None:
            current["startLoss"] = val
        prev_best = current.get("bestLoss")
        if prev_best is None or val < float(prev_best):
            current["bestLoss"] = val
        if eval_loss is not None:
            eval_history: List[float] = list(current.get("evalLossHistory") or [])
            eval_history.append(float(eval_loss))
            if len(eval_history) > 120:
                eval_history = eval_history[-120:]
            current["evalLossHistory"] = eval_history
            current["evalLoss"] = float(eval_loss)
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def append_log_line(path: str, line: str, max_lines: int = 16) -> Dict[str, Any]:
    p = Path(path)
    with file_lock(p):
        current = read_status(path)
        log_tail: List[str] = list(current.get("logTail") or [])
        log_tail.append(line)
        if len(log_tail) > max_lines:
            log_tail = log_tail[-max_lines:]
        current["logTail"] = log_tail
        current["updatedUtc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(p, current)
        return current


def _cli_main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Locked atomic JSON patcher CLI shim")
    ap.add_argument("--file", required=True, help="Target JSON file path")
    ap.add_argument("--patch-json", required=True, help="JSON object string or @path to patch into target")
    ap.add_argument("--no-timestamp", action="store_true", help="Do not set updatedUtc")
    args = ap.parse_args(argv)
    raw = args.patch_json
    patch_obj = json.loads(Path(raw[1:]).read_text(encoding="utf-8-sig")) if raw.startswith("@") else json.loads(raw)
    if not isinstance(patch_obj, dict):
        raise SystemExit("--patch-json must decode to a JSON object")
    patch_json_file(args.file, patch_obj, touch_updated_utc=not args.no_timestamp)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
