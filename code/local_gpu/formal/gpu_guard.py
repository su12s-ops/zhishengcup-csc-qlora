"""Windows GPU guard copied/adapted from the verified C2.1.1 guard.

Usage: gpu_guard.py <out_dir> <train|eval> [worker args...]

The guard is a separate process from the worker.  It samples board-wide GPU
memory and per-PID dedicated usage, records both, and aborts the worker on a
hardware-specific limit breach.
"""
from __future__ import annotations

import ctypes as ct
import json
import os
import subprocess
import sys
import time
import traceback
from ctypes import wintypes as wt
from pathlib import Path
from queue import Queue
from threading import Thread


from memory import limits
HERE = Path(__file__).resolve().parent
HOME = HERE.parent
ROOT = HOME.parent


class Value(ct.Structure):
    _fields_ = [("status", wt.DWORD), ("value", ct.c_double)]


class Item(ct.Structure):
    _fields_ = [("name", wt.LPWSTR), ("v", Value)]


class Dedicated:
    """PDH GPU Process Memory(*)\\Dedicated Usage for one PID."""

    def __init__(self):
        self.pdh = ct.WinDLL("pdh")
        self.query = ct.c_void_p()
        self.counter = ct.c_void_p()
        if self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)) != 0:
            raise RuntimeError("PDH open")
        if self.pdh.PdhAddEnglishCounterW(
            self.query, r"\GPU Process Memory(*)\Dedicated Usage", 0, ct.byref(self.counter)
        ) != 0:
            raise RuntimeError("PDH counter")

    def read(self, pid):
        if self.pdh.PdhCollectQueryData(self.query) != 0:
            raise RuntimeError("PDH collect")
        count, size = wt.DWORD(), wt.DWORD()

        def get(buf):
            return self.pdh.PdhGetFormattedCounterArrayW(
                self.counter, 0x200, ct.byref(size), ct.byref(count), buf
            )

        get(None)
        if not size.value:
            return None
        buf = ct.create_string_buffer(size.value)
        if get(buf):
            return None
        items = ct.cast(buf, ct.POINTER(Item))
        vals = [
            items[i].v.value
            for i in range(count.value)
            if items[i].name.startswith(f"pid_{pid}_") and items[i].v.status in (0, 1)
        ]
        return sum(vals) / 2**20 if vals else None

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def smi(fields):
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        timeout=8,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()
    return [x.strip() for x in out.split(",")]


def enforce(used, dedicated, limit):
    if max(used, dedicated or 0) >= limit:
        raise MemoryError(f"guard {limit} MiB, board={used}, dedicated={dedicated}")


def run_stage(out: Path, kind: str, worker_args: list[str]) -> dict:
    out = Path(out).resolve()
    if not out.is_dir():
        raise RuntimeError(f"guard output directory does not exist: {out}")
    for name in ("gpu.jsonl", "status.json"):
        if (out / name).exists():
            raise RuntimeError(f"guard artifacts already exist in {out}: {name}; refusing overwrite")
    limit, launch = limits(int(smi("memory.total")[0]))
    pdh = Dedicated()
    proc = None
    stream = None
    result = {
        "status": "pending", "kind": kind, "board_peak": 0, "dedicated_peak": None,
        "samples": 0, "pid_samples": 0, "guard_mib": limit,
        "launch_board_lt_mib": launch, "timezone": "Asia/Shanghai (UTC+08:00)",
    }
    start = time.perf_counter()
    try:
        uid, gpu, total, used, free, driver = smi(
            "uuid,name,memory.total,memory.used,memory.free,driver_version"
        )
        total, used, free = int(float(total)), int(float(used)), int(float(free))
        result.update(
            uuid=uid, gpu=gpu, total_mib=total, initial_board_mib=used,
            free_mib=free, driver=driver,
        )
        if not uid.startswith("GPU-"):
            raise RuntimeError(f"unexpected GPU: {gpu} / {uid}")
        if used >= launch:
            raise MemoryError(f"GPU board already in use at launch: {used} MiB >= {launch} MiB")
        enforce(used, None, limit)
        env = dict(
            os.environ,
            CSC_LIMIT=str(limit),
            CSC_ALLOC=str(min(6600, limit - used - 500)),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=uid,
            RUN_DIR=str(out),
            FORMAL_ARCHIVE=str(out),
            PYTHONUTF8="1",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        stream = subprocess.Popen(
            [
                "nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                "--format=csv,noheader,nounits", "--loop-ms=200",
            ],
            stdout=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        samples: Queue = Queue()

        def collect():
            for line in stream.stdout:
                samples.put((time.monotonic(), line))

        Thread(target=collect, daemon=True).start()
        console_path = out / ("worker_console.log" if kind == "train" else "console.log")
        with console_path.open("xb") as console:
            proc = subprocess.Popen(
                [
                    sys.executable, "-X", "utf8", "-B", "-u",
                    str(HERE / "worker.py"), kind, "--archive", str(out), *worker_args,
                ],
                stdout=console,
                stderr=subprocess.STDOUT,
                cwd=str(ROOT),
                env=env,
            )
            result["worker_pid"] = proc.pid
            while proc.poll() is None:
                pidfile = out / "pid.json"
                pid = None
                if pidfile.exists():
                    try:
                        pid = json.loads(pidfile.read_text("utf-8-sig"))
                    except Exception:
                        pid = None
                timestamp, line = samples.get(timeout=20)
                if time.monotonic() - timestamp >= 5:
                    raise RuntimeError("stale nvidia-smi sample stream")
                board = int(float(line.strip()))
                mem = pdh.read(pid) if pid else None
                with (out / "gpu.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "time": time.time(),
                        "pid": pid,
                        "board_mib": board,
                        "dedicated_mib": mem,
                    }) + "\n")
                result["samples"] += 1
                result["board_peak"] = max(result["board_peak"], board)
                if mem is not None:
                    result["dedicated_peak"] = max(result["dedicated_peak"] or 0, mem)
                    result["pid_samples"] += 1
                enforce(board, mem, limit)
            result["worker_returncode"] = proc.returncode
            if proc.returncode != 0:
                raise RuntimeError(f"worker exit {proc.returncode}; see {console_path}")
        if (result["dedicated_peak"] or 0) <= 0 or result["pid_samples"] <= 0:
            raise RuntimeError("missing WDDM per-process dedicated-memory samples")
        result["status"] = "finished"
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            subprocess.run(
                ["taskkill.exe", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, text=True, timeout=20,
            )
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
        result.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if stream is not None:
            try:
                stream.kill()
                stream.wait(timeout=5)
            except Exception:
                pass
        try:
            pdh.close()
        except Exception:
            pass
        result["seconds"] = time.perf_counter() - start
        try:
            write_json(out / "status.json", result)
        except Exception:
            pass
    return result


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: gpu_guard.py <out_dir> <train|eval> [worker args...]")
    out = Path(sys.argv[1])
    kind = sys.argv[2]
    if kind not in ("train", "eval"):
        raise SystemExit("kind must be train or eval")
    res = run_stage(out, kind, sys.argv[3:])
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
