"""Isolated GPU worker: official evaluation or one fresh-arm QLoRA trainer."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
HOME = HERE.parent
ROOT = HOME.parent
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HERE))


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["train", "eval"])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--data")
    ap.add_argument("--adapter")
    ap.add_argument("--resume-from", type=int, default=None)
    args = ap.parse_args()
    out = Path(os.environ.get("RUN_DIR", args.archive)).resolve()
    archive = Path(args.archive).resolve()
    write_json(out / "pid.json", os.getpid())
    import torch

    if torch.cuda.device_count() != 1 or torch.version.cuda != "12.6":
        raise RuntimeError("one CUDA 12.6 device required")
    torch.cuda.set_per_process_memory_fraction(
        min(0.94, int(os.environ["CSC_ALLOC"]) * 2**20 / torch.cuda.get_device_properties(0).total_memory), 0
    )
    import audit as A

    ev = A.ev
    base = HOME / "models" / "Qwen3-1.7B-Base"
    if args.kind == "eval":
        if not args.data or not args.adapter:
            raise RuntimeError("eval needs --data and --adapter")
        data = str(Path(args.data).resolve())
        adapter = str(Path(args.adapter).resolve())
        if not Path(adapter).is_dir():
            raise RuntimeError(f"missing adapter: {adapter}")
        ev_args = [
            "--base_model", str(base),
            "--data", data,
            "--adapter", adapter,
            "--output_dir", str(out),
            "--limit", "0",
        ]
        write_json(
            out / "command.json",
            {
                "script": ev.__file__,
                "sha256": ev.sha256_file(Path(ev.__file__)),
                "args": ev_args,
                "shell": False,
                "process": "isolated Python worker calling unmodified eval_qlora.main",
            },
        )
        rc = ev.main(ev_args)
        if rc != 0:
            raise RuntimeError("official evaluation failed")
    else:
        _tc_args = ["train", "--archive", str(archive)]
        if args.resume_from is not None:
            _tc_args += ["--resume-from", str(args.resume_from)]
        write_json(
            out / "worker_command.json",
            {
                "script": str(HERE / "trainer.py"),
                "sha256": A.ev.sha256_file(HERE / "trainer.py"),
                "args": _tc_args,
            },
        )
        from trainer import main as train_main

        train_main(archive, resume_epoch=args.resume_from)
    torch.cuda.synchronize()
    peaks = {
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "worker_pid": os.getpid(),
    }
    write_json(out / "framework.json", peaks)
    if not (0 < peaks["allocated_mib"] <= peaks["reserved_mib"] < int(os.environ["CSC_LIMIT"])):
        raise RuntimeError(f"framework memory outside expected range: {peaks}")


if __name__ == "__main__":
    main()
