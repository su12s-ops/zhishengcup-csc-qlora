"""CLI behind train.ps1.

Subcommands:
  train       allocate one number, freeze one arm, run guarded fresh QLoRA
  evaluate    run one official eval in an isolated guarded process
  report      publish/rerun the one Markdown report in its archive
  link-report record the shared report relative path in the earlier archive
  list        show registered history and archives
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
HOME = HERE.parent
ROOT = HOME.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HOME))

from archive import (  # noqa: E402
    AlreadyArchived, ArchiveError, ArchiveManager, DEFAULT_ARCHIVE_ROOT,
    ReportConflict, ReportEvidenceError, append_event, read_json, sha256_bytes,
    sha256_file, write_json,
)
import trainer as T  # noqa: E402


def canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_from_root(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise RuntimeError(f"{path}:{i} not object")
        if set(r) != {"id", "text_wrong", "text_correct"}:
            raise RuntimeError(f"{path}:{i} must contain only id/text_wrong/text_correct")
        if not all(isinstance(r[k], str) and r[k] for k in r):
            raise RuntimeError(f"{path}:{i} non-string/empty field")
        if r["id"] in seen:
            raise RuntimeError(f"{path}:{i} duplicate id {r['id']}")
        seen.add(r["id"])
        rows.append(r)
    if not rows:
        raise RuntimeError(f"empty dataset: {path}")
    return rows


def norm_text(s: str) -> str:
    return re.sub("[^一-龥a-z0-9]", "", unicodedata.normalize("NFKC", s).lower())


def check_eval_leakage(train_rows: list[dict[str, Any]], eval_datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    train_ids = {r["id"] for r in train_rows}
    train_surface = {}
    train_norm = {}
    for r in train_rows:
        for field in ("text_wrong", "text_correct"):
            train_surface.setdefault(r[field], []).append((r["id"], field))
            train_norm.setdefault(norm_text(r[field]), []).append((r["id"], field))
    report = {}
    for split, desc in eval_datasets.items():
        p = resolve_from_root(desc["path"])
        rows = load_rows(p)
        if desc.get("n") is not None and len(rows) != desc["n"]:
            raise RuntimeError(f"eval n mismatch {split}: expected {desc['n']}, got {len(rows)}")
        if desc.get("sha256") and sha256_file(p) != desc["sha256"]:
            raise RuntimeError(f"eval sha mismatch {split}")
        id_hit = sorted(train_ids & {r["id"] for r in rows})
        exact = []
        normal = []
        for r in rows:
            for field in ("text_wrong", "text_correct"):
                if r[field] in train_surface:
                    exact.append({"eval_id": r["id"], "field": field, "train": train_surface[r[field]]})
                n = norm_text(r[field])
                if n in train_norm:
                    normal.append({"eval_id": r["id"], "field": field, "train": train_norm[n]})
        report[split] = {
            "path": str(p), "n": len(rows), "sha256": sha256_file(p),
            "id_overlap": len(id_hit), "exact_surface_overlap": len(exact),
            "normalized_overlap": len(normal),
            "id_overlap_ids": id_hit[:20], "exact_examples": exact[:10],
            "normalized_examples": normal[:10],
        }
        if id_hit or exact or normal:
            raise RuntimeError(
                f"evaluation leakage refused for {split}: ids={len(id_hit)}, exact={len(exact)}, normalized={len(normal)}"
            )
    return report


def code_hashes() -> dict[str, str]:
    files = [
        HERE / "__init__.py", HERE / "archive.py", HERE / "cli.py",
        HERE / "worker.py", HERE / "gpu_guard.py", HERE / "trainer.py",
        ROOT / "train.ps1", ROOT / "project.py", HERE / "memory.py", HOME / "audit.py",
        ROOT / "qlora_eval" / "eval_qlora.py",
        ROOT / "round2" / "cloud_v2" / "prepare_sft.py",
        ROOT / "round2" / "cloud_v2" / "train_qlora.py",
    ]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in files if p.is_file()}


def build_config(job: dict[str, Any], alloc: dict[str, Any], archive: Path, train_sha: str, n: int) -> tuple[dict[str, Any], dict[str, Any]]:
    training = job["training"]
    data = dict(job["data"])
    validation = dict(data["validation"])
    vp = resolve_from_root(validation["path"])
    validation.update({"local_path": str(vp), "sha256": sha256_file(vp)})
    if validation.get("n") is not None and len(load_rows(vp)) != validation["n"]:
        raise RuntimeError("validation n mismatch while freezing config")
    data["validation"] = validation
    data["train_local"] = str((archive / "train.jsonl").resolve())
    data["train_n"] = n
    data["train_sha256"] = train_sha
    data["arm"] = job.get("arm")
    data["epoch_orders"] = job["data"]["epoch_orders"]
    data["epoch_order_sha256"] = job["data"]["epoch_order_sha256"]
    sched = T.schedule(n, training["accum"], training["epochs"], training["lr"])
    data["token_budget"] = {
        "accounting": "actual selected rows with same official tokenizer, prompt template and loss mask; computed again in training",
        "expected_total_tokens_per_epoch": job.get("data", {}).get("token_budget", {}).get("total_tokens_per_epoch"),
    }
    cfg = {
        "schema_version": "formal_two_arm_control_v1",
        "experiment": job.get("experiment", {}),
        "purpose": job.get("purpose", ""),
        "archive": {
            "sequence": alloc["sequence"], "label": alloc["label"],
            "uid": alloc["record"]["uid"], "base_uid": alloc["record"].get("base_uid"),
            "started_at": alloc["record"]["started_at"],
            "started_at_utc": alloc["record"]["started_at_utc"],
            "timezone": alloc["record"]["timezone"],
        },
        "training": training,
        "data": data,
        "audit": job.get("audit", {}),
        "pairing": job.get("pairing", {}),
        "source_hashes": job.get("source_hashes", {}),
        "code_version": "formal-archive-v1.0.0",
        "code_sha256": code_hashes(),
        "schedule_expected": {
            "n": n, "steps_per_epoch": sched["steps_per_epoch"],
            "total_steps": sched["total_steps"], "warmup_steps": sched["warmup_steps"],
            "tail_group_size": sched["tail_group_size"],
        },
        "shared_report": {
            "rule": "One shared comparison Markdown is stored in the last-started archive and named after that archive.",
            "status": "pending_until_last_arm_allocated",
            "early_arm_pointer": "archive_links.shared_report_relative",
        },
        "archive_links": {},
    }
    return cfg, sched


def cmd_train(args) -> int:
    job_path = resolve_from_root(args.job)
    job = read_json(job_path)
    if job.get("schema") != "formal_train_job_v1":
        raise RuntimeError("job schema must be formal_train_job_v1")
    for key in ("experiment_id", "training_uid", "arm", "train_file", "training", "data"):
        if key not in job:
            raise RuntimeError(f"job missing {key}")
    training = job["training"]
    # Recompute and enforce rules that must hold independently of the job file.
    must = {
        "base": "Qwen3-1.7B-Base", "quantization": "nf4", "double_quant": True,
        "r": 8, "alpha": 16, "dropout": 0.05, "lr": 0.0001,
        "batch": 1, "accum": 8, "max_len": 256, "seed": 20261216,
        "optimizer": "AdamW", "grad_clip": 1.0, "warmup_ratio": 0.05,
    }
    for k, want in must.items():
        if training.get(k) is not want and training.get(k) != want:
            raise RuntimeError(f"unexpected fixed training setting {k}={training.get(k)!r}")
    if training.get("epochs") not in (3, 6):
        raise RuntimeError(f"unexpected fixed training setting epochs={training.get('epochs')!r}")
    train_path = resolve_from_root(job["train_file"])
    rows = load_rows(train_path)
    n = len(rows)
    if job["data"].get("train_n") != n:
        raise RuntimeError("job train_n does not equal actual rows")
    if not (isinstance(n, int) and n > 0 and isinstance(training["accum"], int) and training["accum"] > 0):
        raise RuntimeError("bad n/accum")
    sched = T.schedule(n, training["accum"], training["epochs"], training["lr"])
    for k in ("steps_per_epoch", "total_steps", "warmup_steps"):
        if training.get(k) != sched[k]:
            raise RuntimeError(f"training {k} != computed {sched[k]}")
    ids = [r["id"] for r in rows]
    orders = job["data"].get("epoch_orders")
    exp_orders = T.expected_orders(ids, training["seed"], training["epochs"])
    epoch_keys = [str(e) for e in range(1, training["epochs"] + 1)]
    if not isinstance(orders, dict) or [orders.get(e) for e in epoch_keys] != exp_orders:
        raise RuntimeError("frozen epoch orders do not match fixed-seed shuffle of pair-ordered train file")
    expected_hashes = {
        e: hashlib.sha256("\n".join(exp_orders[i]).encode()).hexdigest() for i, e in enumerate(epoch_keys)
    }
    if job["data"].get("epoch_order_sha256") != expected_hashes:
        raise RuntimeError("job epoch order hashes mismatch")
    if job["data"].get("train_sha256") and sha256_file(train_path) != job["data"]["train_sha256"]:
        raise RuntimeError("job train sha256 mismatch")
    eval_datasets = job.get("eval_datasets") or {}
    needed = {"validation", "holdout", "dev"}
    if not needed.issubset(eval_datasets):
        raise RuntimeError("job must freeze all three eval datasets")
    leakage = check_eval_leakage(rows, eval_datasets)
    if job.get("audit", {}).get("leakage_free") is False:
        raise RuntimeError("audit says leakage_free=false")

    if args.dry_run:
        print("Job checks passed")
        return 0
    manager = ArchiveManager(args.root or DEFAULT_ARCHIVE_ROOT)
    manager.ensure_registry()
    try:
        alloc = manager.allocate(
            uid=job["training_uid"], experiment_id=job["experiment_id"],
            arm=job["arm"], purpose=job.get("purpose", ""),
            restart=bool(args.restart),
            resume_archive=args.resume_archive,
            metadata={"job_path": str(job_path), "job_sha256": sha256_file(job_path)},
        )
    except AlreadyArchived as exc:
        print(json.dumps({
            "status": "existing_archive_not_restarted", "path": str(exc.path),
            "sequence": (exc.record or {}).get("sequence"),
            "message": str(exc),
        }, ensure_ascii=False), flush=True)
        return 2
    archive = Path(alloc["path"]).resolve()
    if alloc.get("resumed"):
        return _cmd_train_resume(job_path, job, archive, manager, alloc)
    try:
        train_copy = archive / "train.jsonl"
        with train_copy.open("xb") as f:
            f.write(train_path.read_bytes())
        train_sha = sha256_file(train_copy)
        cfg, sched2 = build_config(job, alloc, archive, train_sha, n)
        write_json(archive / "train_config.json", cfg)
        config_sha = sha256_file(archive / "train_config.json")
        manager.update_record(
            archive, status="running", config_sha256=config_sha, train_sha256=train_sha,
            train_n=n, job_sha256=sha256_file(job_path),
            leakage_precheck=leakage,
        )
        append_event(archive / "archive_events.jsonl", {
            "event": "training_launching", "sequence": alloc["sequence"], "label": alloc["label"],
            "train_n": n, "steps_per_epoch": sched2["steps_per_epoch"],
            "total_steps": sched2["total_steps"], "config_sha256": config_sha,
        })
        guard_log = archive / "guard_stdout.log"
        cmd = [
            sys.executable, "-X", "utf8", "-B", "-u", str(HERE / "gpu_guard.py"),
            str(archive), "train",
        ]
        with guard_log.open("xb") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        status = read_json(archive / "status.json") if (archive / "status.json").is_file() else {}
        if rc != 0 or status.get("status") != "finished":
            raise RuntimeError(f"guarded training failed rc={rc}; see {guard_log}")
        summary = read_json(archive / "training_summary.json")
        adapter_sha = sha256_file(archive / "adapter" / "adapter_model.safetensors")
        final_summary = {
            "sequence": alloc["sequence"], "label": alloc["label"], "arm": job["arm"],
            "config_sha256": config_sha, "adapter_model_sha256": adapter_sha,
            "initial_parameters_sha256": summary["initial_parameters_sha256"],
            "total_steps": summary["total_steps"],
            "steps_per_epoch": summary["steps_per_epoch"],
            "seconds": summary["seconds"],
            "max_allocated_mib": summary["max_allocated_mib"],
            "max_reserved_mib": summary["max_reserved_mib"],
            "guard_status": status,
        }
        manager.mark_finished(archive, **final_summary)
        append_event(archive / "training_log.jsonl", {
            "event": "archive_finalized", "sequence": alloc["sequence"],
            "adapter_model_sha256": adapter_sha, "finished_at_beijing": summary["finished_at_beijing"],
        })
        print(json.dumps({"status": "finished", "path": str(archive), "sequence": alloc["sequence"],
                          "label": alloc["label"], "config_sha256": config_sha,
                          "adapter_model_sha256": adapter_sha}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        try:
            manager.mark_failed(archive, repr(exc))
        except Exception:
            pass
        print(json.dumps({"status": "failed", "path": str(archive), "sequence": alloc["sequence"],
                          "error": repr(exc)}, ensure_ascii=False), flush=True)
        raise


def _cmd_train_resume(job_path: Path, job: dict[str, Any], archive: Path,
                      manager: ArchiveManager, alloc: dict[str, Any]) -> int:
    """Attach and continue from a complete epoch-boundary resume state (same archive/number)."""
    rec = read_json(archive / "archive_record.json")
    cfg = read_json(archive / "train_config.json")
    if rec.get("status") == "finished" or (archive / "training_summary.json").is_file():
        raise RuntimeError("archive already finished; refusing resume")
    if cfg.get("training") != job.get("training"):
        raise RuntimeError("resume job training block differs from frozen config")
    if sha256_file(archive / "train.jsonl") != cfg["data"]["train_sha256"]:
        raise RuntimeError("resume archive train hash mismatch")
    metas = sorted((archive / "checkpoints").glob("epoch_*/resume_state.json"))
    if not metas:
        raise RuntimeError("no complete resume_state found: adapter-only restart is not accepted as resume")
    meta = read_json(metas[-1])
    epoch = int(meta.get("epoch", -1))
    state_path = metas[-1].parent / meta["state_file"]
    if not meta.get("complete") or not state_path.is_file() or sha256_file(state_path) != meta["state_sha256"]:
        raise RuntimeError("resume state incomplete or hash mismatch")
    nrun = int(rec.get("resume_count", 1))
    out = archive / f"resume_run_{nrun}"
    if out.exists():
        raise RuntimeError(f"resume run directory already exists: {out}")
    out.mkdir(parents=False, exist_ok=False)
    guard_log = out / "guard_stdout.log"
    cmd = [sys.executable, "-X", "utf8", "-B", "-u", str(HERE / "gpu_guard.py"),
           str(out), "train", "--archive", str(archive), "--resume-from", str(epoch)]
    with guard_log.open("xb") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    status = read_json(out / "status.json") if (out / "status.json").is_file() else {}
    if rc != 0 or status.get("status") != "finished":
        raise RuntimeError(f"guarded resume failed rc={rc}; see {guard_log}")
    summary = read_json(archive / "training_summary.json")
    adapter_sha = sha256_file(archive / "adapter" / "adapter_model.safetensors")
    final_summary = {
        "sequence": rec["sequence"], "label": rec["label"], "arm": job["arm"],
        "config_sha256": rec.get("config_sha256"),
        "adapter_model_sha256": adapter_sha,
        "initial_parameters_sha256": summary["initial_parameters_sha256"],
        "total_steps": summary["total_steps"], "steps_per_epoch": summary["steps_per_epoch"],
        "seconds": summary["seconds"], "max_allocated_mib": summary["max_allocated_mib"],
        "max_reserved_mib": summary["max_reserved_mib"], "guard_status": status,
        "resumed_from_epoch": epoch, "resume_run_dir": str(out),
    }
    manager.mark_finished(archive, **final_summary)
    append_event(archive / "archive_events.jsonl", {
        "event": "resume_finished", "sequence": rec["sequence"], "from_epoch": epoch,
        "adapter_model_sha256": adapter_sha,
    })
    print(json.dumps({"status": "finished_resume", "path": str(archive), "sequence": rec["sequence"],
                      "label": rec["label"], "from_epoch": epoch, "adapter_model_sha256": adapter_sha},
                     ensure_ascii=False), flush=True)
    return 0


def cmd_evaluate(args) -> int:
    manager = ArchiveManager(args.root or DEFAULT_ARCHIVE_ROOT)
    archive = Path(args.archive).resolve()
    if archive.parent != manager.root.resolve():
        raise RuntimeError("archive outside root")
    rec = read_json(archive / "archive_record.json")
    cfg = read_json(archive / "train_config.json")
    if rec.get("status") != "finished":
        raise RuntimeError("training is not finished; evaluation refused")
    adapter = archive / "adapter"
    if not (adapter / "adapter_config.json").is_file() or not (adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError("final adapter missing")
    split = args.split
    if split not in ("validation", "holdout", "dev"):
        raise RuntimeError("invalid split")
    data_path = resolve_from_root(args.data or cfg["data"][split if split != "dev" else "dev"]["path"])
    rows = load_rows(data_path)
    expected_n = args.expected_n if args.expected_n is not None else cfg["data"].get(split, {}).get("n")
    if expected_n is not None and len(rows) != expected_n:
        raise RuntimeError(f"eval rows mismatch expected {expected_n}, got {len(rows)}")
    eval_root = archive / "evaluation"
    eval_root.mkdir(exist_ok=True)
    out = eval_root / split
    if out.exists():
        st = out / "status.json"
        if st.is_file() and read_json(st).get("status") == "finished":
            print(json.dumps({"status": "already_evaluated", "split": split, "path": str(out)}, ensure_ascii=False))
            return 0
        raise RuntimeError(f"evaluation directory exists but is not complete; preserving it, refusing overwrite: {out}")
    out.mkdir(exist_ok=False)
    try:
        guard_log = out / "guard_stdout.log"
        cmd = [
            sys.executable, "-X", "utf8", "-B", "-u", str(HERE / "gpu_guard.py"),
            str(out), "eval", "--data", str(data_path), "--adapter", str(adapter),
        ]
        with guard_log.open("xb") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        status = read_json(out / "status.json") if (out / "status.json").is_file() else {}
        if rc != 0 or status.get("status") != "finished":
            raise RuntimeError(f"guarded evaluation failed rc={rc}; see {guard_log}")
        runs = sorted(p for p in out.glob("run_*") if p.is_dir())
        if len(runs) != 1:
            raise RuntimeError(f"expected exactly one raw run dir, found {len(runs)}")
        run_dir = runs[0]
        pred = run_dir / "predictions.jsonl"
        metrics = run_dir / "metrics.json"
        if not pred.is_file() or not metrics.is_file():
            raise RuntimeError("raw predictions/metrics missing")
        m = read_json(metrics)
        preds = [json.loads(x) for x in pred.read_text("utf-8").splitlines() if x.strip()]
        if m.get("n") != len(rows) or len(preds) != len(rows) or m.get("dataset", {}).get("limit") != 0:
            raise RuntimeError("evaluation cardinality/limit mismatch")
        if m.get("dataset", {}).get("sha256") != sha256_file(data_path):
            raise RuntimeError("evaluation dataset sha mismatch")
        if m.get("adapter_config", {}).get("r") != 8 or m.get("adapter_config", {}).get("lora_alpha") != 16:
            raise RuntimeError("official metrics adapter config mismatch")
        entry = {
            "split": split, "out_dir": str(out), "raw_run_dir": str(run_dir.resolve()),
            "predictions": str(pred.resolve()), "metrics": str(metrics.resolve()),
            "n": len(rows), "dataset_sha256": sha256_file(data_path),
            "predictions_sha256": sha256_file(pred), "metrics_sha256": sha256_file(metrics),
            "adapter_model_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "official_script_sha256": read_json(out / "command.json")["sha256"],
            "exact_matches": m.get("exact_matches"), "em": m.get("em"), "fpr": m.get("fpr"),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        index_path = eval_root / "index.json"
        index = read_json(index_path) if index_path.is_file() else {
            "schema": "formal_eval_index_v1", "archive": rec["label"], "sequence": rec["sequence"],
            "archive_uid": rec["uid"], "evaluations": {},
        }
        if index["archive_uid"] != rec["uid"]:
            raise RuntimeError("evaluation index run mismatch")
        index["evaluations"][split] = entry
        write_json(index_path, index)
        evrec = dict(rec.get("evaluations", {}))
        evrec[split] = {"path": str(out), "n": len(rows), "metrics_sha256": entry["metrics_sha256"]}
        manager.update_record(archive, evaluations=evrec)
        append_event(archive / "training_log.jsonl", {
            "event": "evaluation_finished", "split": split, "n": len(rows),
            "em": m.get("em"), "exact_matches": m.get("exact_matches"), "fpr": m.get("fpr"),
            "predictions_sha256": entry["predictions_sha256"],
        })
        print(json.dumps({"status": "finished", "split": split, "path": str(out),
                          "raw_run": str(run_dir), "n": len(rows), "em": m.get("em"),
                          "exact_matches": m.get("exact_matches")}, ensure_ascii=False), flush=True)
        return 0
    except BaseException:
        # Preserve incomplete evaluation folder and its logs; do not delete or overwrite.
        raise


def cmd_report(args) -> int:
    manager = ArchiveManager(args.root or DEFAULT_ARCHIVE_ROOT)
    content = Path(args.source).read_text("utf-8-sig")
    evidence = read_json(args.evidence) if args.evidence else None
    try:
        out = manager.publish_report(args.archive, content, evidence=evidence, allow_replace=bool(args.allow_replace))
    except (ReportConflict, ReportEvidenceError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 3
    print(json.dumps({"status": "published", "path": str(out), "sha256": sha256_file(out)}, ensure_ascii=False), flush=True)
    return 0


def cmd_link_report(args) -> int:
    manager = ArchiveManager(args.root or DEFAULT_ARCHIVE_ROOT)
    result = manager.link_shared_report(args.first, args.last)
    print(json.dumps({"status": "linked", **result}, ensure_ascii=False), flush=True)
    return 0


def cmd_list(args) -> int:
    manager = ArchiveManager(args.root or DEFAULT_ARCHIVE_ROOT)
    print(json.dumps(manager.discover(), ensure_ascii=False, indent=2), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="override archive root (tests only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--job", required=True)
    tr.add_argument("--dry-run", action="store_true")
    tr.add_argument("--restart", action="store_true")
    tr.add_argument("--resume-archive", default=None)
    tr.set_defaults(func=cmd_train)
    eva = sub.add_parser("evaluate")
    eva.add_argument("--archive", required=True)
    eva.add_argument("--split", required=True, choices=["validation", "holdout", "dev"])
    eva.add_argument("--data", default=None)
    eva.add_argument("--expected-n", type=int, default=None)
    eva.set_defaults(func=cmd_evaluate)
    rep = sub.add_parser("report")
    rep.add_argument("--archive", required=True)
    rep.add_argument("--source", required=True)
    rep.add_argument("--evidence", default=None)
    rep.add_argument("--allow-replace", action="store_true")
    rep.set_defaults(func=cmd_report)
    link = sub.add_parser("link-report")
    link.add_argument("--first", required=True)
    link.add_argument("--last", required=True)
    link.set_defaults(func=cmd_link_report)
    ls = sub.add_parser("list")
    ls.set_defaults(func=cmd_list)
    args = ap.parse_args()
    try:
        return args.func(args)
    except AlreadyArchived as exc:
        print(json.dumps({"status": "existing_archive", "path": str(exc.path)}, ensure_ascii=False), flush=True)
        return 2
    except Exception as exc:
        print(json.dumps({"status": "error", "error": repr(exc)}, ensure_ascii=False), flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
