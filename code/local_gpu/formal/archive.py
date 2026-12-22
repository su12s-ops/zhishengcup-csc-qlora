"""Crash-safe, Beijing-time archive allocation and report publication.

No third-party package is required.  All writes for a new formal training go
into a directory created exclusively by this module.  Tests can inject both
the archive root and the clock, so they never consume a production number.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable


BEIJING = timezone(timedelta(hours=8), name="Asia/Shanghai")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE_ROOT = ROOT / "local_gpu" / "experiments"
REGISTRY_NAME = ".formal_archive_registry.json"
LOCK_NAME = ".formal_archive.lock"
RECORD_NAME = "archive_record.json"
LABEL_RE = re.compile(r"^(\d{2})月(\d{2})日_(\d{2})时(\d{2})分_第(\d+)次训练$")
LEGACY_RE = re.compile(r"^c211_(train|epochstudy|seedcheck)_(\d{8})_(\d{6})_([0-9a-f]+)$")


class ArchiveError(RuntimeError):
    pass


class AlreadyArchived(ArchiveError):
    def __init__(self, message: str, path: Path, record: dict[str, Any] | None = None):
        super().__init__(message)
        self.path = path
        self.record = record


class ReportConflict(ArchiveError):
    pass


class ReportEvidenceError(ArchiveError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_event(path: Path, event: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts_utc": datetime.now(timezone.utc).isoformat(), **event}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def beijing_now() -> datetime:
    # Fixed UTC+08:00 is exact for Beijing (no daylight-saving transitions) and
    # avoids requiring the optional tzdata wheel on Windows.
    return datetime.now(BEIJING)


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("clock must return a timezone-aware datetime")
    return dt.astimezone(BEIJING).isoformat()


def label_for(dt: datetime, sequence: int) -> str:
    local = dt.astimezone(BEIJING)
    return (
        f"{local.month:02d}月{local.day:02d}日_"
        f"{local.hour:02d}时{local.minute:02d}分_第{sequence}次训练"
    )


def _birth_or_ctime(stat_result: os.stat_result) -> float:
    # Windows exposes st_birthtime on modern CPython; fall back to st_ctime.
    return float(getattr(stat_result, "st_birthtime", stat_result.st_ctime))


def _historical_start_evidence(folder: Path) -> dict[str, Any] | None:
    """Return launch evidence only when an old formal training really started.

    Plans, adapter checks, checkpoints, smoke runs named train_A, and load-only
    folders do not match LEGACY_RE and are never counted.
    """
    m = LEGACY_RE.match(folder.name)
    if not m:
        return None
    candidates: list[tuple[float, str]] = []
    # A plan-only folder has no pid, command, launch log, or training adapter.
    for pat in (
        "training/pid.json",
        "training/command.json",
        "training/epoch_*.json",
        "training/summary.json",
        "training/adapters/R1/adapter_config.json",
        "training/adapter/adapter_config.json",
        "training_interrupted_*/pid.json",
        "training_interrupted_*/command.json",
        "logs/training_launch*.log",
        "logs/training_launch_stdout.log",
    ):
        for p in folder.glob(pat):
            if p.is_file():
                candidates.append((_birth_or_ctime(p.stat()), p.relative_to(folder).as_posix()))
    if not candidates:
        return None
    # A legacy folder merely containing a copied adapter is not sufficient:
    # require a process/log/command artifact from an actual trainer launch.
    launch_markers = [
        rel for _, rel in candidates
        if rel.startswith("training/pid.json")
        or rel.startswith("training/command.json")
        or rel.startswith("training_interrupted_")
        or rel.startswith("logs/training_launch")
    ]
    if not launch_markers:
        return None
    start_ts, evidence_file = min(candidates)
    kind = m.group(1)
    return {
        "uid": folder.name,
        "kind": f"legacy_{kind}",
        "source_dir": str(folder.resolve()),
        "started_epoch": start_ts,
        "started_at": datetime.fromtimestamp(start_ts, BEIJING).isoformat(),
        "launch_evidence": evidence_file,
        "formal": True,
    }


class ArchiveManager:
    """Allocate formal training numbers and publish reports without overwrite."""

    def __init__(
        self,
        root: Path | str | None = None,
        clock: Callable[[], datetime] = beijing_now,
        create: bool = True,
    ):
        self.root = Path(root) if root is not None else DEFAULT_ARCHIVE_ROOT
        self.clock = clock
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / REGISTRY_NAME
        self.lock_path = self.root / LOCK_NAME

    # ------------------------- registry and discovery -------------------------
    def _registry_lock(self):
        return _FileLock(self.lock_path)

    def _discover_archives(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return found
        for p in sorted(self.root.iterdir(), key=lambda x: x.name):
            if not p.is_dir():
                continue
            rp = p / RECORD_NAME
            if not rp.is_file():
                continue
            try:
                r = read_json(rp)
            except Exception:
                continue
            if r.get("formal") is True and isinstance(r.get("sequence"), int):
                r = dict(r)
                r["archive_dir"] = str(p.resolve())
                found.append(r)
        return found

    def _load_or_init_registry_locked(self) -> dict[str, Any]:
        if self.registry_path.is_file():
            reg = read_json(self.registry_path)
            if not isinstance(reg, dict) or not isinstance(reg.get("historical"), dict):
                raise ArchiveError("invalid archive registry")
        else:
            reg = {
                "schema": "formal_archive_registry_v1",
                "timezone": "Asia/Shanghai (UTC+08:00)",
                "historical": {},
                "archives": {},
                "note": "Historical formal runs are de-duplicated by unique run id; resume/checkpoints never add a number.",
            }
        # Discover legacy folders that are not yet registered.  They are sorted
        # by actual launch-file birth time, never by plan or report time.
        legacy = []
        for p in sorted(self.root.iterdir() if self.root.is_dir() else []):
            if not p.is_dir() or not LEGACY_RE.match(p.name):
                continue
            if p.name in reg["historical"]:
                continue
            ev = _historical_start_evidence(p)
            if ev is not None:
                legacy.append(ev)
        if legacy:
            used = [int(x["sequence"]) for x in reg["historical"].values()]
            used += [int(x["sequence"]) for x in reg.get("archives", {}).values()
                     if isinstance(x, dict) and isinstance(x.get("sequence"), int)]
            used += [r["sequence"] for r in self._discover_archives()]
            used += [int(m.group(5)) for p in self.root.iterdir()
                     if p.is_dir() and (m := LABEL_RE.match(p.name))]
            nxt = max([10, *used]) + 1
            for ev in sorted(legacy, key=lambda x: (x["started_epoch"], x["uid"])):
                ev = dict(ev, sequence=nxt)
                reg["historical"][ev["uid"]] = ev
                nxt += 1
        if legacy or not self.registry_path.exists():
            write_json(self.registry_path, reg)
        return reg

    def ensure_registry(self) -> dict[str, Any]:
        with self._registry_lock():
            return self._load_or_init_registry_locked()

    def discover(self) -> list[dict[str, Any]]:
        with self._registry_lock():
            reg = self._load_or_init_registry_locked()
        rows = []
        for uid, r in reg["historical"].items():
            rows.append(dict(r, registered_as="historical", uid=uid))
        for r in self._discover_archives():
            rows.append(dict(r, registered_as="archive"))
        rows.sort(key=lambda x: (x["sequence"], x.get("started_at", ""), x.get("uid", "")))
        return rows

    def _next_number_locked(self, reg: dict[str, Any]) -> int:
        used: list[int] = []
        for x in reg.get("historical", {}).values():
            if isinstance(x.get("sequence"), int):
                used.append(x["sequence"])
        for x in reg.get("archives", {}).values():
            if isinstance(x.get("sequence"), int):
                used.append(x["sequence"])
        used.extend(r["sequence"] for r in self._discover_archives())
        if self.root.is_dir():
            for p in self.root.iterdir():
                if p.is_dir():
                    m = LABEL_RE.match(p.name)
                    if m:
                        used.append(int(m.group(5)))
        return max([10, *used]) + 1

    # ------------------------------ allocation -------------------------------
    def _find_by_uid(self, uid: str) -> tuple[Path, dict[str, Any]] | None:
        for p in sorted(self.root.iterdir()) if self.root.is_dir() else []:
            rp = p / RECORD_NAME if p.is_dir() else None
            if rp is not None and rp.is_file():
                try:
                    r = read_json(rp)
                except Exception:
                    continue
                if r.get("uid") == uid:
                    return p, r
        return None

    def allocate(
        self,
        *,
        uid: str,
        experiment_id: str,
        arm: str = "",
        purpose: str = "",
        restart: bool = False,
        resume_archive: Path | str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reserve exactly one new number, or attach to a verified resume.

        A failed formal attempt keeps its number.  A from-scratch restart must
        use restart=True (fresh uid) and therefore receives a new number.
        """
        if not uid or not experiment_id:
            raise ArchiveError("uid and experiment_id are required")
        self.root.mkdir(parents=True, exist_ok=True)
        with self._registry_lock():
            reg = self._load_or_init_registry_locked()
            if resume_archive is not None:
                p = Path(resume_archive).resolve()
                if p.parent != self.root.resolve() or not (p / RECORD_NAME).is_file():
                    raise ArchiveError("resume archive is not a formal archive under this root")
                old = read_json(p / RECORD_NAME)
                if old.get("base_uid", old.get("uid")) != uid or (old.get("uid") != uid and not str(old.get("uid", "")).startswith(uid + "::restart::")):
                    raise ArchiveError("resume uid does not match archive record")
                if old.get("experiment_id") != experiment_id or old.get("formal") is not True:
                    raise ArchiveError("resume archive belongs to another experiment")
                old["resume_count"] = int(old.get("resume_count", 0)) + 1
                old["last_resumed_at"] = _iso(self.clock())
                old["status"] = old.get("status", "allocated")
                write_json(p / RECORD_NAME, old)
                append_event(p / "archive_events.jsonl", {"event": "resume_attached", "uid": uid})
                return {"path": p, "label": old["label"], "sequence": old["sequence"], "record": old, "resumed": True}

            existing = self._find_by_uid(uid)
            if existing is not None and not restart:
                p, old = existing
                raise AlreadyArchived(
                    f"same formal task uid already archived at {p}; use resume to attach or restart for a new number",
                    p,
                    old,
                )
            actual_uid = uid
            if restart:
                existing_base = self._find_by_uid(uid)
                if existing_base is not None:
                    actual_uid = f"{uid}::restart::{uuid.uuid4().hex[:12]}"
                else:
                    actual_uid = f"{uid}::restart::{uuid.uuid4().hex[:12]}"
            seq = self._next_number_locked(reg)
            now = self.clock()
            label = label_for(now, seq)
            folder = self.root / label
            try:
                folder.mkdir(parents=False, exist_ok=False)
            except FileExistsError as exc:
                raise ArchiveError(f"archive directory collision: {folder}") from exc
            rec = {
                "schema": "formal_archive_v1",
                "formal": True,
                "sequence": seq,
                "label": label,
                "uid": actual_uid,
                "base_uid": uid,
                "experiment_id": experiment_id,
                "arm": arm,
                "purpose": purpose,
                "status": "allocated",
                "started_at": _iso(now),
                "started_at_utc": now.astimezone(timezone.utc).isoformat(),
                "timezone": "Asia/Shanghai (UTC+08:00)",
                "restart": bool(restart),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            if metadata:
                rec["metadata"] = metadata
            # Update registry before returning so a crash still leaves the number reserved.
            reg.setdefault("archives", {})[actual_uid] = {
                "sequence": seq, "label": label, "path": str(folder.resolve()), "uid": actual_uid
            }
            write_json(folder / RECORD_NAME, rec)
            write_json(self.registry_path, reg)
            append_event(folder / "archive_events.jsonl", {"event": "allocated", "sequence": seq, "label": label, "uid": actual_uid})
            return {"path": folder, "label": label, "sequence": seq, "record": rec, "resumed": False}

    # --------------------------- lifecycle updates ---------------------------
    def update_record(self, archive_dir: Path | str, **fields: Any) -> dict[str, Any]:
        archive_dir = Path(archive_dir).resolve()
        rp = archive_dir / RECORD_NAME
        if not rp.is_file() or archive_dir.parent != self.root.resolve():
            raise ArchiveError("not a formal archive directory")
        rec = read_json(rp)
        rec.update(fields)
        write_json(rp, rec)
        return rec

    def mark_finished(self, archive_dir: Path | str, **fields: Any) -> dict[str, Any]:
        now = self.clock()
        rec = self.update_record(
            archive_dir,
            status="finished",
            ended_at=_iso(now),
            ended_at_utc=now.astimezone(timezone.utc).isoformat(),
            **fields,
        )
        append_event(Path(archive_dir) / "archive_events.jsonl", {"event": "finished"})
        return rec

    def mark_failed(self, archive_dir: Path | str, error: str, **fields: Any) -> dict[str, Any]:
        now = self.clock()
        rec = self.update_record(
            archive_dir,
            status="failed",
            failed_at=_iso(now),
            failed_at_utc=now.astimezone(timezone.utc).isoformat(),
            error=error,
            **fields,
        )
        append_event(Path(archive_dir) / "archive_events.jsonl", {"event": "failed", "error": error})
        return rec

    # ------------------------------ report -----------------------------------
    @staticmethod
    def report_path(archive_dir: Path | str) -> Path:
        archive_dir = Path(archive_dir).resolve()
        rec = read_json(archive_dir / RECORD_NAME)
        if not LABEL_RE.match(rec["label"]) or archive_dir.name != rec["label"]:
            raise ArchiveError("archive label/path mismatch")
        return archive_dir / (rec["label"] + ".md")

    def check_report_evidence(self, archive_dir: Path | str, evidence: dict[str, Any] | None) -> dict[str, Any]:
        archive_dir = Path(archive_dir).resolve()
        rec = read_json(archive_dir / RECORD_NAME)
        if evidence is not None:
            if "archive_sequence" not in evidence or "archive_label" not in evidence or "archive_uid" not in evidence:
                raise ReportEvidenceError("report evidence lacks archive identity")
            if (evidence["archive_sequence"] != rec["sequence"]
                    or evidence["archive_label"] != rec["label"]
                    or evidence["archive_uid"] != rec["uid"]):
                raise ReportEvidenceError("report evidence belongs to another archive/run")
        return rec

    def publish_report(
        self,
        archive_dir: Path | str,
        content: str,
        *,
        evidence: dict[str, Any] | None = None,
        allow_replace: bool = False,
    ) -> Path:
        archive_dir = Path(archive_dir).resolve()
        if archive_dir.parent != self.root.resolve():
            raise ArchiveError("report must live inside this archive root")
        rec = self.check_report_evidence(archive_dir, evidence)
        out = archive_dir / (rec["label"] + ".md")
        data = content.encode("utf-8")
        digest = sha256_bytes(data)
        if out.exists():
            old = sha256_file(out)
            if old == digest:
                return out  # idempotent rerun, no overwrite or new number
            if not allow_replace:
                raise ReportConflict(f"report exists with different content; refusing to overwrite: {out}")
        tmp = out.with_name(out.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
        rec = read_json(archive_dir / RECORD_NAME)
        rec["report"] = {
            "path": str(out),
            "relative_path": out.name,
            "sha256": digest,
            "written_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(archive_dir / RECORD_NAME, rec)
        append_event(archive_dir / "archive_events.jsonl", {"event": "report_published", "sha256": digest})
        return out

    def link_shared_report(self, first_archive: Path | str, last_archive: Path | str) -> dict[str, Any]:
        """Record the final report's relative path in the earlier arm's config.

        Training fields stay frozen; only archive metadata and a pointer are
        appended after the later archive has been allocated.
        """
        first = Path(first_archive).resolve()
        last = Path(last_archive).resolve()
        r1 = read_json(first / RECORD_NAME)
        r2 = read_json(last / RECORD_NAME)
        if first.parent != self.root.resolve() or last.parent != self.root.resolve():
            raise ArchiveError("archives outside this root")
        if r1.get("experiment_id") != r2.get("experiment_id"):
            raise ArchiveError("different experiment ids")
        rel = os.path.relpath(last / (r2["label"] + ".md"), first).replace("\\", "/")
        rel_from_root = Path(rel)
        if rel_from_root.is_absolute() or ".." not in rel_from_root.parts:
            raise ArchiveError("unexpected report relative path")
        cfg_path = first / "train_config.json"
        if cfg_path.is_file():
            cfg = read_json(cfg_path)
            old_hash = sha256_file(cfg_path)
            cfg["archive_links"] = {
                "shared_report_relative": rel,
                "shared_report_archive_label": r2["label"],
                "shared_report_archive_dir": str(last),
                "linked_at_utc": datetime.now(timezone.utc).isoformat(),
                "note": "Post-freeze pointer only; training parameters/data/orders are unchanged.",
            }
            hist = cfg.setdefault("train_config_amendments", [])
            hist.append({"before_sha256": old_hash, "change": "archive_links.shared_report_relative"})
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cfg2_path = last / "train_config.json"
        if cfg2_path.is_file():
            cfg2 = read_json(cfg2_path)
            cfg2["archive_links"] = {
                "shared_report_relative": r2["label"] + ".md",
                "shared_report_archive_label": r2["label"],
                "shared_report_archive_dir": str(last),
                "note": "This is the last-started archive and holds the one shared comparison report.",
            }
            cfg2_path.write_text(json.dumps(cfg2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        append_event(first / "archive_events.jsonl", {"event": "shared_report_linked", "relative": rel})
        append_event(last / "archive_events.jsonl", {"event": "shared_report_link_target", "first": str(first)})
        return {"relative": rel, "first": str(first), "last": str(last)}


class _FileLock:
    def __init__(self, path: Path, timeout: float = 20.0, stale_after: float = 300.0):
        self.path = Path(path)
        self.timeout = timeout
        self.stale_after = stale_after
        self.fd: int | None = None

    def __enter__(self):
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, json.dumps({"pid": os.getpid(), "acquired": time.time()}).encode())
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_after:
                        self.path.unlink()
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() >= deadline:
                    raise ArchiveError(f"archive lock timeout: {self.path}")
                time.sleep(0.05)

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            try:
                os.close(self.fd)
            finally:
                self.fd = None
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
        return False
