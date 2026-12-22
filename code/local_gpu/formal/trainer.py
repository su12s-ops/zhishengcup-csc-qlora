"""One fresh-arm QLoRA training process with complete per-step evidence.

Adapted from the verified local C2.1.1 manual loop.  The data cardinality is
read from the frozen config; no 467-row, 177-step, or old run path is assumed.
Only writes inside the archive directory supplied by the guard/entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
HOME = HERE.parent
ROOT = HOME.parent
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HERE))
BEIJING = timezone(timedelta(hours=8))


def bj_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, BEIJING).isoformat()


def utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc).isoformat()


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_log(path: Path, rec: dict[str, Any]) -> None:
    rec = dict(rec)
    rec.setdefault("ts_utc", utc_iso())
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    """The unchanged 5% linear warmup + cosine formula from the verified loop."""
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive")
    if not 1 <= step <= total_steps:
        raise ValueError("step outside schedule")
    factor = (
        step / warmup_steps
        if step <= warmup_steps
        else 0.5 * (1 + math.cos(math.pi * (step - warmup_steps - 1) / (total_steps - warmup_steps)))
    )
    return peak_lr * factor


def schedule(n: int, accum: int, epochs: int, peak_lr: float) -> dict[str, Any]:
    if not (isinstance(n, int) and n > 0 and isinstance(accum, int) and accum > 0 and isinstance(epochs, int) and epochs > 0):
        raise ValueError("invalid n/accum/epochs")
    u = math.ceil(n / accum)
    total = u * epochs
    warmup = math.ceil(0.05 * total)
    group_sizes = [min(accum, n - i) for i in range(0, n, accum)]
    lrs = [learning_rate(step, total, warmup, peak_lr) for step in range(1, total + 1)]
    epoch_end_steps = [u * e for e in range(1, epochs + 1)]
    return {
        "n": n, "accum": accum, "epochs": epochs, "steps_per_epoch": u,
        "total_steps": total, "warmup_steps": warmup, "warmup_ratio": 0.05,
        "group_sizes": group_sizes, "tail_group_size": group_sizes[-1],
        "last_group_normalization": "loss / actual_group_size",
        "epoch_end_steps": epoch_end_steps, "learning_rates": lrs,
    }


def expected_orders(ids_in_pair_order: list[str], seed: int, epochs: int) -> list[list[str]]:
    rng = random.Random(seed)
    order = list(ids_in_pair_order)
    out = []
    for _ in range(epochs):
        rng.shuffle(order)
        out.append(list(order))
    return out


def validate_frozen_config(cfg: dict[str, Any]) -> dict[str, Any]:
    c = cfg["training"]
    d = cfg["data"]
    required = {
        "base": "Qwen3-1.7B-Base", "quantization": "nf4", "double_quant": True,
        "r": 8, "alpha": 16, "dropout": 0.05, "lr": 0.0001,
        "batch": 1, "accum": 8, "max_len": 256, "seed": 20261216,
        "optimizer": "AdamW", "grad_clip": 1.0, "warmup_ratio": 0.05,
        "precision": "fp16_autocast_gradscaler_128",
    }
    for k, want in required.items():
        got = c.get(k)
        if type(want) is bool:
            if got is not want:
                raise RuntimeError(f"config {k}: expected {want!r}, got {got!r}")
        else:
            if got != want:
                raise RuntimeError(f"config {k}: expected {want!r}, got {got!r}")
    if c.get("epochs") not in (3, 6):
        raise RuntimeError(f"config epochs: expected 3 or 6, got {c.get('epochs')!r}")
    if c.get("targets") != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise RuntimeError("target_modules must be exactly q/k/v/o projections")
    if c.get("bias") != "none" or c.get("weight_decay") != 0.0 or c.get("betas") != [0.9, 0.999] or c.get("eps") != 1e-8:
        raise RuntimeError("optimizer config mismatch")
    if c.get("checkpointing") is not True or c.get("gradient_checkpointing_reentrant") is not False:
        raise RuntimeError("gradient checkpointing mismatch")
    rows = read_jsonl(Path(d["train_local"]))
    n = len(rows)
    if n <= 0 or d.get("train_n") != n:
        raise RuntimeError("train_n mismatch")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != n:
        raise RuntimeError("duplicate training ids")
    for r in rows:
        if set(r) != {"id", "text_wrong", "text_correct"} or not all(isinstance(r[k], str) for k in r):
            raise RuntimeError("train row schema mismatch")
    if hash_file := d.get("train_sha256"):
        if sha_file(Path(d["train_local"])) != hash_file:
            raise RuntimeError("train.jsonl hash mismatch")
    expected = schedule(n, c["accum"], c["epochs"], c["lr"])
    for k in ("steps_per_epoch", "total_steps", "warmup_steps"):
        if c.get(k) != expected[k]:
            raise RuntimeError(f"schedule/accounting mismatch for {k}: config={c.get(k)}, computed={expected[k]}")
    orders = d.get("epoch_orders")
    epoch_keys = [str(e) for e in range(1, c["epochs"] + 1)]
    if not isinstance(orders, dict) or set(orders) != set(epoch_keys):
        raise RuntimeError(f"epoch_orders must have keys 1..{c['epochs']}")
    for e in epoch_keys:
        o = orders[e]
        if len(o) != n or len(set(o)) != n or set(o) != set(ids):
            raise RuntimeError(f"epoch {e} order is not a permutation of training ids")
    exp = expected_orders(ids, c["seed"], c["epochs"])
    if [orders[e] for e in epoch_keys] != exp:
        raise RuntimeError("epoch_orders do not match fixed seed shuffle of pair-ordered train rows")
    for e in epoch_keys:
        hs = hashlib.sha256("\n".join(orders[e]).encode()).hexdigest()
        if d["epoch_order_sha256"][e] != hs:
            raise RuntimeError(f"epoch {e} order hash mismatch")
    return {"n": n, "ids": ids, "schedule": expected, "orders": [orders[e] for e in epoch_keys]}


def verify_adapter(path: Path, c: dict[str, Any]) -> dict[str, Any]:
    # Reuse the previously verified PEFT tensor/config validator read-only.
    import audit  # installs paths for the verified kit and SFT helpers
    from train_qlora import validate
    from safetensors.torch import load_file
    import torch

    validate(path, c)
    state = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    if not all(torch.isfinite(p).all() for p in state.values()):
        raise RuntimeError("nonfinite adapter weights")
    nonzero = sum(bool(p.count_nonzero()) for n, p in state.items() if ".lora_B." in n)
    return {
        "tensors": len(state),
        "nonzero_B": nonzero,
        "files": {
            name: sha_file(path / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
    }


def parameter_digest(params: dict[str, Any]) -> str:
    import torch
    h = hashlib.sha256()
    for name, p in sorted(params.items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(archive_arg: str | Path, resume_epoch: int | None = None):
    from audit import ev, sft
    archive = Path(archive_arg).resolve()
    if not (archive / "train_config.json").is_file() or not (archive / "train.jsonl").is_file():
        raise RuntimeError("archive lacks frozen train_config.json or train.jsonl")
    cfg = json.loads((archive / "train_config.json").read_text("utf-8"))
    c = cfg["training"]
    d = cfg["data"]
    d = dict(d)
    d["train_local"] = str((archive / "train.jsonl").resolve())
    cfg["data"] = d
    frozen = validate_frozen_config(cfg)
    n = frozen["n"]
    ids = frozen["ids"]
    sched = frozen["schedule"]
    orders = frozen["orders"]
    log_path = archive / "training_log.jsonl"
    resume_meta = None
    if resume_epoch is None:
        if log_path.exists():
            raise RuntimeError("training_log.jsonl already exists; refusing duplicate training into archive")
        log_path.touch(exist_ok=False)
        append_log(log_path, {
            "event": "trainer_started", "archive_label": cfg.get("archive", {}).get("label"),
            "arm": d.get("arm"), "n": n, "steps_per_epoch": sched["steps_per_epoch"],
            "total_steps": sched["total_steps"], "warmup_steps": sched["warmup_steps"],
            "seed": c["seed"], "gpu_worker_pid": os.getpid(),
        })
    else:
        meta_path = archive / "checkpoints" / f"epoch_{resume_epoch}" / "resume_state.json"
        if not meta_path.is_file():
            raise RuntimeError(f"resume state metadata missing: {meta_path}")
        resume_meta = json.loads(meta_path.read_text("utf-8"))
        if not resume_meta.get("complete") or int(resume_meta.get("epoch", -1)) != resume_epoch:
            raise RuntimeError("resume state is not complete or epoch mismatch")
        state_path = meta_path.parent / resume_meta["state_file"]
        if not state_path.is_file() or sha_file(state_path) != resume_meta["state_sha256"]:
            raise RuntimeError("resume state sha mismatch")
        raw = log_path.read_bytes()
        need = int(resume_meta["training_log_bytes"])
        if len(raw) < need or hashlib.sha256(raw[:need]).hexdigest() != resume_meta["training_log_sha256"]:
            raise RuntimeError("training log prefix does not match resume state")
        if len(raw) > need:
            suffix = archive / f"training_log.interrupted_suffix.{resume_epoch}.jsonl"
            if suffix.exists():
                raise RuntimeError("interrupted suffix already exists; refusing overwrite")
            suffix.write_bytes(raw[need:])
            log_path.write_bytes(raw[:need])
        append_log(log_path, {"event": "resume_started", "from_epoch": resume_epoch,
                               "state_sha256": resume_meta["state_sha256"]})

    import numpy as np
    import torch
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed
    from bitsandbytes.nn import Linear4bit

    resume_state = None
    if resume_meta is not None:
        resume_state = torch.load(meta_path.parent / resume_meta["state_file"],
                                  map_location="cpu", weights_only=False)
        if int(resume_state.get("epoch", -1)) != resume_epoch or int(resume_state.get("step", -1)) != int(resume_meta["step"]):
            raise RuntimeError("resume state epoch/step mismatch")
        if resume_state.get("config_sha256") != sha_file(archive / "train_config.json"):
            raise RuntimeError("resume state config sha mismatch")

    base = Path(c["base_path"])
    ev.check_base_model(base)
    set_seed(c["seed"])
    tokenizer = sft.tokenizer(base)
    rows = read_jsonl(archive / "train.jsonl")
    # Read raw texts directly for encode; ev.read_dataset's tuple shape is not needed.
    data_by_id: dict[str, dict[str, Any]] = {}
    total_tokens = supervised_tokens = 0
    max_tokens = 0
    for r in rows:
        feat = sft.encode((r["id"], r["text_wrong"], r["text_correct"]), tokenizer, c["max_len"])
        if len(feat["input_ids"]) > c["max_len"]:
            raise RuntimeError("silent truncation attempted")
        if len(feat["labels"]) != len(feat["input_ids"]):
            raise RuntimeError("mask shape")
        if any(feat["labels"][i] != -100 for i in range(len(feat["labels"]) - sum(x != -100 for x in feat["labels"]))):
            raise RuntimeError("prompt mask includes target")
        data_by_id[r["id"]] = feat
        total_tokens += len(feat["input_ids"])
        supervised_tokens += sum(x != -100 for x in feat["labels"])
        max_tokens = max(max_tokens, len(feat["input_ids"]))
    if set(data_by_id) != set(ids):
        raise RuntimeError("encoded ids differ from frozen order")
    val_cfg = d["validation"]
    val_path = Path(val_cfg["local_path"])
    if sha_file(val_path) != val_cfg["sha256"]:
        raise RuntimeError("validation file hash mismatch")
    va_rows, va_answered = ev.read_dataset(val_path)
    if not va_answered or len(va_rows) != val_cfg["n"]:
        raise RuntimeError("validation n/answer mismatch")
    val_data = [(r[0], sft.encode(r, tokenizer, c["max_len"])) for r in va_rows]
    for _, feat in val_data:
        if len(feat["input_ids"]) > c["max_len"]:
            raise RuntimeError("validation truncation")

    # 4-bit NF4 + double quant base, FP16 compute, identical official base.
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        quantization_config=quant_cfg,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    if not model.is_loaded_in_4bit:
        raise RuntimeError("base is not loaded in 4-bit")
    layers = [m for m in model.modules() if isinstance(m, Linear4bit)]
    qstates = [x.weight.quant_state for x in layers]
    if len(layers) != 196 or any(q is None or q.quant_type != "nf4" or q.state2 is None for q in qstates):
        raise RuntimeError("runtime NF4 double-quantization missing")
    if any(x.compute_dtype != torch.float16 for x in layers):
        raise RuntimeError("compute dtype is not FP16")
    quant_info = {
        "load_seconds": round(load_seconds, 3),
        "nf4_double_layers": len(layers),
        "compute_dtype": "float16",
        "device": str(model.device),
        "tokenizer_length": len(tokenizer),
        "vocab_size": model.config.vocab_size,
        "allocated_mib_after_load": round(torch.cuda.memory_allocated() / 2**20, 2),
        "reserved_mib_after_load": round(torch.cuda.memory_reserved() / 2**20, 2),
    }
    write_json(archive / "quantization.json", quant_info)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM", r=c["r"], lora_alpha=c["alpha"],
            lora_dropout=c["dropout"], target_modules=c["targets"], bias="none",
        ),
    )
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(params) != 224 or any("lora_" not in name for name in params):
        raise RuntimeError("trainable parameter set mismatch")
    if any((not p.is_cuda) or p.dtype != torch.float32 or not p.is_contiguous() for p in params.values()):
        raise RuntimeError("LoRA parameters must be contiguous CUDA FP32")
    nparams = sum(p.numel() for p in params.values())
    if nparams != c.get("trainable_params_expected", 3211264):
        raise RuntimeError(f"trainable numel {nparams}")
    if not (model.is_gradient_checkpointing and not model.config.use_cache):
        raise RuntimeError("gradient checkpointing/cache state mismatch")
    model.train()
    initial = {name: p.detach().clone() for name, p in params.items()}
    initial_hash = parameter_digest(initial)
    initial_nonzero_B = sum(bool(p.count_nonzero()) for name, p in params.items() if ".lora_B." in name)
    required_zero_B = all(not p.count_nonzero().item() for name, p in params.items() if ".lora_B." in name)
    if initial_nonzero_B != 0 or not required_zero_B:
        raise RuntimeError("fresh LoRA initialisation is not zero-B")
    seed_runtime = {
        "seed": c["seed"], "initial_parameters_sha256": initial_hash,
        "torch_cpu_rng_sha256": hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
        "cuda_rng_sha256": [
            hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
            for x in torch.cuda.get_rng_state_all()
        ],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    write_json(archive / "seed_runtime.json", seed_runtime)
    append_log(log_path, {
        "event": "model_prepared", "initial_parameters_sha256": initial_hash,
        "initial_nonzero_B": initial_nonzero_B, "trainable_params": nparams,
        "trainable_tensors": len(params), "quantization": quant_info,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    })

    optimizer = torch.optim.AdamW(
        list(params.values()), lr=c["lr"], weight_decay=c["weight_decay"],
        betas=tuple(c["betas"]), eps=c["eps"],
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)

    if resume_state is not None:
        if initial_hash != resume_state.get("initial_parameters_sha256"):
            raise RuntimeError("resume state initial parameter hash mismatch")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(resume_state["adapter_state"][name].to(device=p.device, dtype=p.dtype))
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        for st in optimizer.state.values():
            for kk, vv in st.items():
                if isinstance(vv, torch.Tensor) and kk != "step":
                    st[kk] = vv.cuda()
        scaler.load_state_dict(resume_state["scaler_state_dict"])
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])
        random.setstate(resume_state["python_random_state"])
        np.random.set_state(resume_state["numpy_random_state"])
        append_log(log_path, {"event": "resume_state_loaded", "epoch": resume_epoch,
                               "step": int(resume_state["step"]), "state_sha256": resume_meta["state_sha256"]})

    def forward(row_feat):
        batch = {k: v.cuda() for k, v in sft.collate([row_feat], tokenizer.pad_token_id).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**batch).loss
        if not (torch.isfinite(loss) and loss.item() > 0):
            raise RuntimeError("invalid loss")
        return loss

    def reserved_mib():
        return round(torch.cuda.max_memory_reserved() / 2**20, 2)

    def allocated_mib():
        return round(torch.cuda.max_memory_allocated() / 2**20, 2)

    def validation_nll():
        model.eval()
        with torch.no_grad():
            score = sum(forward(feat).item() for _, feat in val_data) / len(val_data)
        model.train()
        if not math.isfinite(score):
            raise RuntimeError("nonfinite validation NLL")
        return score

    run_started_utc = utc_iso()
    if resume_state is None:
        run_start_perf = time.perf_counter()
        v0 = validation_nll()
        append_log(log_path, {
            "event": "validation_nll", "step": 0, "epoch": 0, "n": len(val_data),
            "loss": v0, "algorithm": "mean of per-sentence supervised-token NLL",
        })
        step = 0
        losses: list[float] = []
        epoch_summaries: list[dict[str, Any]] = []
        micro_count = 0
        start_epoch = 1
    else:
        prior = read_jsonl(log_path)
        step = int(resume_state["step"])
        losses = [float(x) for x in resume_state["losses"]]
        epoch_summaries = list(resume_state["epoch_summaries"])
        micro_count = int(resume_state["micro_count"])
        start_epoch = int(resume_state["epoch"]) + 1
        run_start_perf = time.perf_counter() - float(resume_state["elapsed_seconds"])
        v0 = next(float(x["loss"]) for x in prior if x.get("event") == "validation_nll" and x.get("step") == 0)
        if len(losses) != micro_count:
            raise RuntimeError("resume state losses/micro count mismatch")
        if step != epoch_summaries[-1]["step"]:
            raise RuntimeError("resume state summary step mismatch")
    for epoch in range(start_epoch, c["epochs"] + 1):
        epoch_start_perf = time.perf_counter()
        epoch_order = orders[epoch - 1]
        epoch_ids_seen: list[str] = []
        epoch_losses: list[float] = []
        groups: list[list[str]] = []
        for i in range(0, n, c["accum"]):
            groups.append(epoch_order[i:i + c["accum"]])
        if [len(g) for g in groups] != sched["group_sizes"]:
            raise RuntimeError("group size schedule mismatch")
        for local_step, group in enumerate(groups, 1):
            step += 1
            lr = learning_rate(step, sched["total_steps"], sched["warmup_steps"], c["lr"])
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_start = time.perf_counter()
            group_losses: list[float] = []
            group_tokens = group_supervised = 0
            for micro_idx, sid in enumerate(group):
                feat = data_by_id[sid]
                loss = forward(feat)
                # Normalize by the ACTUAL group size, including a short tail.
                scaler.scale(loss / len(group)).backward()
                lv = loss.item()
                losses.append(lv)
                epoch_losses.append(lv)
                group_losses.append(lv)
                group_tokens += len(feat["input_ids"])
                group_supervised += sum(x != -100 for x in feat["labels"])
                epoch_ids_seen.append(sid)
                micro_count += 1
                reserved = torch.cuda.max_memory_reserved() / 2**20
                del loss
                append_log(log_path, {
                    "event": "micro_step", "epoch": epoch, "update_step": step,
                    "epoch_step": local_step, "micro_idx": micro_idx + 1,
                    "group_size": len(group), "id": sid,
                    "tokens": len(feat["input_ids"]),
                    "supervised_tokens": sum(x != -100 for x in feat["labels"]),
                    "loss": lv, "reserved_mib": round(reserved, 2),
                    "elapsed": round(time.perf_counter() - run_start_perf, 3),
                })
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(
                list(params.values()), c["grad_clip"], error_if_nonfinite=True
            ).item()
            if not (math.isfinite(grad) and grad > 0):
                raise RuntimeError("invalid gradient norm")
            before = [p.detach().clone() for p in params.values()]
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            with torch.no_grad():
                delta = torch.stack(
                    [(p - b).square().sum() for p, b in zip(params.values(), before)]
                ).sum().sqrt().item()
            del before
            if not (math.isfinite(delta) and delta > 0):
                raise RuntimeError("weights did not change or delta nonfinite")
            if not all(optimizer.state[p]["step"].item() == step for p in params.values()):
                raise RuntimeError("optimizer update skipped")
            if not all(torch.isfinite(p).all().item() for p in params.values()):
                raise RuntimeError("nonfinite parameters after update")
            if min(group_losses) <= 0 or not all(math.isfinite(x) for x in group_losses + [grad, delta, lr]):
                raise RuntimeError("nonfinite/nonpositive step evidence")
            optimizer.zero_grad(set_to_none=True)
            append_log(log_path, {
                "event": "update_step", "epoch": epoch, "step": step,
                "epoch_step": local_step, "epoch_total_steps": sched["steps_per_epoch"],
                "total_steps": sched["total_steps"], "n": len(group),
                "ids": group, "group_size": len(group),
                "tokens": group_tokens, "supervised_tokens": group_supervised,
                "lr": lr, "loss": sum(group_losses) / len(group),
                "grad_norm": grad, "delta_l2": delta,
                "seconds": time.perf_counter() - step_start,
                "elapsed": time.perf_counter() - run_start_perf,
                "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
                "allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 2),
                "max_reserved_mib": reserved_mib(), "max_allocated_mib": allocated_mib(),
                "scale_before": scale_before, "scale_after": scaler.get_scale(),
                "tail_group": local_step == sched["steps_per_epoch"] and len(group) < c["accum"],
            })
        if local_step != sched["steps_per_epoch"] or step != epoch * sched["steps_per_epoch"]:
            raise RuntimeError("dynamic update-step count mismatch")
        if len(epoch_ids_seen) != n or len(set(epoch_ids_seen)) != n or set(epoch_ids_seen) != set(ids):
            raise RuntimeError("epoch sample uniqueness/coverage failure")
        if epoch_ids_seen != epoch_order:
            raise RuntimeError("epoch order mismatch")
        order_sha = hashlib.sha256("\n".join(epoch_ids_seen).encode()).hexdigest()
        if order_sha != d["epoch_order_sha256"][str(epoch)]:
            raise RuntimeError("order hash post-train mismatch")
        epoch_adapter = archive / "checkpoints" / f"epoch_{epoch}" / "adapter"
        if epoch_adapter.exists():
            raise RuntimeError("epoch adapter already exists")
        epoch_adapter.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(epoch_adapter, safe_serialization=True, save_embedding_layers=False)
        ainfo = verify_adapter(epoch_adapter, c)
        if ainfo["tensors"] != 224 or ainfo["nonzero_B"] != 112:
            raise RuntimeError(f"unexpected adapter structure: {ainfo}")
        if not model.training:
            raise RuntimeError("model not in train mode at epoch end")
        score = validation_nll()
        append_log(log_path, {
            "event": "validation_nll", "step": step, "epoch": epoch,
            "n": len(val_data), "loss": score,
            "algorithm": "mean of per-sentence supervised-token NLL",
        })
        with torch.no_grad():
            dd = sum((p - initial[name]).float().square().sum().item() for name, p in params.items())
            changed = sum((p - initial[name]).abs().max().item() > 0 for name, p in params.items())
            max_delta = max((p - initial[name]).abs().max().item() for name, p in params.items())
        ep = {
            "epoch": epoch, "step": step, "unique_ids": len(set(epoch_ids_seen)),
            "sample_uses": len(epoch_losses), "ids_order_sha256": order_sha,
            "mean_loss": sum(epoch_losses) / len(epoch_losses),
            "validation_nll": score, "adapter": ainfo,
            "adapter_path": str(epoch_adapter),
            "changed_tensors": changed, "delta_from_initial_l2": math.sqrt(dd),
            "max_abs_delta": max_delta,
            "seconds": time.perf_counter() - epoch_start_perf,
            "epoch_end_step": step,
        }
        epoch_summaries.append(ep)
        append_log(log_path, {"event": "epoch_end", **ep})
        write_json(archive / "checkpoints" / f"epoch_{epoch}" / "metrics.json", ep)
        # Epoch-boundary full resume state: optimizer/scheduler(scaler)/RNG/data cursor.
        # This does not touch the training arithmetic; it only records the exact state.
        _rp = archive / "checkpoints" / f"epoch_{epoch}" / "resume_state.pt"
        _payload = {
            "schema": "formal_resume_state_v1",
            "epoch": epoch, "step": step, "config_sha256": sha_file(archive / "train_config.json"),
            "adapter_state": {name: p.detach().cpu().clone().contiguous() for name, p in params.items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "losses": list(losses), "epoch_summaries": epoch_summaries,
            "micro_count": micro_count,
            "elapsed_seconds": time.perf_counter() - run_start_perf,
            "data_cursor": {"next_epoch": epoch + 1, "epoch_step": 0, "sample_index": 0},
            "initial_parameters_sha256": initial_hash,
            "next_epoch": epoch + 1,
        }
        _tmp = _rp.with_name(_rp.name + ".tmp")
        torch.save(_payload, _tmp)
        os.replace(_tmp, _rp)
        _meta = {
            "schema": "formal_resume_state_meta_v1", "epoch": epoch, "step": step,
            "state_file": "resume_state.pt", "state_sha256": sha_file(_rp),
            "state_bytes": _rp.stat().st_size, "complete": True,
            "training_log_bytes": log_path.stat().st_size, "training_log_sha256": sha_file(log_path),
            "next_epoch": epoch + 1, "data_cursor": {"next_epoch": epoch + 1, "epoch_step": 0, "sample_index": 0},
            "contains": ["adapter_state", "optimizer_state_dict", "scaler_state_dict", "torch_rng_state",
                         "cuda_rng_state_all", "python_random_state", "numpy_random_state", "losses",
                         "epoch_summaries", "micro_count", "elapsed_seconds", "data_cursor"],
            "note": "epoch-boundary full state; resume only when complete and hashes match",
            "saved_at_utc": utc_iso(),
        }
        write_json(archive / "checkpoints" / f"epoch_{epoch}" / "resume_state.json", _meta)
        append_log(log_path, {"event": "resume_state_saved", "epoch": epoch, "step": step,
                               "state_sha256": _meta["state_sha256"], "state_bytes": _meta["state_bytes"]})
        if os.environ.get("FORMAL_TEST_STOP_AFTER_EPOCH") == str(epoch):
            raise SystemExit(97)  # test-only gate; no effect unless env var explicitly set
    if step != sched["total_steps"] or len(losses) != n * c["epochs"] or micro_count != n * c["epochs"]:
        raise RuntimeError("final sample/update accounting mismatch")
    final_adapter = archive / "adapter"
    if final_adapter.exists():
        raise RuntimeError("final adapter directory already exists")
    shutil.copytree(archive / "checkpoints" / f"epoch_{c['epochs']}" / "adapter", final_adapter)
    final_info = verify_adapter(final_adapter, c)
    if final_info["files"] != epoch_summaries[-1]["adapter"]["files"]:
        raise RuntimeError(f"final adapter differs from epoch {c['epochs']} checkpoint")
    # Optional independent initial-hash cross-arm check is done by the orchestrator.
    run_seconds = time.perf_counter() - run_start_perf
    finished_ts = time.time()
    summary = {
        "schema": "formal_training_summary_v1",
        "archive_label": cfg.get("archive", {}).get("label"),
        "sequence": cfg.get("archive", {}).get("sequence"),
        "arm": d.get("arm"),
        "train_n": n,
        "epochs": c["epochs"],
        "steps_per_epoch": sched["steps_per_epoch"],
        "total_steps": sched["total_steps"],
        "warmup_steps": sched["warmup_steps"],
        "sample_uses": n * c["epochs"],
        "micro_steps": micro_count,
        "dataset_tokens_sum": total_tokens,
        "dataset_supervised_tokens_sum": supervised_tokens,
        "per_epoch_tokens_exposure": total_tokens * c["epochs"],
        "per_epoch_supervised_tokens_exposure": supervised_tokens * c["epochs"],
        "max_input_tokens": max_tokens,
        "mean_input_tokens": total_tokens / n,
        "mean_supervised_tokens": supervised_tokens / n,
        "mean_loss": sum(losses) / len(losses),
        "validation_nll_step0": v0,
        "epochs_metrics": epoch_summaries,
        "initial_parameters_sha256": initial_hash,
        "final_parameters_delta_l2": epoch_summaries[-1]["delta_from_initial_l2"],
        "final_changed_tensors": epoch_summaries[-1]["changed_tensors"],
        "final_adapter": final_info,
        "final_adapter_path": str(final_adapter),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        "quantization": quant_info,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "run_started_utc": run_started_utc,
        "finished_utc": utc_iso(finished_ts),
        "finished_at_beijing": bj_iso(finished_ts),
        "seconds": run_seconds,
        "micro_evidence_records": micro_count,
        "update_evidence_records": step,
        "validation_nll_points": c["epochs"] + 1,
        "zero_B_at_initial": True,
        "skipped_updates": 0,
    }
    if resume_epoch is not None:
        summary["resumed_from_epoch"] = resume_epoch
    write_json(archive / "training_summary.json", summary)
    append_log(log_path, {"event": "training_finished", **summary})
    print(json.dumps({k: summary[k] for k in (
        "train_n", "total_steps", "warmup_steps", "sample_uses", "mean_loss",
        "validation_nll_step0", "max_allocated_mib", "max_reserved_mib", "seconds"
    )}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train"])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--resume-from", type=int, default=None)
    args = ap.parse_args()
    main(args.archive, resume_epoch=args.resume_from)
