#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""智胜杯 QLoRA 本地自测工具。

数据：UTF-8 JSONL，每行一个对象，模型只读取 text_wrong。
    带参考答案（dev 集、自备练习集）：{"id": "D0001", "text_wrong": "...", "text_correct": "..."}   推理并判分
    不带参考答案：                {"id": "T0001", "text_wrong": "..."}                              只推理，不判分

在 qlora_eval 目录执行，基座默认为 models/Qwen3-1.7B-Base，数据默认为 data/dev.jsonl。
不带 --adapter 时写入 result_original/run_<时间>_<编号>/，带 --adapter 时写入 result_adapter/run_<时间>_<编号>/：
python eval_qlora.py --adapter adapter --output_dir smoke_result --limit 2   # 先跑两条，检查环境和依赖
python eval_qlora.py --adapter adapter                                      # 自己的适配器，评 data/dev.jsonl
python eval_qlora.py                                                        # 不带 --adapter：未微调基座

评测口径固定：4-bit NF4 + 双重量化、PEFT 热加载、单句、贪心解码、最大生成长度 min(2 × 输入字符数, 200)、仅 str.strip()。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

# 全程离线：在导入 transformers 之前关掉网络探测
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TOOL_VERSION = "2.0.0"
SCRIPT_DIR = Path(__file__).resolve().parent
# 统一提示词，逐字符固定：全角冒号、全角括号，提示词与句子之间只有一个换行
INSTRUCTION = "纠正下句中的错别字或词语，只输出纠正后的句子，若原句正确则输出原句："
PROMPT = INSTRUCTION + "\n{text}"
MAX_NEW_TOKENS_CAP = 200
GARBLED_OVERLAP = 0.2


class EvalError(RuntimeError):
    """原因已经写清楚、可以直接给选手看的错误：缺依赖、没有可用的 CUDA GPU。"""


def read_dataset(path: Path):
    """读取并严格校验数据集，返回 (rows, has_answer)。

    rows 为 [(id, text_wrong, text_correct 或 None)]。text_correct 可以整份文件都没有（只推理、不判分），
    但不能有的行有、有的行没有。
    """
    rows, seen = [], set()
    with_answer = without_answer = 0
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"数据第 {line_no} 行不是合法 JSON：{exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"数据第 {line_no} 行必须是 JSON 对象")
            for field in ("id", "text_wrong"):
                if field not in obj:
                    raise ValueError(f"数据第 {line_no} 行缺少字段 {field}")
                if not isinstance(obj[field], str):
                    raise ValueError(f"数据第 {line_no} 行的 {field} 必须是字符串")
            sample_id = obj["id"]
            if not sample_id.strip():
                raise ValueError(f"数据第 {line_no} 行的 id 不能为空")
            if sample_id in seen:
                raise ValueError(f"数据中存在重复 id：{sample_id}")
            if not obj["text_wrong"].strip():
                raise ValueError(f"数据第 {line_no} 行的 text_wrong 不能为空")
            seen.add(sample_id)
            if "text_correct" in obj:
                if not isinstance(obj["text_correct"], str):
                    raise ValueError(f"数据第 {line_no} 行的 text_correct 必须是字符串")
                with_answer += 1
                rows.append((sample_id, obj["text_wrong"], obj["text_correct"]))
            else:
                without_answer += 1
                rows.append((sample_id, obj["text_wrong"], None))
    if not rows:
        raise ValueError("数据文件中没有样本")
    if with_answer and without_answer:
        raise ValueError("数据里 text_correct 有的行有、有的行没有：要么每行都带（推理并判分），要么都不带（只推理）")
    return rows, bool(with_answer)


OFFICIAL_MODEL_FILES = {
    "config.json": (
        727,
        "1bb33a92c3548fbc68b889b490e810440435253598835bd71dff0396060c12db",
    ),
    "model.safetensors": (
        3441185608,
        "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841",
    ),
    "generation_config.json": (
        138,
        "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    ),
    "tokenizer.json": (
        7031645,
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ),
    "tokenizer_config.json": (
        9678,
        "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
    ),
    "vocab.json": (
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
    "merges.txt": (
        1671853,
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    ),
}


def check_base_model(base_model: Path):
    """逐字节核验组委会冻结的官方基座、模型配置和分词器。"""
    for name, (expected_size, expected_sha256) in OFFICIAL_MODEL_FILES.items():
        path = base_model / name
        if not path.is_file():
            raise ValueError(f"基座目录缺少官方文件：{path}")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"基座文件大小与官方版本不符：{name}；应为 {expected_size} 字节，实际为 {actual_size} 字节。"
                "请重新下载组委会指定的 Qwen3-1.7B-Base。"
            )
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"基座文件与官方版本不符：{name}\n"
                f"官方 SHA256：{expected_sha256}\n实际 SHA256：{actual_sha256}\n"
                "请重新下载官方基座，不要修改模型或分词器文件。"
            )


def validate_adapter(adapter_dir: Path):
    """检查标准 PEFT LoRA 适配器；不读取或执行参赛队训练代码。"""
    config_path = adapter_dir / "adapter_config.json"
    weight_path = adapter_dir / "adapter_model.safetensors"
    if not config_path.is_file():
        raise ValueError(f"适配器缺少文件：{config_path}")
    if not weight_path.is_file():
        raise ValueError(f"适配器缺少文件：{weight_path}")
    with config_path.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError("仅支持 peft_type=LORA 的标准适配器")
    if config.get("use_dora") or config.get("use_qalora"):
        raise ValueError("公开自测脚本仅支持普通 LoRA/QLoRA，不支持 DoRA 或 QALoRA 变体")
    if config.get("modules_to_save") or config.get("trainable_token_indices"):
        raise ValueError("不支持额外保存完整模块或训练词表索引的适配器")
    return config


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 以下字符级编辑对齐与现有比赛判分脚本一致，用于字级 P/R/F1。
def _align(x, y, off, favor=None, eps=1e-3):
    def cost(op, i, ch):
        return 1 - eps if favor is not None and (op, i, ch) in favor else 1

    n, m = len(x), len(y)
    row0 = [0]
    for j in range(1, m + 1):
        row0.append(row0[j - 1] + cost("ins", off, y[j - 1]))
    rows = [row0]
    for i in range(1, n + 1):
        xi = x[i - 1]
        prev = rows[i - 1]
        cur = [prev[0] + cost("del", i - 1 + off, None)] + [0] * m
        for j in range(1, m + 1):
            c = prev[j - 1] if xi == y[j - 1] else prev[j - 1] + cost("sub", i - 1 + off, y[j - 1])
            u = prev[j] + cost("del", i - 1 + off, None)
            left = cur[j - 1] + cost("ins", i + off, y[j - 1])
            cur[j] = c if c <= u and c <= left else (u if u <= left else left)
        rows.append(cur)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and x[i - 1] == y[j - 1]:
            ops.append(("=", i - 1 + off, x[i - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and rows[i][j] == rows[i - 1][j - 1] + cost("sub", i - 1 + off, y[j - 1]):
            ops.append(("sub", i - 1 + off, y[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and rows[i][j] == rows[i - 1][j] + cost("del", i - 1 + off, None):
            ops.append(("del", i - 1 + off, None))
            i -= 1
        elif j > 0:
            ops.append(("ins", i + off, y[j - 1]))
            j -= 1
        else:
            ops.append(("del", i - 1 + off, None))
            i -= 1
    ops.reverse()
    return ops


def edit_ops(a, b, favor=None):
    n, m = len(a), len(b)
    prefix = 0
    while prefix < n and prefix < m and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < n - prefix and suffix < m - prefix and a[n - 1 - suffix] == b[m - 1 - suffix]:
        suffix += 1
    return (
        [("=", i, a[i]) for i in range(prefix)]
        + _align(a[prefix:n - suffix], b[prefix:m - suffix], prefix, favor)
        + [("=", i, a[i]) for i in range(n - suffix, n)]
    )


def changes(a, b, favor=None):
    return [op for op in edit_ops(a, b, favor) if op[0] != "="]


def overlap_ratio(output, source):
    if not output:
        return 0.0
    out_counts, source_counts = Counter(output), Counter(source)
    return sum(min(v, source_counts[k]) for k, v in out_counts.items()) / len(output)


def score_sample(wrong, gold, pred):
    gold_ops = changes(wrong, gold)
    status = "ok"
    if not pred:
        status = "empty"
    elif len(pred) > min(2 * len(wrong), MAX_NEW_TOKENS_CAP):
        status = "overlong"
    elif overlap_ratio(pred, wrong) < GARBLED_OVERLAP:
        status = "garbled"
    if status != "ok":
        return {
            "status": status, "correct": 0, "wrong_change": 0,
            "missed": len(gold_ops), "over": 0, "gold_ops": gold_ops, "pred_ops": [],
        }
    gold_set = set(gold_ops)
    pred_ops = changes(wrong, pred, favor=gold_set)
    pred_set = set(pred_ops)
    error_positions = {pos for _, pos, _ in gold_ops}
    return {
        "status": status,
        "correct": len(gold_set & pred_set),
        "wrong_change": len(pred_set - gold_set),
        "missed": len(gold_set - pred_set),
        "over": sum(1 for op in pred_set - gold_set if op[1] not in error_positions),
        "gold_ops": gold_ops,
        "pred_ops": pred_ops,
    }


def compute_metrics(rows, predictions):
    """rows 与 predictions 顺序一致；predictions 为 [ {"id", "text"} ]。rows 必须带参考答案。"""
    if len(rows) != len(predictions):
        raise ValueError("预测数量与数据样本数量不一致")
    correct = wrong_change = missed = over = total_chars = 0
    exact = exact_error = exact_clean = changed_clean = n_error = 0
    statuses = Counter()
    for (sample_id, wrong, gold), pred_obj in zip(rows, predictions):
        if pred_obj["id"] != sample_id:
            raise ValueError(f"预测 id 顺序不一致：{sample_id}")
        pred = pred_obj["text"]
        scored = score_sample(wrong, gold, pred)
        correct += scored["correct"]
        wrong_change += scored["wrong_change"]
        missed += scored["missed"]
        over += scored["over"]
        total_chars += len(gold)
        exact += int(pred == gold)
        if wrong == gold:
            exact_clean += int(pred == gold)
            changed_clean += int(pred != gold)
        else:
            n_error += 1
            exact_error += int(pred == gold)
        statuses[scored["status"]] += 1
    n = len(rows)
    n_clean = n - n_error
    precision = correct / (correct + wrong_change) if correct + wrong_change else 0.0
    recall = correct / (correct + missed) if correct + missed else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "em": exact / n,
        "em_on_error": exact_error / n_error if n_error else None,   # 没有这类句子时记 null，不记 0
        "em_on_clean": exact_clean / n_clean if n_clean else None,
        "fpr": changed_clean / n_clean if n_clean else None,
        "char_precision": precision,
        "char_recall": recall,
        "char_f1": f1,
        "over_correction_rate": over / total_chars if total_chars else 0.0,
        "exact_matches": exact,
        "counts": {
            "correct": correct,
            "wrong_change": wrong_change,
            "missed": missed,
            "gold_errors": correct + missed,
            "model_changes": correct + wrong_change,
            "over_correction_chars": over,
            "total_chars": total_chars,
            "error_sentences": n_error,
            "clean_sentences": n_clean,
            "clean_changed": changed_clean,
        },
        "output_status": dict(statuses),
    }


def dtype_kw(transformers_version, dtype):
    match = re.match(r"(\d+)\.(\d+)", transformers_version)
    major, minor = (int(x) for x in match.groups()) if match else (4, 56)
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def run_inference(base_model: Path, adapter: Optional[Path], rows):
    """重依赖延迟导入：模型加载、适配器热加载和逐句推理。"""
    try:
        import bitsandbytes as bnb
        import peft
        import torch
        import transformers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise EvalError("缺少模型运行依赖，请先执行：python -m pip install -r requirements.txt") from exc

    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:  # 显卡被环境变量屏蔽时，前者仍可能是 True
        raise EvalError("未检测到可用 CUDA GPU。本工具的 4-bit 评测只能在 NVIDIA GPU 上运行，不支持纯 CPU；"
                        "先用 nvidia-smi 检查显卡和驱动。")

    device = torch.device("cuda:0")
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model),
        quantization_config=quantization,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
        **dtype_kw(transformers.__version__, compute_dtype),
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    transformers.set_seed(42)
    load_seconds = time.perf_counter() - started

    predictions = []
    infer_started = time.perf_counter()
    for index, (sample_id, wrong, _) in enumerate(rows, 1):
        encoded = tokenizer(
            PROMPT.format(text=wrong), return_tensors="pt", add_special_tokens=False
        ).to(device)
        max_new_tokens = max(1, min(2 * len(wrong), MAX_NEW_TOKENS_CAP))
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        predictions.append({"id": sample_id, "text": text})
        if index % 10 == 0 or index == len(rows):
            print(f"推理进度：{index}/{len(rows)}", flush=True)

    torch.cuda.synchronize()
    info = {
        "tool_version": TOOL_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "quantization": "4-bit NF4 + double quant",
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "adapter_used": adapter is not None,
        "batch_size": 1,
        "decoding": "greedy; do_sample=False; num_beams=1; one candidate",
        "postprocess": "Python str.strip() only",
        "max_new_tokens": "min(2 * len(text_wrong), 200)",
        "instruction": INSTRUCTION,
        "prompt_template": PROMPT,
        "load_time_s": round(load_seconds, 2),
        "infer_time_s": round(time.perf_counter() - infer_started, 2),
        "total_time_s": round(time.perf_counter() - started, 2),
        "peak_alloc_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }
    return predictions, info


def create_run_dir(output_dir, has_adapter):
    if output_dir:
        root = Path(output_dir).expanduser()
    else:
        folder = "result_adapter" if has_adapter else "result_original"
        root = SCRIPT_DIR / folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / f"run_{timestamp}_{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_predictions(path: Path, predictions):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:  # UTF-8 无 BOM、LF 换行
        for obj in predictions:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows 控制台编码不稳，避免因打印中文而崩溃
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="加载本地 Qwen3-1.7B-Base 与可选 PEFT QLoRA 适配器，完成 JSONL 数据推理；数据带参考答案时同时判分。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base_model", default=str(SCRIPT_DIR / "models" / "Qwen3-1.7B-Base"),
                        help="本地完整基座模型目录（默认 models/Qwen3-1.7B-Base）")
    parser.add_argument("--adapter", default=None, help="本地 PEFT 适配器目录；省略则评测未微调基座")
    parser.add_argument("--data", default=str(SCRIPT_DIR / "data" / "dev.jsonl"),
                        help="JSONL 数据文件：每行 id、text_wrong，可带 text_correct（默认 data/dev.jsonl）")
    parser.add_argument("--output_dir", default=None,
                        help="结果根目录；默认按是否使用适配器写入 result_original 或 result_adapter，每次运行创建独立子目录")
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 条，供环境冒烟测试；0 为全部")
    parser.add_argument("--overwrite", action="store_true",
                        help="兼容旧命令；现在每次都会创建新目录，通常不需要此参数")
    args = parser.parse_args(argv)

    if args.limit < 0:
        parser.error("--limit 不能小于 0")
    base_model = Path(args.base_model).expanduser()
    data_path = Path(args.data).expanduser()
    adapter = Path(args.adapter).expanduser() if args.adapter else None

    try:
        if not data_path.is_file():
            raise ValueError(f"数据文件不存在：{data_path}")
        check_base_model(base_model)
        rows, has_answer = read_dataset(data_path)
        n_in_file = len(rows)
        if args.limit:
            rows = rows[: args.limit]
        adapter_config = validate_adapter(adapter) if adapter is not None else None
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    output_dir = create_run_dir(args.output_dir, adapter is not None)
    pred_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    if not args.overwrite:
        existing = [str(p) for p in (pred_path, metrics_path) if p.exists()]
        if existing:
            parser.error("结果文件已存在；请更换 output_dir 或添加 --overwrite：" + "、".join(existing))

    print(f"基座：{base_model}")
    print(f"适配器：{adapter if adapter is not None else '无（未微调基座）'}")
    mode = "带参考答案，推理并判分" if has_answer else "不带参考答案，只推理不判分"
    print(f"数据：{data_path}，本次 {len(rows)} 条（{mode}）")
    print(f"结果目录：{output_dir}")
    try:
        predictions, run_info = run_inference(base_model, adapter, rows)
    except EvalError as exc:  # 缺依赖、没有可用 GPU：原因已经写清楚，不再打印调用栈
        sys.exit(f"运行失败：{exc}")
    except RuntimeError as exc:  # 其余运行错误保留原始报错，方便排查；显存不足时补一句提示
        if "out of memory" in str(exc).lower():
            print("显存不足：关掉其他占用显卡的程序后重试。", file=sys.stderr)
        raise

    metrics = {"scored": has_answer}
    if has_answer:
        metrics.update(compute_metrics(rows, predictions))
    metrics.update({
        "tool_version": TOOL_VERSION,
        "dataset": {
            "file": data_path.name,
            "sha256": sha256_file(data_path),
            "samples_in_file": n_in_file,
            "samples_evaluated": len(rows),
            "limit": args.limit,
            "has_answer": has_answer,
        },
        "adapter_config": adapter_config,
        "run_info": run_info,
    })

    write_predictions(pred_path, predictions)
    write_json(metrics_path, metrics)
    print()
    if has_answer:
        print("评测完成")
        rate = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731  数据里没有这类句子时显示“—”
        print(f"EM：{metrics['em']:.4f}（{metrics['exact_matches']}/{metrics['n']}）；"
              f"含错句 EM：{rate(metrics['em_on_error'])}；正确句 EM：{rate(metrics['em_on_clean'])}")
        print(f"误改率 FPR：{rate(metrics['fpr'])}；字级 F1：{metrics['char_f1']:.4f}")
    else:
        print("推理完成（数据不带参考答案，未判分）")
    print(f"推理用时：{run_info['infer_time_s']:.1f} 秒；峰值显存：{run_info['peak_alloc_MiB']:.0f} MiB")
    print(f"模型原始输出文件：{pred_path}")
    print(f"指标文件：{metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
