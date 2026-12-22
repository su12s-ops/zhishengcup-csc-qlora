from pathlib import Path
import json
import eval_qlora as ev

def tokenizer(path):
    from transformers import AutoTokenizer

    for name, (size, h) in ev.OFFICIAL_MODEL_FILES.items():
        if not name.endswith(".safetensors") and (
            path.joinpath(name).stat().st_size != size
            or ev.sha256_file(path / name) != h
        ):
            raise ValueError(name)
    t = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if t.pad_token is None:
        t.pad_token = t.eos_token
    return t


def encode(row, t, max_len):
    sid, x, y = row
    prompt = ev.PROMPT.format(text=x)
    a = t.encode(prompt, add_special_tokens=False)
    b = t.encode(y, add_special_tokens=False)
    if not b or t.decode(a) != prompt or t.decode(b) != y or t.eos_token_id in a + b:
        raise ValueError(sid)
    if len(b) + 1 > min(2 * len(x), 200):
        raise ValueError("generation budget " + sid)
    target = b + [t.eos_token_id]
    if len(a + target) > max_len:
        raise ValueError("truncation " + sid)
    return dict(
        input_ids=a + target,
        labels=[-100] * len(a) + target,
        attention_mask=[1] * len(a + target),
    )


def collate(items, pad):
    import torch

    m = max(len(i["input_ids"]) for i in items)
    return {
        k: torch.tensor([i[k] + [v] * (m - len(i[k])) for i in items], dtype=torch.long)
        for k, v in [("input_ids", pad), ("labels", -100), ("attention_mask", 0)]
    }
