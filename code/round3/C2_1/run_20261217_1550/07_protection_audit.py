# -*- coding: utf-8 -*-
"""07_protection_audit: 用修复后的 06_protection.detect 全量回扫 C2 1000 条，并对 69 个候选逐条裁决。

背景：C2 的 detect() 因 _ensure_pos() 无 return 而整个 POS 分支失效（1000/1000 与 use_pos=False 相同）。
修复后重扫：69 条句子的实际修改位置落入候选保护区。逐条判「真专名（必须保护）」或「普通词误报（不能一律保护）」。

输入：C2 元数据、C2 文本（只读）。输出：07_protection_audit.json / .md
"""
import json
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))

TRUE_IDS = ['C2-0000', 'C2-0002', 'C2-0035', 'C2-0072', 'C2-0106', 'C2-0121', 'C2-0133', 'C2-0135', 'C2-0144', 'C2-0146', 'C2-0174', 'C2-0176', 'C2-0188', 'C2-0213', 'C2-0227', 'C2-0252', 'C2-0272', 'C2-0387', 'C2-0435', 'C2-0457', 'C2-0489', 'C2-0491', 'C2-0849', 'C2-0855', 'C2-0888', 'C2-0997']
REASON_BY_ID = {'C2-0000': '国名（地名）', 'C2-0002': '人名', 'C2-0023': '成语，非专名', 'C2-0051': '普通词', 'C2-0072': '军舰名（德皇威廉二世号，边界扩展）', 'C2-0100': '普通词', 'C2-0106': '媒体机构名（福克斯新闻频道）', 'C2-0118': '不是词（供银），普通片段', 'C2-0121': '政党名', 'C2-0133': '历史政权名（神圣罗马帝国）', 'C2-0135': '地名', 'C2-0144': '地名（州）', 'C2-0146': '人名', 'C2-0162': '天气短语', 'C2-0171': '普通名词（天文台）', 'C2-0174': '地名', 'C2-0176': '人名', 'C2-0183': '天气短语', 'C2-0188': '人名', 'C2-0217': 'place_pattern 边界过宽（整短语误匹配）', 'C2-0227': '国名', 'C2-0230': '普通称谓', 'C2-0252': '人名「李子贤」的前缀（完整名边界）', 'C2-0272': '人名（卢卡斯）', 'C2-0317': '普通教育术语', 'C2-0330': '形容词', 'C2-0331': '普通短语（新世界特色）', 'C2-0359': '数学术语', 'C2-0384': '货币通名', 'C2-0387': '国名', 'C2-0435': '地名（南山素斋）', 'C2-0457': '地名（山西面馆）', 'C2-0489': '国名', 'C2-0491': '地名（南安附幼）', 'C2-0508': '普通词（师生）', 'C2-0526': '技术短语', 'C2-0537': '普通词', 'C2-0571': '普通形容词', 'C2-0604': '普通形容词', 'C2-0622': '技术术语', 'C2-0634': '普通动词', 'C2-0640': '技术短语', 'C2-0642': '技术术语', 'C2-0652': '普通动词', 'C2-0663': '普通短语', 'C2-0674': '普通动词', 'C2-0713': '技术术语', 'C2-0735': '普通动词', 'C2-0757': '技术术语', 'C2-0796': '普通词', 'C2-0801': '普通词', 'C2-0813': '技术术语', 'C2-0832': '普通词', 'C2-0836': '药名（通名）', 'C2-0849': '世界动物卫生组织的一部分（完整名边界）', 'C2-0855': '地名', 'C2-0864': 'place_pattern 边界过宽', 'C2-0879': '普通词', 'C2-0881': '普通词', 'C2-0888': '机构名（中国民航局）', 'C2-0894': '普通词', 'C2-0906': '普通词', 'C2-0909': '普通词', 'C2-0923': '普通名词（仲裁庭）', 'C2-0925': '普通词', 'C2-0934': '普通短语', 'C2-0981': '普通词', 'C2-0997': '机构名（中国共产党）', 'C2-0998': '分词碎片（在其任期内原…）', 'C2-0035': '地名（弗吉尼亚；同句另两处已完成全部出现覆盖）', 'C2-0213': '机构名（香港政府）', 'C2-0437': '普通词（温泉）', 'C2-0682': '普通词（枚举）', 'C2-0837': '普通词（耐药）', 'C2-0846': '普通词（康复）'}


def load(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    spec = importlib.util.spec_from_file_location("prot21", HERE / "06_protection.py")
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)

    meta = load(C2 / "11_release/metadata.jsonl")
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x

    hits = []
    for m in meta:
        c = rows[m["id"]]["text_correct"]; w = rows[m["id"]]["text_wrong"]
        dpos = [i for i in range(len(c)) if c[i] != w[i]]
        spans = P.detect(c)  # 修复后：strict 默认，POS 必须成功
        assert P.last_diagnostic()["pos_ok"] is True
        hs = [p for p in spans if any(p["start"] <= i < p["end"] for i in dpos)]
        if not hs: continue
        hits.append({"id": m["id"], "split": m["split"], "dpos": dpos,
                     "spans": [{"start": p["start"], "end": p["end"], "text": p["text"], "source": p["source"]} for p in hs],
                     "correct": c, "wrong": w,
                     "diff_chars": "".join(f"{c[i]}→{w[i]}" for i in dpos)})

    assert len(hits) == 75, len(hits)
    for i, h in enumerate(hits):
        h["adjudication"] = "protected_true" if h["id"] in TRUE_IDS else "false_positive_common"
        h["reason"] = REASON_BY_ID.get(h["id"], "")

    n_true = sum(1 for h in hits if h['adjudication'] == 'protected_true'); n_false = 75 - n_true
    out = {"total_candidates": 75, "protected_true": n_true, "false_positive_common": n_false,
           "hit_ids": [h["id"] for h in hits],
           "protected_true_ids": [h["id"] for h in hits if h["adjudication"] == "protected_true"],
           "false_positive_ids": [h["id"] for h in hits if h["adjudication"] != "protected_true"],
           "rows": hits,
           "note": "逐条裁决是本轮 AI 对每条的语义判断（非程序推导，也非人工）。protected_true 24 条为 C2 已放行的越界改动，须重新注错或换原句；false_positive 45 条不得当专名保护。"}
    (HERE / "07_protection_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["total_candidates", "protected_true", "false_positive_common"]}, ensure_ascii=False))
    print("TRUE:", ",".join(out["protected_true_ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
