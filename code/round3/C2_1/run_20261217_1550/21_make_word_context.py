# -*- coding: utf-8 -*-
"""05_generators_data/word_context_c21.jsonl 的构建：自建「词语混淆与搭配」语境词表。

来源：C2 的 187 条 confusion_pairs 中逐条筛出「语境依赖」的 18 条（原样保留 accept/note），
加 5 条按任务书方向自建的常见词对（行使/行驶 等，自己写 accept/block 与说明，不从成品句对反推）。
每条记录 usage/accept/block/evidence；两种合法用法均保留在正确语料里（正确句不只是错的）。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "05_generators_data"


def main():
    conf = [json.loads(x) for x in (DATA / "confusion_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pick = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 43, 74, 75, 89, 103, 104, 105]
    out = []
    for k, i in enumerate(pick):
        r = conf[i]
        out.append({"id": "W%02d" % k, "from": "c2_confusion_pairs#%d" % i, "correct": r["correct"], "wrong": r["wrong"],
                    "accept": r.get("accept", ""), "block": "", "note": r.get("note", ""),
                    "usage": "语境依赖：正确词出现且上下文命中 accept 才可注错。"})
    extra = [
        {"id": "W18", "from": "self_audit_20261217", "correct": "行使", "wrong": "行驶",
         "accept": "行使(?:权利|权力|职权|职责|表决权|选举权|自由|职能|监督权)",
         "block": "", "note": "「行使」是使用权利/权力；「行驶」是车船行进。",
         "usage": "只能出现在「行使+权利/权力/职权」等宾语前；无宾语或指车船时禁。"},
        {"id": "W19", "from": "self_audit_20261217", "correct": "行驶", "wrong": "行使",
         "accept": "行驶(?:车辆|汽车|列车|船只|在|于|过|到|至|了|中|时|的|证|速度|里程|方向)",
         "block": "", "note": "「行驶」指车船行驶；「行使」指行使权利。",
         "usage": "主语为车船、后有方向/地点/车辆等；非权利语境。"},
        {"id": "W20", "from": "self_audit_20261217", "correct": "必需品", "wrong": "必需晶",
         "accept": "生活必需品|必需品", "block": "", "note": "「必需品」是名词；「必需」修饰名词。",
         "usage": "只用于名词「必需品」固定搭配。"},
        {"id": "W21", "from": "self_audit_20261217", "correct": "招聘启事", "wrong": "招聘启示",
         "accept": "招聘启事|启事", "block": "", "note": "「启事」公开声明；「启示」启发。",
         "usage": "招领/招聘/征稿等启事；非「启示」。"},
        {"id": "W22", "from": "self_audit_20261217", "correct": "从中受益", "wrong": "从中收益",
         "accept": "从中受益|受益", "block": "", "note": "「受益」得到利益；「收益」名词性收入。",
         "usage": "「从中受益/受益匪浅」；非名词收入。"},
    ]
    out.extend(extra)
    with open(DATA / "word_context_c21.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("word_context_c21", len(out))


if __name__ == "__main__":
    main()
