# -*- coding: utf-8 -*-
"""08_protection_regression: 先在旧 C2 副本上复现缺陷，再验证 C2.1 修复。

- 五个真实专名错例（C2-0002/0072/0106/0888/0997）旧 detect 漏检 -> 新 detect 命中
- 同名出现两次只改第二次：旧代码 text.find 后 break 只保护第一处 -> 新代码保护全部出现
- 未见机构全称 / 平台与系统全称 / 普通名词与专名同形
- 关闭或破坏词性依赖：旧代码静默 pass -> 新代码抛 ProtectionUnavailable 并留诊断
- C1 四个回归名称、嵌套长名称、相邻重复
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C2 = ROOT / "round3" / "C2" / "run_20261217_1247"
sys.path.insert(0, str(ROOT / "round3" / "C" / "packages"))


def loadmod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def covered(spans, positions):
    return sorted(set(i for i in positions if any(s["start"] <= i < s["end"] for s in spans)))


def main():
    old = loadmod(C2 / "06_protection.py", "oldprot")
    new = loadmod(HERE / "06_protection.py", "newprot")
    audit = json.loads((HERE / "07_protection_audit.json").read_text(encoding="utf-8"))
    byid = {r["id"]: r for r in audit["rows"]}

    out = {"cases": [], "summary": {}}

    def add(case, ok, detail):
        out["cases"].append({"case": case, "pass": bool(ok), "detail": detail})

    # --- 0. 旧模块的 _ensure_pos 直接证据 ---
    out["old_ensure_pos_returns"] = old._ensure_pos() is None
    add("old_ensure_pos_returns_None", old._ensure_pos() is None, "C2 06_protection.py:29-36 设 _POS 后无 return")

    # --- 1. five real cases ---
    for cid in ["C2-0002", "C2-0072", "C2-0106", "C2-0888", "C2-0997"]:
        r = byid[cid]
        c = r["correct"]; d = r["dpos"]
        os_ = old.detect(c); ns = new.detect(c)
        oc = covered(os_, d); nc = covered(ns, d)
        add("five_real_" + cid, (len(oc) == 0 and len(nc) > 0),
            {"old_covered": oc, "new_covered": nc, "new_span": [s["text"] for s in ns if any(s["start"] <= i < s["end"] for i in d)],
             "diff_chars": r["diff_chars"]})
        # restart new module diagnostics after use
    # change this check after first new.detect: do a fresh old call outcome recorded above.

    # --- 2. same name twice, only second changed ---
    t = "希斯在演讲。后来希斯又发言。"
    pos = t.rfind("希")
    new2 = new.detect(t)
    old2 = old.detect(t)
    # old with a working ensure_pos to isolate "only first occurrence" bug
    import jieba.posseg as pseg
    _orig_ensure = old._ensure_pos
    old._ensure_pos = lambda: pseg
    old2p = old.detect(t)
    old._ensure_pos = _orig_ensure
    hits_new = covered(new2, [pos]); hits_old = covered(old2, [pos]); hits_oldp = covered(old2p, [pos])
    add("same_name_twice_second_only", len(hits_new) == 1 and len(hits_old) == 0 and len(hits_oldp) == 0,
        {"new_spans": [(s["start"], s["end"], s["text"]) for s in new2],
         "old_spans": [(s["start"], s["end"]) for s in old2],
         "old_with_working_pos_spans": [(s["start"], s["end"]) for s in old2p]})

    # --- 3. unseen institution full name (not in name library) ---
    t3 = "国家市场监督管理总局发布了两项公告。"
    s3 = new.detect(t3)
    add("unseen_org_fullname", any("市场监督管理总局" in s["text"] for s in s3), {"spans": [s["text"] for s in s3]})

    # --- 4. platform & system full names (C1 four) ---
    names = ["国家政务大数据平台", "国家企业信用信息公示系统", "全国信用信息共享平台", "全国职称评审信息查询系统"]
    t4 = "、".join(names) + "均已上线。"
    s4 = new.detect(t4)
    ok4 = all(any(s["start"] <= t4.find(n) and s["end"] >= t4.find(n) + len(n) for s in s4) for n in names)
    add("c1_platform_system_fullnames", ok4, {"spans": [s["text"] for s in s4]})
    add("assert_required", new.assert_required() == 4, new.assert_required())

    # --- 5. common noun vs proper noun same form ---
    t5 = "朝阳区的朝阳产业正在发展。"
    s5 = new.detect(t5)
    texts5 = [s["text"] for s in s5]
    add("common_vs_proper_same_form", "朝阳区" in texts5 and "朝阳产业" not in texts5,
        {"spans": [(s["text"], s["source"]) for s in s5]})

    # --- 6. POS dependency broken: old silent, new raises + diagnostic ---
    oldbad = loadmod(C2 / "06_protection.py", "oldprot_bad")
    oldbad._POS = None; oldbad._POS_ERROR = None

    def _boom_old():
        raise RuntimeError("simulated pos broken")

    oldbad._ensure_pos = _boom_old
    old_detect_bad = oldbad.detect("希斯在演讲。")  # old swallows exception -> []
    newbad = loadmod(HERE / "06_protection.py", "newprot_bad")
    import types
    newbad._ensure_pos = lambda: (_ for _ in ()).throw(newbad.ProtectionUnavailable("simulated pos broken"))
    raised = None
    try:
        newbad.detect("希斯在演讲。")
    except Exception as e:  # noqa: BLE001
        raised = type(e).__name__
    diag = newbad.last_diagnostic()
    add("pos_dependency_broken", old_detect_bad == [] and raised == "ProtectionUnavailable" and diag.get("pos_ok") is False,
        {"old_returned": old_detect_bad, "new_raised": raised, "diagnostic": diag})

    # --- 7. nested long name & repeated occurrences ---
    t7 = "中国共产党中央委员会和中国共产党。"
    s7 = new.detect(t7)
    add("nested_long_name", any(s["text"] == "中国共产党中央委员会" for s in s7) and
        sum(1 for s in s7 if s["text"] == "中国共产党") == 1,
        {"spans": [(s["start"], s["end"], s["text"], s["source"]) for s in s7]})
    t7b = "香港香港"
    s7b = new.detect(t7b)
    add("repeated_occurrence_all", any(s["start"] == 0 and s["end"] == 4 for s in s7b), [s["text"] for s in s7b])

    # --- 8. boundary extension (德皇威廉二世号 / 福克斯新闻频道) ---
    for tt, want in [("德皇威廉二世号驶离港口。", "德皇威廉二世号"), ("福克斯新闻频道报道了这一消息。", "福克斯新闻频道")]:
        s = new.detect(tt); add("boundary_" + want, any(x["text"] == want for x in s), [x["text"] for x in s])

    # --- 9. old 1000: use_pos True == False (the audit claim) vs new differs ---
    meta = [json.loads(x) for x in (C2 / "11_release/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = {}
    for s in ["train", "validation", "holdout"]:
        for line in (C2 / f"11_release/{s}.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line); rows[x["id"]] = x
    old_same = 0
    for m in meta[:200]:
        c = rows[m["id"]]["text_correct"]
        old_same += (old.detect(c) == old.detect(c, use_pos=False))
    new_diff = sum(1 for m in meta if new.detect(rows[m["id"]]["text_correct"]) != new.detect(rows[m["id"]]["text_correct"], use_pos=False))
    out["summary"]["old_pos_no_effect_first200"] = old_same
    out["summary"]["new_pos_effective_on_1000"] = new_diff
    add("old_pos_no_effect", old_same == 200, old_same)
    add("new_pos_effective", new_diff >= 70, new_diff)

    out["pass_all"] = all(c["pass"] for c in out["cases"])
    (HERE / "08_protection_regression.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("pass_all", out["pass_all"], "cases", len(out["cases"]))
    for c in out["cases"]:
        if not c["pass"]: print("FAIL", c)


if __name__ == "__main__":
    main()
