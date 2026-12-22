# -*- coding: utf-8 -*-
"""Unit tests for C2 six generators and protection re-detection."""
import sys, importlib.util, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("G", HERE / "05_generators.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
sp2 = importlib.util.spec_from_file_location("P", HERE / "06_protection.py"); P = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(P)


class TestGenerators(unittest.TestCase):
    def test_homophone_reading_equal(self):
        cs = [c for c in G.gen_homophone("我们必须遵守规定。") if c["correct"] == "须"]
        self.assertTrue(cs)
        self.assertTrue(all(c["evidence"]["reading"] == c["evidence"]["candidate_reading"] for c in cs))

    def test_near_reading_diff_group(self):
        cs = [c for c in G.gen_near("他的身体很好。") if c["correct"] == "身"]
        self.assertTrue(cs)
        for c in cs:
            self.assertNotEqual(c["evidence"]["reading"], c["evidence"]["candidate_reading"])
            self.assertIn("/", c["evidence"]["confusion"])

    def test_shape_pair(self):
        cs = [c for c in G.gen_shape("已经完成。") if c["correct"] == "已"]
        self.assertTrue(any(c["wrong"] == "己" for c in cs))
        self.assertTrue(all(c["evidence"].get("shape_note") for c in cs))

    def test_ime_same_pinyin(self):
        cs = G.gen_ime("政务工作需要认真负责。")
        self.assertTrue(any(c["correct"] == "政务" for c in cs))
        for c in cs[:20]:
            self.assertEqual(c["evidence"]["pinyin"], G._WORD_PY.get(c["correct"]))

    def test_word_confusion(self):
        cs = G.gen_word("必须坚持原则。")
        self.assertTrue(any(c["correct"] == "必须" and c["wrong"] == "必需" for c in cs))

    def test_initial_single_and_word(self):
        cs = G.gen_initial("国家政务。")
        self.assertTrue(any(c["type"] == "initial" for c in cs))
        self.assertTrue(any(c["evidence"].get("subtype") == "word" for c in G.gen_initial("随后我们继续工作。")))

    def test_protection_required_names(self):
        for nm in P.REQUIRED:
            ds = P.detect("这是" + nm + "的说明。", use_pos=False)
            self.assertTrue(any(nm in d["text"] for d in ds), nm)

    def test_protected_candidate_rejected(self):
        t = "国家企业信用信息公示系统负责公开。"
        prots = P.detect(t, use_pos=False)
        cs = G.gen_homophone(t)
        self.assertTrue(cs)
        ok, why = G.accept_candidate(t, cs[0], prots)
        if cs[0]["start"] < 12:  # inside name
            self.assertFalse(ok); self.assertEqual(why, "protected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
