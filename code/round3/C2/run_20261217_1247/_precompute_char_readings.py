# -*- coding: utf-8 -*-
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C/packages"))
import jieba
from pypinyin import lazy_pinyin, Style
jieba.initialize()
CF = {w: c for w, c in jieba.dt.FREQ.items() if len(w) == 1 and "\u4e00" <= w <= "\u9fff"}
items = list(CF.items())
out = {}
pg = Path(__file__).resolve().parents[3].joinpath(r"round3\C2\run_20261217_1247\_precompute_progress.txt")
for i, (ch, fq) in enumerate(items):
    if i % 100 == 0:
        pg.write_text(str(i) + " " + ch, encoding="utf-8")
    if fq >= 5:
        out[ch] = lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0]
pg.write_text("DONE " + str(len(out)), encoding="utf-8")
p = Path(__file__).resolve().parents[3].joinpath(r"round3\C2\run_20261217_1247\05_generators_data\char_readings.json")
p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print("wrote", len(out))
