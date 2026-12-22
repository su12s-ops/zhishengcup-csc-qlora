from common import *
from pypdf import PdfReader
from collections import Counter
from pypinyin import lazy_pinyin, Style
import re, statistics

out = Path("research/dataset_analysis")


def classify(a, b):
    x, y = [lazy_pinyin(s, style=Style.TONE3) for s in (a, b)]
    u, v = [lazy_pinyin(s) for s in (a, b)]
    if len(a) > 1 and u == v:
        return "ime?"
    if x == y:
        return "homophone?"
    if u == v:
        return "tone?"
    if a + b in (
        "己已",
        "已己",
        "未末",
        "末未",
        "土士",
        "士土",
        "拨拔",
        "拔拨",
        "休体",
        "体休",
    ):
        return "shape?"
    norm = lambda s: re.sub("([zcs])h", r"\1", s).replace("ng", "n").replace("l", "n")
    if norm(" ".join(u)) == norm(" ".join(v)):
        return "near?"
    if [i[:1] for i in u] == [i[:1] for i in v]:
        return "initial?"
    return "context_or_other?"


def verify():
    files = {
        p.relative_to(KIT).as_posix(): sha(p) for p in KIT.rglob("*") if p.is_file()
    }
    assert len(files) == 6 and all(sha(ROOT / p) == h for p, h in files.items())
    path = Path("official/SHA256SUMS.txt")
    s = "".join(f"{h}  {p}\n" for p, h in sorted(files.items()))
    if path.exists():
        assert path.read_text() == s
    else:
        write(path, s)
    for p in KIT.glob("*.pdf"):
        write(
            "official/" + p.stem + ".txt",
            "\n\n".join(page.extract_text() for page in PdfReader(p).pages),
        )
    for n, (size, h) in official.OFFICIAL_MODEL_FILES.items():
        if n.endswith(".safetensors"):
            continue
        assert sha(Path("local_tokenizer") / n) == h
    dump("official/model.json", official.OFFICIAL_MODEL_FILES)


def main():
    verify()
    rows, ok = official.read_dataset(KIT / "dev.jsonl")
    assert ok and len(set(r[0] for r in rows)) == len(rows)
    ls = []
    spans = []
    pairs = Counter()
    chars = Counter()
    positions = Counter()
    kinds = Counter()
    for i, w, g in rows:
        ops = official.changes(w, g)
        diff = [j for j, (a, b) in enumerate(zip(w, g)) if a != b]
        ranges = list(
            re.finditer("1+", "".join(str(int(a != b)) for a, b in zip(w, g)))
        )
        for m in ranges:
            s, e = m.span()
            a, b = w[s:e], g[s:e]
            t = classify(a, b)
            kinds[t] += 1
            pairs[a + "→" + b] += 1
            spans.append(
                dict(
                    id=i,
                    start=s,
                    end=e,
                    wrong=a,
                    gold=b,
                    candidate=t,
                    context=w[max(s - 5, 0) : e + 5],
                    status="REVIEW_REQUIRED",
                )
            )
        for j in diff:
            positions[j * 10 // len(w)] += 1
            chars[w[j] + "→" + g[j]] += 1
        ls.append(
            dict(
                id=i,
                input_len=len(w),
                gold_len=len(g),
                clean=w == g,
                char_diff=len(diff),
                runs=len(ranges),
                edit_ops=len(ops),
                non_han=sum(not re.fullmatch("[一-龥]{2}", w[j] + g[j]) for j in diff),
                close=any(b.start() - a.end() <= 3 for a, b in zip(ranges, ranges[1:])),
                input=w,
                gold=g,
            )
        )
    stats = {
        k: dict(sorted(Counter(r[k] for r in ls).items())) for k in list(ls[0])[1:-2]
    }
    stats.update(
        n=len(rows),
        mean=statistics.mean(len(r[1]) for r in rows),
        positions=positions,
        candidates=kinds,
        top_spans=pairs.most_common(30),
        top_chars=chars.most_common(30),
        unequal=sum(len(w) != len(g) for _, w, g in rows),
    )
    dump(out / "stats.json", stats)
    table(out / "rows.csv", ls)
    table(out / "spans.csv", spans)
    print(stats)
    print([w for _, w, g in rows if w == g])
    print([(i, w, g) for i, w, g in rows if len(w) != len(g)][:4])


if __name__ == "__main__":
    main()
