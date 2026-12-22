from pathlib import Path
from pypinyin import lazy_pinyin as py, Style

R = Path(__file__).parent


def sound(k, a, b):
    x, y = py(a), py(b)
    if k == "homophone":
        return py(a, style=Style.TONE3) == py(b, style=Style.TONE3)
    if k == "ime":
        return x == y
    if k == "initial":
        return x != y and [s[0] for s in x] == [s[0] for s in y]
    if k == "near":
        return x != y and all(
            i == j
            or any(
                i.replace(u, v) == j or j.replace(u, v) == i
                for u, v in [
                    ("ng", "n"),
                    ("zh", "z"),
                    ("ch", "c"),
                    ("sh", "s"),
                    ("l", "n"),
                    ("f", "h"),
                ]
            )
            for i, j in zip(x, y)
        )
    return True
