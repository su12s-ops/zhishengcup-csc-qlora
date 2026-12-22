from pypinyin import lazy_pinyin, Style
from pathlib import Path
import re


def py(s):
    return lazy_pinyin(s, style=Style.TONE3)


def norm(s):
    return re.sub("[0-9]", "", s)


def near(x):
    x = re.sub("([zcs])h", r"\1", x)
    return x.replace("ng", "n").replace("l", "n").replace("f", "h")


def valid(a, b, t):
    if a == b or len(a) != len(b):
        return False
    p, q = py(a), py(b)
    u, v = list(map(norm, p)), list(map(norm, q))
    dif = [i for i in range(len(a)) if a[i] != b[i]]
    if t == "word":
        return len(a) >= 4
    if t == "ime":
        return (
            u == v
            and len(a) == 2
            and a + b
            not in "预定预订 检查监察 需要须要 发现发线 修改休改 使用实用 维护卫护 服务负物"
        )
    if len(dif) != 1:
        return False
    i = dif[0]
    if t == "homophone":
        return p == q
    if t == "near":
        return u != v and near(u[i]) == near(v[i])
    if t == "initial":
        return u[i][0] == v[i][0] and near(u[i]) != near(v[i])
    return t == "shape"


if __name__ == "__main__":
    for l in Path("data/raw/lexicon.txt").read_text("utf8").splitlines():
        if l.isascii():
            t = l
            continue
        print(
            t,
            " ".join(
                x for x in l.split() if valid(x[: len(x) // 2], x[len(x) // 2 :], t)
            ),
        )
