from pathlib import Path
import hashlib, json, csv, sys

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "official/kit"
sys.path.insert(0, str(KIT / "qlora_eval"))
if not KIT.exists():
    KIT = ROOT / "data"
    sys.path.insert(0, str(ROOT / "qlora_eval"))
import eval_qlora as official


def sha(p):
    return official.sha256_file(Path(p))


def write(p, s):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf8", newline="\n")


def dump(p, x):
    write(p, json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def lines(p, rows):
    write(p, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read(p):
    return [json.loads(x) for x in Path(p).read_text("utf8").splitlines()]


def table(p, records):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)
