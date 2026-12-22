from audit import HOME, ROOT, ev, check
import shutil, subprocess, json
from datetime import datetime

MODEL = HOME / "models/Qwen3-1.7B-Base"
URL = "https://modelscope.cn/models/Qwen/Qwen3-1.7B-Base"


def now():
    return datetime.now().astimezone().isoformat()


def download():
    (HOME / "logs").mkdir(exist_ok=True)
    (HOME / "reports").mkdir(exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    repo = HOME / "logs/repo.json"
    if not repo.exists():
        subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "https://modelscope.cn/api/v1/models/Qwen/Qwen3-1.7B-Base/repo/files?Revision=master&Recursive=true",
                "-o",
                str(repo),
            ],
            check=True,
        )
    meta = {r["Name"]: r for r in json.loads(repo.read_text("utf8"))["Data"]["Files"]}
    started = now()
    records = {}
    for name, (size, h) in ev.OFFICIAL_MODEL_FILES.items():
        p = MODEL / name

        def valid(f):
            return f.is_file() and f.stat().st_size == size and ev.sha256_file(f) == h

        check(meta[name]["Size"] == size and meta[name]["Sha256"] == h, name)
        src = "verified local model"
        if not p.exists():
            prior = ROOT / "local_tokenizer" / name
            if valid(prior):
                src = str(prior)
                shutil.copyfile(prior, p)
            else:
                src = URL + "/resolve/master/" + name
                tmp = p.with_suffix(p.suffix + ".part")
                print(now(), src, flush=True)
                if not valid(tmp):
                    subprocess.run(
                        [
                            "curl.exe",
                            "-fsSL",
                            "--retry",
                            "3",
                            "--speed-limit",
                            "1024",
                            "--speed-time",
                            "90",
                            "-C",
                            "-",
                            "-o",
                            str(tmp),
                            src,
                        ],
                        check=True,
                    )
                check(valid(tmp), name)
                tmp.rename(p)
        check(valid(p), p)
        records[name] = dict(
            source=src, bytes=size, sha256=h, revision=meta[name]["Revision"]
        )
        print(now(), name, h, flush=True)
    ev.check_base_model(MODEL)
    report = HOME / "reports/model.json"
    if not report.exists():
        ev.write_json(
            report,
            dict(
                url=URL, branch="master", started=started, finished=now(), files=records
            ),
        )


if __name__ == "__main__":
    download()
