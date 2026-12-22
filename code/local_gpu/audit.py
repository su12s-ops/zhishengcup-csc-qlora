from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(ROOT / "qlora_eval"), str(ROOT / "round2/cloud_v2")]
import eval_qlora as ev
import prepare_sft as sft


def check(ok, message):
    if not ok:
        raise ValueError(message)
