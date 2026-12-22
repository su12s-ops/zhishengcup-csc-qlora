import os


def limits(total):
    low = os.environ.get("CSC_LOW") == "1"
    ceiling = min(6800 if low else 7200, total - (1024 if low else 768))
    launch = min(3200, ceiling - 4000)
    if launch <= 0:
        raise RuntimeError("Insufficient GPU memory for the guarded profile")
    return ceiling, launch
