"""ETT データを data/raw/ に取得する(すでにあるファイルは飛ばす)。

出典: https://github.com/zhouhaoyi/ETDataset
"""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
        path = RAW_DIR / f"{name}.csv"
        if path.exists():
            print(f"{path.name}: あり(飛ばす)")
            continue
        with urllib.request.urlopen(f"{BASE}/{name}.csv", timeout=60) as r:
            path.write_bytes(r.read())
        print(f"{path.name}: 取得した({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
