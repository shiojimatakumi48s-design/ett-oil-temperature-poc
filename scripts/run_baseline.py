"""単純予測の誤差を出す。

  python scripts/run_baseline.py --dataset ETTh1 --horizon 24

test は最後の確認だけに使うので、--split test を付けたときだけ計算する。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import naive  # noqa: E402
from src.data import STEPS_PER_HOUR, TARGET, load, split  # noqa: E402
from src.metrics import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(STEPS_PER_HOUR), default="ETTh1")
    ap.add_argument("--horizon", type=int, default=24, help="何時間先を予測するか")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()

    df = load(args.dataset)
    df["pred"] = naive(df, args.dataset, args.horizon)
    part = split(df, args.dataset)[args.split]
    score = evaluate(part[TARGET], part["pred"])
    print(f"{args.dataset} / {args.horizon} 時間先 / {args.split} ({part.index[0]} - {part.index[-1]}, {len(part)} 行)")
    print(f"MAE {score['MAE']:.3f}  RMSE {score['RMSE']:.3f}")


if __name__ == "__main__":
    main()
