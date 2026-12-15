"""Step 5 の追加: 油温が大きく動く局面での誤差(outputs/pred_<period>.csv を使う)。

  python scripts/step5c_error_analysis.py --period val
  python scripts/step5c_error_analysis.py --period test   # 先に step2_4_forecast.py --period test が必要

- 大きく動く局面 = 予測時点から予測時刻までの油温の変化 |y(T) − y(T−h)| が、その期間の上位 20% の時刻
- 急な上昇 = 変化 y(T) − y(T−h) が上位 10% の時刻。偏り = 予測 − 実績の平均(負なら低めに外している)
結果は outputs/error_moves_<period>.csv。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = ["持続性", "持続性+日変化", "LGBM ローリング再学習", "LGBM 80%点"]


def summarize(d: pd.DataFrame, h: int) -> list[list]:
    """1 つの変圧器・予測時間について、局面別の MAE と偏りを返す。
    """
    move = d.y - d["持続性"]  # 持続性の予測 = 予測時点の油温
    big = move.abs() >= move.abs().quantile(0.8)
    rise = move >= move.quantile(0.9)
    rows = []
    for m in METHODS:
        e = d[m] - d.y
        rows.append([h, m, e.abs().mean(), e.abs()[big].mean(), e[rise].mean(), int(big.sum()), int(rise.sum())])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["val", "test"], default="val")
    a = ap.parse_args()
    path = ROOT / "outputs" / f"pred_{a.period}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に scripts/step2_4_forecast.py --period {a.period} を実行する")
    P = pd.read_csv(path, index_col=0, parse_dates=True)
    out = []
    for name, g in P.groupby("dataset"):
        for h, d in g.groupby("horizon"):
            out += [[name, *r] for r in summarize(d, h)]
    r = pd.DataFrame(out, columns=["data", "h", "method", "MAE_all", "MAE_big_move_top20", "bias_rise_top10",
                                   "n_big", "n_rise"])
    r.to_csv(ROOT / "outputs" / f"error_moves_{a.period}.csv", index=False)
    print(f"[{a.period}] 大きく動く局面(上位 20%)の MAE と、急な上昇(上位 10%)での偏り [℃]")
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
