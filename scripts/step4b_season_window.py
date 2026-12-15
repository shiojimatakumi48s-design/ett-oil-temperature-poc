"""Step 4 の追加比較: 目的変数 × 年周期の特徴量 × 学習のしかた。

  python scripts/step4b_season_window.py

年周期: month = 月(本編の構成) / doy = 通日の sin・cos を追加 / none = 年周期なし
学習: 全期間 / ローリング(その時点までの全データ) / ローリング1年(直前 1 年だけ)
選択は val で行う。test は参考(本編の test 評価より後に追加した比較)。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import TARGET, load, split  # noqa: E402
from src.forecast import HORIZONS, fit_predict, make_features, predict_strategy, train_index  # noqa: E402


def rolling_1y(X, y, base, ix, h, target):
    out, start = [], ix[0]
    while start <= ix[-1]:
        stop = start + pd.Timedelta(days=30)
        b = ix[(ix >= start) & (ix < stop)]
        out.append(fit_predict(X, y, base, train_index(y, start, h, days=365), b, target))
        start = stop
    return pd.concat(out)


def main():
    rows = []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        y, parts = df[TARGET], split(df, name)
        ang = 2 * np.pi * df.index.dayofyear / 365.25
        for h in HORIZONS:
            base, X = y.shift(h), make_features(df, h)
            none = X.drop(columns="cal_month")
            feats = {"month": X, "doy": X.assign(cal_doy_sin=np.sin(ang), cal_doy_cos=np.cos(ang)), "none": none}
            for period in ("val", "test"):
                ix = parts[period].index
                for target in (("delta", "level") if name == "ETTh1" else ("delta",)):
                    for fn, F in feats.items():
                        for s, fn2 in (("全期間", None), ("ローリング再学習", None), ("ローリング1年", rolling_1y)):
                            if fn2:
                                p = fn2(F, y, base, ix, h, target)
                            else:
                                p = predict_strategy(s, F, y, base, ix, h, target=target)
                            e = p - y.loc[ix]
                            rows.append([name, period, h, target, fn, s, e.abs().mean(), e.mean()])
            print(name, h, "完了", flush=True)
            r = pd.DataFrame(rows, columns=["data", "period", "h", "target", "season", "train", "MAE", "bias"])
            r.to_csv(ROOT / "outputs" / "season_window.csv", index=False)
    for k in ("MAE", "bias"):
        print(f"\n{k}")
        print(r.pivot(index=["data", "target", "season", "train"], columns=["period", "h"], values=k)[["val", "test"]].round(2).to_string())


if __name__ == "__main__":
    main()
