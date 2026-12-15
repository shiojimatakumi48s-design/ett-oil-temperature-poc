"""Step 5 の追加: 2017 年夏(7〜9 月)のバックテストで、固定しきい値 24.6℃ の超過を検知できるか。

  python scripts/step5b_summer.py

test 期間には 24.6℃ を超える時間がないため、超過が起きる直近の夏で評価する。
30 日ごとに、その時点までのデータだけで学習し直す(夏の実測を先取りしない)。
24.6℃ は変圧器1の全期間(2016-07〜2018-06)の 90% 点で、設備の警報温度ではない。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import naive, naive_daily  # noqa: E402
from src.data import TARGET, load  # noqa: E402
from src.forecast import HORIZONS, make_features, predict_strategy  # noqa: E402


def main():
    df = load("ETTh1")
    y = df[TARGET]
    thr = round(float(y.quantile(0.9)), 1)
    ix = df.loc["2017-07-01":"2017-09-30"].index
    hot = y.loc[ix] > thr
    run = (hot != hot.shift()).cumsum()[hot]  # 連続した超過を 1 件と数える
    ev = [(g.index[0], g.index[-1]) for _, g in run.groupby(run)]
    print(f"しきい値 {thr}℃ / {len(ix)} 時間中 {int(hot.sum())} 時間超過 / {len(ev)} 件 / 最高 {y.loc[ix].max():.1f}℃")
    rows, best = [], {}
    for h in HORIZONS:
        X = make_features(df, h)
        base = y.shift(h)
        out = {"現在値": naive(df, "ETTh1", h), "現在値+日変化": naive_daily(df, "ETTh1", h)}
        out["LGBM"] = predict_strategy("ローリング再学習", X, y, base, ix, h)
        out["LGBM 80%点"] = predict_strategy("ローリング再学習", X, y, base, ix, h, quantile=0.8)
        for m, p in out.items():
            p = p.loc[ix]
            w = p > thr
            tp = int((w & hot).sum())
            lead = []
            for s, e in ev:
                hit = w.loc[s:e]
                hit = hit.index[hit]
                lead.append((s - hit[0]) / pd.Timedelta("1h") + h if len(hit) else -np.inf)
            lead = np.array(lead)
            best[m] = np.maximum(best.get(m, -np.inf), lead)
            rows.append([h, m, (p - y.loc[ix]).abs().mean(), int(w.sum()), tp / max(int(w.sum()), 1), tp / hot.sum(),
                         int((lead >= 1).sum())])
    r = pd.DataFrame(rows, columns=["h", "method", "MAE", "alarms_h", "precision", "recall", "events_ahead"])
    r.to_csv(ROOT / "outputs" / "summer2017.csv", index=False)
    print(r.round(2).to_string(index=False))
    for m, b in best.items():
        a = b[b >= 1]
        print(f"{m}: いずれかの予測時間で事前に気づけた {len(a)}/{len(ev)} 件、リードタイム中央値 {np.median(a) if len(a) else float('nan')} 時間")


if __name__ == "__main__":
    main()
