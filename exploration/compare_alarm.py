"""高温アラートとしての比較(6 時間先、条件 A)。pre と val だけを使い、test は使わない。

  python exploration/compare_alarm.py

警戒温度: 予測時点までの 30 日間の 90% 点(仮の基準)。
分位点モデル: 油温の「高めの見積もり」(80% 点・90% 点)を LightGBM で直接予測する。
AP: 判定のしきい値を動かしたときの適合率・再現率をまとめた値(大きいほど良い)。
"""
import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exploration.models as models  # noqa: E402
from src.baseline import naive, naive_daily  # noqa: E402
from src.data import TARGET, load  # noqa: E402
from exploration.features import make_features  # noqa: E402


def split(df, _name):
    """予備調査で使った分割(train 12 / val 4 / test 4 か月)。本編の分割とは違う。"""
    n = [8640, 2880, 2880]
    return {k: df.iloc[sum(n[:i]):sum(n[:i + 1])] for i, k in enumerate(("train", "val", "test"))}


H = 6
_build = models.build


def build(kind):
    if kind.startswith("q"):
        params = _build("lgbm").get_params()
        params.update(objective="quantile", alpha=float(kind[1:]) / 100)
        return LGBMRegressor(**params)
    return _build(kind)


models.build = build


def main():
    rows = []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        y, s = df[TARGET], split(df, name)
        tr = s["train"].index
        base, X = naive(df, name, H), make_features(df, H)
        for period, ix in (("pre", tr[tr >= "2017-01-01"]), ("val", s["val"].index)):
            thr = base.rolling(720).quantile(0.9).loc[ix]
            out = {"naive(現在の油温で判定)": base.loc[ix], "naive_daily": naive_daily(df, name, H).loc[ix]}
            for label, kind in (("model_A", "mean"), ("80%点モデル", "q80"), ("90%点モデル", "q90")):
                out[label] = models.walk_forward(kind, X, y, base, ix, H)
            hot = y.loc[ix] > thr
            for m, p in out.items():
                w = p > thr
                tp = (hot & w).sum()
                rows.append([name, period, m, average_precision_score(hot, p - thr), tp / w.sum(), tp / hot.sum(),
                             w.mean(), (y.loc[ix] <= p).mean()])
    r = pd.DataFrame(rows, columns=["data", "period", "method", "AP", "precision", "recall", "alarm_rate", "covered"])
    print(r.round(2).to_string(index=False))
    r.to_csv(ROOT / "outputs" / "exploration" / "alarm_pre_val.csv", index=False)


if __name__ == "__main__":
    main()
