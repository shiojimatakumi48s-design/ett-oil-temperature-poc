"""モデルと単純予測を同じ条件で比べる。

  python exploration/run_model.py                       # 採用した構成を val で評価
  python exploration/run_model.py --period pre          # 2017 年 1〜6 月(train の後半)で確認
  python exploration/run_model.py --model lgbm --target level --no-clip   # 設定を変えて比較
  python exploration/run_model.py --period test --save  # 最後の確認だけに使う

条件 A: 予測時点までの油温とカレンダーだけ
条件 B: A に加えて、予測する時刻 T の負荷(負荷の計画値や予測値がある場合の上限の目安)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import naive, naive_daily  # noqa: E402
from src.data import TARGET, load  # noqa: E402
from exploration.features import make_features  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from exploration.models import walk_forward  # noqa: E402



def split(df, _name):
    """予備調査で使った分割(train 12 / val 4 / test 4 か月)。本編の分割とは違う。"""
    n = [8640, 2880, 2880]
    return {k: df.iloc[sum(n[:i]):sum(n[:i + 1])] for i, k in enumerate(("train", "val", "test"))}


def improvement_ci(y, p, b, n=2000, seed=42):
    """b に対する MAE の改善率と 95% 区間(1 週間単位のブロックブートストラップ)。"""
    d = pd.DataFrame({"m": (y - p).abs(), "b": (y - b).abs()})
    w = d.groupby((np.arange(len(d)) // 168)).sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(w), (n, len(w)))
    s = w[idx].sum(axis=1)
    lo, hi = np.percentile(100 * (1 - s[:, 0] / s[:, 1]), [2.5, 97.5])
    return 100 * (1 - d.m.sum() / d.b.sum()), lo, hi


def alarm(y, p, thr):
    """油温が thr を超えるかどうかの判定の適合率・再現率。"""
    e, w = y > thr, p > thr
    tp = int((e & w).sum())
    return tp / max(int(w.sum()), 1), tp / max(int(e.sum()), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ETTh1", "ETTh2"], choices=["ETTh1", "ETTh2"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[6, 24, 72])
    ap.add_argument("--period", choices=["pre", "val", "test"], default="val")
    ap.add_argument("--model", choices=["mean", "ridge", "lgbm"], default="mean")
    ap.add_argument("--target", choices=["delta", "level"], default="delta")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--past-load", action="store_true")
    ap.add_argument("--refit-days", type=int, default=30)
    ap.add_argument("--save", action="store_true", help="予測と指標を outputs/ に保存する")
    a = ap.parse_args()

    rows, preds = [], []
    for name in a.datasets:
        df = load(name)
        y, parts = df[TARGET], split(df, name)
        tr = parts["train"].index
        ix = tr[tr >= "2017-01-01"] if a.period == "pre" else parts[a.period].index
        for h in a.horizons:
            base = naive(df, name, h)
            # 警戒温度: 予測時点までの 30 日間の 90% 点(仮の基準)
            thr = base.rolling(30 * 24).quantile(0.9).loc[ix]
            out = {"naive": base.loc[ix], "naive_daily": naive_daily(df, name, h).loc[ix]}
            simple = min(out, key=lambda k: evaluate(y.loc[ix], out[k])["MAE"])
            for cond, use_t in (("A", False), ("B", True)):
                X = make_features(df, h, use_load_at_t=use_t, use_past_load=a.past_load)
                out[f"model_{cond}"] = walk_forward(
                    a.model, X, y, base, ix, h, a.target, not a.no_clip, a.refit_days)
            for m, p in out.items():
                s = evaluate(y.loc[ix], p)
                imp, lo, hi = improvement_ci(y.loc[ix], p, out[simple])
                pr, rc = alarm(y.loc[ix], p, thr)
                rows.append([name, h, m, s["MAE"], s["RMSE"], simple, imp, lo, hi, pr, rc])
            preds.append(pd.DataFrame({"y": y.loc[ix], "thr": thr, **out}).assign(dataset=name, horizon=h))
    r = pd.DataFrame(rows, columns=["data", "h", "method", "MAE", "RMSE", "best_simple",
                                    "improve_%", "ci_low", "ci_high", "alarm_precision", "alarm_recall"])
    print(f"期間: {a.period} ({ix[0]} - {ix[-1]})  改善率は、その条件で誤差が小さい方の単純予測が基準")
    print(r.round(2).to_string(index=False))
    if a.save:
        r.to_csv(ROOT / "outputs" / "exploration" / f"metrics_{a.period}.csv", index=False)
        pd.concat(preds).to_csv(ROOT / "outputs" / "exploration" / f"pred_{a.period}.csv")


if __name__ == "__main__":
    main()
