"""Step 5: 運用価値の評価(outputs/pred_val.csv と pred_test.csv を使う)。

  python scripts/step5_value.py

仮定(設備の警報温度が分からないため):
- 高温しきい値 = 予測する時刻の 24 時間前までの 30 日間の油温の 90% 点。水準の変化に追従する相対的な基準で、
  設備の危険温度ではない。すべてのホライズンで同じ値を使い、同じ事象を評価する
- 高温事象 = しきい値を超えた時間帯。間隔が 6 時間未満なら 1 件にまとめる
- 事前検知 = 事象が始まる 1 時間以上前に、その事象中の時刻について「超える」と予測できたこと
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import TARGET, load  # noqa: E402

MAIN = "LGBM ローリング再学習"
METHODS = {"持続性": "現在値で判定", "持続性+日変化": "現在値+日変化", MAIN: "LGBM", "LGBM 80%点": "LGBM 80%点"}


def events(hot):
    t = hot.index[hot]
    if len(t) == 0:
        return []
    g = (pd.Series(t).diff() >= pd.Timedelta("6h")).cumsum().to_numpy()
    return [(t[g == i][0], t[g == i][-1]) for i in np.unique(g)]


def main():
    al, mg = [], []
    P = {p: pd.read_csv(ROOT / "outputs" / f"pred_{p}.csv", index_col=0, parse_dates=True) for p in ("val", "test")}
    for name in ("ETTh1", "ETTh2"):
        thr_all = load(name)[TARGET].shift(24).rolling(24 * 30).quantile(0.9)
        for h in sorted(P["val"].horizon.unique()):
            part = {p: d[(d.dataset == name) & (d.horizon == h)] for p, d in P.items()}
            for p, d in part.items():
                thr = thr_all.loc[d.index]
                hot = d.y > thr
                ev = events(hot)
                for m, label in METHODS.items():
                    w = d[m] > thr
                    tp = (w & hot).sum()
                    lead = []
                    for s, e in ev:
                        hit = w.loc[s:e]
                        hit = hit.index[hit]
                        lead.append((s - hit[0]) / pd.Timedelta("1h") + h if len(hit) else np.nan)
                    lead = np.array(lead)
                    ahead = lead >= 1
                    al.append([name, h, p, label, hot.mean(), tp / max(w.sum(), 1), tp / hot.sum(), len(ev),
                               ahead.mean(), np.median(lead[ahead]) if ahead.any() else np.nan])
            # 片側の安全余裕: val の誤差から決め、test で守れたかを見る
            for m, label in list(METHODS.items())[:3]:
                e = {p: d.y - d[m] for p, d in part.items()}
                for q in (0.95, 0.99):
                    k = e["val"].quantile(q)
                    mg.append([name, h, label, q, k, (e["test"] <= k).mean(), e["test"].quantile(q)])
    a = pd.DataFrame(al, columns=["data", "h", "period", "method", "hot_rate", "precision", "recall", "events",
                                  "event_ahead", "median_lead_h"])
    g = pd.DataFrame(mg, columns=["data", "h", "method", "q", "margin_val", "test_coverage", "margin_test"])
    a.to_csv(ROOT / "outputs" / "alarm.csv", index=False)
    g.to_csv(ROOT / "outputs" / "margin.csv", index=False)
    for p in ("val", "test"):
        print(f"\n高温事象の検知 [{p}]")
        print(a[a.period == p].drop(columns="period").round(2).to_string(index=False))
    print("\n安全余裕 [℃]")
    print(g.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
