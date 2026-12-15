"""Step 6: 負荷計画に使えるか。計画負荷を変えたとき、採用モデルの予測油温がどう動くか(val のみ)。

  python scripts/step6_load_planning.py              # m11: 採用モデルのまま
  python scripts/step6_load_planning.py --objective huber              # m12a: 目的関数だけ Huber に変える
  python scripts/step6_load_planning.py --objective huber --monotone   # m12b: さらに有効負荷の計画値に単調増加の制約

採用モデル(m05: 変化量を学習 + 計画負荷あり + 30 日ごとのローリング再学習)を学習し直し、
予測時点 T0 の後 T0+1 〜 T の計画負荷だけを動かして予測し直す。過去の負荷と油温は変えない。
- 動かすのは有効負荷 3 系統(HUFL, MUFL, LUFL)。各系統に同じ量 d を足す(総負荷は 3d 増える)
- 応答 = (動かした予測 - 元の予測) / 総負荷の増分 [℃ / 総負荷 1 単位]
- 物理的には、負荷を増やせば油温は上がる(応答は正)はず。負荷の単位は公開データでは匿名化されている
- 余裕 = val の誤差(実測 - 予測)の 95% / 99% 点。単純予測は「持続性」「持続性+日変化」の小さい方
- 余裕の換算 = (単純予測で必要な余裕 - LGBM で必要な余裕) / 応答

結果は outputs/load_response*.csv と outputs/load_headroom*.csv(Huber のときは末尾に _huber、制約ありは _mono)。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import naive, naive_daily  # noqa: E402
from src.data import TARGET, load, split  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.forecast import HORIZONS, fit_predict, make_features, train_index  # noqa: E402

USEFUL = ["HUFL", "MUFL", "LUFL"]
DELTAS = (-1.0, 1.0)  # 各系統に足す量(総負荷は ±3)


def shift_plan(X: pd.DataFrame, d: float) -> pd.DataFrame:
    """T0+1 〜 T の計画負荷(plan_ 列)だけを、有効負荷 3 系統それぞれ d 増やした特徴量を返す。

    plan_<c>_<k> と plan_<c>_mean は d 増え、plan_<c>_chg(T の計画 - T0 の実績)も d 増える。
    """
    X = X.copy()
    for c in USEFUL:
        cols = [k for k in X.columns if k.startswith(f"plan_{c}_")]
        X[cols] = X[cols] + d
    return X


def rolling_response(X, y, base, ix, h, step_days=30, **kw):
    """ローリング再学習(m05)の各モデルで、元の予測と計画負荷を動かした予測を出す。
    """
    out, start = [], ix[0]
    while start <= ix[-1]:
        block = ix[(ix >= start) & (ix < start + pd.Timedelta(days=step_days))]
        p0, m = fit_predict(X, y, base, train_index(y, start, h), block, return_model=True, **kw)
        r = {"pred": p0}
        for d in DELTAS:
            r[f"pred_{d:+g}"] = pd.Series(m.predict(shift_plan(X.loc[block], d)), index=block) + base.loc[block]
        out.append(pd.DataFrame(r).assign(model_start=start.date()))
        start += pd.Timedelta(days=step_days)
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monotone", action="store_true")
    ap.add_argument("--objective", choices=["l1", "huber"], default="l1")
    a = ap.parse_args()
    sfx = ("_huber" if a.objective == "huber" else "") + ("_mono" if a.monotone else "")
    t0 = time.time()
    rows, per_block, hr = [], [], []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        y = df[TARGET]
        ix = split(df, name)["val"].index
        for h in HORIZONS:
            X = make_features(df, h)
            r = rolling_response(X, y, y.shift(h), ix, h, monotone=a.monotone, objective=a.objective)
            mae = evaluate(y.loc[ix], r["pred"])["MAE"]
            err = {"simple": [y.loc[ix] - naive(df, name, h).loc[ix], y.loc[ix] - naive_daily(df, name, h).loc[ix]],
                   "lgbm": y.loc[ix] - r["pred"]}
            typ = split(df, name)["train"][USEFUL].sum(axis=1).abs().mean()
            for d in DELTAS:
                s = (r[f"pred_{d:+g}"] - r["pred"]) / (3 * d)  # 総負荷 1 単位あたりの応答
                rows.append([name, h, mae, 3 * d, s.mean(), s.quantile(0.1), s.median(), s.quantile(0.9), (s > 0).mean(),
                             (s.abs() < 1e-9).mean()])
                for b, g in s.groupby(r.model_start):
                    per_block.append([name, h, 3 * d, b, g.mean(), (g > 0).mean()])
                if d > 0:  # 削れる余裕 [℃] を負荷に換算する(応答が正のときだけ意味がある)
                    for q in (0.95, 0.99):
                        simple = min(e.quantile(q) for e in err["simple"])
                        lg = err["lgbm"].quantile(q)
                        resp = s.mean()
                        extra = (simple - lg) / resp if resp > 0 else np.nan
                        hr.append([name, h, q, simple, lg, simple - lg, resp, extra, 100 * extra / typ])
            print(name, h, "完了", f"{time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows, columns=["data", "h", "val_MAE", "d_total", "resp_mean", "p10", "p50", "p90", "share_pos", "share_zero"])
    blk = pd.DataFrame(per_block, columns=["data", "h", "d_total", "model_start", "resp_mean", "share_pos"])
    hd = pd.DataFrame(hr, columns=["data", "h", "q", "margin_simple", "margin_lgbm", "saved_C", "resp", "extra_load",
                                   "extra_load_pct_of_mean"])
    res.to_csv(ROOT / "outputs" / f"load_response{sfx}.csv", index=False)
    blk.to_csv(ROOT / "outputs" / f"load_response_block{sfx}.csv", index=False)
    hd.to_csv(ROOT / "outputs" / f"load_headroom{sfx}.csv", index=False)

    print("\n計画負荷への応答 [℃ / 総負荷 1 単位](val)")
    print(res.round(3).to_string(index=False))
    print("\nモデルごと(30 日ごと)の平均応答(総負荷 +3)")
    print(blk[blk.d_total > 0].pivot(index=["data", "h"], columns="model_start", values="resp_mean").round(3).to_string())
    print("\n余裕の換算(val)")
    print(hd.round(2).to_string(index=False))
    print(f"\n所要時間 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
