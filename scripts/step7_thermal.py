"""Step 7: 熱モデルを骨格にする構成(val のみ)。

  python scripts/step7_thermal.py --mode phys     # m13a: 熱モデル単体(src/thermal.py)
  python scripts/step7_thermal.py --mode hybrid   # m13b: m05 の目的変数を「熱モデルの予測からの残差」に変える
  python scripts/step7_thermal.py --mode phys --iec-alpha   # m13c: m13a の α を IEC の標準値(τo 180 分)に固定

どちらも 30 日ごとに、その時点までのデータで熱モデルの係数(と LightGBM)を学習し直す(m05 と同じローリング)。
計画負荷への応答は step6 と同じ測り方: T0+1 〜 T の有効負荷 3 系統に各 ±1(総負荷 ±3)。
hybrid では、熱モデルの入力と LightGBM の plan_ 特徴量の両方を動かす。
余裕 = val の誤差の 95% / 99% 点。単純予測は「持続性」「持続性+日変化」の小さい方。
結果は outputs/thermal_<mode>.csv(--iec-alpha のときは <mode>_iec)、thermal_<mode>_params.csv、thermal_<mode>_headroom.csv。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.step6_load_planning import DELTAS, shift_plan  # noqa: E402
from src import thermal  # noqa: E402
from src.baseline import naive, naive_daily  # noqa: E402
from src.data import TARGET, load, split  # noqa: E402
from src.forecast import HORIZONS, fit_predict, make_features, train_index  # noqa: E402
from src.metrics import evaluate  # noqa: E402


def rolling(df, h, ix, mode, step_days=30, alpha=None):
    """30 日ごとに学習し直し、元の予測と計画負荷を動かした予測を返す。
    """
    y = df[TARGET]
    X = make_features(df, h) if mode == "hybrid" else None
    out, prm, start = [], [], ix[0]
    while start <= ix[-1]:
        block = ix[(ix >= start) & (ix < start + pd.Timedelta(days=step_days))]
        tr = train_index(y, start, h)
        p = thermal.fit(df, tr, alpha)
        prm.append([start.date(), p["alpha"], p["b"]])
        phys = thermal.predict(df, h, p)
        r = {}
        if mode == "phys":
            r["pred"] = phys.loc[block]
        else:
            r["pred"], m = fit_predict(X, y, phys, tr, block, return_model=True)
        for d in DELTAS:
            moved = thermal.predict(df, h, p, load_shift=3 * d).loc[block]
            if mode == "hybrid":
                moved = moved + pd.Series(m.predict(shift_plan(X.loc[block], d)), index=block)
            r[f"pred_{d:+g}"] = moved
        out.append(pd.DataFrame(r).assign(model_start=start.date()))
        start += pd.Timedelta(days=step_days)
    return pd.concat(out), prm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["phys", "hybrid"], required=True)
    ap.add_argument("--iec-alpha", action="store_true")
    a = ap.parse_args()
    tag = a.mode + ("_iec" if a.iec_alpha else "")
    t0 = time.time()
    rows, params, hr = [], [], []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        y = df[TARGET]
        ix = split(df, name)["val"].index
        typ = split(df, name)["train"][thermal.USEFUL].sum(axis=1).abs().mean()
        for h in HORIZONS:
            r, prm = rolling(df, h, ix, a.mode, alpha=thermal.IEC_ALPHA if a.iec_alpha else None)
            params += [[name, h, *p] for p in prm]
            s = evaluate(y.loc[ix], r["pred"])
            simple_err = [y.loc[ix] - naive(df, name, h).loc[ix], y.loc[ix] - naive_daily(df, name, h).loc[ix]]
            simple_mae = min(e.abs().mean() for e in simple_err)
            resp = (r["pred_+1"] - r["pred"]) / 3
            rows.append([name, h, s["MAE"], s["RMSE"], simple_mae, resp.mean(), resp.quantile(0.1), resp.quantile(0.9),
                         (resp > 0).mean()])
            for q in (0.95, 0.99):
                ms = min(e.quantile(q) for e in simple_err)
                mm = (y.loc[ix] - r["pred"]).quantile(q)
                extra = (ms - mm) / resp.mean() if resp.mean() > 0 else np.nan
                hr.append([name, h, q, ms, mm, ms - mm, resp.mean(), extra, 100 * extra / typ])
            print(name, h, "完了", f"{time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows, columns=["data", "h", "val_MAE", "val_RMSE", "best_simple_MAE", "resp_mean", "resp_p10",
                                      "resp_p90", "share_pos"])
    prm = pd.DataFrame(params, columns=["data", "h", "model_start", "alpha", "b"])
    hd = pd.DataFrame(hr, columns=["data", "h", "q", "margin_simple", "margin_model", "saved_C", "resp", "extra_load",
                                   "extra_load_pct_of_mean"])
    out = ROOT / "outputs"
    res.to_csv(out / f"thermal_{tag}.csv", index=False)
    prm.to_csv(out / f"thermal_{tag}_params.csv", index=False)
    hd.to_csv(out / f"thermal_{tag}_headroom.csv", index=False)
    print(f"\n[{tag}] val の誤差と計画負荷への応答 [℃ / 総負荷 1 単位]")
    print(res.round(3).to_string(index=False))
    print("\n熱モデルの係数(h=1 のときの各ブロック)")
    print(prm[prm.h == 1].round(4).to_string(index=False))
    print("\n余裕の換算(val)")
    print(hd.round(2).to_string(index=False))
    print(f"\n所要時間 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
