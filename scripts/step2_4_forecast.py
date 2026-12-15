"""Step 2〜4: ベースライン、LightGBM、分布シフト対策の比較。

  python scripts/step2_4_forecast.py --period val
  python scripts/step2_4_forecast.py --period test   # 最後の確認だけに使う

予測値を outputs/pred_<period>.csv、指標を outputs/metrics_<period>.csv に保存する。
採用した構成は「変化量を学習 + 計画負荷あり + ローリング再学習」(val で決定)。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import all_baselines  # noqa: E402
from src.data import TARGET, load, split  # noqa: E402
from src.forecast import HORIZONS, STRATEGIES, fit_predict, make_features, predict_strategy, train_index  # noqa: E402
from src.metrics import evaluate, improvement_ci  # noqa: E402

MAIN = "LGBM ローリング再学習"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["val", "test"], default="val")
    a = ap.parse_args()
    rows, preds, imps = [], [], []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        y, ix = df[TARGET], split(df, name)[a.period].index
        for h in HORIZONS:
            base = y.shift(h)
            out = {k: v.loc[ix] for k, v in all_baselines(df, name, h).items()}
            simple = min(out, key=lambda k: evaluate(y.loc[ix], out[k])["MAE"])
            X, X0 = make_features(df, h, plan=True), make_features(df, h, plan=False)
            for s in STRATEGIES:
                out[f"LGBM {s}"] = predict_strategy(s, X, y, base, ix, h)
            roll = STRATEGIES[-1]
            out["LGBM 計画負荷なし"] = predict_strategy(roll, X0, y, base, ix, h)
            out["LGBM 初版(油温そのもの・全期間)"] = predict_strategy("全期間", X, y, base, ix, h, target="level")
            out["LGBM 油温そのもの・ローリング"] = predict_strategy(roll, X, y, base, ix, h, target="level")
            out["LGBM 80%点"] = predict_strategy(roll, X, y, base, ix, h, quantile=0.8)
            for m, p in out.items():
                s = evaluate(y.loc[ix], p)
                i0 = improvement_ci(y.loc[ix], p, out["持続性"])
                i1 = improvement_ci(y.loc[ix], p, out[simple])
                rows.append([name, h, m, s["MAE"], s["RMSE"], *i0, simple, *i1])
            preds.append(pd.DataFrame({"y": y.loc[ix], **out}).assign(dataset=name, horizon=h))
            _, model = fit_predict(X, y, base, train_index(y, ix[0], h), ix, return_model=True)
            g = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
            imps.append((g / g.sum()).rename("share").rename_axis("feature").reset_index().assign(dataset=name, horizon=h))
            print(name, h, "完了", flush=True)
    cols = ["data", "h", "method", "MAE", "RMSE", "vs持続性_%", "lo", "hi", "best_simple", "vs最良単純_%", "lo2", "hi2"]
    r = pd.DataFrame(rows, columns=cols)
    out_dir = ROOT / "outputs"
    r.to_csv(out_dir / f"metrics_{a.period}.csv", index=False)
    pd.concat(preds).to_csv(out_dir / f"pred_{a.period}.csv")
    pd.concat(imps).to_csv(out_dir / f"importance_{a.period}.csv", index=False)
    for k in ("MAE", "RMSE"):
        print(f"\n[{a.period}] {k}")
        print(r.pivot(index="method", columns=["data", "h"], values=k).loc[r.method.unique()].round(2).to_string())
    print(f"\n採用モデル({MAIN})の改善率")
    print(r[r.method == MAIN].drop(columns="method").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
