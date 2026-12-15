"""Step 8: いろいろなモデルを、採用モデル m05 と同じ条件で変圧器1・2 に当てはめて比べる。

  .venv\\Scripts\\python scripts/step8_model_zoo.py --period val
  .venv\\Scripts\\python scripts/step8_model_zoo.py --period test   # 最後の確認だけに使う
  .venv\\Scripts\\python scripts/step8_model_zoo.py --period val --data ETTh1   # 変圧器を 1 台に絞る(1 回 30 分以内に収めるため)

比べるモデル
- 基準: 持続性、持続性+日変化(src/baseline.py)、LightGBM(m05。src/forecast.py の build のまま)
- 線形: Ridge(alpha 100)、Lasso(alpha 0.01)。欠損は median で埋め、StandardScaler で標準化。どちらも学習データだけで fit
- 木: ランダムフォレスト(二乗誤差。MAE 基準の分割は非常に遅いため)、XGBoost(reg:absoluteerror)、
  CatBoost(MAE。入っていなければ飛ばす。Python 3.15 の Windows 向けの配布がないため、今の環境では使えない)
- 統計: ARIMA(2,1,1)+外生変数(時刻の sin/cos、1 日と半日の周期)、ARIMAX(さらに有効負荷 3 系統の時刻 T の計画値)

条件(m05 にそろえる)
- 機械学習: make_features(df, h, plan=True) で「予測時点の油温からの変化量」を学習。予測時間ごとの direct 予測。
  30 日ごとに、その時点までの全データで学習し直す(train_index。学習行の条件は src/forecast.py の fit_predict と同じ)
- ハイパーパラメータは調整しない。大きさだけ LightGBM にそろえる(木 150 本、学習率 0.03、深さ 4、葉の最小 100 行)。シード 42
- ARIMA: statsmodels の「回帰+ARIMA 誤差」(y_t = x_t β + u_t)。1 つのモデルで全予測時間を出す。30 日ごとに、ブロック開始の 24 時間前までの
  直近 90 日でパラメータを推定し、パラメータを固定して全期間をフィルタし直す。予測時点 T0 のフィルタ済みの状態 a から
  y(T0+h) = x(T0+h) β + Z T^h a で予測する(get_forecast と一致することを 1 点で assert)。
  この形では、負荷は予測する時刻 T の値だけが予測に入る(T0+1〜T−1 の計画値は使わない)

計画負荷への応答(step6 と同じ定義): T0+1〜T の有効負荷 3 系統の計画値を各 +1 したときの予測の変化 ÷ 総負荷の増分(3)。
ARIMAX は 3 系統の負荷の係数の平均(+1 ずつで総負荷 +3 なので、同じ定義になる)。正の向きが物理的に妥当。

出力: outputs/zoo_metrics_<period>.csv、zoo_pred_<period>.csv、zoo_response_<period>.csv、ログ outputs/step8_<period>.log
(--data で 1 台に絞ったときは <period>_<data>。例: zoo_metrics_val_ETTh1.csv)
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.step6_load_planning import USEFUL, shift_plan  # noqa: E402
from src.baseline import all_baselines  # noqa: E402
from src.data import TARGET, load, split  # noqa: E402
from src.forecast import HORIZONS, SEED, build, make_features, train_index  # noqa: E402
from src.metrics import evaluate, improvement_ci  # noqa: E402

STEP_DAYS = 30
ARIMA_ORDER = (2, 1, 1)
ARIMA_DAYS = 90
MAIN = "LightGBM(m05)"


def ml_models() -> dict:
    """比べる機械学習のモデルを、名前 → 作る関数 の辞書で返す。CatBoost は入っていなければ含めない。
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    def linear(est):
        return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est())

    m = {
        MAIN: lambda: build(),
        "Ridge": linear(lambda: Ridge(alpha=100.0)),
        "Lasso": linear(lambda: Lasso(alpha=0.01, max_iter=5000)),
        "ランダムフォレスト": lambda: RandomForestRegressor(
            n_estimators=150, min_samples_leaf=100, max_features=0.5, n_jobs=-1, random_state=SEED),
        "XGBoost": lambda: XGBRegressor(
            objective="reg:absoluteerror", n_estimators=150, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist", n_jobs=-1, random_state=SEED),
    }
    try:
        from catboost import CatBoostRegressor
        m["CatBoost"] = lambda: CatBoostRegressor(
            loss_function="MAE", iterations=150, learning_rate=0.03, depth=4, random_seed=SEED, verbose=0,
            thread_count=-1)
    except ImportError:
        print("CatBoost は入っていないので飛ばす")
    return m


def blocks(ix: pd.DatetimeIndex):
    """評価期間を 30 日ごとのブロックに分ける(m05 のローリング再学習と同じ区切り)。
    """
    start = ix[0]
    while start <= ix[-1]:
        yield start, ix[(ix >= start) & (ix < start + pd.Timedelta(days=STEP_DAYS))]
        start += pd.Timedelta(days=STEP_DAYS)


def run_ml(make, X, y, base, ix, h):
    """30 日ごとに学習し直し、予測と、計画負荷を +1 したときの予測を返す。
    """
    t = y - base
    pred, moved = [], []
    for start, blk in blocks(ix):
        tr = train_index(y, start, h)
        ok = (X["ot_lag168"].notna() & X["ot_mean168"].notna() & t.notna()).loc[tr].to_numpy()
        idx = tr[ok]
        m = make().fit(X.loc[idx], t.loc[idx])
        pred.append(pd.Series(m.predict(X.loc[blk]), index=blk) + base.loc[blk])
        moved.append(pd.Series(m.predict(shift_plan(X.loc[blk], 1.0)), index=blk) + base.loc[blk])
    return pd.concat(pred), pd.concat(moved)


def arima_exog(df: pd.DataFrame, loads: bool) -> pd.DataFrame:
    """ARIMA の外生変数。時刻の sin/cos(1 日と半日の周期)、loads=True なら有効負荷 3 系統の時刻 T の値も加える。
    """
    hr = df.index.hour.to_numpy()
    x = pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * hr / 24) for k in (1, 2) for f, fn in (("sin", np.sin), ("cos", np.cos))},
                     index=df.index)
    if loads:
        x = pd.concat([x, df[USEFUL]], axis=1)
    return x


def run_arima(df, ix, loads, checked):
    """30 日ごとにパラメータを推定し、全期間をフィルタし直して、全予測時間の予測を返す。

    返り値: {h: 予測}、{h: 計画負荷を +1 したときの予測}、ブロックごとの (開始, 負荷の係数の平均)。
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = df[TARGET]
    x = arima_exog(df, loads)
    nx = x.shape[1]
    pred = {h: [] for h in HORIZONS}
    moved = {h: [] for h in HORIZONS}
    coefs = []
    for start, blk in blocks(ix):
        end = start - pd.Timedelta(hours=24)
        win = (y.index > end - pd.Timedelta(days=ARIMA_DAYS)) & (y.index <= end)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(y[win], exog=x[win], order=ARIMA_ORDER).fit(disp=False)
            full = SARIMAX(y, exog=x, order=ARIMA_ORDER)
            f = full.filter(res.params)
        beta = res.params.iloc[:nx].to_numpy()
        Z = full.ssm["design"][:, :, 0] if full.ssm["design"].ndim == 3 else full.ssm["design"]
        T = full.ssm["transition"][:, :, 0] if full.ssm["transition"].ndim == 3 else full.ssm["transition"]
        a = f.filtered_state  # (状態の数, 時刻の数)。列 i は時刻 i までのデータでフィルタした状態
        pos = y.index.get_indexer(blk)
        xb = x.to_numpy()
        lb = np.mean(beta[-len(USEFUL):]) if loads else 0.0
        coefs.append((start, lb))
        for h in HORIZONS:
            Th = np.linalg.matrix_power(T, h)
            p = xb[pos] @ beta + (Z @ Th @ a[:, pos - h]).ravel()
            pred[h].append(pd.Series(p, index=blk))
            moved[h].append(pd.Series(p + 3 * lb, index=blk))  # 3 系統に各 +1(総負荷 +3)
        if not checked:  # 1 点で get_forecast と一致するかを確かめる
            i0 = pos[0] - 24
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sub = SARIMAX(y.iloc[:i0 + 1], exog=x.iloc[:i0 + 1], order=ARIMA_ORDER).filter(res.params)
                ref = sub.get_forecast(steps=24, exog=x.iloc[i0 + 1:i0 + 25]).predicted_mean.iloc[-1]
            mine = float(xb[i0 + 24] @ beta + (Z @ np.linalg.matrix_power(T, 24) @ a[:, i0]).ravel()[0])
            assert np.isclose(ref, mine, atol=1e-6), (ref, mine)
            print(f"  get_forecast との一致を確認: {ref:.6f} = {mine:.6f}")
            checked = True
    return ({h: pd.concat(v) for h, v in pred.items()}, {h: pd.concat(v) for h, v in moved.items()}, coefs, checked)


class Tee:
    """標準出力とログファイルの両方に書く。"""

    def __init__(self, path):
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def main():
    """実行の入口。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["val", "test"], default="val")
    ap.add_argument("--data", choices=["ETTh1", "ETTh2"], default=None, help="1 台だけ実行する(省略時は 2 台とも)")
    a = ap.parse_args()
    names = [a.data] if a.data else ["ETTh1", "ETTh2"]
    tag = f"{a.period}_{a.data}" if a.data else a.period
    out = ROOT / "outputs"
    sys.stdout = Tee(out / f"step8_{tag}.log")
    t_all = time.time()
    models = ml_models()
    rows, preds, resp = [], [], []
    elapsed = {}
    checked = False
    for name in names:
        df = load(name)
        y = df[TARGET]
        ix = split(df, name)[a.period].index
        P = {h: {"y": y.loc[ix]} for h in HORIZONS}
        R = {h: {} for h in HORIZONS}
        for h in HORIZONS:
            for k, v in all_baselines(df, name, h).items():
                P[h][k] = v.loc[ix]
        for label, loads in (("ARIMA(2,1,1)", False), ("ARIMAX(2,1,1)", True)):
            t0 = time.time()
            p, mv, cf, checked = run_arima(df, ix, loads, checked)
            elapsed[label] = elapsed.get(label, 0) + time.time() - t0
            for h in HORIZONS:
                P[h][label] = p[h]
                R[h][label] = (mv[h] - p[h]) / 3
            print(f"{name} {label} 完了 {time.time() - t0:.0f}s 負荷の係数の平均(ブロックごと): "
                  f"{[round(c, 4) for _, c in cf] if loads else '-'}", flush=True)
        for h in HORIZONS:
            X = make_features(df, h, plan=True)
            base = y.shift(h)
            for label, make in models.items():
                t0 = time.time()
                p, mv = run_ml(make, X, y, base, ix, h)
                elapsed[label] = elapsed.get(label, 0) + time.time() - t0
                P[h][label] = p
                R[h][label] = (mv - p) / 3
            print(f"{name} {h}h 機械学習 完了 経過 {time.time() - t_all:.0f}s", flush=True)
        for h in HORIZONS:
            yt = P[h]["y"]
            simple = ["持続性", "24h前", "168h前", "持続性+日変化"]
            best = min(simple, key=lambda k: evaluate(yt, P[h][k])["MAE"])
            for label, p in P[h].items():
                if label == "y":
                    continue
                s = evaluate(yt, p)
                rows.append([name, h, label, s["MAE"], s["RMSE"],
                             *improvement_ci(yt, p, P[h]["持続性"]), best, *improvement_ci(yt, p, P[h][best]),
                             *improvement_ci(yt, p, P[h][MAIN])])
            for label, r in R[h].items():
                resp.append([name, h, label, r.mean(), r.quantile(0.1), r.quantile(0.9), (r > 0).mean()])
            preds.append(pd.DataFrame(P[h]).assign(dataset=name, horizon=h))
    cols = ["data", "h", "method", "MAE", "RMSE", "vs持続性_%", "lo", "hi", "best_simple", "vs最良単純_%", "lo2", "hi2",
            f"vs{MAIN}_%", "lo3", "hi3"]
    r = pd.DataFrame(rows, columns=cols)
    rp = pd.DataFrame(resp, columns=["data", "h", "method", "resp_mean", "resp_p10", "resp_p90", "share_pos"])
    r.to_csv(out / f"zoo_metrics_{tag}.csv", index=False)
    rp.to_csv(out / f"zoo_response_{tag}.csv", index=False)
    pd.concat(preds).to_csv(out / f"zoo_pred_{tag}.csv")
    order = list(dict.fromkeys(r.method))
    for k in ("MAE", "RMSE"):
        print(f"\n[{a.period}] {k} [℃]")
        print(r.pivot(index="method", columns=["data", "h"], values=k).loc[order].round(2).to_string())
    print(f"\n[{a.period}] 最良の単純予測に対する改善率 [%](95% 区間)")
    r["imp"] = r.apply(lambda q: f"{q['vs最良単純_%']:+.0f} ({q.lo2:+.0f}〜{q.hi2:+.0f})", axis=1)
    print(r.pivot(index="method", columns=["data", "h"], values="imp").loc[order].to_string())
    print(f"\n[{a.period}] {MAIN} に対する改善率 [%](正なら m05 より良い)")
    print(r.pivot(index="method", columns=["data", "h"], values=f"vs{MAIN}_%").loc[order].round(1).to_string())
    print(f"\n[{a.period}] 計画負荷への応答 [℃ / 総負荷 1 単位](平均)")
    print(rp.pivot(index="method", columns=["data", "h"], values="resp_mean").round(4).to_string())
    print(f"\nモデルごとの所要時間 [秒]({len(names)} 台 × 5 予測時間の合計)")
    print({k: round(v) for k, v in elapsed.items()})
    print(f"全体の所要時間 {time.time() - t_all:.0f} 秒")


if __name__ == "__main__":
    main()
