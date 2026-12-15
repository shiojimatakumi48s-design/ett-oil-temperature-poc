"""LightGBM によるホライズン別の direct 予測(1 時間間隔のデータ用)。

予測する時刻を T、予測を出す時刻を T0 = T - h とする。
行の index は T。油温と実績の負荷は T0 以前だけを使い、計画負荷だけ T0+1 〜 T を使う。
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.data import LOADS, TARGET

SEED = 42
HORIZONS = (1, 3, 6, 12, 24)
LAGS = (1, 2, 3, 6, 12, 24, 48, 168)


def make_features(df: pd.DataFrame, h: int, plan: bool = True, past_load: bool = True) -> pd.DataFrame:
    """列名の先頭で種類が分かる(ot_ / load_ / plan_ / cal_)。

    仮定: 負荷は計画どおりに運用されるとみなし、実測負荷を計画負荷の代わりに使う。
    油温のラグは「予測を出す時点の油温との差」で持ち、水準の変化の影響を減らす。
    """
    f = {}
    now = df.shift(h)  # T0 時点の値
    ot = now[TARGET]
    f["ot_now"] = ot
    for k in LAGS:
        f[f"ot_lag{k}"] = ot - ot.shift(k)
    for w in (6, 24, 168):
        f[f"ot_mean{w}"] = ot - ot.rolling(w).mean()
        f[f"ot_std{w}"] = ot.rolling(w).std()
    for c in LOADS:
        x = now[c]
        if past_load:
            f[f"load_{c}_now"] = x
            for k in LAGS:
                f[f"load_{c}_lag{k}"] = x.shift(k)
            f[f"load_{c}_mean24"] = x.rolling(24).mean()
            f[f"load_{c}_std24"] = x.rolling(24).std()
            f[f"load_{c}_chg24"] = x - x.shift(24)
        if plan:
            for k in range(1, h + 1):  # T0+k の計画負荷
                f[f"plan_{c}_{k}"] = df[c].shift(h - k)
            f[f"plan_{c}_mean"] = df[c].rolling(h).mean()
            f[f"plan_{c}_chg"] = df[c] - x
    hour, dow = df.index.hour, df.index.dayofweek
    f["cal_hour"] = hour
    f["cal_hour_sin"], f["cal_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["cal_dow"] = dow
    f["cal_month"] = df.index.month
    return pd.DataFrame(f, index=df.index)


MONOTONE_LOADS = ("HUFL", "MUFL", "LUFL")  # 有効負荷。増やせば油温は下がらないはず


def monotone_constraints(columns) -> list[int]:
    """有効負荷の計画値(plan_HUFL_* など)に +1、それ以外に 0 の単調制約を返す。
    """
    return [int(any(c.startswith(f"plan_{x}_") for x in MONOTONE_LOADS)) for c in columns]


def build(quantile: float | None = None, monotone: list[int] | None = None, objective: str = "l1") -> LGBMRegressor:
    """objective は "l1"(採用モデル)か "huber"(alpha=1.0℃)。単調制約は l1 では使えないため huber と組み合わせる。
    """
    p = dict(
        objective=objective, n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
        random_state=SEED, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True,
    )
    if objective == "huber":
        p.update(alpha=1.0)
    if quantile is not None:
        p.update(objective="quantile", alpha=quantile)
    if monotone is not None:
        p.update(monotone_constraints=monotone)
    return LGBMRegressor(**p)


def fit_predict(X, y, base, train_idx, pred_idx, target="delta", weight=None, quantile=None, return_model=False,
                monotone=False, objective="l1"):
    """target="delta" は予測時点の油温 base からの変化量、"level" は油温そのものを学習する。

    monotone=True で、有効負荷の計画値に単調増加の制約を入れる。
    """
    t = y - base if target == "delta" else y
    ok = (X["ot_lag168"].notna() & X["ot_mean168"].notna() & t.notna()).loc[train_idx].to_numpy()
    idx = train_idx[ok]
    m = build(quantile, monotone_constraints(X.columns) if monotone else None, objective).fit(X.loc[idx], t.loc[idx], sample_weight=None if weight is None else weight.loc[idx])
    p = pd.Series(m.predict(X.loc[pred_idx]), index=pred_idx)
    p = p + base.loc[pred_idx] if target == "delta" else p
    return (p, m) if return_model else p


def train_index(y, start, h, days=None):
    """start 以降を予測するときに使える学習行。最初の予測を出す時点(start - h)までに正解が分かった行だけ。"""
    end = start - pd.Timedelta(hours=h)
    idx = y.index[y.index <= end]
    return idx[idx > end - pd.Timedelta(days=days)] if days else idx


STRATEGIES = ("全期間", "2017年以降", "直近1年", "重み付け", "ローリング再学習")


def predict_strategy(strategy, X, y, base, pred_idx, h, half_life_days=180, step_days=30, **kw) -> pd.Series:
    start = pred_idx[0]
    if strategy == "全期間":
        return fit_predict(X, y, base, train_index(y, start, h), pred_idx, **kw)
    if strategy == "2017年以降":
        idx = train_index(y, start, h)
        return fit_predict(X, y, base, idx[idx >= "2017-01-01"], pred_idx, **kw)
    if strategy == "直近1年":
        return fit_predict(X, y, base, train_index(y, start, h, days=365), pred_idx, **kw)
    if strategy == "重み付け":  # 半減期 180 日
        idx = train_index(y, start, h)
        age = (idx[-1] - idx) / pd.Timedelta(days=1)
        return fit_predict(X, y, base, idx, pred_idx, weight=pd.Series(0.5 ** (age / half_life_days), index=idx), **kw)
    if strategy == "ローリング再学習":  # 30 日ごとに、その時点までの全データで学習し直す
        out = []
        while start <= pred_idx[-1]:
            stop = start + pd.Timedelta(days=step_days)
            block = pred_idx[(pred_idx >= start) & (pred_idx < stop)]
            out.append(fit_predict(X, y, base, train_index(y, start, h), block, **kw))
            start = stop
        return pd.concat(out)
    raise ValueError(strategy)
