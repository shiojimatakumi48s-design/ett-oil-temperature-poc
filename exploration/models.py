"""モデル。既定では、予測時点の油温からの変化量(delta)を学習する。"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def build(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if kind == "lgbm":
        # MAE で評価するので L1 損失。木は浅めにして過学習を抑える
        return LGBMRegressor(
            objective="l1", n_estimators=400, learning_rate=0.03, num_leaves=15,
            min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=5.0, random_state=SEED, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True,
        )
    raise ValueError(kind)


def fit_predict(kind, X, y, base, train_idx, pred_idx, target="delta", clip=True) -> pd.Series:
    """train_idx で学習し pred_idx を予測する。base は予測時点の油温。

    kind="mean" は ridge と lgbm の平均。
    clip=True のとき、特徴量を学習期間の 0.5〜99.5% 点に丸める(センサー異常で予測が飛ぶのを防ぐ)。
    """
    if kind == "mean":
        return sum(fit_predict(k, X, y, base, train_idx, pred_idx, target, clip) for k in ("ridge", "lgbm")) / 2
    t = y - base if target == "delta" else y
    ok = X.loc[train_idx].notna().all(axis=1) & t.loc[train_idx].notna()
    idx = train_idx[ok.to_numpy()]
    Xtr, Xte = X.loc[idx], X.loc[pred_idx]
    if clip:
        lo, hi = Xtr.quantile(0.005), Xtr.quantile(0.995)
        Xtr, Xte = Xtr.clip(lo, hi, axis=1), Xte.clip(lo, hi, axis=1)
    m = build(kind).fit(Xtr, t.loc[idx])
    p = pd.Series(np.asarray(m.predict(Xte)), index=pred_idx)
    return p + base.loc[pred_idx] if target == "delta" else p


def walk_forward(kind, X, y, base, pred_idx, h, target="delta", clip=True, step_days=30) -> pd.Series:
    """step_days ごとに、その時点までに正解が分かっているデータで学習し直す。"""
    out, start, end = [], pred_idx[0], pred_idx[-1]
    while start <= end:
        stop = start + pd.Timedelta(days=step_days)
        block = pred_idx[(pred_idx >= start) & (pred_idx < stop)]
        train_idx = y.index[y.index <= start - pd.Timedelta(hours=h)]
        out.append(fit_predict(kind, X, y, base, train_idx, block, target, clip))
        start = stop
    return pd.concat(out)
