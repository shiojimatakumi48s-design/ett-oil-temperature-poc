"""上部油温の 1 次遅れの熱モデル(IEC 60076-7 の差分式の形を簡略化したもの)。

IEC 60076-7 の上部油温の差分式:
    Θ(t) = Θ(t-1) + Δt/(k11·τo) · [ Δθor·((1 + K²R)/(1 + R))^x − (Θ(t-1) − θa) ]
公開データには外気温 θa、定格(負荷率 K)、時定数 τo がないため、次のように置き換え、係数は学習期間から推定する。
- 外気温の項 → 予測時点 T0 までの 168 時間の油温の平均 θ̄ と、時刻別の項 c_hour
- 負荷による上昇 → 総負荷(HUFL + MUFL + LUFL)の、T0 までの 168 時間の平均からのずれに比例(1 次で近似)
- 1 時間あたりの追従の速さ α = Δt/(k11·τo)

1 時間ごとの式  Θ(t) = Θ(t-1) + α · [ θ̄ + c_hour(t) + b·(L(t) − L̄) − Θ(t-1) ]
を学習期間の 1 時間ごとの変化に最小二乗で当てはめ、予測時は T0 の実測油温から計画負荷で h 回進める。
b > 0 なら、負荷を増やすと予測は必ず上がる(応答は α·b·Σ(1−α)^k)。
"""
import numpy as np
import pandas as pd

from src.data import TARGET

USEFUL = ["HUFL", "MUFL", "LUFL"]
WINDOW = 168


def total_load(df: pd.DataFrame) -> pd.Series:
    """総負荷 = 有効負荷 3 系統の和。
    """
    return df[USEFUL].sum(axis=1)


IEC_ALPHA = 60 / (0.5 * 180)  # IEC 60076-7 の自冷式(ONAN)の標準値: k11 = 0.5、τo = 180 分、Δt = 60 分


def fit(df: pd.DataFrame, train_idx: pd.Index, alpha: float | None = None) -> dict:
    """1 時間ごとの式を、train_idx の行(時刻 t)の油温の変化に当てはめる。

    説明変数は (θ̄(t-1) − Θ(t-1))、時刻のダミー 24 個、(L(t) − L̄(t-1))。θ̄, L̄ は t-1 までの 168 時間の平均。
    alpha を与えると α を固定し、ΔΘ/α − (θ̄ − Θ(t-1)) を時刻のダミーと負荷のずれに当てはめる(b と c_hour だけ推定)。
    """
    y, L = df[TARGET], total_load(df)
    prev = y.shift(1)
    lvl = y.rolling(WINDOW).mean().shift(1)
    lbar = L.rolling(WINDOW).mean().shift(1)
    Z = pd.DataFrame({"gap": lvl - prev, "load": L - lbar}, index=df.index)
    H = pd.get_dummies(df.index.hour).set_axis(df.index).astype(float).add_prefix("h")
    A = pd.concat([Z, H], axis=1)
    dy = y - prev
    ok = A.notna().all(axis=1) & dy.notna()
    idx = train_idx[ok.loc[train_idx].to_numpy()]
    if alpha is not None:
        B = A.drop(columns="gap").loc[idx].to_numpy()
        coef, *_ = np.linalg.lstsq(B, (dy / alpha - Z["gap"]).loc[idx].to_numpy(), rcond=None)
        return {"alpha": alpha, "b": float(coef[0]), "c_hour": coef[1:]}
    coef, *_ = np.linalg.lstsq(A.loc[idx].to_numpy(), dy.loc[idx].to_numpy(), rcond=None)
    alpha = float(coef[0])
    return {"alpha": alpha, "b": float(coef[1]) / alpha, "c_hour": coef[2:] / alpha}


def predict(df: pd.DataFrame, h: int, params: dict, load_shift: float = 0.0) -> pd.Series:
    """行 T の値 = T0 = T−h の実測油温から、T0+1 〜 T の計画負荷で h 回進めた油温。

    load_shift は T0+1 〜 T の総負荷に足す量(計画負荷を変えたときの応答を見るため)。
    θ̄ と L̄ は T0 までの 168 時間の平均で固定する。
    """
    y, L = df[TARGET], total_load(df)
    a, b, c = params["alpha"], params["b"], params["c_hour"]
    theta = y.shift(h).to_numpy()
    lvl = y.rolling(WINDOW).mean().shift(h).to_numpy()
    lbar = L.rolling(WINDOW).mean().shift(h).to_numpy()
    hour = df.index.hour.to_numpy()
    for k in range(1, h + 1):  # T0+k
        lk = L.shift(h - k).to_numpy() + load_shift
        ck = c[(hour - h + k) % 24]
        theta = theta + a * (lvl + ck + b * (lk - lbar) - theta)
    return pd.Series(theta, index=df.index)
