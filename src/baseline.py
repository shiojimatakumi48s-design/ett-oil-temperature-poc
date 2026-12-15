"""ベースライン。モデルはこれより良くなければ意味がない。"""
import math

import pandas as pd

from src.data import STEPS_PER_HOUR, TARGET


def naive(df: pd.DataFrame, name: str, horizon_hours: int) -> pd.Series:
    """持続性: horizon_hours 時間前(予測を出す時点)の油温をそのまま予測値にする。"""
    if horizon_hours < 1:
        raise ValueError("horizon_hours は 1 以上にする")
    return df[TARGET].shift(horizon_hours * STEPS_PER_HOUR[name])


def seasonal_naive(df: pd.DataFrame, name: str, period_hours: int, horizon_hours: int) -> pd.Series:
    """季節ナイーブ: 予測する時刻の period_hours 時間前の油温。"""
    if horizon_hours > period_hours:
        raise ValueError("horizon_hours が period_hours を超えると、まだ分からない値を使ってしまう")
    return df[TARGET].shift(period_hours * STEPS_PER_HOUR[name])


def naive_daily(df: pd.DataFrame, name: str, horizon_hours: int, days: int = 7) -> pd.Series:
    """持続性 + 日変化: 直近 days 日の同じ時間帯の平均変化量を足す(追加で用意した強めの基準)。"""
    step, h = STEPS_PER_HOUR[name], horizon_hours
    first = math.ceil(h / 24)  # 予測を出す時点で結果が分かっている最も新しい日
    y = df[TARGET]
    change = sum(y.shift(24 * k * step) - y.shift((24 * k + h) * step) for k in range(first, first + days)) / days
    return naive(df, name, h) + change


def all_baselines(df, name, h) -> dict[str, pd.Series]:
    return {
        "持続性": naive(df, name, h),
        "24h前": seasonal_naive(df, name, 24, h),
        "168h前": seasonal_naive(df, name, 168, h),
        "持続性+日変化": naive_daily(df, name, h),
    }
