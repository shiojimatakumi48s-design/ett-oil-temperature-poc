"""h 時間先の油温を予測するための特徴量(1 時間間隔のデータ用)。

予測する時刻を T、予測を出す時刻を T-h とする。
- 油温と過去の負荷は T-h 以前の値だけを使う(過去の負荷は val で効かなかったので既定では入れない)
- カレンダー(時刻・曜日)は T の値を使う(前もって分かる)
- use_load_at_t=True のときだけ、時刻 T の負荷を使う
"""
import numpy as np
import pandas as pd

from src.data import LOADS, TARGET


def make_features(df: pd.DataFrame, h: int, use_load_at_t: bool = False, use_past_load: bool = False) -> pd.DataFrame:
    f = {}
    hour, dow = df.index.hour, df.index.dayofweek
    for k in (1, 2):
        f[f"hour_sin{k}"] = np.sin(2 * np.pi * k * hour / 24)
        f[f"hour_cos{k}"] = np.cos(2 * np.pi * k * hour / 24)
    f["weekend"] = (dow >= 5).astype(float)

    now = df[TARGET].shift(h)  # 予測を出す時点の油温
    f["ot_now"] = now
    # 以下は ot_now との差で持つ(水準の変化に引きずられにくくする)
    for k in (1, 2, 3, 6, 12, 24, 48, 168):
        f[f"ot_d{k}"] = now - df[TARGET].shift(h + k)
    for w in (24, 168):
        f[f"ot_mean{w}_d"] = now - df[TARGET].shift(h).rolling(w).mean()
    # T と同じ時刻で、予測時点までに分かっている直近の日の油温
    same = int(np.ceil(h / 24)) * 24
    f["ot_same_hour_d"] = now - df[TARGET].shift(same)
    f["ot_same_hour_prev_d"] = now - df[TARGET].shift(same + 24)
    f["ot_std24"] = df[TARGET].shift(h).rolling(24).std()

    for c in LOADS:
        if use_past_load:
            f[f"{c}_now"] = df[c].shift(h)
            f[f"{c}_mean24"] = df[c].shift(h).rolling(24).mean()
        if use_load_at_t:
            f[f"{c}_t"] = df[c]
            f[f"{c}_t_d"] = df[c] - df[c].shift(h)
            f[f"{c}_t_mean6"] = df[c].rolling(6).mean()
    return pd.DataFrame(f, index=df.index)
