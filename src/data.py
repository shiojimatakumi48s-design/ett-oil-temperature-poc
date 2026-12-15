"""ETT データの読み込みと時系列分割。"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TARGET = "OT"
LOADS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
STEPS_PER_HOUR = {"ETTh1": 1, "ETTh2": 1, "ETTm1": 4, "ETTm2": 4}
SPLIT_DAYS = {"train": 480, "val": 120}  # 残り(直近の約 4 か月)が test


def load(name: str) -> pd.DataFrame:
    """date を index にして読み込む。"""
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に scripts/download_data.py を実行する")
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def split(df: pd.DataFrame, name: str) -> dict[str, pd.DataFrame]:
    """時系列順に train / val / test に分ける。test は直近期。

    train 2016-07-01 - 2017-10-23 / val 2017-10-24 - 2018-02-20 / test 2018-02-21 - 2018-06-26
    ラグ特徴量は、分ける前の df 全体で作ってから分ける(過去の値だけを使うので未来は混ざらない)。
    """
    day = 24 * STEPS_PER_HOUR[name]
    a = SPLIT_DAYS["train"] * day
    b = a + SPLIT_DAYS["val"] * day
    return {"train": df.iloc[:a], "val": df.iloc[a:b], "test": df.iloc[b:]}
