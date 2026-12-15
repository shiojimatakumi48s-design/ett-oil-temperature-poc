# %% [markdown]
# # EDA
# 分布や傾向は train を中心に見る(test を見て方針を決めない)

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import LOADS, TARGET, load, split  # noqa: E402

NAME = "ETTh1"
df = load(NAME)
train = split(df, NAME)["train"]

# %% 基本統計・欠損
print(train.describe().round(2))
print("欠損:", int(df.isna().sum().sum()), " 時刻の重複:", int(df.index.duplicated().sum()))

# %% 油温の推移
fig, ax = plt.subplots(figsize=(12, 4))
train[TARGET].plot(ax=ax, lw=0.6)
ax.set(title=f"{NAME} oil temperature (train)", xlabel="", ylabel="OT [degC]")
fig.tight_layout()
plt.show()

# %% 負荷と油温の相関
print(train[LOADS + [TARGET]].corr()[TARGET].round(2))

# %% ここから自分の分析を足す
