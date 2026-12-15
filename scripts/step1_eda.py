"""Step 1: EDA。図を reports/figures/、数値を outputs/ に保存する。

  python scripts/step1_eda.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import LOADS, TARGET, load  # noqa: E402
from src.plotting import BLUE, GRAY, ORANGE, save, setup  # noqa: E402

plt = setup()
D = {n: load(n) for n in ("ETTh1", "ETTh2")}
NAME = {"ETTh1": "変圧器1 (ETTh1)", "ETTh2": "変圧器2 (ETTh2)"}
COL = {"ETTh1": BLUE, "ETTh2": ORANGE}


def total_load(d):
    """総負荷 = 有効負荷 3 系統(HUFL + MUFL + LUFL)の和。事前調査の相関はこの定義で一致した。"""
    return d[["HUFL", "MUFL", "LUFL"]].sum(axis=1)


def longest_run(s):
    g = (s != s.shift()).cumsum()
    n = s.groupby(g).transform("size")
    i = n.idxmax()
    run = s[g == g.loc[i]]
    return int(n.max()), run.index[0], run.index[-1], float(run.iloc[0])


def main():
    for n, d in D.items():
        print(f"\n### {n}: {d.index[0]} - {d.index[-1]}, {len(d)} 行, 欠損 {int(d.isna().sum().sum())}, "
              f"時刻の抜け {int((d.index.to_series().diff().dropna() != pd.Timedelta('1h')).sum())}")
        st = d.describe().T
        st.to_csv(ROOT / "outputs" / f"eda_stats_{n}.csv")
        print(st.round(2).to_string())
        print("最長の同値連続:", {c: longest_run(d[c]) for c in [*LOADS, TARGET]})
        t = total_load(d)
        print("総負荷とOTの相関 年別", {y: round(t[str(y)].corr(d[TARGET][str(y)]), 2) for y in (2016, 2017, 2018)})
        q = t.groupby(t.index.to_period("Q")).apply(lambda x: x.corr(d[TARGET].loc[x.index]))
        print("四半期別", q.round(2).to_dict())
        # 季節(月平均)を除くと、負荷そのものの影響がどれだけ残るか
        dm = lambda s: s - s.rolling(24 * 7, center=True).mean()  # noqa: E731
        print("7日移動平均を除いた相関 年別",
              {y: round(dm(t)[str(y)].corr(dm(d[TARGET])[str(y)]), 2) for y in (2016, 2017, 2018)})
        y = d[TARGET]
        print("同じ月の平均OT 2016→2017", {m: (round(y[f"2016-{m:02d}"].mean(), 1), round(y[f"2017-{m:02d}"].mean(), 1)) for m in range(7, 13)})
        dev = y - y.resample("D").transform("mean")
        hr = dev.groupby(d.index.hour).mean()
        wk = y.groupby(d.index.dayofweek).mean()
        print("日内変動(平均)の幅", round(hr.max() - hr.min(), 2), "最高時刻", hr.idxmax(), "最低時刻", hr.idxmin(),
              " 曜日平均の幅", round(wk.max() - wk.min(), 2))
        dw = y - y.rolling(24 * 7, center=True).mean()
        wk2 = dw.groupby(d.index.dayofweek).mean()
        print("7日移動平均を除いた曜日差の幅", round(wk2.max() - wk2.min(), 2))

    # 1. OT の推移
    fig, ax = plt.subplots(figsize=(11, 4))
    for n, d in D.items():
        ax.plot(d[TARGET].resample("D").mean(), color=COL[n], lw=1.3, label=NAME[n])
    ax.set_ylabel("油温 日平均 [℃]")
    ax.legend(loc="upper right")
    save(fig, "01_ot_timeseries")

    # 2. 分布
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2))
    for a, c in zip(axs.flat, [*LOADS, TARGET]):
        for n, d in D.items():
            a.hist(d[c], bins=60, color=COL[n], alpha=0.55, density=True, label=NAME[n])
        a.set_title(c, fontsize=11)
        a.set_yticks([])
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), loc="center")
    save(fig, "02_distributions")

    # 3. 自己相関(生の値と、前日差)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for n, d in D.items():
        y = d[TARGET]
        acf = [y.autocorr(k) for k in range(1, 169)]
        acd = [(y - y.rolling(168, center=True).mean()).autocorr(k) for k in range(1, 169)]
        axs[0].plot(range(1, 169), acf, color=COL[n], label=NAME[n])
        axs[1].plot(range(1, 169), acd, color=COL[n])
        print(n, "自己相関", {k: round(acf[k - 1], 3) for k in (1, 3, 6, 12, 24, 48, 168)},
              "| 季節を除く", {k: round(acd[k - 1], 2) for k in (1, 3, 6, 12, 24, 48, 168)})
    axs[0].set(title="油温そのもの", xlabel="ラグ [時間]", ylabel="自己相関")
    axs[1].set(title="7日移動平均を除いたもの", xlabel="ラグ [時間]", xticks=range(0, 169, 24))
    axs[0].legend()
    save(fig, "03_autocorrelation")

    # 4. 負荷と OT の関係の変化(主対象)
    d = D["ETTh1"]
    t = total_load(d)
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    for a, y in zip(axs, (2016, 2017, 2018)):
        x, o = t[str(y)], d[TARGET][str(y)]
        a.scatter(x, o, s=3, alpha=0.15, color=BLUE, linewidths=0)
        b = np.polyfit(x, o, 1)
        xs = np.array(np.percentile(x, [1, 99]))
        a.plot(xs, np.polyval(b, xs), color=ORANGE, lw=2)
        a.set(title=f"{y}年  r = {x.corr(o):+.2f}", xlabel="総負荷", xlim=(-30, 50), ylim=(-5, 47))
    axs[0].set_ylabel("油温 [℃]")
    q = t.groupby(t.index.to_period("Q")).apply(lambda x: x.corr(d[TARGET].loc[x.index]))
    axs[3].bar([str(i)[2:] for i in q.index], q, color=[BLUE if v > 0 else ORANGE for v in q])
    axs[3].axhline(0, color=GRAY, lw=0.8)
    axs[3].set(title="四半期別の相関", ylim=(-0.6, 0.6))
    axs[3].tick_params(axis="x", labelsize=9)
    save(fig, "04_load_ot_shift")

    # 5. 日周期・週周期
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for n, d in D.items():
        y = d[TARGET]
        dev = y - y.resample("D").transform("mean")
        axs[0].plot(dev.groupby(d.index.hour).mean(), color=COL[n], marker="o", ms=3, label=NAME[n])
        dw = y - y.rolling(168, center=True).mean()
        axs[1].plot(list("月火水木金土日"), dw.groupby(d.index.dayofweek).mean(), color=COL[n], marker="o", ms=4)
    axs[0].set(title="時刻別(日平均との差)", xlabel="時刻", ylabel="油温の差 [℃]", xticks=range(0, 24, 3))
    axs[1].set(title="曜日別(7日移動平均との差)")
    axs[0].legend()
    save(fig, "05_daily_weekly")

    # 6. 変圧器2 の負荷計の固着
    d = D["ETTh2"]["2017-03-15":"2017-07-01"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(d.HUFL, color=GRAY, lw=0.7, label="HUFL")
    ax.plot(d.MUFL, color=ORANGE, lw=1.2, label="MUFL")
    ax.set_ylabel("負荷")
    ax.legend(loc="upper right")
    save(fig, "06_sensor_stuck")


if __name__ == "__main__":
    main()
