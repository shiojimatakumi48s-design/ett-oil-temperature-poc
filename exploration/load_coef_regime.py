"""負荷の効果の向きが時期でどう変わるか(記述統計。モデルの選択には使わない)。

  python exploration/load_coef_regime.py

src/thermal.py の 1 時間ごとの式を、月ごと(と四半期ごと)のデータだけに当てはめ、総負荷の係数 b の向きを見る。
全期間(test 期間を含む)の実測値を使うが、予測の評価ではないので test を見た回数には数えない。
- b > 0: 負荷が平均より高いと油温が上がる(物理的に自然な向き)
- 日内の形: 時刻別の平均で、油温と総負荷のピーク時刻を比べる
結果は outputs/load_coef_monthly.csv。
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import thermal  # noqa: E402
from src.data import TARGET, load  # noqa: E402


def by_period(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """期間(月 "M" / 四半期 "Q")ごとに熱モデルを当てはめ、α・b と油温・総負荷の平均を返す。
    """
    L = thermal.total_load(df)
    rows = []
    for per, g in df.groupby(df.index.to_period(freq)):
        p = thermal.fit(df, g.index)
        rows.append([str(per), p["alpha"], p["b"], g[TARGET].mean(), g[TARGET].std(), L.loc[g.index].mean()])
    return pd.DataFrame(rows, columns=["period", "alpha", "b", "OT_mean", "OT_std", "load_mean"])


def main():
    out = []
    for name in ("ETTh1", "ETTh2"):
        df = load(name)
        m = by_period(df, "M").assign(data=name)
        out.append(m)
        print(f"\n== {name} 月別")
        print(m.drop(columns="data").round(3).to_string(index=False))
        print(f"{name} 四半期別の b:", by_period(df, "Q").set_index("period").b.round(2).to_dict())
        L = thermal.total_load(df)
        for y in ("2016", "2017"):
            g, t = df.loc[f"{y}-08", TARGET], L.loc[f"{y}-08"]
            print(f"{name} {y}-08 時刻別平均のピーク: 油温 {g.groupby(g.index.hour).mean().idxmax()} 時、"
                  f"総負荷 {t.groupby(t.index.hour).mean().idxmax()} 時")
    pd.concat(out).to_csv(ROOT / "outputs" / "load_coef_monthly.csv", index=False)


if __name__ == "__main__":
    main()
