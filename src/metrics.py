"""評価指標(元の単位 ℃)。"""
import numpy as np


def evaluate(y_true, y_pred) -> dict[str, float]:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    if np.isnan(err).any():
        raise ValueError("正解か予測に欠損がある")
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err**2).mean()))}


def improvement_ci(y, p, b, n=2000, seed=42):
    """b に対する MAE の改善率 [%] と 95% 区間(1 週間単位のブロックブートストラップ)。"""
    e = np.c_[np.abs(np.asarray(y) - np.asarray(p)), np.abs(np.asarray(y) - np.asarray(b))]
    g = np.arange(len(e)) // 168
    w = np.array([e[g == i].sum(axis=0) for i in np.unique(g)])
    s = w[np.random.default_rng(seed).integers(0, len(w), (n, len(w)))].sum(axis=1)
    lo, hi = np.percentile(100 * (1 - s[:, 0] / s[:, 1]), [2.5, 97.5])
    t = w.sum(axis=0)
    return float(100 * (1 - t[0] / t[1])), float(lo), float(hi)
