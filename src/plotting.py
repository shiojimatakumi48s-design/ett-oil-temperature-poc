"""図の共通設定。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
BLUE, ORANGE, GRAY, GREEN = "#2a5bd7", "#d9662b", "#8a8f98", "#2b8a6e"


def setup():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Yu Gothic", "Meiryo", "Noto Sans CJK JP", "IPAexGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.7, "font.size": 11,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
    })
    return plt


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=180)
