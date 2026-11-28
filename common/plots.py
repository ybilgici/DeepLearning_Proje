"""
Ortak çizim yardımcıları — Yiğit (Y2.2).

Stil sabit: Adam kırmızı kesikli, AMSGrad mavi düz; seed'ler için ortalama ± std bandı.
`common/synthetic.py` ve `common/mnist_exp.py` aynı renk ve çizgi stilini kullanıyor, bu
yüzden bütün figürler tek tip görünür.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE: Dict[str, dict] = {
    "adam": dict(color="#d62728", ls="--", lw=1.8, label="Adam"),
    "amsgrad": dict(color="#1f77b4", ls="-", lw=1.8, label="AMSGrad"),
}


def style(opt: str, **over) -> dict:
    s = dict(STYLE[opt])
    s.update(over)
    return s


def mean_std(df: pd.DataFrame, col: str, index: str = "step", by: str = "seed"):
    """(adım, seed) pivotundan adımlar, ortalama ve std (ddof=1; tek seed'de 0)."""
    piv = df.pivot_table(index=index, columns=by, values=col, aggfunc="mean").sort_index()
    mu = piv.mean(axis=1).to_numpy()
    sd = piv.std(axis=1, ddof=1).fillna(0.0).to_numpy() if piv.shape[1] > 1 else np.zeros_like(mu)
    return piv.index.to_numpy(), mu, sd, piv.shape[1]


def band(ax, steps, mu, sd, opt: str, label: Optional[str] = None, alpha: float = 0.18):
    s = style(opt, label=label or STYLE[opt]["label"])
    ax.plot(steps, mu, **s)
    ax.fill_between(steps, mu - sd, mu + sd, color=s["color"], alpha=alpha, lw=0)


def plot_metrics(df: pd.DataFrame, metrics: Sequence[tuple], *, title: str = "",
                 optimizers: Sequence[str] = ("adam", "amsgrad"), labels: Optional[Dict[str, str]] = None,
                 min_step: int = 0, logx: bool = False, figsize=None):
    """Her metrik için bir panel: optimizer başına ortalama ± std bandı.

    metrics: [(sütun, y-ekseni etiketi), ...]
    labels : optimizer → lejant etiketi (ör. seçilen α, β₂ ve seed sayısıyla)
    """
    d = df[df["step"] >= min_step] if min_step else df
    figsize = figsize or (5.2 * len(metrics), 3.9)
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, squeeze=False)
    for ax, (col, ylabel) in zip(axes[0], metrics):
        for opt in optimizers:
            sub = d[d["optimizer"] == opt]
            if sub.empty or col not in sub or sub[col].isna().all():
                continue
            steps, mu, sd, n = mean_std(sub, col)
            lab = (labels or {}).get(opt, f"{STYLE[opt]['label']} (n={n})")
            band(ax, steps, mu, sd, opt, label=lab)
        ax.set_xlabel("İterasyon")
        ax.set_ylabel(ylabel)
        if logx:
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    if title:
        fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def save_fig(fig, name: str, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    print("kaydedildi:", os.path.join(folder, name + ".png / .pdf"))
