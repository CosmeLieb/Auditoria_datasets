import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def heatmap_kappa(K, N, min_compartidos=30, ruta=None):
    anots = list(K.index)
    M = K.values.copy()
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(anots), 0.8 + 0.7 * len(anots)))
    cmap = plt.get_cmap("RdYlBu").copy()
    cmap.set_bad("#dddddd")                      # gris = no calculable
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(anots)), anots, rotation=45, ha="right")
    ax.set_yticks(range(len(anots)), anots)
    for i in range(len(anots)):
        for j in range(len(anots)):
            if np.isnan(M[i, j]):
                txt = "n/c" if N.values[i, j] < min_compartidos else "indef."
            else:
                txt = f"{M[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Cohen's κ")
    ax.set_title(f"κ por pares (gris: <{min_compartidos} ítems compartidos o indefinido)")
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=130)
    return fig
