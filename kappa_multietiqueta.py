"""Kappa de Cohen por pares para etiquetas multi-etiqueta (una columna 0/1 por etiqueta)."""
import numpy as np
import pandas as pd


def kappa_binario(x, y):
    """Kappa de Cohen entre dos vectores 0/1. NaN si no esta definido (ambos usan un unico valor igual)."""
    px, py = x.mean(), y.mean()
    pe = px * py + (1 - px) * (1 - py)
    return np.nan if np.isclose(pe, 1) else ((x == y).mean() - pe) / (1 - pe)


def kappa_pares_macro(df, etiquetas, col_item, col_anot, min_compartidos=30, min_etiquetas=3):
    """Matriz de kappa por pares de anotadores. Para cada pareja: kappa binario por etiqueta sobre los
    items que ambos anotaron, y media de las etiquetas donde esta definido. Devuelve (K, N)."""
    d = df[df.groupby(col_item)[col_item].transform("size") >= 2]
    anots = sorted(d[col_anot].unique())
    W = {e: d.pivot(index=col_item, columns=col_anot, values=e) for e in etiquetas}
    K = pd.DataFrame(np.nan, index=anots, columns=anots)
    N = pd.DataFrame(0, index=anots, columns=anots)
    for i, a in enumerate(anots):
        for b in anots[i:]:
            if a == b:
                K.loc[a, b] = 1.0
                continue
            ok = W[etiquetas[0]][[a, b]].dropna().index
            N.loc[a, b] = N.loc[b, a] = len(ok)
            if len(ok) < min_compartidos:
                continue
            ks = [kappa_binario(W[e].loc[ok, a].values, W[e].loc[ok, b].values) for e in etiquetas]
            ks = [k for k in ks if not np.isnan(k)]
            if len(ks) >= min_etiquetas:
                K.loc[a, b] = K.loc[b, a] = float(np.mean(ks))
    return K, N
