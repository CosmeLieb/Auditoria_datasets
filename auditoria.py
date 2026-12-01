"""Logica de la auditoria, separada de la interfaz para poder probarla sin Streamlit."""
import json
import operator
import numpy as np
import pandas as pd
from kappa_multietiqueta import kappa_pares_macro

OPERADORES = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def cargar_guias(ruta="guias.json"):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def calcular_indicadores(df, col_item, col_anot, etiquetas, min_compartidos=30, max_anotadores=40):
    """Devuelve (dict de indicadores, K, N, frecuencias). Un indicador no calculable vale None."""
    ind = {}
    por_item = df.groupby(col_item).size()
    ind["pct_items_una_sola_anotacion"] = float((por_item == 1).mean() * 100)
    ind["anotaciones_por_item_media"] = float(por_item.mean())

    freq = df[etiquetas].mean().sort_values(ascending=False)          # prevalencia de cada etiqueta
    pos = freq[freq > 0]
    ind["ratio_desbalance_etiquetas"] = float(pos.iloc[0] / pos.iloc[-1]) if len(pos) > 1 else None

    # Solo los anotadores con mas items, para acotar el coste (cuadratico) y la legibilidad
    top = df[col_anot].value_counts().head(max_anotadores).index
    K, N = kappa_pares_macro(df[df[col_anot].isin(top)], etiquetas, col_item, col_anot, min_compartidos)
    tri = np.triu_indices(len(K), 1)
    valores = K.values[tri]
    ind["pct_pares_calculables"] = float(np.mean(~np.isnan(valores)) * 100) if len(valores) else None
    ind["kappa_medio_pares"] = float(np.nanmean(valores)) if np.any(~np.isnan(valores)) else None
    return ind, K, N, freq


def evaluar_reglas(indicadores, reglas):
    """Aplica la tabla de reglas. Devuelve una fila por regla: estado 'alerta', 'ok' o 'no calculable'."""
    filas = []
    for r in reglas:
        v = indicadores.get(r["indicador"])
        if v is None:
            estado = "no calculable"
        else:
            estado = "alerta" if OPERADORES[r["operador"]](v, r["umbral"]) else "ok"
        filas.append({**r, "valor": v, "estado": estado})
    return filas
