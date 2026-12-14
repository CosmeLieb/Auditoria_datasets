"""Lógica de la auditoría, separada de la interfaz para poder probarla sin Streamlit.

Versión 4: se ha retirado el kappa de Cohen por pares (y sus indicadores
pct_pares_calculables y kappa_medio_pares). Quedan tres indicadores simples.
"""
import json
import math
import operator

OPERADORES = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def cargar_guias(ruta="guias.json"):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def calcular_indicadores(tabla, etiquetas, excluir_no_claras=True):
    """Calcula los indicadores a partir de la tabla común (item | anotador | (no_clara) | etiquetas 0/1).

    Si excluir_no_claras es True y existe la columna «no_clara», las anotaciones marcadas como
    no claras no cuentan: no aportan ninguna etiqueta, así que no se consideran anotaciones válidas.

    Devuelve (dict de indicadores, frecuencia de cada etiqueta). Un indicador no calculable vale None.
    """
    if excluir_no_claras and "no_clara" in tabla.columns:
        tabla = tabla[~tabla["no_clara"]]

    ind = {}
    if tabla.empty:                       # p. ej., todas las anotaciones eran «no claras»
        return {"pct_items_una_sola_anotacion": None, "anotaciones_por_item_media": None,
                "ratio_desbalance_etiquetas": None}, None

    # Cuántas anotaciones tiene cada ítem
    por_item = tabla.groupby("item").size()
    ind["pct_items_una_sola_anotacion"] = float((por_item == 1).mean() * 100)
    ind["anotaciones_por_item_media"] = float(por_item.mean())

    # Proporción de anotaciones que marcan cada etiqueta, de mayor a menor
    freq = tabla[etiquetas].mean().sort_values(ascending=False)
    pos = freq[freq > 0]                  # las etiquetas que nadie usa no entran en el cociente
    ind["ratio_desbalance_etiquetas"] = float(pos.iloc[0] / pos.iloc[-1]) if len(pos) > 1 else None
    return ind, freq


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


def indicadores_no_claras(tabla, proporcion_anotadores=0.10):
    """Indicadores sobre las anotaciones marcadas como «no claras». Todavía no tienen regla
    (no se han encontrado umbrales en la literatura): solo se muestran.
    Devuelve {} si el dataset no tiene la columna «no_clara».
    """
    if "no_clara" not in tabla.columns:
        return {}
    ind = {}
    ind["pct_anotaciones_no_claras"] = float(tabla["no_clara"].mean() * 100)

    # Por ítem: cuántas de sus anotaciones son «no claras»
    por_item = tabla.groupby("item")["no_clara"].agg(["sum", "size"])
    ind["pct_items_con_alguna_no_clara"] = float((por_item["sum"] > 0).mean() * 100)
    # «Mayoría»: más de la mitad de sus anotaciones (un ítem con una sola anotación «no clara» cuenta)
    ind["pct_items_no_claros_por_mayoria"] = float((por_item["sum"] > por_item["size"] / 2).mean() * 100)

    # Concentración: qué parte de las marcas aportan los anotadores que más marcan
    por_anotador = tabla.groupby("anotador")["no_clara"].sum().sort_values(ascending=False)
    total = por_anotador.sum()
    n_top = max(1, math.ceil(proporcion_anotadores * len(por_anotador)))
    ind["pct_no_claras_del_10pct_anotadores"] = float(por_anotador.iloc[:n_top].sum() / total * 100) if total else None
    ind["n_anotadores_sin_no_claras"] = int((por_anotador == 0).sum())
    return ind
