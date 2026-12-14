"""Lógica de la auditoría, separada de la interfaz para poder probarla sin Streamlit.

Versión 4: se ha retirado el kappa de Cohen por pares (y sus indicadores
pct_pares_calculables y kappa_medio_pares). Quedan tres indicadores simples.
"""
import json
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
