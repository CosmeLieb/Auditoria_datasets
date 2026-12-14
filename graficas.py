"""Visualizaciones de la auditoría (versión 4).

Cada gráfica tiene dos partes separadas:
  1. Una función que PREPARA LOS DATOS (solo pandas). Se puede probar sin Streamlit.
  2. Una función que DIBUJA la gráfica con Altair (la librería de gráficas que trae Streamlit).
"""
import altair as alt
import pandas as pd

# Más etiquetas que esto y la gráfica apilada sería ilegible: se dibujan barras simples.
MAX_ETIQUETAS_APILADAS = 9

# Colores para las etiquetas, siempre en este orden (la 1.ª etiqueta, azul; la 2.ª, naranja...).
# Se ha comprobado que los colores contiguos se distinguen también con daltonismo.
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
          "#008a17", "#6a4ce2", "#ec4647", "#9b59b6"]
# Las categorías que no son etiquetas van en gris, para que no se confundan con ellas.
GRISES = {"(no clara)": "#7a7a7a", "(sin etiqueta)": "#c4c4c4"}


# ----------------------------------------------------------------------------- Anotaciones por anotador
def anotaciones_por_anotador(tabla, etiquetas, excluir_no_claras=True):
    """Prepara los datos de la gráfica «anotaciones por anotador».

    Devuelve (desglose, total, apilada):
      - desglose: una fila por anotador y una columna por categoría. Si hay pocas etiquetas, las
        categorías son las etiquetas (cuántas veces marcó cada una) más «(no clara)» y
        «(sin etiqueta)» cuando existen. Si hay muchas, una sola columna «anotaciones».
      - total: número de anotaciones (filas) de cada anotador.
      - apilada: True si el desglose es por etiqueta.
    Los anotadores van ordenados de más a menos anotaciones.
    """
    if excluir_no_claras and "no_clara" in tabla.columns:
        tabla = tabla[~tabla["no_clara"]]

    total = tabla.groupby("anotador").size().sort_values(ascending=False)
    apilada = len(etiquetas) <= MAX_ETIQUETAS_APILADAS

    if not apilada:
        return total.to_frame("anotaciones"), total, False

    # Cuántas veces marca cada anotador cada etiqueta (suma de los 0/1)
    desglose = tabla.groupby("anotador")[etiquetas].sum()

    # Anotaciones que no marcan ninguna etiqueta: se separan las «no claras» del resto
    ninguna = tabla[etiquetas].sum(axis=1) == 0
    if "no_clara" in tabla.columns:
        desglose["(no clara)"] = tabla.groupby("anotador")["no_clara"].sum()
        ninguna = ninguna & ~tabla["no_clara"]
    desglose["(sin etiqueta)"] = ninguna.groupby(tabla["anotador"]).sum()

    # Las columnas grises solo se muestran si tienen algún valor
    for extra in GRISES:
        if extra in desglose.columns and desglose[extra].sum() == 0:
            desglose = desglose.drop(columns=extra)

    return desglose.loc[total.index].astype(int), total, True


def grafico_anotaciones_por_anotador(desglose, total, apilada):
    """Dibuja barras horizontales: un anotador por barra, ordenados de más a menos anotaciones."""
    # Altair necesita los datos en formato «largo»: una fila por anotador y categoría
    largo = desglose.reset_index().melt(id_vars="anotador", var_name="categoria", value_name="n")
    largo["total_anotaciones"] = largo["anotador"].map(total)
    categorias = list(desglose.columns)
    largo["orden"] = largo["categoria"].map({c: i for i, c in enumerate(categorias)})  # orden del apilado

    etiquetas = [c for c in categorias if c not in GRISES]
    colores = PALETA[:len(etiquetas)] + [GRISES[c] for c in categorias if c in GRISES]

    eje_y = alt.Y("anotador:N", sort=list(total.index), title="Anotador")
    if apilada:
        color = alt.Color("categoria:N", title="Etiqueta",
                          scale=alt.Scale(domain=categorias, range=colores), sort=categorias)
        titulo_x = "Número de marcas (una anotación puede marcar varias etiquetas)"
    else:
        color = alt.value(PALETA[0])                     # una sola serie: un solo color, sin leyenda
        titulo_x = "Número de anotaciones"

    grafica = (
        alt.Chart(largo)
        .mark_bar()
        .encode(
            x=alt.X("n:Q", stack="zero", title=titulo_x),
            y=eje_y,
            color=color,
            order=alt.Order("orden:Q"),
            tooltip=[alt.Tooltip("anotador:N", title="Anotador"),
                     alt.Tooltip("categoria:N", title="Categoría"),
                     alt.Tooltip("n:Q", title="Cantidad", format=","),
                     alt.Tooltip("total_anotaciones:Q", title="Anotaciones del anotador", format=",")],
        )
        .properties(height=max(200, 18 * len(total)))   # 18 píxeles por anotador
    )
    return grafica
