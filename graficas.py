"""Visualizaciones de la auditoría (versión 4.2).

Cada gráfica tiene dos partes separadas:
  1. Una función que PREPARA LOS DATOS (solo pandas). Se puede probar sin Streamlit.
  2. Una función que DIBUJA la gráfica con Altair (la librería de gráficas que trae Streamlit).

Idea clave: una ANOTACIÓN es una fila de la tabla (un anotador etiquetando un ítem),
aunque esa fila marque varias etiquetas. Las gráficas cuentan anotaciones, no marcas.
"""
import altair as alt
import pandas as pd

# Más etiquetas que esto y la gráfica apilada sería ilegible: se dibujan barras simples.
MAX_ETIQUETAS_APILADAS = 9

# Colores para las etiquetas, siempre en este orden (la 1.ª etiqueta, azul; la 2.ª, naranja...).
# Se ha comprobado que los colores contiguos se distinguen también con daltonismo.
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
          "#008a17", "#6a4ce2", "#ec4647", "#9b59b6"]

# Categorías que no son una etiqueta concreta: van en grises para no confundirlas con las etiquetas.
VARIAS, NO_CLARA, SIN_ETIQUETA = "(varias etiquetas)", "(no clara)", "(sin etiqueta)"
GRISES = {VARIAS: "#4a4a4a", NO_CLARA: "#8a8a8a", SIN_ETIQUETA: "#c4c4c4"}

# Escala de un solo color (de claro a oscuro) para el mapa de calor
AZULES = ["#cce3fd", "#1757ac"]


def _num_etiquetas(tabla, etiquetas):
    """Cuántas etiquetas marca cada anotación (fila)."""
    return tabla[etiquetas].sum(axis=1)


def _es_no_clara(tabla):
    """Serie True/False: qué anotaciones están marcadas como «no claras» (todo False si no hay columna)."""
    if "no_clara" in tabla.columns:
        return tabla["no_clara"]
    return pd.Series(False, index=tabla.index)


# ============================================================================= 1. Anotaciones por anotador
def categoria_de_cada_anotacion(tabla, etiquetas):
    """Asigna a cada anotación UNA sola categoría, para que nunca se cuente dos veces:
        - «(no clara)»          si está marcada como no clara (tiene prioridad sobre lo demás),
        - «(sin etiqueta)»      si no marca ninguna etiqueta,
        - «(varias etiquetas)»  si marca dos o más,
        - el nombre de la etiqueta, si marca exactamente una.
    """
    n = _num_etiquetas(tabla, etiquetas)
    unica = tabla[etiquetas].idxmax(axis=1)          # nombre de la etiqueta marcada (vale si n == 1)
    categoria = unica.where(n == 1, VARIAS)          # 2 o más -> «varias»
    categoria = categoria.where(n > 0, SIN_ETIQUETA)  # 0 -> «sin etiqueta»
    categoria = categoria.where(~_es_no_clara(tabla), NO_CLARA)
    return categoria


def anotaciones_por_anotador(tabla, etiquetas):
    """Prepara los datos de la gráfica «anotaciones por anotador».

    Siempre cuenta TODAS las anotaciones, también las «no claras».
    Devuelve (desglose, total, apilada):
      - desglose: una fila por anotador y una columna por categoría. Cada anotación está en una
        sola columna, así que la suma de la fila es el número de anotaciones del anotador.
        Con más de MAX_ETIQUETAS_APILADAS etiquetas hay una sola columna, «anotaciones».
      - total: número de anotaciones de cada anotador, de mayor a menor.
      - apilada: True si el desglose es por categoría.
    """
    total = tabla.groupby("anotador").size().sort_values(ascending=False)
    apilada = len(etiquetas) <= MAX_ETIQUETAS_APILADAS
    if not apilada:
        return total.to_frame("anotaciones"), total, False

    categoria = categoria_de_cada_anotacion(tabla, etiquetas)
    desglose = pd.crosstab(tabla["anotador"], categoria).rename_axis(columns=None)  # anotaciones por anotador y categoría

    # Orden de las columnas: primero las etiquetas (en el orden elegido), después las grises
    orden = [c for c in list(etiquetas) + list(GRISES) if c in desglose.columns]
    desglose = desglose[orden].loc[total.index]
    return desglose, total, True


def grafico_anotaciones_por_anotador(desglose, total, apilada):
    """Dibuja barras horizontales: un anotador por barra, ordenados de más a menos anotaciones."""
    # Altair necesita los datos en formato «largo»: una fila por anotador y categoría
    largo = desglose.reset_index().melt(id_vars="anotador", var_name="categoria", value_name="n")
    largo = largo[largo["n"] > 0]
    largo["total_anotaciones"] = largo["anotador"].map(total)
    categorias = list(desglose.columns)
    largo["orden"] = largo["categoria"].map({c: i for i, c in enumerate(categorias)})  # orden del apilado

    if apilada:
        etiquetas = [c for c in categorias if c not in GRISES]
        colores = PALETA[:len(etiquetas)] + [GRISES[c] for c in categorias if c in GRISES]
        color = alt.Color("categoria:N", title="Categoría",
                          scale=alt.Scale(domain=categorias, range=colores), sort=categorias)
    else:
        color = alt.value(PALETA[0])                     # una sola serie: un solo color, sin leyenda

    return (
        alt.Chart(largo)
        .mark_bar()
        .encode(
            x=alt.X("n:Q", stack="zero", title="Número de anotaciones"),
            y=alt.Y("anotador:N", sort=list(total.index), title="Anotador"),
            color=color,
            order=alt.Order("orden:Q"),
            tooltip=[alt.Tooltip("anotador:N", title="Anotador"),
                     alt.Tooltip("categoria:N", title="Categoría"),
                     alt.Tooltip("n:Q", title="Anotaciones en esta categoría", format=","),
                     alt.Tooltip("total_anotaciones:Q", title="Anotaciones del anotador", format=",")],
        )
        .properties(height=max(200, 18 * len(total)))   # 18 píxeles por anotador
    )


# ============================================================================= 2. Multietiqueta por anotador
def multietiqueta_por_anotador(tabla, etiquetas):
    """Prepara los datos de la gráfica de anotaciones multietiqueta.

    Solo usa las anotaciones con dos o más etiquetas (las «no claras» se dejan fuera).
    Devuelve (matriz, resumen), o (None, None) si no hay ninguna anotación multietiqueta:
      - matriz: una fila por anotador que ha hecho alguna multietiqueta y una columna por etiqueta.
        Cada celda: en cuántas de sus anotaciones multietiqueta aparece esa etiqueta.
        (Una anotación con «joy» y «love» suma 1 en «joy» y 1 en «love»: por eso las filas
        de la matriz no suman el número de anotaciones; eso está en el resumen.)
      - resumen: por anotador, total de anotaciones, anotaciones multietiqueta y su porcentaje.
        Incluye a TODOS los anotadores, también a los que no han hecho ninguna.
    """
    n = _num_etiquetas(tabla, etiquetas)
    es_multi = (n >= 2) & ~_es_no_clara(tabla)
    if not es_multi.any():
        return None, None

    resumen = pd.DataFrame({
        "anotaciones": tabla.groupby("anotador").size(),
        "multietiqueta": es_multi.groupby(tabla["anotador"]).sum(),
    })
    resumen["% multietiqueta"] = resumen["multietiqueta"] / resumen["anotaciones"] * 100
    resumen = resumen.sort_values(["multietiqueta", "anotaciones"], ascending=False)

    multi = tabla[es_multi]
    matriz = multi.groupby("anotador")[etiquetas].sum()
    columnas = matriz.sum().sort_values(ascending=False)             # etiquetas más usadas primero
    matriz = matriz[columnas[columnas > 0].index]
    matriz = matriz.loc[[a for a in resumen.index if a in matriz.index]]
    return matriz.astype(int), resumen


def grafico_multietiqueta(matriz, resumen, en_porcentaje=False):
    """Mapa de calor: una fila por anotador, una columna por etiqueta.
    El color indica en cuántas anotaciones multietiqueta del anotador aparece la etiqueta
    (o qué porcentaje de ellas, si en_porcentaje es True). Las celdas a cero se dejan en blanco."""
    largo = matriz.reset_index().melt(id_vars="anotador", var_name="etiqueta", value_name="n")
    largo = largo[largo["n"] > 0]
    largo["multietiqueta"] = largo["anotador"].map(resumen["multietiqueta"])
    largo["pct"] = largo["n"] / largo["multietiqueta"] * 100
    campo, titulo = ("pct", "% de sus anotaciones multietiqueta") if en_porcentaje \
        else ("n", "Anotaciones multietiqueta con esta etiqueta")

    return (
        alt.Chart(largo)
        .mark_rect()
        .encode(
            x=alt.X("etiqueta:N", sort=list(matriz.columns), title="Etiqueta",
                    axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("anotador:N", sort=list(matriz.index), title="Anotador"),
            color=alt.Color(f"{campo}:Q", title=titulo, scale=alt.Scale(range=AZULES)),
            tooltip=[alt.Tooltip("anotador:N", title="Anotador"),
                     alt.Tooltip("etiqueta:N", title="Etiqueta"),
                     alt.Tooltip("n:Q", title="Anotaciones multietiqueta con esta etiqueta", format=","),
                     alt.Tooltip("pct:Q", title="% de sus anotaciones multietiqueta", format=".1f"),
                     alt.Tooltip("multietiqueta:Q", title="Anotaciones multietiqueta del anotador",
                                 format=",")],
        )
        .properties(height=max(200, 18 * len(matriz)))
    )
