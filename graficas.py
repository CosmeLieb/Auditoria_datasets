"""Visualizaciones de la auditoría (versión 4.2).

Cada gráfica tiene dos partes separadas:
  1. Una función que PREPARA LOS DATOS (solo pandas). Se puede probar sin Streamlit.
  2. Una función que DIBUJA la gráfica con Altair (la librería de gráficas que trae Streamlit).

Idea clave: una ANOTACIÓN es una fila de la tabla (un anotador etiquetando un ítem),
aunque esa fila marque varias etiquetas. Las gráficas cuentan anotaciones, no marcas.
"""
import altair as alt
import numpy as np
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


# ============================================================================= 3. Anotaciones «no claras» por anotador
def no_claras_por_anotador(tabla):
    """Prepara los datos de la gráfica de anotaciones «no claras».

    Devuelve una tabla con una fila por anotador (de mayor a menor porcentaje) y las columnas
    «anotaciones» (todas las suyas), «no claras» y «% no claras».
    Devuelve None si el dataset no tiene la columna «no clara» o si nadie la ha marcado.
    """
    if "no_clara" not in tabla.columns or not tabla["no_clara"].any():
        return None
    datos = pd.DataFrame({
        "anotaciones": tabla.groupby("anotador").size(),
        "no claras": tabla.groupby("anotador")["no_clara"].sum().astype(int),
    })
    datos["% no claras"] = datos["no claras"] / datos["anotaciones"] * 100
    return datos.sort_values(["% no claras", "no claras"], ascending=False)


def grafico_no_claras(datos, tasa_global):
    """Barras horizontales con el % de anotaciones «no claras» de cada anotador, más una línea
    discontinua con la tasa global. Al pasar el ratón se ven sus anotaciones y sus «no claras»."""
    datos = datos.reset_index()
    barras = (
        alt.Chart(datos)
        .mark_bar(color=PALETA[0])
        .encode(
            x=alt.X("% no claras:Q", title="% de sus anotaciones marcadas como «no claras»"),
            y=alt.Y("anotador:N", sort=list(datos["anotador"]), title="Anotador"),
            tooltip=[alt.Tooltip("anotador:N", title="Anotador"),
                     alt.Tooltip("% no claras:Q", title="% no claras", format=".1f"),
                     alt.Tooltip("no claras:Q", title="Anotaciones «no claras»", format=","),
                     alt.Tooltip("anotaciones:Q", title="Anotaciones en total", format=",")],
        )
    )
    referencia = pd.DataFrame({"tasa": [tasa_global],
                               "texto": [f"Tasa global: {tasa_global:.2f} %"]})
    linea = (alt.Chart(referencia)
             .mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="#666666")
             .encode(x="tasa:Q", tooltip=[alt.Tooltip("texto:N", title="Referencia")]))
    texto = (alt.Chart(referencia)
             .mark_text(align="left", dx=4, dy=-6, color="#666666", fontSize=11)
             .encode(x="tasa:Q", y=alt.value(0), text="texto:N"))
    return (barras + linea + texto).properties(height=max(200, 18 * len(datos)))


# ============================================================================= 6. Etiquetas que aparecen juntas
def etiquetas_juntas(tabla, etiquetas):
    """Prepara los datos del mapa de etiquetas que aparecen juntas en una misma anotación.

    Solo se usan las anotaciones válidas (las «no claras» se dejan fuera).
    Devuelve (veces, coincidencia), o (None, None) si no hay anotaciones multietiqueta:
      - veces: matriz etiqueta × etiqueta con el número de anotaciones que marcan las dos.
      - coincidencia: de las anotaciones que marcan A o B, % que marcan las dos
        (permite comparar con justicia parejas de etiquetas frecuentes y raras).
    La diagonal (una etiqueta consigo misma) se deja a cero. Las etiquetas que nunca aparecen
    junto a otra se quitan. Las filas y columnas van de la etiqueta más usada a la menos usada.
    """
    validas = tabla[~_es_no_clara(tabla)]
    marcas = validas[etiquetas].astype(int)
    veces = marcas.T @ marcas                            # producto de matrices: cuenta las parejas
    usos = pd.Series([veces.loc[e, e] for e in etiquetas], index=etiquetas)   # la diagonal: usos de cada etiqueta
    for e in etiquetas:
        veces.loc[e, e] = 0
    if veces.values.sum() == 0:
        return None, None

    con_pareja = [e for e in usos.sort_values(ascending=False).index if veces.loc[e].sum() > 0]
    veces = veces.loc[con_pareja, con_pareja]
    u = usos[con_pareja].values
    coincidencia = veces / (u[:, None] + u[None, :] - veces.values) * 100   # juntas / (A o B)
    return veces, coincidencia


def parejas_mas_frecuentes(veces, coincidencia, n=10, por="veces"):
    """Tabla con las n parejas de etiquetas más frecuentes (cada pareja una sola vez)."""
    filas = []
    etiquetas = list(veces.index)
    for i, a in enumerate(etiquetas):
        for b in etiquetas[i + 1:]:
            if veces.loc[a, b] > 0:
                filas.append({"etiqueta A": a, "etiqueta B": b, "veces juntas": int(veces.loc[a, b]),
                              "% coincidencia": round(float(coincidencia.loc[a, b]), 1)})
    orden = "veces juntas" if por == "veces" else "% coincidencia"
    return pd.DataFrame(filas).sort_values(orden, ascending=False).head(n).reset_index(drop=True)


def grafico_etiquetas_juntas(veces, coincidencia, en_porcentaje=False):
    """Mapa de calor etiqueta × etiqueta. Es simétrico: la casilla (A, B) es igual que la (B, A)."""
    matriz = coincidencia if en_porcentaje else veces
    largo = matriz.rename_axis("fila").reset_index().melt(id_vars="fila", var_name="columna", value_name="valor")
    largo["veces"] = veces.values.flatten(order="F")      # mismo orden que melt (columna a columna)
    largo["pct"] = coincidencia.values.flatten(order="F")
    largo = largo[largo["veces"] > 0]                    # casillas a cero, en blanco
    orden = list(veces.index)
    titulo = "% de coincidencia" if en_porcentaje else "Veces juntas"
    return (
        alt.Chart(largo)
        .mark_rect()
        .encode(
            x=alt.X("columna:N", sort=orden, title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("fila:N", sort=orden, title=None),
            # Escala de raíz cuadrada (sqrt): si no, unas pocas parejas muy frecuentes dejarían el resto sin color
            # Escala «inferno» invertida: amarillo claro = pocas veces, casi negro = muchas.
            # (Para probar el sentido original, negro = pocas, cambiar reverse=True por reverse=False.)
            color=alt.Color("valor:Q", title=titulo,
                            scale=alt.Scale(scheme="inferno", reverse=True, type="sqrt")),
            tooltip=[alt.Tooltip("fila:N", title="Etiqueta A"),
                     alt.Tooltip("columna:N", title="Etiqueta B"),
                     alt.Tooltip("veces:Q", title="Veces juntas", format=","),
                     alt.Tooltip("pct:Q", title="% de coincidencia", format=".1f")],
        )
        .properties(height=max(250, 20 * len(orden)))
    )


# ============================================================================= 4. Concentración del trabajo
def concentracion_trabajo(tabla, n_grupos=10):
    """Prepara los datos de la gráfica de concentración del trabajo.

    1. Ordena a los anotadores de más a menos anotaciones (cuentan todas, también las «no claras»).
    2. Los reparte en n_grupos grupos de tamaño parecido (con 81 anotadores: uno de 9 y nueve de 8).
    3. Calcula qué porcentaje de todas las anotaciones hizo cada grupo.
    Si hay menos anotadores que grupos, cada anotador es un grupo.

    Devuelve una tabla con una fila por grupo y las columnas «grupo» (p. ej. «1.º–9.º»),
    «personas», «anotaciones», «% anotaciones» y «anotadores» (sus identificadores).
    """
    por_anotador = tabla.groupby("anotador").size().sort_values(ascending=False)
    n_grupos = min(n_grupos, len(por_anotador))
    total = por_anotador.sum()
    filas = []
    for posiciones in np.array_split(np.arange(len(por_anotador)), n_grupos):
        primero, ultimo = posiciones[0] + 1, posiciones[-1] + 1       # puestos en el ranking (desde 1)
        grupo = por_anotador.iloc[posiciones]
        filas.append({
            "grupo": f"{primero}.º" if primero == ultimo else f"{primero}.º–{ultimo}.º",
            "personas": len(grupo),
            "anotaciones": int(grupo.sum()),
            "% anotaciones": grupo.sum() / total * 100,
            "anotadores": ", ".join(map(str, grupo.index)),
        })
    return pd.DataFrame(filas)


def grafico_concentracion(datos):
    """Barras verticales: una por grupo, del más activo al menos activo. La línea discontinua marca
    el porcentaje que haría cada grupo si todos los anotadores hubieran anotado lo mismo."""
    reparto_igual = 100 / len(datos)
    barras = (
        alt.Chart(datos)
        .mark_bar(color=PALETA[0])
        .encode(
            x=alt.X("grupo:N", sort=list(datos["grupo"]), axis=alt.Axis(labelAngle=-45),
                    title="Grupo de anotadores (puesto en el ranking, del más activo al menos activo)"),
            y=alt.Y("% anotaciones:Q", title="% de todas las anotaciones"),
            tooltip=[alt.Tooltip("grupo:N", title="Puestos"),
                     alt.Tooltip("personas:Q", title="Personas en el grupo"),
                     alt.Tooltip("anotaciones:Q", title="Anotaciones del grupo", format=","),
                     alt.Tooltip("% anotaciones:Q", title="% de todas las anotaciones", format=".1f"),
                     alt.Tooltip("anotadores:N", title="Anotadores")],
        )
    )
    referencia = pd.DataFrame({"valor": [reparto_igual],
                               "texto": [f"Reparto igualitario: {reparto_igual:.0f} % por grupo"]})
    linea = (alt.Chart(referencia)
             .mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="#666666")
             .encode(y="valor:Q", tooltip=[alt.Tooltip("texto:N", title="Referencia")]))
    texto = (alt.Chart(referencia)
             .mark_text(align="left", dy=-6, color="#666666", fontSize=11)
             .encode(y="valor:Q", x=alt.value(4), text="texto:N"))      # 4 píxeles desde la izquierda
    return (barras + linea + texto).properties(height=320)


# ============================================================================= Alfa de Krippendorff por etiqueta
def grafico_alfa_por_etiqueta(tabla_alfas):
    """Barras horizontales: el alfa de cada etiqueta, de mayor a menor, con dos líneas
    discontinuas en los umbrales de Krippendorff (0,667 y 0,800).
    Las etiquetas con alfa no calculable (None) no se dibujan."""
    datos = tabla_alfas.dropna(subset=["alfa"]).sort_values("alfa", ascending=False)
    barras = (
        alt.Chart(datos)
        .mark_bar(color=PALETA[0])
        .encode(
            x=alt.X("alfa:Q", title="Alfa de Krippendorff (nominal, etiqueta presente / ausente)"),
            y=alt.Y("etiqueta:N", sort=list(datos["etiqueta"]), title="Etiqueta"),
            tooltip=[alt.Tooltip("etiqueta:N", title="Etiqueta"),
                     alt.Tooltip("alfa:Q", title="Alfa", format=".3f"),
                     alt.Tooltip("veces marcada:Q", title="Veces marcada", format=",")],
        )
    )
    umbrales = pd.DataFrame({"valor": [0.667, 0.800],
                             "texto": ["0,667: conclusiones provisionales", "0,800: fiabilidad aceptable"]})
    lineas = (alt.Chart(umbrales)
              .mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="#666666")
              .encode(x="valor:Q", tooltip=[alt.Tooltip("texto:N", title="Umbral")]))
    return (barras + lineas).properties(height=max(200, 18 * len(datos)))
