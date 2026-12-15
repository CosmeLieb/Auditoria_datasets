"""Página principal del auditor (versión 4). Las secciones se ejecutan de arriba abajo:
1. Carga de los datos  ->  2. Visualizaciones  ->  3. Alfa de Krippendorff  ->  4. Indicadores y alertas
->  5. Asesor con IA
"""
import pandas as pd
import streamlit as st

from alfa import calcular_alfas, interpretar
from asesor import MODELO_POR_DEFECTO, cargar_fragmentos, construir_prompt, consultar_gemini, recuperar
from auditoria import calcular_indicadores, cargar_guias, evaluar_reglas, indicadores_no_claras
from graficas import (MAX_ETIQUETAS_APILADAS, anotaciones_por_anotador, concentracion_trabajo,
                      grafico_alfa_por_etiqueta, grafico_anotaciones_por_anotador, grafico_concentracion,
                      grafico_etiquetas_juntas, grafico_multietiqueta, grafico_no_claras,
                      etiquetas_juntas, multietiqueta_por_anotador, no_claras_por_anotador,
                      parejas_mas_frecuentes)
from ingesta_ui import asistente_ingesta

st.set_page_config(page_title="Auditor de etiquetado (prototipo)", layout="wide")
st.title("Auditor de calidad del etiquetado manual")
st.caption("Prototipo experimental de un TFM. Los umbrales y las guías son provisionales.")

# ---------------------------------------------------------------- 1. Carga de los datos
resultado_carga = asistente_ingesta()
if resultado_carga is None:
    st.stop()                    # hasta que los datos no estén listos, no se muestra nada más

tabla, etiquetas = resultado_carga.tabla, resultado_carga.etiquetas

excluir = False
if resultado_carga.tiene_no_clara:
    excluir = st.checkbox("Excluir de los indicadores las anotaciones marcadas como «no claras»", value=True,
                          help="Esas anotaciones no aportan ninguna etiqueta. Si se excluyen, un ítem con una "
                               "anotación válida y otra «no clara» cuenta como ítem con una sola anotación. "
                               "No afecta a las gráficas de anotaciones por anotador.")


@st.cache_data(show_spinner="Calculando indicadores…")
def calcular(tabla, etiquetas, excluir):
    return calcular_indicadores(tabla, list(etiquetas), excluir)


ind, freq = calcular(tabla, tuple(etiquetas), excluir)
ind_no_claras = indicadores_no_claras(tabla)      # {} si el dataset no tiene la columna «no clara»
ind = {**ind, **ind_no_claras}                    # se añaden a los demás (aún sin regla)

# ---------------------------------------------------------------- 2. Visualizaciones
st.header("2. Visualizaciones")

# 2.1 Distribución de etiquetas
st.subheader("Distribución de etiquetas")
if freq is None:
    st.warning("No quedan anotaciones válidas para calcular la distribución.")
else:
    st.caption("Proporción de anotaciones que marcan cada etiqueta (una anotación puede marcar varias).")
    st.bar_chart(freq.rename("proporción de anotaciones"))

# 2.2 Anotaciones por anotador
st.subheader("Anotaciones por anotador")
st.caption("Cuenta todas las anotaciones, también las «no claras» (la casilla de arriba solo afecta a los "
           "indicadores). Cada anotación se cuenta una sola vez, aunque marque varias etiquetas.")
desglose, total, apilada = anotaciones_por_anotador(tabla, etiquetas)
if apilada:
    st.caption("Cada barra es un anotador. Cada color de etiqueta reúne las anotaciones que marcan SOLO esa "
               "etiqueta; las que marcan dos o más van a «(varias etiquetas)» (su detalle, en la gráfica "
               "siguiente).")
else:
    st.caption(f"Hay {len(etiquetas)} etiquetas (más de {MAX_ETIQUETAS_APILADAS}), así que no se desglosa "
               "por etiqueta: cada barra es el número de anotaciones de un anotador.")


def elegir_cuantos(n_total, texto, clave):
    """Con muchos anotadores la gráfica sería muy alta: se deja elegir cuántos mostrar."""
    if n_total <= 30:
        return n_total
    return st.slider(texto, 10, n_total, 30, key=clave)


top = total.index[:elegir_cuantos(len(total), "Anotadores que se muestran (los que más anotaciones tienen)",
                                  "n_anotaciones")]
st.altair_chart(grafico_anotaciones_por_anotador(desglose.loc[top], total.loc[top], apilada))
with st.expander("Ver los datos en tabla"):
    st.dataframe(desglose.assign(**{"total anotaciones": total}))

# 2.2 bis Concentración del trabajo
st.subheader("Concentración del trabajo")
grupos = concentracion_trabajo(tabla)
st.caption(f"Los anotadores se ordenan de más a menos anotaciones y se reparten en {len(grupos)} grupos de "
           "tamaño parecido. Cada barra es la parte de todas las anotaciones que hizo ese grupo; la línea "
           "discontinua es lo que haría cada grupo si todos hubieran anotado lo mismo. Cuanto más alta es la "
           "primera barra y más bajas las últimas, más concentrado está el trabajo en pocas personas. "
           "Cuentan todas las anotaciones, también las «no claras».")
st.altair_chart(grafico_concentracion(grupos))
with st.expander("Ver los datos en tabla"):
    st.dataframe(grupos.round({"% anotaciones": 1}), hide_index=True)

# 2.3 Multietiqueta por anotador (solo si el dataset tiene anotaciones con varias etiquetas)
matriz, resumen = multietiqueta_por_anotador(tabla, etiquetas)
if matriz is not None:
    st.subheader("Anotaciones multietiqueta por anotador")
    con_multi = int((resumen["multietiqueta"] > 0).sum())
    st.caption(f"{con_multi} de {len(resumen)} anotadores han hecho al menos una anotación con dos o más "
               "etiquetas. Cada fila es uno de ellos (de más a menos anotaciones multietiqueta) y cada "
               "columna, una etiqueta. El color indica en cuántas de sus anotaciones multietiqueta aparece "
               "esa etiqueta. Una anotación con «joy» y «love» cuenta en las dos columnas. "
               "Las celdas en blanco valen cero.")
    medida = st.radio("Mostrar", ["Número de anotaciones", "% de las anotaciones multietiqueta del anotador"],
                      horizontal=True, key="medida_multi", help="El porcentaje permite comparar anotadores que han hecho "
                                            "muchas anotaciones con otros que han hecho pocas.")
    filas = matriz.index[:elegir_cuantos(len(matriz), "Anotadores que se muestran (los que más "
                                         "anotaciones multietiqueta tienen)", "n_multietiqueta")]
    st.altair_chart(grafico_multietiqueta(matriz.loc[filas], resumen, en_porcentaje=medida.startswith("%")))
    with st.expander("Ver los datos en tabla"):
        st.dataframe(resumen.round({"% multietiqueta": 1}).join(matriz))

# 2.4 Anotaciones «no claras» por anotador (solo si existe la columna y alguien la ha marcado)
datos_nc = no_claras_por_anotador(tabla)
if datos_nc is not None:
    st.subheader("Anotaciones «no claras» por anotador")
    # Cifras resumen (indicadores sin regla: no hay umbrales en la literatura)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Anotaciones «no claras»", f"{ind_no_claras['pct_anotaciones_no_claras']:.2f} %",
              help="Porcentaje de todas las anotaciones marcadas como «no claras».")
    c2.metric("Ítems con alguna «no clara»", f"{ind_no_claras['pct_items_con_alguna_no_clara']:.2f} %",
              help="Ítems en los que al menos un anotador marcó «no clara».")
    c3.metric("Ítems «no claros» por mayoría", f"{ind_no_claras['pct_items_no_claros_por_mayoria']:.2f} %",
              help="Ítems en los que más de la mitad de sus anotaciones son «no claras». "
                   "Un ítem con una sola anotación, y «no clara», cuenta.")
    c4.metric("Marcas del 10 % de anotadores", f"{ind_no_claras['pct_no_claras_del_10pct_anotadores']:.1f} %",
              help="Parte de todas las marcas «no claras» que aportan el 10 % de anotadores que más marcan.")

    con_marca = datos_nc[datos_nc["no claras"] > 0]
    st.caption(f"Cada barra es el porcentaje de las anotaciones de un anotador marcadas como «no claras». "
               f"Pasa el ratón por encima para ver cuántas anotaciones ha hecho en total y cuántas son "
               f"«no claras». La línea discontinua es la tasa global. "
               f"{ind_no_claras['n_anotadores_sin_no_claras']} anotadores no tienen ninguna marca y no aparecen.")
    filas_nc = con_marca.index[:elegir_cuantos(len(con_marca), "Anotadores que se muestran (los de mayor "
                                               "porcentaje)", "n_no_claras")]
    st.altair_chart(grafico_no_claras(con_marca.loc[filas_nc], ind_no_claras["pct_anotaciones_no_claras"]))
    with st.expander("Ver los datos en tabla"):
        st.dataframe(datos_nc.round({"% no claras": 2}))

# 2.5 Etiquetas que aparecen juntas (solo si hay anotaciones multietiqueta)
veces, coincidencia = etiquetas_juntas(tabla, etiquetas)
if veces is not None:
    st.subheader("Etiquetas que aparecen juntas")
    st.caption("Cada casilla cruza dos etiquetas: cuanto más oscura, más a menudo se marcan las dos en la misma "
               "anotación. El mapa es simétrico (la casilla A-B es igual que la B-A). Las casillas en blanco "
               "valen cero. Las anotaciones «no claras» no se usan.")
    medida_j = st.radio("Mostrar", ["Veces juntas", "% de coincidencia"], horizontal=True, key="medida_juntas",
                        help="% de coincidencia: de las anotaciones que marcan A o B, qué porcentaje marca "
                             "las dos. Sirve para comparar parejas de etiquetas frecuentes con parejas de "
                             "etiquetas poco usadas.")
    en_pct = medida_j.startswith("%")
    sin_pareja = [e for e in etiquetas if e not in veces.index]
    if sin_pareja:
        st.caption("Etiquetas que nunca aparecen junto a otra (no se muestran): " + ", ".join(sin_pareja))
    st.altair_chart(grafico_etiquetas_juntas(veces, coincidencia, en_porcentaje=en_pct))
    st.caption("Las 10 parejas más frecuentes según la medida elegida:")
    st.dataframe(parejas_mas_frecuentes(veces, coincidencia, por="pct" if en_pct else "veces"), hide_index=True)

# ---------------------------------------------------------------- 3. Alfa de Krippendorff
st.header("3. Acuerdo entre anotadores: alfa de Krippendorff")
st.caption("Calculado con las librerías krippendorff y NLTK. Escala nominal.")


@st.cache_data(show_spinner="Calculando el alfa de Krippendorff…")
def calcular_alfa(tabla, etiquetas, forzar):
    return calcular_alfas(tabla, list(etiquetas), forzar_una_etiqueta=forzar)


def texto_alfa(valor):
    """0.2134 -> «0,213»; None -> «—»."""
    return "—" if valor is None else f"{valor:.3f}".replace(".", ",")


def num(n):
    """12345 -> «12.345» (separador de miles español)."""
    return f"{n:,}".replace(",", ".")


res_alfa = calcular_alfa(tabla, tuple(etiquetas), False)

# Si los datos son multietiqueta, se puede forzar el caso de una sola etiqueta
if res_alfa["multietiqueta"]:
    n_varias = int((tabla[etiquetas].sum(axis=1) >= 2).sum())
    pct_varias = f"{n_varias / len(tabla) * 100:.1f}".replace(".", ",")
    st.info(f"Datos detectados: **multietiqueta** ({num(n_varias)} anotaciones con dos o más etiquetas, "
            f"el {pct_varias} % del total).")
    if st.checkbox("Tratar los datos como «una etiqueta por anotación» (se apartan las anotaciones con varias)",
                   help="Útil si el dataset es de una sola etiqueta y las filas con varias son errores."):
        res_alfa = calcular_alfa(tabla, tuple(etiquetas), True)
else:
    st.info("Datos detectados: **una etiqueta por anotación**.")

# Qué datos han entrado en el cálculo
inf = res_alfa["informe"]
c1, c2, c3 = st.columns(3)
c1.metric("Ítems usados", num(inf["items_usados"]),
          help="Ítems con al menos 2 anotaciones válidas.")
c2.metric("Anotaciones usadas", num(inf["anotaciones_usadas"]))
c3.metric("Ítems apartados (una sola anotación)", num(inf["items_una_sola_anotacion"]))
apartadas = [f"{num(inf.get('no_claras', 0))} «no claras»", f"{num(inf['sin_etiqueta'])} sin ninguna etiqueta"]
if "con_varias_apartadas" in inf:
    apartadas.append(f"{num(inf['con_varias_apartadas'])} con varias etiquetas")
st.caption("Anotaciones apartadas antes del cálculo: " + ", ".join(apartadas)
           + ". El alfa solo describe los ítems con dos o más anotaciones.")

if inf["items_usados"] == 0:
    st.warning("No hay ítems con dos o más anotaciones válidas: el alfa no se puede calcular.")
elif not res_alfa["multietiqueta"]:
    st.metric("Alfa de Krippendorff (nominal)", texto_alfa(res_alfa["nominal"]))
    st.write(interpretar(res_alfa["nominal"]))
    ind["alfa_nominal"] = res_alfa["nominal"]
else:
    # Opción B: un alfa global con tres distancias entre conjuntos
    st.subheader("Alfa global con distancias entre conjuntos")
    conj = res_alfa["conjuntos"]
    st.dataframe(pd.DataFrame([{"Distancia": d, "Alfa": texto_alfa(v), "Lectura orientativa": interpretar(v)}
                               for d, v in conj.items()]), hide_index=True)
    st.caption("Los tres valores no se comparan entre sí como si fueran la misma medida: cada distancia "
               "entiende el desacuerdo de una forma. Indica siempre la distancia junto al valor. "
               "Los umbrales de Krippendorff se propusieron para el caso clásico: aquí son solo orientativos.")
    for d, v in conj.items():
        ind[f"alfa_{d.lower()}"] = v
    with st.expander("¿Qué mide cada distancia?"):
        st.markdown("""
Las tres van de **0** (las dos anotaciones son idénticas) a **1** (diferencia máxima).

- **Hamming**: proporción de etiquetas en las que los dos anotadores difieren, sobre el total de etiquetas.
  Cuenta como acuerdo tanto marcar los dos una etiqueta como no marcarla ninguno. Es el resumen global
  de los alfas por etiqueta de abajo.
- **Jaccard**: 1 − (etiquetas compartidas ÷ etiquetas distintas entre los dos). Solo mira lo que sí se marca.
- **MASI** (Passonneau, 2006): Jaccard multiplicado por un peso según la relación entre los conjuntos
  (iguales, uno dentro del otro, solapamiento parcial, nada en común). Castiga menos tener una etiqueta
  de más que tener etiquetas distintas. Es la más usada en anotación de emociones.

**Lectura del alfa** (Krippendorff): 1 = acuerdo perfecto; 0 = acuerdo como el del azar;
negativo = desacuerdo sistemático. ≥ 0,800 fiabilidad aceptable; 0,667–0,800 solo conclusiones provisionales.
""")

    # Opción A: un alfa por etiqueta
    st.subheader("Alfa por etiqueta")
    st.caption("Para cada etiqueta: ¿coinciden los anotadores en si está presente o no? "
               "Las líneas discontinuas marcan 0,667 y 0,800.")
    por_et = res_alfa["por_etiqueta"]
    st.altair_chart(grafico_alfa_por_etiqueta(por_et))
    no_calc = por_et.loc[por_et["alfa"].isna(), "etiqueta"].tolist()
    if no_calc:
        st.caption("No calculable (sin variación en los ítems usados): " + ", ".join(no_calc))
    with st.expander("Ver los datos en tabla"):
        st.dataframe(por_et.assign(lectura=por_et["alfa"].map(lambda v: interpretar(None if pd.isna(v) else v)))
                     .round({"alfa": 3}), hide_index=True)

# ---------------------------------------------------------------- 3. Indicadores y alertas
st.header("4. Indicadores y alertas")
guias = cargar_guias()
st.caption(guias["_aviso"])
resultado = pd.DataFrame(evaluar_reglas(ind, guias["reglas"]))
st.dataframe(resultado[["id", "indicador", "valor", "operador", "umbral", "estado", "gravedad"]], hide_index=True)

# Indicadores calculados que todavía no tienen una regla asociada
sin_regla = {k: v for k, v in ind.items() if k not in set(resultado["indicador"])}
if sin_regla:
    st.caption("Otros indicadores (sin regla): " +
               ", ".join(f"{k} = {'—' if v is None else round(v, 2)}" for k, v in sin_regla.items()))

for _, r in resultado[resultado["estado"] == "alerta"].iterrows():
    with st.expander(f"{r['id']} · {r['mensaje']}"):
        st.write(f"**Recomendación:** {r['recomendacion']}")
        st.write(f"**Fuente:** {r['fuente']}" + ("" if r["verificada"] else "  _(sin verificar)_"))

# ---------------------------------------------------------------- 4. Asesor con IA
st.header("5. Recomendaciones con IA")
alertas = [r.to_dict() for _, r in resultado[resultado["estado"] == "alerta"].iterrows()]
fragmentos = recuperar(alertas, cargar_fragmentos())
with st.expander("Fragmentos de las guías que se enviarán al modelo"):
    for f in fragmentos:
        st.markdown(f"**[{f['id']}]** {f['fuente']}  \n{f['texto']}")
st.caption("Solo se envían los indicadores agregados y los fragmentos de las guías; no se envían los datos.")

if "GEMINI_API_KEY" not in st.secrets:
    st.info("Falta la clave de Gemini en los 'Secrets' de la app. Las reglas anteriores funcionan sin ella.")
elif not alertas:
    st.success("No hay alertas activas, no hace falta pedir recomendaciones.")
elif st.button("Generar recomendaciones"):
    prompt = construir_prompt(ind, alertas, fragmentos)
    with st.spinner("Consultando al modelo…"):
        texto, error = consultar_gemini(prompt, st.secrets["GEMINI_API_KEY"],
                                        st.secrets.get("GEMINI_MODEL", MODELO_POR_DEFECTO))
    if error:
        st.error(f"No se pudo obtener respuesta: {error}")
    else:
        st.markdown(texto)
    with st.expander("Ver el prompt enviado"):
        st.code(prompt)
