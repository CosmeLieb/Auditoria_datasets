"""Página principal del auditor (versión 4). Las secciones se ejecutan de arriba abajo:
1. Carga de los datos  ->  2. Distribución de etiquetas  ->  3. Indicadores y alertas  ->  4. Asesor con IA
"""
import pandas as pd
import streamlit as st

from asesor import MODELO_POR_DEFECTO, cargar_fragmentos, construir_prompt, consultar_gemini, recuperar
from auditoria import calcular_indicadores, cargar_guias, evaluar_reglas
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
                               "anotación válida y otra «no clara» cuenta como ítem con una sola anotación.")


@st.cache_data(show_spinner="Calculando indicadores…")
def calcular(tabla, etiquetas, excluir):
    return calcular_indicadores(tabla, list(etiquetas), excluir)


ind, freq = calcular(tabla, tuple(etiquetas), excluir)

# ---------------------------------------------------------------- 2. Distribución de etiquetas
st.header("2. Distribución de etiquetas")
if freq is None:
    st.warning("No quedan anotaciones válidas para calcular la distribución.")
else:
    st.caption("Proporción de anotaciones que marcan cada etiqueta (una anotación puede marcar varias).")
    st.bar_chart(freq.rename("proporción de anotaciones"))

# ---------------------------------------------------------------- 3. Indicadores y alertas
st.header("3. Indicadores y alertas")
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
st.header("4. Recomendaciones con IA")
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
