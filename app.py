import pandas as pd
import streamlit as st

from asesor import MODELO_POR_DEFECTO, cargar_fragmentos, construir_prompt, consultar_gemini, recuperar

from auditoria import calcular_indicadores, cargar_guias, evaluar_reglas
from grafica import heatmap_kappa

st.set_page_config(page_title="Auditor de etiquetado (prototipo)", layout="wide")
st.title("Auditor de calidad del etiquetado manual")
st.caption("Prototipo experimental de un TFM. Los umbrales y las guías son provisionales.")

# ---------------------------------------------------------------- 1. Entrada
st.sidebar.header("1. Datos")
archivo = st.sidebar.file_uploader("CSV con anotaciones individuales", type="csv")
usar_muestra = st.sidebar.checkbox("Usar la muestra incluida (GoEmotions)", value=archivo is None)


@st.cache_data(show_spinner="Leyendo datos…")
def leer(origen):
    return pd.read_csv(origen)


if archivo is not None and not usar_muestra:
    df = leer(archivo)
elif usar_muestra:
    df = leer("ejemplos/goemotions_muestra.csv")
else:
    st.info("Sube un CSV o marca la muestra para empezar.")
    st.stop()

# ---------------------------------------------------------------- 2. Mapeo de columnas
st.sidebar.header("2. Qué es cada columna")
cols = list(df.columns)
col_item = st.sidebar.selectbox("Identificador del ítem", cols, index=cols.index("id") if "id" in cols else 0)
col_anot = st.sidebar.selectbox("Identificador del anotador", cols,
                                index=cols.index("rater_id") if "rater_id" in cols else 0)
binarias = [c for c in cols if c not in (col_item, col_anot) and set(df[c].dropna().unique()) <= {0, 1}]
etiquetas = st.sidebar.multiselect("Columnas de etiquetas (0/1)", binarias, default=binarias)

st.sidebar.header("3. Parámetros")
min_comp = st.sidebar.slider("Mínimo de ítems compartidos por pareja", 10, 100, 30)
max_anot = st.sidebar.slider("Máx. anotadores en el mapa de calor", 10, 60, 30)

if len(etiquetas) < 2:
    st.warning("Selecciona al menos dos columnas de etiquetas.")
    st.stop()


@st.cache_data(show_spinner="Calculando indicadores…")
def calcular(df, col_item, col_anot, etiquetas, min_comp, max_anot):
    return calcular_indicadores(df, col_item, col_anot, list(etiquetas), min_comp, max_anot)


ind, K, N, freq = calcular(df, col_item, col_anot, tuple(etiquetas), min_comp, max_anot)

# ---------------------------------------------------------------- 3. Gráficas
st.subheader("Datos")
c1, c2, c3 = st.columns(3)
c1.metric("Filas (anotaciones)", f"{len(df):,}")
c2.metric("Ítems", f"{df[col_item].nunique():,}")
c3.metric("Anotadores", f"{df[col_anot].nunique():,}")

st.subheader("Distribución de etiquetas")
st.bar_chart(freq.rename("proporción de anotaciones"))

st.subheader("Acuerdo entre anotadores (κ de Cohen por pares, media entre etiquetas)")
st.pyplot(heatmap_kappa(K, N, min_compartidos=min_comp))

# ---------------------------------------------------------------- 4. Alertas y recomendaciones
st.subheader("Indicadores y alertas")
guias = cargar_guias()
st.caption(guias["_aviso"])
resultado = pd.DataFrame(evaluar_reglas(ind, guias["reglas"]))
resumen = resultado[["id", "indicador", "valor", "operador", "umbral", "estado", "gravedad"]]
st.dataframe(resumen, use_container_width=True, hide_index=True)

for _, r in resultado[resultado["estado"] == "alerta"].iterrows():
    with st.expander(f"{r['id']} · {r['mensaje']}"):
        st.write(f"**Recomendación:** {r['recomendacion']}")
        st.write(f"**Fuente:** {r['fuente']}" + ("" if r["verificada"] else "  _(sin verificar)_"))

# ---------------------------------------------------------------- 5. Asesor con IA
st.subheader("Recomendaciones con IA")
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
