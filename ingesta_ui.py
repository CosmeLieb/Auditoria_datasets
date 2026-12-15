"""Asistente de carga (versión 4): solo CSV, una fila por anotación.

El usuario sube el CSV y, con unos selectores, indica qué columna es cada cosa.
Toda la comprobación de los datos la hace carga_csv.py.
"""
import streamlit as st

from carga_csv import ErrorCarga, leer_csv, preparar_tabla, preparar_tabla_una_columna, sugerir_columnas

FORMATO = """**Formato que se acepta**
- Archivo **CSV** separado por **comas** y en **UTF-8**.
- **Una fila por anotación** (un anotador etiquetando un ítem).
- Una columna con el identificador del **ítem** y otra con el del **anotador**.
- Las etiquetas, de una de estas dos formas:
    - **una columna por etiqueta**, con valores **0 o 1** (admite varias etiquetas por anotación);
    - **una sola columna** con la etiqueta de cada anotación (una etiqueta por anotación).
- **Tipo de datos aceptado:** solo **categorías sin orden** (escala nominal), por ejemplo emociones o
  «positivo / negativo / neutro». De momento no se aceptan escalas ordenadas (1–5, bajo/medio/alto)
  ni valores numéricos continuos.
- *Opcional:* una columna que indique si la anotación se marcó como **no clara** (True/False, 1/0 o sí/no).
- Las demás columnas (texto, autor, fecha…) se ignoran."""


@st.cache_data(show_spinner="Leyendo el archivo…")
def _leer(contenido):
    # Se guarda en caché: Streamlit vuelve a ejecutar la página con cada clic y así no se relee el archivo.
    return leer_csv(contenido)


def _indice(opciones, sugerida):
    """Posición de la opción sugerida dentro de la lista (0 si no está)."""
    return opciones.index(sugerida) if sugerida in opciones else 0


def asistente_ingesta(ruta_muestra="ejemplos/goemotions_muestra.csv"):
    """Devuelve un Resultado (ver carga_csv.py) o None si el usuario aún no ha terminado."""
    st.header("1. Carga de los datos")
    with st.expander("¿Qué formato debe tener el archivo?"):
        st.markdown(FORMATO)

    # ---- Paso A: elegir el archivo
    archivo = st.file_uploader("Archivo CSV con las anotaciones", type=["csv"])
    usar_muestra = st.checkbox("Usar la muestra incluida (GoEmotions)", value=archivo is None)
    if usar_muestra:
        with open(ruta_muestra, "rb") as f:
            contenido, nombre = f.read(), "goemotions_muestra.csv"
    elif archivo is not None:
        contenido, nombre = archivo.getvalue(), archivo.name
    else:
        st.info("Sube un archivo CSV o marca la muestra para empezar.")
        return None

    try:
        df = _leer(contenido)
    except ErrorCarga as e:
        st.error(str(e))
        return None
    st.caption(f"Vista previa de «{nombre}» ({len(df):,} filas, {df.shape[1]} columnas):")
    st.dataframe(df.head(5))

    # ---- Paso B: indicar qué es cada columna
    sug = sugerir_columnas(df)
    cols = list(df.columns)
    st.subheader("¿Qué contiene cada columna?")
    st.caption("Se proponen opciones a partir de los nombres y los valores de las columnas. Revísalas.")

    c1, c2, c3 = st.columns(3)
    col_item = c1.selectbox("Columna que identifica cada **ítem**", cols, index=_indice(cols, sug["item"]))
    resto = [c for c in cols if c != col_item]
    col_anot = c2.selectbox("Columna que identifica al **anotador**", resto, index=_indice(resto, sug["anotador"]))

    # «no clara» es opcional: la primera opción (None) significa «el dataset no tiene esa columna»
    opciones_nc = [None] + [c for c in resto if c != col_anot]
    col_no_clara = c3.selectbox("Columna de anotaciones **no claras** (opcional)", opciones_nc,
                                index=_indice(opciones_nc, sug["no_clara"]),
                                format_func=lambda c: "(el dataset no la tiene)" if c is None else c,
                                help="Marca las anotaciones que el anotador no pudo etiquetar por ambigüedad "
                                     "u otro problema. Se guarda aparte; no se trata como una etiqueta.")

    usadas = {col_item, col_anot, col_no_clara}
    disponibles = [c for c in cols if c not in usadas]

    # ¿Cómo están escritas las etiquetas?
    estructura = st.radio("¿Cómo están las etiquetas en el archivo?",
                          ["Una columna por etiqueta (0/1)", "Una sola columna con la etiqueta"],
                          index=0 if sug["etiquetas"] else 1, horizontal=True)
    una_columna = estructura.startswith("Una sola")
    if una_columna:
        col_etiqueta = st.selectbox("Columna con la **etiqueta** de cada anotación", disponibles)
        etiquetas = [col_etiqueta]
        st.caption("Escala: nominal (categorías sin orden). Cada valor distinto de la columna es una etiqueta.")
    else:
        etiquetas = st.multiselect("Columnas de **etiquetas** (0/1)", disponibles,
                                   default=[c for c in sug["etiquetas"] if c in disponibles])

    # ---- Paso C: comprobar y preparar la tabla
    # La «firma» recoge el archivo y las elecciones. Si cambian, hay que volver a pulsar el botón.
    firma = (nombre, len(contenido), col_item, col_anot, col_no_clara, una_columna, tuple(etiquetas))
    if st.button("Comprobar y preparar los datos", type="primary"):
        try:
            if una_columna:
                tabla = preparar_tabla_una_columna(df, col_item, col_anot, etiquetas[0], col_no_clara)
            else:
                tabla = preparar_tabla(df, col_item, col_anot, etiquetas, col_no_clara)
            st.session_state["ingesta"] = (firma, tabla)
        except ErrorCarga as e:
            st.session_state.pop("ingesta", None)
            st.error(str(e))
            return None

    guardado = st.session_state.get("ingesta")
    if not guardado or guardado[0] != firma:
        st.info("Revisa los selectores y pulsa «Comprobar y preparar los datos». "
                "Si cambias algo después, púlsalo de nuevo.")
        return None

    resultado = guardado[1]
    st.success("Los datos cumplen el formato.")
    cifras = list(resultado.resumen.items())
    for fila in range(0, len(cifras), 3):                 # tres cifras por fila
        columnas = st.columns(3)
        for col, (k, v) in zip(columnas, cifras[fila:fila + 3]):
            col.metric(k, f"{v:,}".replace(",", "."))
    return resultado
