"""Asistente de carga: hace al usuario las preguntas necesarias antes de analizar el dataset."""
import streamlit as st

from normalizacion import (ESTRUCTURAS, ErrorNormalizacion, Informe, OpcionesEstructura, OpcionesLectura,
                           detectar_formato, leer_archivo, listar_hojas, normalizar, sugerir_columnas)

SEPARADORES = {"Detectar automáticamente": "auto", "Coma  ,": ",", "Punto y coma  ;": ";",
               "Tabulador": "\t", "Barra vertical  |": "|"}
CODIFICACIONES = {"Detectar automáticamente": "auto", "UTF-8": "utf-8", "Latin-1 (ISO-8859-1)": "latin-1"}
DUPLICADOS = {"Conservar la primera anotación": "primera", "Conservar la última": "ultima",
              "Eliminar todas las anotaciones de ese par": "eliminar_todas"}


@st.cache_data(show_spinner="Leyendo el archivo…")
def _leer(contenido, nombre, formato, separador, codificacion, hoja, fila_cabecera, clave_json, registro_anidado):
    informe = Informe()
    op = OpcionesLectura(formato, separador, codificacion, hoja or None, fila_cabecera, clave_json, registro_anidado)
    return leer_archivo(contenido, nombre, op, informe), informe


def mostrar_informe(informe):
    for a in informe.avisos:
        st.warning(a)
    for n in informe.no_calculables:
        st.info("No se podrá calcular: " + n)
    with st.expander("Qué se ha hecho con los datos (informe de preprocesado)"):
        for p in informe.pasos:
            st.write("• " + p)
    if informe.resumen:
        cols = st.columns(min(len(informe.resumen), 4))
        for i, (k, v) in enumerate(informe.resumen.items()):
            cols[i % len(cols)].metric(k, f"{v:,.1f}" if isinstance(v, float) else f"{v:,}")


def _elegir(etiqueta, opciones, sugerida=None, permitir_ninguna=False):
    lista = ([None] if permitir_ninguna else []) + list(opciones)
    idx = lista.index(sugerida) if sugerida in lista else 0
    return st.selectbox(etiqueta, lista, index=idx, format_func=lambda x: "(ninguna)" if x is None else x)


def asistente_ingesta(ruta_muestra="ejemplos/goemotions_muestra.csv"):
    """Devuelve un Resultado ya normalizado, o None si el usuario aún no ha terminado."""
    st.header("1. Carga y normalización de los datos")
    archivo = st.file_uploader("Archivo con las anotaciones (CSV, XLSX o JSON)",
                               type=["csv", "tsv", "txt", "xlsx", "json", "jsonl"])
    usar_muestra = st.checkbox("Usar la muestra incluida (GoEmotions)", value=archivo is None)
    if archivo is not None and not usar_muestra:
        contenido, nombre = archivo.getvalue(), archivo.name
    elif usar_muestra:
        with open(ruta_muestra, "rb") as f:
            contenido, nombre = f.read(), "goemotions_muestra.csv"
    else:
        st.info("Sube un archivo o marca la muestra para empezar.")
        return None

    try:
        formato = detectar_formato(nombre)
    except ErrorNormalizacion as e:
        st.error(str(e))
        return None

    # ---- A. Cómo está guardado el archivo
    with st.expander("A. ¿Cómo está guardado el archivo?", expanded=True):
        separador, codificacion, hoja, fila, clave, anidado = "auto", "auto", None, 1, "", ""
        if formato == "csv":
            separador = SEPARADORES[st.selectbox("Separador de columnas", list(SEPARADORES))]
            codificacion = CODIFICACIONES[st.selectbox("Codificación del texto", list(CODIFICACIONES))]
        elif formato == "xlsx":
            try:
                hoja = st.selectbox("Hoja del Excel", listar_hojas(contenido))
            except ErrorNormalizacion as e:
                st.error(str(e))
                return None
        else:
            clave = st.text_input("Clave donde está la lista de registros (vacío si el JSON ya es una lista)")
            anidado = st.text_input("Clave con la lista de anotaciones dentro de cada registro (vacío si no hay)")
        fila = int(st.number_input("Fila donde están los nombres de las columnas", min_value=1, value=1, step=1))

    try:
        df, informe_lectura = _leer(contenido, nombre, formato, separador, codificacion, hoja, fila, clave, anidado)
    except ErrorNormalizacion as e:
        st.error(str(e))
        return None
    st.caption("Vista previa de las primeras filas, tal como se han leído:")
    st.dataframe(df.head(5), use_container_width=True)
    for a in informe_lectura.avisos:
        st.warning(a)

    sug = sugerir_columnas(df)
    cols = list(df.columns)

    # ---- B. Estructura
    with st.expander("B. ¿Qué estructura tienen las anotaciones?", expanded=True):
        claves = list(ESTRUCTURAS)
        pred = "multietiqueta_binaria" if len(sug["binarias"]) >= 3 else "largo"
        est = st.radio("Elige la que mejor describe tu archivo", claves, index=claves.index(pred),
                       format_func=lambda k: ESTRUCTURAS[k])
        col_item = _elegir("Columna que identifica cada ítem (texto, imagen…)", cols, sug["item"])
        col_anot, col_etq, cols_anot, cols_etq = None, None, (), ()
        if est in ("largo", "multietiqueta_lista", "multietiqueta_binaria"):
            col_anot = _elegir("Columna que identifica al anotador", [c for c in cols if c != col_item], sug["anotador"])
        if est in ("largo", "multietiqueta_lista"):
            col_etq = _elegir("Columna de etiquetas", [c for c in cols if c not in (col_item, col_anot)], sug["etiqueta"])
        if est == "ancho":
            cols_anot = tuple(st.multiselect("Columnas que corresponden a anotadores", [c for c in cols if c != col_item]))
        if est == "multietiqueta_binaria":
            cols_etq = tuple(st.multiselect("Columnas de etiquetas (0/1)", [c for c in cols if c not in (col_item, col_anot)],
                                            default=sug["binarias"]))
        if est == "agregada":
            cols_etq = tuple(st.multiselect("Columnas numéricas (proporciones, recuentos o puntuaciones)",
                                            [c for c in cols if c != col_item]))
        sep_lista = st.text_input("Separador entre etiquetas dentro de la celda", value=",") if est == "multietiqueta_lista" else ","

    # ---- C. Limpieza
    with st.expander("C. Limpieza y casos especiales"):
        nulos = tuple(x.strip() for x in st.text_input("Otros valores que significan «sin dato» (separados por comas)").split(",") if x.strip())
        minus = st.checkbox("Tratar «Toxic» y «toxic» como la misma etiqueta", value=True)
        dup = DUPLICADOS[st.selectbox("Si un anotador aparece varias veces con el mismo ítem", list(DUPLICADOS))]
        vacio = st.checkbox("Una celda de etiquetas vacía es una anotación sin etiquetas (no un dato perdido)", value=True) \
            if est == "multietiqueta_lista" else True

    op = OpcionesEstructura(est, col_item, col_anot, col_etq, cols_anot, cols_etq, sep_lista, nulos, minus, dup, vacio)
    firma = (nombre, len(contenido))
    if st.button("Aplicar normalización", type="primary"):
        try:
            informe = Informe()
            informe.pasos += informe_lectura.pasos
            st.session_state["ingesta"] = (firma, normalizar(df, op, informe))
        except ErrorNormalizacion as e:
            st.session_state.pop("ingesta", None)
            st.error(str(e))
            return None
    guardado = st.session_state.get("ingesta")
    if not guardado or guardado[0] != firma:
        st.info("Responde a las preguntas y pulsa «Aplicar normalización». Si cambias algo después, púlsalo de nuevo.")
        return None
    resultado = guardado[1]
    st.success("Datos normalizados.")
    mostrar_informe(resultado.informe)
    return resultado
