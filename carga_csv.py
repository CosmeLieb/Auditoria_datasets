"""Carga de las anotaciones desde un CSV con un formato ACOTADO (versión 4).

Formato que se acepta (el de GoEmotions):
  - Un archivo CSV separado por comas y codificado en UTF-8.
  - Una fila por anotación (un anotador etiquetando un ítem).
  - Una columna que identifica el ítem (texto, imagen...).
  - Una columna que identifica al anotador.
  - Una columna por etiqueta, con valores 0 (no la marca) o 1 (sí la marca).
  - OPCIONAL: una columna que indica si la anotación se marcó como «no clara»
    (el anotador no pudo etiquetar el ítem por ambigüedad u otro problema).
    Esta columna se guarda aparte y NO se trata como una etiqueta.
  - El resto de columnas (texto, autor, fecha...) se ignoran.

Si el archivo no cumple el formato, se lanza un ErrorCarga con un mensaje claro.
Este módulo NO intenta arreglar los datos: solo los comprueba y los ordena.
No usa Streamlit, así que se puede probar por separado (ver test_carga.py).
"""
import io
from dataclasses import dataclass, field

import pandas as pd

# Valores que se aceptan en la columna «no clara» y cómo se traducen
VALORES_VERDADERO = {"1", "true", "verdadero", "si", "sí", "yes"}
VALORES_FALSO = {"0", "false", "falso", "no", ""}

# Pistas en el nombre de las columnas para proponer una opción por defecto en los selectores
PISTAS_ITEM = ("id", "item", "ítem", "text_id", "example_id")
PISTAS_ANOTADOR = ("rater_id", "rater", "annotator", "anotador", "worker", "worker_id", "annotator_id")
PISTAS_NO_CLARA = ("unclear", "no_clar", "ambig", "skip", "problem")


class ErrorCarga(Exception):
    """Error de formato con un mensaje pensado para el usuario."""


@dataclass
class Resultado:
    tabla: pd.DataFrame            # item | anotador | (no_clara) | una columna 0/1 por etiqueta
    etiquetas: list                # nombres de las columnas de etiquetas
    tiene_no_clara: bool           # True si el usuario indicó una columna «no clara»
    resumen: dict = field(default_factory=dict)   # cifras para mostrar en pantalla


# ----------------------------------------------------------------------------- 1. Lectura
def leer_csv(contenido):
    """Lee los bytes de un CSV (coma, UTF-8). Todo se lee como texto para no alterar los
    identificadores (por ejemplo, que «007» no se convierta en 7)."""
    try:
        texto = contenido.decode("utf-8-sig")      # «-sig» quita la marca BOM que pone Excel
    except UnicodeDecodeError:
        raise ErrorCarga("El archivo no está en UTF-8. Guárdalo de nuevo como «CSV UTF-8» y vuelve a subirlo.")
    try:
        df = pd.read_csv(io.StringIO(texto), sep=",", dtype=str, keep_default_na=False)
    except Exception as e:
        raise ErrorCarga(f"No se pudo leer el CSV (¿está separado por comas?). Detalle: {e}")
    if df.shape[1] < 3:
        raise ErrorCarga(f"Solo se han encontrado {df.shape[1]} columna(s). Se necesitan al menos ítem, "
                         "anotador y una etiqueta. ¿Seguro que el separador es la coma?")
    if df.empty:
        raise ErrorCarga("El archivo no tiene filas de datos.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ----------------------------------------------------------------------------- 2. Sugerencias
def _es_binaria(serie):
    """True si todos los valores de la columna son 0 o 1 (admite también 0.0 y 1.0)."""
    valores = set(serie.str.strip().unique())
    return len(valores) > 0 and valores <= {"0", "1", "0.0", "1.0"}


def _es_logica(serie):
    """True si la columna parece de sí/no (True/False, 0/1...)."""
    valores = set(serie.str.strip().str.lower().unique())
    return len(valores) > 0 and valores <= (VALORES_VERDADERO | VALORES_FALSO)


def _primera_coincidencia(columnas, pistas, excluir=()):
    """Devuelve la primera columna cuyo nombre coincide (o contiene) alguna pista."""
    candidatas = [c for c in columnas if c not in excluir]
    for p in pistas:                                # 1.º, coincidencia exacta
        for c in candidatas:
            if c.lower() == p:
                return c
    for p in pistas:                                # 2.º, el nombre contiene la pista
        for c in candidatas:
            if p in c.lower():
                return c
    return None


def sugerir_columnas(df):
    """Propone qué columna es el ítem, el anotador, la marca «no clara» y las etiquetas.
    Son solo sugerencias: el usuario decide en los selectores."""
    cols = list(df.columns)
    item = _primera_coincidencia(cols, PISTAS_ITEM)
    anot = _primera_coincidencia(cols, PISTAS_ANOTADOR, excluir=(item,))
    no_clara = _primera_coincidencia(cols, PISTAS_NO_CLARA, excluir=(item, anot))
    if no_clara is not None and not _es_logica(df[no_clara]):
        no_clara = None                             # el nombre encajaba, pero los valores no son sí/no
    usadas = {item, anot, no_clara}
    etiquetas = [c for c in cols if c not in usadas and _es_binaria(df[c])]
    return {"item": item, "anotador": anot, "no_clara": no_clara, "etiquetas": etiquetas}


# ----------------------------------------------------------------------------- 3. Comprobación y tabla común
def _a_logico(serie, nombre):
    """Convierte la columna «no clara» a True/False. Falla si hay valores que no se entienden."""
    s = serie.str.strip().str.lower()
    raros = sorted(set(s.unique()) - VALORES_VERDADERO - VALORES_FALSO)
    if raros:
        raise ErrorCarga(f"La columna «{nombre}» (anotación no clara) debe contener sí/no, True/False o 1/0. "
                         f"Valores no reconocidos: {raros[:5]}")
    return s.isin(VALORES_VERDADERO)


def preparar_tabla(df, col_item, col_anot, etiquetas, col_no_clara=None):
    """Comprueba el formato y devuelve un Resultado con la tabla común.
    Lanza ErrorCarga si algo no cumple el formato acotado."""
    etiquetas = list(etiquetas)

    # 3.1 Las columnas elegidas existen y no se repiten entre papeles
    if col_item is None or col_anot is None:
        raise ErrorCarga("Indica qué columna identifica los ítems y cuál identifica a los anotadores.")
    if not etiquetas:
        raise ErrorCarga("Elige al menos una columna de etiquetas.")
    papeles = [col_item, col_anot] + ([col_no_clara] if col_no_clara else []) + etiquetas
    faltan = [c for c in papeles if c not in df.columns]
    if faltan:
        raise ErrorCarga(f"Estas columnas no están en el archivo: {faltan}")
    repetidas = sorted({c for c in papeles if papeles.count(c) > 1})
    if repetidas:
        raise ErrorCarga(f"Una misma columna no puede tener dos papeles a la vez: {repetidas}")

    # 3.2 Los identificadores no pueden estar vacíos
    item = df[col_item].str.strip()
    anot = df[col_anot].str.strip()
    for nombre, serie in ((col_item, item), (col_anot, anot)):
        vacias = int((serie == "").sum())
        if vacias:
            raise ErrorCarga(f"La columna «{nombre}» tiene {vacias} celda(s) vacía(s). Cada anotación "
                             "necesita su ítem y su anotador.")

    # 3.3 Las etiquetas solo pueden valer 0 o 1
    no_binarias = [c for c in etiquetas if not _es_binaria(df[c])]
    if no_binarias:
        ejemplo = sorted(set(df[no_binarias[0]].str.strip().unique()) - {"0", "1", "0.0", "1.0"})[:5]
        raise ErrorCarga(f"Las columnas de etiquetas solo pueden contener 0 o 1. No lo cumplen: {no_binarias[:5]}"
                         f"{' …' if len(no_binarias) > 5 else ''} (por ejemplo, en «{no_binarias[0]}» aparece {ejemplo}).")

    # 3.4 Construir la tabla común
    tabla = pd.DataFrame({"item": item, "anotador": anot})
    if col_no_clara:
        tabla["no_clara"] = _a_logico(df[col_no_clara], col_no_clara)
    for c in etiquetas:
        tabla[c] = df[c].str.strip().astype(float).astype("int8")

    # 3.5 Un anotador no puede anotar dos veces el mismo ítem
    dup = tabla.duplicated(["item", "anotador"], keep=False)
    if dup.any():
        ej = tabla.loc[dup, ["item", "anotador"]].iloc[0]
        raise ErrorCarga(f"Hay {int(dup.sum())} filas en las que un mismo anotador anota el mismo ítem más de "
                         f"una vez (por ejemplo, ítem «{ej['item']}» y anotador «{ej['anotador']}»). "
                         "Este prototipo no decide cuál conservar: corrígelo en el archivo.")

    # 3.6 Resumen para mostrar al usuario
    sin_etiqueta = tabla[etiquetas].sum(axis=1) == 0
    resumen = {"Anotaciones": len(tabla), "Ítems": tabla["item"].nunique(),
               "Anotadores": tabla["anotador"].nunique(), "Etiquetas": len(etiquetas)}
    if col_no_clara:
        resumen["Anotaciones «no claras»"] = int(tabla["no_clara"].sum())
        resumen["Sin etiqueta y sin marca «no clara»"] = int((sin_etiqueta & ~tabla["no_clara"]).sum())
    else:
        resumen["Anotaciones sin ninguna etiqueta"] = int(sin_etiqueta.sum())

    return Resultado(tabla=tabla, etiquetas=etiquetas, tiene_no_clara=bool(col_no_clara), resumen=resumen)


# ----------------------------------------------------------------------------- 4. Formato de una sola columna
MAX_CATEGORIAS = 50                 # más categorías suele indicar que se ha elegido una columna equivocada
SEPARADORES = (";", "|", ",")       # si aparecen, probablemente hay varias etiquetas en una celda


def preparar_tabla_una_columna(df, col_item, col_anot, col_etiqueta, col_no_clara=None):
    """Formato «una sola columna con la etiqueta de cada anotación» (escala nominal).

    La columna se convierte en una columna 0/1 por categoría y después se aplican las mismas
    comprobaciones que al formato de columnas 0/1. Así el resto de la herramienta no cambia.
    Una celda vacía queda como una anotación sin ninguna etiqueta.
    """
    if col_etiqueta is None or col_etiqueta not in df.columns:
        raise ErrorCarga("Indica qué columna contiene la etiqueta de cada anotación.")
    if col_etiqueta in (col_item, col_anot, col_no_clara):
        raise ErrorCarga("La columna de la etiqueta no puede ser la misma que la del ítem, el anotador "
                         "o la marca «no clara».")

    valores = df[col_etiqueta].str.strip()
    con_separador = valores[valores.str.contains("|".join("\\" + s for s in SEPARADORES))]
    if not con_separador.empty:
        raise ErrorCarga(f"Algunas celdas de «{col_etiqueta}» parecen tener varias etiquetas (por ejemplo, "
                         f"«{con_separador.iloc[0]}»). Este formato admite una sola etiqueta por anotación: "
                         "para varias, usa una columna 0/1 por etiqueta.")

    categorias = sorted(v for v in valores.unique() if v != "")
    if not categorias:
        raise ErrorCarga(f"La columna «{col_etiqueta}» está vacía.")
    if len(categorias) > MAX_CATEGORIAS:
        raise ErrorCarga(f"La columna «{col_etiqueta}» tiene {len(categorias)} valores distintos (el máximo es "
                         f"{MAX_CATEGORIAS}). ¿Seguro que es la columna de las etiquetas?")
    reservados = {"item", "anotador", "no_clara", col_item, col_anot, col_no_clara}
    if reservados & set(categorias):
        raise ErrorCarga(f"Hay etiquetas con nombres reservados por la herramienta: {sorted(reservados & set(categorias))}.")

    # Una columna «0»/«1» por categoría, como en el formato de columnas 0/1
    nuevo = df[[col_item, col_anot] + ([col_no_clara] if col_no_clara else [])].copy()
    for c in categorias:
        nuevo[c] = (valores == c).map({True: "1", False: "0"})
    return preparar_tabla(nuevo, col_item, col_anot, categorias, col_no_clara)
