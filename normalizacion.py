"""
Ingesta y normalizacion de datasets de anotaciones.

Convierte CSV / XLSX / JSON, con estructuras distintas, a UNA tabla canonica:

    item | anotador | <una columna 0/1 por etiqueta>        (una fila por ítem y anotador)

- Una sola etiqueta por anotacion  -> una unica columna con un 1 (modo "una_etiqueta").
- Varias etiquetas por anotacion   -> varias columnas con 1 (modo "multi_etiqueta").
- Etiqueta agregada (sin anotadores individuales) -> no hay tabla canonica; se devuelve 'agregada'.

No usa Streamlit, para poder probarse por separado. Principios: no corregir en silencio (todo queda
en el informe), no inventar datos y no modificar el archivo original.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NULOS_POR_DEFECTO = ("", "na", "n/a", "nan", "null", "none", "-", "--", "---", "?")

ESTRUCTURAS = {
    "largo": "Largo: una fila por anotación, con una columna de ítem, una de anotador y una de etiqueta",
    "ancho": "Ancho: una fila por ítem y una columna por anotador (cada celda es la etiqueta que dio)",
    "multietiqueta_binaria": "Multi-etiqueta en columnas 0/1: una columna por etiqueta (como GoEmotions)",
    "multietiqueta_lista": "Multi-etiqueta en una celda: varias etiquetas separadas, p. ej. «alegría, sorpresa»",
    "agregada": "Etiqueta agregada: solo hay proporciones o puntuaciones por ítem, sin anotadores",
}
AVISO_ETIQUETAS = 50
MAX_ETIQUETAS = 300


class ErrorNormalizacion(Exception):
    """Error que se puede mostrar tal cual al usuario."""


@dataclass
class OpcionesLectura:
    formato: str = "auto"            # auto | csv | xlsx | json
    separador: str = "auto"          # auto | , | ; | \t | |
    codificacion: str = "auto"       # auto | utf-8 | latin-1
    hoja: str | None = None          # xlsx: nombre de la hoja (None = la primera)
    fila_cabecera: int = 1           # fila (desde 1) donde estan los nombres de columna
    clave_json: str = ""             # ruta con puntos hasta la lista de registros
    registro_anidado: str = ""       # JSON: clave de cada registro que contiene una lista de anotaciones


@dataclass
class OpcionesEstructura:
    estructura: str
    col_item: str
    col_anotador: str | None = None
    col_etiqueta: str | None = None                    # largo / multietiqueta_lista
    cols_anotadores: tuple = ()                        # ancho
    cols_etiquetas: tuple = ()                         # multietiqueta_binaria / agregada
    separador_lista: str = ","
    nulos_extra: tuple = ()
    minusculas: bool = True                            # unifica 'Toxic' / 'toxic'
    duplicados: str = "primera"                        # primera | ultima | eliminar_todas
    vacio_es_anotacion: bool = True                    # lista vacia = anotacion sin etiquetas
    mapa_etiquetas: dict = field(default_factory=dict)  # {'tóxico': 'toxic', ...}


@dataclass
class Informe:
    pasos: list = field(default_factory=list)
    avisos: list = field(default_factory=list)
    no_calculables: list = field(default_factory=list)
    resumen: dict = field(default_factory=dict)

    def paso(self, texto):
        self.pasos.append(texto)

    def aviso(self, texto):
        self.avisos.append(texto)


@dataclass
class Resultado:
    tabla: pd.DataFrame | None        # item, anotador, etiquetas 0/1 (None si es agregada)
    agregada: pd.DataFrame | None     # item + columnas numericas (solo si es agregada)
    etiquetas: list
    modo: str                         # una_etiqueta | multi_etiqueta | agregada
    informe: Informe


# ------------------------------------------------------------------ lectura
def detectar_formato(nombre):
    ext = nombre.lower().rsplit(".", 1)[-1] if "." in nombre else ""
    if ext in ("csv", "tsv", "txt"):
        return "csv"
    if ext in ("xlsx", "xlsm"):
        return "xlsx"
    if ext in ("json", "jsonl", "ndjson"):
        return "json"
    raise ErrorNormalizacion(f"Formato no reconocido (.{ext}). Usa CSV, XLSX o JSON.")


def listar_hojas(contenido):
    try:
        return pd.ExcelFile(io.BytesIO(contenido)).sheet_names
    except Exception as e:
        raise ErrorNormalizacion(f"No se pudo abrir el Excel: {e}")


def _decodificar(contenido, codificacion, informe):
    if codificacion != "auto":
        try:
            return contenido.decode(codificacion)
        except (UnicodeDecodeError, LookupError):
            raise ErrorNormalizacion(f"El archivo no se puede leer como {codificacion}. Prueba con otra codificación.")
    try:
        texto = contenido.decode("utf-8-sig")
        informe.paso("Codificación detectada: UTF-8.")
        return texto
    except UnicodeDecodeError:
        informe.aviso("El archivo no es UTF-8; se leyó como Latin-1. Si ves acentos mal, indica la codificación.")
        return contenido.decode("latin-1")


def _detectar_separador(texto):
    primera = next((l for l in texto.splitlines() if l.strip()), "")
    cuentas = {s: primera.count(s) for s in (",", ";", "\t", "|")}
    mejor = max(cuentas, key=cuentas.get)
    return mejor if cuentas[mejor] > 0 else ","


def _celda(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _a_texto(df):
    return df.apply(lambda c: c.map(_celda)).astype(object)


def _leer_json(texto, op, informe):
    try:
        datos = json.loads(texto)
    except json.JSONDecodeError:
        try:
            datos = [json.loads(l) for l in texto.splitlines() if l.strip()]
            informe.paso("JSON en líneas: un registro por línea.")
        except json.JSONDecodeError as e:
            raise ErrorNormalizacion(f"El JSON no es válido: {e}")
    if op.clave_json:
        for k in op.clave_json.split("."):
            try:
                datos = datos[int(k)] if isinstance(datos, list) else datos[k]
            except (KeyError, IndexError, ValueError, TypeError):
                raise ErrorNormalizacion(f"No se encontró la clave «{op.clave_json}» en el JSON.")
    if isinstance(datos, dict):
        listas_de_registros = [k for k, v in datos.items()
                               if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)]
        if len(listas_de_registros) == 1:
            informe.paso(f"El JSON es un objeto; se usó la lista de registros «{listas_de_registros[0]}».")
            datos = datos[listas_de_registros[0]]
        elif datos and all(isinstance(v, list) for v in datos.values()):
            datos = pd.DataFrame(datos)
        else:
            raise ErrorNormalizacion("El JSON es un objeto sin una lista de registros clara. "
                                     "Indica en «clave del JSON» dónde está (por ejemplo «datos» o «datos.items»).")
    if isinstance(datos, pd.DataFrame):
        df = datos
    elif isinstance(datos, list) and datos and all(isinstance(r, dict) for r in datos):
        if op.registro_anidado:
            meta = [k for k in datos[0] if k != op.registro_anidado]
            try:
                df = pd.json_normalize(datos, record_path=op.registro_anidado, meta=meta,
                                       meta_prefix="meta.", errors="ignore")
            except Exception as e:
                raise ErrorNormalizacion(f"No se pudo aplanar «{op.registro_anidado}»: {e}")
            informe.paso(f"Se aplanó la lista anidada «{op.registro_anidado}»; los campos del nivel superior "
                         f"llevan el prefijo «meta.».")
        else:
            df = pd.json_normalize(datos)
    else:
        raise ErrorNormalizacion("No se reconoce la estructura del JSON (se espera una lista de registros).")
    return _a_texto(df)


def leer_archivo(contenido, nombre, op=None, informe=None):
    """Lee CSV/XLSX/JSON. Todo se lee como texto para no perder ceros iniciales ni mezclar tipos."""
    op = op or OpcionesLectura()
    informe = informe if informe is not None else Informe()
    formato = detectar_formato(nombre) if op.formato == "auto" else op.formato
    if formato == "csv":
        texto = _decodificar(contenido, op.codificacion, informe)
        sep = _detectar_separador(texto) if op.separador == "auto" else op.separador
        informe.paso("Separador " + ("detectado" if op.separador == "auto" else "indicado")
                     + f": {'tabulador' if sep == chr(9) else repr(sep)}.")
        try:
            df = pd.read_csv(io.StringIO(texto), sep=sep, header=op.fila_cabecera - 1, dtype=str,
                             keep_default_na=False)
        except Exception as e:
            raise ErrorNormalizacion(f"No se pudo leer el CSV ({e}). Revisa el separador y la fila de cabecera.")
        df = df.astype(object)
    elif formato == "xlsx":
        try:
            df = pd.read_excel(io.BytesIO(contenido), sheet_name=op.hoja or 0, header=op.fila_cabecera - 1,
                               dtype=str, keep_default_na=False).astype(object)
        except ImportError:
            raise ErrorNormalizacion("Falta la biblioteca openpyxl para leer Excel (añádela a requirements.txt).")
        except Exception as e:
            raise ErrorNormalizacion(f"No se pudo leer el Excel ({e}).")
        informe.paso(f"Hoja leída: {op.hoja or 'la primera'}.")
    elif formato == "json":
        df = _leer_json(_decodificar(contenido, op.codificacion, informe), op, informe)
    else:
        raise ErrorNormalizacion(f"Formato desconocido: {formato}")
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] == 1 and formato == "csv":
        informe.aviso("El archivo se leyó con una sola columna: probablemente el separador no es el correcto.")
    if len(df) == 0:
        raise ErrorNormalizacion("El archivo no contiene filas de datos.")
    informe.paso(f"Se leyeron {len(df):,} filas y {df.shape[1]} columnas.")
    return df


def sugerir_columnas(df):
    """Heuristica para preseleccionar columnas. Es solo una sugerencia que el usuario confirma."""
    cols = list(df.columns)
    bajas = {c: c.lower() for c in cols}
    item = next((c for c in cols if bajas[c] in ("id", "item", "item_id", "text_id", "example_id",
                                                  "instance_id", "sample_id")), None)
    item = item or next((c for c in cols if "item" in bajas[c]), cols[0])
    anot = next((c for c in cols if c != item and any(k in bajas[c] for k in
                 ("anot", "rater", "worker", "coder", "labeler", "annotator"))), None)
    etq = next((c for c in cols if bajas[c] in ("label", "etiqueta", "class", "clase", "category", "categoria")), None)
    binarias = [c for c in cols if c not in (item, anot)
                and set(df[c].astype(str).str.strip().unique()) <= {"0", "1"}]
    return {"item": item, "anotador": anot, "etiqueta": etq, "binarias": binarias}


# ------------------------------------------------------------------ limpieza
def _nulos(op):
    return set(NULOS_POR_DEFECTO) | {str(x).strip().lower() for x in op.nulos_extra}


def _limpiar_id(serie, nulos):
    s = serie.astype(str).str.strip().str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    return s.where(~s.str.lower().isin(nulos), None)


def _limpiar_etiqueta(serie, nulos, op):
    s = serie.astype(str).str.strip()
    if op.minusculas:
        s = s.str.lower()
    s = s.where(~s.str.lower().isin(nulos), None)
    if op.mapa_etiquetas:
        mapa = {str(k).strip().lower() if op.minusculas else str(k).strip(): v for k, v in op.mapa_etiquetas.items()}
        s = s.map(lambda v: mapa.get(v, v) if v is not None else v)
    return s


def _comprobar_columnas(df, columnas):
    faltan = [c for c in columnas if c and c not in df.columns]
    if faltan:
        raise ErrorNormalizacion(f"No existen las columnas: {', '.join(faltan)}.")


def _renombrar_reservadas(etiquetas):
    return [f"{e}_etq" if e in ("item", "anotador") else e for e in etiquetas]


def _onehot(serie, informe):
    n = serie.nunique()
    if n < 2:
        raise ErrorNormalizacion("La columna de etiquetas tiene un único valor; no hay variación que analizar.")
    if n > MAX_ETIQUETAS:
        raise ErrorNormalizacion(f"La columna de etiquetas tiene {n} valores distintos. "
                                 "¿Es realmente una etiqueta? Elige otra columna.")
    if n > AVISO_ETIQUETAS:
        informe.aviso(f"Hay {n} etiquetas distintas: comprueba que la columna elegida es la etiqueta.")
    return pd.get_dummies(serie, dtype=np.int8)


# ------------------------------------------------------------------ construccion
def _tabla_desde_largo(df, items, anots, etq, informe, op):
    t = pd.DataFrame({"item": items, "anotador": anots, "_etq": etq})
    n0 = len(t)
    t = t.dropna(subset=["item", "anotador", "_etq"])
    if len(t) < n0:
        informe.paso(f"Se descartaron {n0 - len(t):,} filas sin ítem, anotador o etiqueta "
                     "(valores vacíos o tipo NA, N/A, -, etc.).")
    dummies = _onehot(t["_etq"], informe)
    etiquetas = _renombrar_reservadas(list(dummies.columns))
    dummies.columns = etiquetas
    tabla = pd.concat([t[["item", "anotador"]].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    return tabla, etiquetas


def _tabla_binaria(df, items, anots, op, informe):
    mapa = {"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0, "si": 1, "sí": 1, "1.0": 1, "0.0": 0}
    datos = {}
    malas = np.zeros(len(df), dtype=bool)
    for c in op.cols_etiquetas:
        v = df[c].astype(str).str.strip().str.lower().map(mapa)
        malas |= v.isna().to_numpy()
        datos[c] = v
    t = pd.DataFrame(datos)
    t.insert(0, "anotador", anots.values)
    t.insert(0, "item", items.values)
    descartar = malas | t["item"].isna().to_numpy() | t["anotador"].isna().to_numpy()
    if descartar.any():
        informe.paso(f"Se descartaron {int(descartar.sum()):,} filas con ítem o anotador vacío, o con valores "
                     "que no son 0/1 en las columnas de etiquetas.")
    t = t[~descartar].reset_index(drop=True)
    etiquetas = _renombrar_reservadas(list(op.cols_etiquetas))
    t.columns = ["item", "anotador"] + etiquetas
    t[etiquetas] = t[etiquetas].astype(np.int8)
    return t, etiquetas


def _trozos_lista(celda, sep):
    celda = celda.strip()
    if celda.startswith("["):
        try:
            v = json.loads(celda)
            if isinstance(v, list):
                return [str(x) for x in v]
        except json.JSONDecodeError:
            pass
    return celda.split(sep) if celda else []


def _tabla_lista(df, items, anots, op, informe, nulos):
    crudo = df[op.col_etiqueta].astype(str).str.strip()
    vacia = crudo.isin(["", "[]"])
    listas = crudo.map(lambda c: [] if c in ("", "[]") else _trozos_lista(c, op.separador_lista))
    listas = listas.map(lambda ts: [m for m in (_limpiar_token(t, nulos, op) for t in ts) if m is not None])
    t = pd.DataFrame({"item": items.values, "anotador": anots.values})
    ok = t["item"].notna() & t["anotador"].notna()
    if not op.vacio_es_anotacion:
        ok &= ~vacia.to_numpy()
    if (~ok).any():
        informe.paso(f"Se descartaron {int((~ok).sum()):,} filas sin ítem, anotador o (si se pidió) sin etiquetas.")
    t, listas = t[ok].reset_index(drop=True), listas[ok.to_numpy()].reset_index(drop=True)
    n_vacias = int((listas.map(len) == 0).sum())
    if n_vacias:
        informe.paso(f"{n_vacias:,} anotaciones no tienen ninguna etiqueta (se conservan como anotación vacía).")
    explotado = listas.explode()
    dummies = pd.get_dummies(explotado, dtype=np.int8).groupby(level=0).max().reindex(t.index, fill_value=0)
    if dummies.shape[1] < 2:
        raise ErrorNormalizacion("Se encontró menos de dos etiquetas distintas en la columna elegida.")
    if dummies.shape[1] > MAX_ETIQUETAS:
        raise ErrorNormalizacion(f"Hay {dummies.shape[1]} etiquetas distintas; ¿se separaron bien? Revisa el separador.")
    etiquetas = _renombrar_reservadas(list(dummies.columns))
    dummies.columns = etiquetas
    return pd.concat([t, dummies], axis=1), etiquetas


def _limpiar_token(t, nulos, op):
    t = t.strip()
    if op.minusculas:
        t = t.lower()
    if t.lower() in nulos:
        return None
    if op.mapa_etiquetas:
        mapa = {str(k).strip().lower() if op.minusculas else str(k).strip(): v for k, v in op.mapa_etiquetas.items()}
        t = mapa.get(t, t)
    return t


def _duplicados(tabla, politica, informe):
    n0 = len(tabla)
    tabla = tabla.drop_duplicates()
    if n0 - len(tabla):
        informe.paso(f"Se eliminaron {n0 - len(tabla):,} filas completamente idénticas.")
    dup = tabla.duplicated(["item", "anotador"], keep=False)
    if dup.any():
        pares = tabla.loc[dup, ["item", "anotador"]].drop_duplicates().shape[0]
        if politica == "ultima":
            tabla = tabla.drop_duplicates(["item", "anotador"], keep="last")
        elif politica == "eliminar_todas":
            tabla = tabla[~dup]
        else:
            tabla = tabla.drop_duplicates(["item", "anotador"], keep="first")
        informe.aviso(f"{pares:,} pares (ítem, anotador) tenían anotaciones distintas repetidas. "
                      f"Política aplicada: {politica.replace('_', ' ')}.")
    return tabla.reset_index(drop=True)


def _resumen(tabla, etiquetas, informe):
    por_item = tabla.groupby("item").size()
    por_anot = tabla.groupby("anotador").size()
    r = {"anotaciones": len(tabla), "ítems": int(por_item.size), "anotadores": int(por_anot.size),
         "etiquetas": len(etiquetas),
         "% ítems con una sola anotación": float((por_item == 1).mean() * 100),
         "anotaciones por ítem (media)": float(por_item.mean())}
    informe.resumen = r
    if r["anotadores"] < 2 or (por_item >= 2).sum() == 0:
        informe.no_calculables.append("Acuerdo entre anotadores y perfiles por anotador "
                                      "(se necesitan al menos 2 anotadores sobre los mismos ítems).")
    poca = int((por_anot < 30).sum())
    if poca:
        informe.aviso(f"{poca} anotadores tienen menos de 30 ítems: sus indicadores serán poco fiables.")


# ------------------------------------------------------------------ punto de entrada
def normalizar(df, op, informe=None):
    """df: tabla leida como texto. Devuelve un Resultado con la tabla canonica."""
    informe = informe if informe is not None else Informe()
    if op.estructura not in ESTRUCTURAS:
        raise ErrorNormalizacion(f"Estructura desconocida: {op.estructura}")
    nulos = _nulos(op)
    est = op.estructura

    _comprobar_columnas(df, [op.col_item, op.col_anotador if est != "ancho" and est != "agregada" else None,
                             op.col_etiqueta if est in ("largo", "multietiqueta_lista") else None,
                             *op.cols_anotadores, *op.cols_etiquetas])
    if est in ("largo", "multietiqueta_lista") and not op.col_etiqueta:
        raise ErrorNormalizacion("Indica la columna de etiquetas.")
    if est in ("largo", "multietiqueta_lista", "multietiqueta_binaria") and not op.col_anotador:
        raise ErrorNormalizacion("Indica la columna que identifica al anotador.")
    if est == "ancho" and len(op.cols_anotadores) < 2:
        raise ErrorNormalizacion("En formato ancho hay que elegir al menos dos columnas de anotadores.")
    if est in ("multietiqueta_binaria", "agregada") and len(op.cols_etiquetas) < 1:
        raise ErrorNormalizacion("Elige las columnas de etiquetas.")
    informe.paso(f"Estructura declarada: {ESTRUCTURAS[est].split(':')[0]}.")

    items = _limpiar_id(df[op.col_item], nulos)

    if est == "agregada":
        t = pd.DataFrame({"item": items})
        for c in op.cols_etiquetas:
            t[c] = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
        n0 = len(t)
        t = t.dropna(subset=["item"]).dropna(subset=list(op.cols_etiquetas), how="all")
        if len(t) < n0:
            informe.paso(f"Se descartaron {n0 - len(t):,} filas sin ítem o sin ningún valor numérico.")
        d = int(t["item"].duplicated().sum())
        if d:
            t = t.drop_duplicates("item")
            informe.aviso(f"{d:,} ítems aparecían repetidos; se conservó la primera fila de cada uno.")
        informe.resumen = {"ítems": len(t), "columnas de etiquetas": len(op.cols_etiquetas)}
        informe.no_calculables += ["Acuerdo entre anotadores", "Perfiles por anotador",
                                   "Indicadores de anotaciones por ítem"]
        informe.aviso("Con etiqueta agregada no hay anotaciones individuales: solo se puede estudiar la distribución.")
        return Resultado(None, t.reset_index(drop=True), list(op.cols_etiquetas), "agregada", informe)

    if est == "ancho":
        largo = df[[op.col_item, *op.cols_anotadores]].copy()
        largo[op.col_item] = items
        largo = largo.melt(id_vars=op.col_item, value_vars=list(op.cols_anotadores),
                           var_name="anotador", value_name="etiqueta")
        informe.paso(f"Se pasó de formato ancho a largo ({len(op.cols_anotadores)} anotadores).")
        tabla, etiquetas = _tabla_desde_largo(largo, largo[op.col_item], largo["anotador"],
                                              _limpiar_etiqueta(largo["etiqueta"], nulos, op), informe, op)
    else:
        anots = _limpiar_id(df[op.col_anotador], nulos)
        if est == "largo":
            tabla, etiquetas = _tabla_desde_largo(df, items, anots,
                                                  _limpiar_etiqueta(df[op.col_etiqueta], nulos, op), informe, op)
        elif est == "multietiqueta_binaria":
            tabla, etiquetas = _tabla_binaria(df, items, anots, op, informe)
        else:
            tabla, etiquetas = _tabla_lista(df, items, anots, op, informe, nulos)

    tabla = _duplicados(tabla, op.duplicados, informe)
    if len(tabla) == 0:
        raise ErrorNormalizacion("Tras la limpieza no quedó ninguna anotación válida.")
    _resumen(tabla, etiquetas, informe)
    modo = "una_etiqueta" if (tabla[etiquetas].sum(axis=1) == 1).all() and est in ("largo", "ancho") else "multi_etiqueta"
    informe.paso(f"Tabla canónica: {len(tabla):,} anotaciones, {len(etiquetas)} etiquetas (modo {modo.replace('_', ' ')}).")
    return Resultado(tabla, None, etiquetas, modo, informe)
