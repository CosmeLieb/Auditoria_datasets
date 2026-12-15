"""Alfa de Krippendorff (versión 4.5).

El cálculo lo hacen dos librerías revisadas por la comunidad:
  - krippendorff (PyPI): alfa clásico, un valor por anotación, y alfa de cada etiqueta (0/1).
  - NLTK (AnnotationTask): alfa con una distancia entre conjuntos de etiquetas (multietiqueta).
Este módulo solo PREPARA los datos, llama a las librerías e INTERPRETA el resultado.
De momento solo se trabaja con escala NOMINAL (categorías sin orden).

Fuentes: Krippendorff (2011), Computing Krippendorff's Alpha-Reliability;
Artstein y Poesio (2008); Passonneau (2006).
"""
import krippendorff
import numpy as np
import pandas as pd
from nltk.metrics.agreement import AnnotationTask
from nltk.metrics.distance import jaccard_distance, masi_distance

UMBRAL_BUENO = 0.800        # Krippendorff: fiabilidad aceptable
UMBRAL_PROVISIONAL = 0.667  # Krippendorff: solo conclusiones provisionales


# ============================================================================= 1. Preparación de los datos
def preparar_datos(tabla, etiquetas, forzar_una_etiqueta=False):
    """Deja solo las anotaciones que pueden entrar en el alfa y cuenta lo que se aparta.

    Pasos, en este orden:
      1. Se quitan las anotaciones «no claras» (no aportan etiqueta).
      2. Se quitan las anotaciones sin ninguna etiqueta (valores perdidos; además, las
         distancias de conjuntos de NLTK fallan con dos conjuntos vacíos).
      3. Si forzar_una_etiqueta es True, se quitan las anotaciones con varias etiquetas.
      4. Se quitan los ítems con menos de 2 anotaciones: el alfa compara anotaciones
         del mismo ítem, y con una sola no hay nada que comparar (Krippendorff, 2011).
    Devuelve (datos, informe). «datos» tiene las mismas columnas que la tabla común.
    """
    informe = {"anotaciones_iniciales": len(tabla), "items_iniciales": tabla["item"].nunique()}
    datos = tabla

    if "no_clara" in datos.columns:
        informe["no_claras"] = int(datos["no_clara"].sum())
        datos = datos[~datos["no_clara"]]

    n_etiquetas = datos[etiquetas].sum(axis=1)
    informe["sin_etiqueta"] = int((n_etiquetas == 0).sum())
    datos = datos[n_etiquetas > 0]

    if forzar_una_etiqueta:
        n_etiquetas = datos[etiquetas].sum(axis=1)
        informe["con_varias_apartadas"] = int((n_etiquetas > 1).sum())
        datos = datos[n_etiquetas == 1]

    por_item = datos.groupby("item").size()
    items_validos = por_item[por_item >= 2].index
    informe["items_una_sola_anotacion"] = int((por_item < 2).sum())
    datos = datos[datos["item"].isin(items_validos)]

    informe["items_usados"] = int(datos["item"].nunique())
    informe["anotaciones_usadas"] = len(datos)
    return datos, informe


def es_multietiqueta(datos, etiquetas):
    """True si alguna anotación marca dos o más etiquetas."""
    return bool((datos[etiquetas].sum(axis=1) >= 2).any())


def _matriz_fiabilidad(datos, columna):
    """Matriz anotadores × ítems que pide la librería krippendorff.
    Cada celda es el valor que el anotador dio al ítem; NaN si no lo anotó."""
    return datos.pivot(index="anotador", columns="item", values=columna).to_numpy(dtype=float)


def _alfa_krippendorff(matriz):
    """Llama a la librería. Devuelve None si el alfa no se puede calcular
    (por ejemplo, si todos los valores son iguales y no hay desacuerdo esperado)."""
    try:
        return float(krippendorff.alpha(reliability_data=matriz, level_of_measurement="nominal"))
    except ValueError:
        return None


# ============================================================================= 2. Una etiqueta por anotación
def alfa_nominal(datos, etiquetas):
    """Alfa clásico: cada anotación tiene una sola etiqueta.
    La etiqueta se convierte en un código numérico (0, 1, 2...). Como la escala se indica
    como nominal, los códigos solo sirven para distinguir categorías, no son cantidades."""
    codigos = {etiqueta: i for i, etiqueta in enumerate(etiquetas)}
    datos = datos.assign(codigo=datos[etiquetas].idxmax(axis=1).map(codigos))
    return _alfa_krippendorff(_matriz_fiabilidad(datos, "codigo"))


# ============================================================================= 3. Multietiqueta
def alfa_por_etiqueta(datos, etiquetas):
    """Opción A: un alfa nominal por etiqueta («¿coinciden en si esta etiqueta está presente?»).
    Devuelve una tabla con la etiqueta, su alfa (None si no se puede calcular) y cuántas veces se marcó."""
    filas = []
    for etiqueta in etiquetas:
        filas.append({"etiqueta": etiqueta,
                      "alfa": _alfa_krippendorff(_matriz_fiabilidad(datos, etiqueta)),
                      "veces marcada": int(datos[etiqueta].sum())})
    return pd.DataFrame(filas)


def crear_distancia_hamming(n_etiquetas):
    """Distancia de Hamming normalizada entre dos conjuntos de etiquetas:
    etiquetas que solo están en uno de los dos conjuntos, divididas entre el total de etiquetas."""
    def distancia_hamming(conjunto_a, conjunto_b):
        return len(conjunto_a ^ conjunto_b) / n_etiquetas    # ^ = diferencia simétrica
    return distancia_hamming


def alfa_conjuntos(datos, etiquetas, distancia):
    """Opción B: alfa con una distancia entre conjuntos, calculado con NLTK.
    Cada anotación se convierte en un conjunto de etiquetas, por ejemplo frozenset({'joy', 'love'}).
    (NLTK necesita frozenset, no list ni set, porque guarda los valores en un conjunto.)"""
    marcas = datos[etiquetas].to_numpy() == 1
    conjuntos = [frozenset(np.array(etiquetas)[fila]) for fila in marcas]
    if len(set(conjuntos)) < 2:
        return None      # sin variación: NLTK devolvería 1, pero el alfa no está definido
    triples = list(zip(datos["anotador"], datos["item"], conjuntos))   # (anotador, ítem, valor)
    return float(AnnotationTask(data=triples, distance=distancia).alpha())


def alfas_conjuntos(datos, etiquetas):
    """Calcula la opción B con las tres distancias."""
    return {
        "Hamming": alfa_conjuntos(datos, etiquetas, crear_distancia_hamming(len(etiquetas))),
        "Jaccard": alfa_conjuntos(datos, etiquetas, jaccard_distance),
        "MASI": alfa_conjuntos(datos, etiquetas, masi_distance),
    }


# ============================================================================= 4. Todo junto
def calcular_alfas(tabla, etiquetas, forzar_una_etiqueta=False):
    """Prepara los datos, detecta el caso y calcula los alfas que correspondan.

    Devuelve un diccionario con:
      - informe: cuántas anotaciones e ítems se han usado y cuántos se han apartado.
      - multietiqueta: True / False (detectado en los datos ya preparados).
      - nominal: alfa clásico (solo si hay una etiqueta por anotación).
      - por_etiqueta: tabla de la opción A (solo multietiqueta).
      - conjuntos: {"Hamming": ..., "Jaccard": ..., "MASI": ...} (solo multietiqueta).
    """
    datos, informe = preparar_datos(tabla, etiquetas, forzar_una_etiqueta)
    resultado = {"informe": informe, "multietiqueta": False,
                 "nominal": None, "por_etiqueta": None, "conjuntos": None}
    if informe["items_usados"] == 0:
        return resultado

    if es_multietiqueta(datos, etiquetas):
        resultado["multietiqueta"] = True
        resultado["por_etiqueta"] = alfa_por_etiqueta(datos, etiquetas)
        resultado["conjuntos"] = alfas_conjuntos(datos, etiquetas)
    else:
        resultado["nominal"] = alfa_nominal(datos, etiquetas)
    return resultado


# ============================================================================= 5. Interpretación
def interpretar(alfa):
    """Lectura del valor según Krippendorff (umbrales 0,800 y 0,667)."""
    if alfa is None:
        return "No calculable (no hay variación en los datos)"
    if alfa >= UMBRAL_BUENO:
        return "Fiabilidad aceptable (≥ 0,800)"
    if alfa >= UMBRAL_PROVISIONAL:
        return "Solo conclusiones provisionales (0,667–0,800)"
    if alfa >= 0:
        return "Por debajo del mínimo de referencia (< 0,667)"
    return "Desacuerdo sistemático: peor que el azar (< 0)"
