"""Pruebas del alfa de Krippendorff (necesitan las librerías krippendorff y nltk instaladas).
Ejecutar con:  python test_alfa.py   (o con pytest)

La prueba principal usa el ejemplo publicado por Krippendorff (2011, «Computing Krippendorff's
Alpha-Reliability»): 4 observadores, 12 unidades, datos nominales con huecos. Resultado: α = 0,743.
"""
from alfa import (alfas_conjuntos, calcular_alfas, crear_distancia_hamming, es_multietiqueta, interpretar,
                  preparar_datos)
from carga_csv import leer_csv, preparar_tabla, preparar_tabla_una_columna


def _ejemplo_krippendorff():
    """El ejemplo de Krippendorff en formato «una sola columna» (las celdas vacías se omiten)."""
    observadores = {
        "A": [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        "B": [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        "C": [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        "D": [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    }
    filas = ["unidad,observador,valor"]
    for obs, valores in observadores.items():
        for unidad, v in enumerate(valores, start=1):
            if v is not None:
                filas.append(f"u{unidad},{obs},v{v}")
    return leer_csv("\n".join(filas).encode("utf-8"))


def test_ejemplo_publicado_nominal():
    r = preparar_tabla_una_columna(_ejemplo_krippendorff(), "unidad", "observador", "valor")
    res = calcular_alfas(r.tabla, r.etiquetas)
    assert not res["multietiqueta"]
    assert round(res["nominal"], 3) == 0.743, res["nominal"]
    assert res["informe"]["items_una_sola_anotacion"] == 1        # la unidad 12 solo tiene un valor


def test_ejemplo_publicado_con_conjuntos():
    # Con una etiqueta por anotación, las tres distancias valen 0 (iguales) o una constante (distintas),
    # así que el alfa debe coincidir con el nominal: 0,743. Comprueba que NLTK recibe bien los datos.
    r = preparar_tabla_una_columna(_ejemplo_krippendorff(), "unidad", "observador", "valor")
    datos, _ = preparar_datos(r.tabla, r.etiquetas)
    for distancia, valor in alfas_conjuntos(datos, r.etiquetas).items():
        assert round(valor, 3) == 0.743, (distancia, valor)


ANA = b"""id,rater_id,no_clara,joy,anger
t1,ana,False,1,0
t1,luis,False,1,1
t2,ana,False,0,1
t2,luis,False,0,1
t3,ana,False,1,0
t3,luis,False,0,1
t4,ana,True,0,0
t4,luis,False,1,0
t5,ana,False,0,0
t5,luis,False,1,0
t6,ana,False,1,0
"""


def test_preparacion_multietiqueta():
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    datos, inf = preparar_datos(r.tabla, r.etiquetas)
    assert inf["no_claras"] == 1 and inf["sin_etiqueta"] == 1
    # t4 y t5 se quedan con una sola anotación válida; t6 solo tenía una
    assert inf["items_una_sola_anotacion"] == 3 and inf["items_usados"] == 3
    assert es_multietiqueta(datos, r.etiquetas)
    datos2, inf2 = preparar_datos(r.tabla, r.etiquetas, forzar_una_etiqueta=True)
    assert inf2["con_varias_apartadas"] == 1 and not es_multietiqueta(datos2, r.etiquetas)


def test_calculo_multietiqueta_completo():
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    res = calcular_alfas(r.tabla, r.etiquetas)
    assert res["multietiqueta"] and res["nominal"] is None
    assert set(res["conjuntos"]) == {"Hamming", "Jaccard", "MASI"}
    assert list(res["por_etiqueta"]["etiqueta"]) == ["joy", "anger"]


def test_distancia_hamming():
    d = crear_distancia_hamming(28)
    assert d(frozenset({"joy"}), frozenset({"joy"})) == 0
    assert d(frozenset({"joy"}), frozenset({"joy", "love"})) == 1 / 28
    assert d(frozenset({"joy"}), frozenset({"anger"})) == 2 / 28


def test_hamming_no_depende_del_numero_de_etiquetas():
    # Deducción comentada en el TFM: dividir entre 28 o entre 100 etiquetas no cambia el alfa,
    # porque el desacuerdo observado y el esperado se dividen por el mismo número.
    from alfa import alfa_conjuntos
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    datos, _ = preparar_datos(r.tabla, r.etiquetas)
    a28 = alfa_conjuntos(datos, r.etiquetas, crear_distancia_hamming(28))
    a100 = alfa_conjuntos(datos, r.etiquetas, crear_distancia_hamming(100))
    assert abs(a28 - a100) < 1e-9


def test_interpretar():
    assert interpretar(None).startswith("No calculable")
    assert interpretar(0.85).startswith("Fiabilidad aceptable")
    assert interpretar(0.70).startswith("Solo conclusiones")
    assert interpretar(0.30).startswith("Por debajo")
    assert interpretar(-0.1).startswith("Desacuerdo sistemático")


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("OK", nombre)
