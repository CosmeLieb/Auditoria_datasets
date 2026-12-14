"""Pruebas sencillas de carga_csv.py y auditoria.py (sin Streamlit).
Ejecutar con:  python test_carga.py   (o con pytest, si está instalado)
"""
from carga_csv import ErrorCarga, leer_csv, preparar_tabla, sugerir_columnas
from auditoria import calcular_indicadores

BUENO = b"""text,id,rater_id,example_very_unclear,joy,anger
hola,a,1,False,1,0
hola,a,2,False,1,1
adios,b,1,True,0,0
adios,b,3,False,0,1
otro,c,2,False,1,0
"""


def _falla(contenido, **kw):
    """Comprueba que preparar la tabla (o leer el CSV) lanza ErrorCarga."""
    try:
        df = leer_csv(contenido)
        preparar_tabla(df, **kw)
    except ErrorCarga:
        return True
    return False


def test_caso_valido():
    df = leer_csv(BUENO)
    sug = sugerir_columnas(df)
    assert sug == {"item": "id", "anotador": "rater_id", "no_clara": "example_very_unclear",
                   "etiquetas": ["joy", "anger"]}, sug
    r = preparar_tabla(df, "id", "rater_id", ["joy", "anger"], "example_very_unclear")
    assert list(r.tabla.columns) == ["item", "anotador", "no_clara", "joy", "anger"]
    assert r.resumen["Anotaciones «no claras»"] == 1
    assert r.resumen["Ítems"] == 3 and r.resumen["Anotadores"] == 3


def test_indicadores_con_y_sin_no_claras():
    r = preparar_tabla(leer_csv(BUENO), "id", "rater_id", ["joy", "anger"], "example_very_unclear")
    ind, _ = calcular_indicadores(r.tabla, r.etiquetas, excluir_no_claras=True)
    # Sin la anotación no clara: a tiene 2, b tiene 1, c tiene 1  ->  2 de 3 ítems con una sola
    assert abs(ind["pct_items_una_sola_anotacion"] - 200 / 3) < 1e-9
    ind2, _ = calcular_indicadores(r.tabla, r.etiquetas, excluir_no_claras=False)
    assert abs(ind2["pct_items_una_sola_anotacion"] - 100 / 3) < 1e-9
    # joy: 3 de 4, anger: 2 de 4  ->  ratio 1,5
    assert abs(ind["ratio_desbalance_etiquetas"] - 1.5) < 1e-9


def test_sin_columna_no_clara():
    r = preparar_tabla(leer_csv(BUENO), "id", "rater_id", ["joy", "anger"])
    assert "no_clara" not in r.tabla.columns and not r.tiene_no_clara


def test_errores():
    kw = dict(col_item="id", col_anot="rater_id", etiquetas=["joy", "anger"], col_no_clara="example_very_unclear")
    assert _falla(b"id;rater_id;joy\na;1;1\n", col_item="id", col_anot="rater_id", etiquetas=["joy"])  # punto y coma
    assert _falla("id,rater_id,joy\nñ,1,1\n".encode("latin-1"), col_item="id", col_anot="rater_id", etiquetas=["joy"])
    assert _falla(BUENO.replace(b"a,1,False,1,0", b"a,1,False,2,0"), **kw)          # etiqueta = 2
    assert _falla(BUENO.replace(b"a,2,", b"a,1,"), **kw)                            # anotador repetido en un ítem
    assert _falla(BUENO.replace(b"otro,c,2", b"otro,,2"), **kw)                     # ítem vacío
    assert _falla(BUENO.replace(b"True", b"quizas"), **kw)                          # «no clara» no reconocida
    assert _falla(BUENO, col_item="id", col_anot="id", etiquetas=["joy"])           # misma columna dos papeles
    assert _falla(BUENO, col_item="id", col_anot="rater_id", etiquetas=[])          # sin etiquetas


# El ejemplo de «Ana»: 5 anotaciones, una multietiqueta y una «no clara»
ANA = b"""id,rater_id,no_clara,joy,anger
t1,ana,False,1,0
t2,ana,False,1,0
t3,ana,False,0,1
t4,ana,False,1,1
t5,ana,True,0,0
t1,luis,False,0,1
"""


def _graficas():
    import sys, types
    sys.modules.setdefault("altair", types.ModuleType("altair"))   # Altair solo hace falta para dibujar
    import graficas
    return graficas


def test_anotaciones_por_anotador():
    g = _graficas()
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    d, total, apilada = g.anotaciones_por_anotador(r.tabla, r.etiquetas)
    assert apilada and list(d.columns) == ["joy", "anger", g.VARIAS, g.NO_CLARA]
    assert d.loc["ana"].tolist() == [2, 1, 1, 1]          # solo joy, solo anger, varias, no clara
    assert d.sum(axis=1).equals(total.loc[d.index])         # la barra mide el número de anotaciones
    assert total["ana"] == 5 and total["luis"] == 1
    # Con más de 9 etiquetas no se desglosa, pero se cuentan igual
    import pandas as pd
    t = pd.DataFrame({"item": ["a", "b"], "anotador": ["1", "1"], **{f"e{i}": [1, 0] for i in range(10)}})
    d3, total3, apilada3 = g.anotaciones_por_anotador(t, [f"e{i}" for i in range(10)])
    assert not apilada3 and list(d3.columns) == ["anotaciones"] and total3["1"] == 2


def test_multietiqueta_por_anotador():
    g = _graficas()
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    matriz, resumen = g.multietiqueta_por_anotador(r.tabla, r.etiquetas)
    assert list(matriz.index) == ["ana"]                    # luis no ha hecho ninguna
    assert matriz.loc["ana"].to_dict() == {"joy": 1, "anger": 1}
    assert resumen.loc["ana", "multietiqueta"] == 1 and resumen.loc["ana", "anotaciones"] == 5
    assert resumen.loc["luis", "multietiqueta"] == 0
    # Sin ninguna anotación multietiqueta, no hay gráfica
    r2 = preparar_tabla(leer_csv(ANA.replace(b"t4,ana,False,1,1", b"t4,ana,False,1,0")),
                        "id", "rater_id", ["joy", "anger"], "no_clara")
    assert g.multietiqueta_por_anotador(r2.tabla, r2.etiquetas) == (None, None)


def test_no_claras():
    g = _graficas()
    from auditoria import indicadores_no_claras
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    d = g.no_claras_por_anotador(r.tabla)
    assert d.loc["ana", "anotaciones"] == 5 and d.loc["ana", "no claras"] == 1
    assert abs(d.loc["ana", "% no claras"] - 20) < 1e-9 and d.loc["luis", "no claras"] == 0
    ind = indicadores_no_claras(r.tabla)
    assert abs(ind["pct_anotaciones_no_claras"] - 100 / 6) < 1e-9
    assert abs(ind["pct_items_con_alguna_no_clara"] - 20) < 1e-9          # t5 de 5 ítems
    assert abs(ind["pct_items_no_claros_por_mayoria"] - 20) < 1e-9        # t5: 1 de 1
    assert ind["pct_no_claras_del_10pct_anotadores"] == 100 and ind["n_anotadores_sin_no_claras"] == 1
    sin = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"])
    assert g.no_claras_por_anotador(sin.tabla) is None and indicadores_no_claras(sin.tabla) == {}


def test_etiquetas_juntas():
    g = _graficas()
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    veces, coinc = g.etiquetas_juntas(r.tabla, r.etiquetas)
    assert veces.loc["joy", "anger"] == 1 and veces.loc["joy", "joy"] == 0
    # joy en 3 anotaciones, anger en 3, juntas en 1  ->  1 / (3 + 3 - 1) = 20 %
    assert abs(coinc.loc["joy", "anger"] - 20) < 1e-9
    top = g.parejas_mas_frecuentes(veces, coinc)
    assert len(top) == 1 and top.loc[0, "veces juntas"] == 1


def test_concentracion_trabajo():
    g = _graficas()
    r = preparar_tabla(leer_csv(ANA), "id", "rater_id", ["joy", "anger"], "no_clara")
    d = g.concentracion_trabajo(r.tabla)                 # 2 anotadores < 10 grupos: un grupo por anotador
    assert d["grupo"].tolist() == ["1.º", "2.º"] and d["anotaciones"].tolist() == [5, 1]
    assert abs(d["% anotaciones"].sum() - 100) < 1e-9 and d.loc[0, "anotadores"] == "ana"
    import pandas as pd
    t = pd.DataFrame({"item": range(81), "anotador": [str(i) for i in range(81)]})
    d81 = g.concentracion_trabajo(t)
    assert len(d81) == 10 and d81["personas"].tolist() == [9] + [8] * 9 and d81.loc[0, "grupo"] == "1.º–9.º"


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("OK", nombre)
