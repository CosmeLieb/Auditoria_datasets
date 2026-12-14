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


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("OK", nombre)
