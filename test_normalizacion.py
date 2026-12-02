import io, json, numpy as np, pandas as pd
from normalizacion import *

def rd(b, nombre, **kw): 
    inf = Informe(); return leer_archivo(b, nombre, OpcionesLectura(**kw), inf), inf

# --- datos base: 6 items, 3 anotadores, 3 clases, con diseno disperso
rng = np.random.default_rng(0)
filas = [(f"t{i}", a, rng.choice(["Tóxico", "neutro", "Odio"])) for i in range(40) for a in rng.choice(["A1","A2","A3","A4"], 3, replace=False)]
base = pd.DataFrame(filas, columns=["item", "anotador", "etiqueta"])

# 1) CSV con ';' y Latin-1, formato largo
b = base.to_csv(sep=";", index=False).encode("latin-1")
df, inf = rd(b, "datos.csv")
r = normalizar(df, OpcionesEstructura("largo", "item", "anotador", "etiqueta"), inf)
print("1 largo ;/latin-1:", r.modo, r.etiquetas, r.informe.resumen["anotaciones"], len(base), [a for a in inf.avisos])
assert len(r.tabla) == len(base) and r.modo == "una_etiqueta" and "tóxico" in r.etiquetas

# 2) XLSX ancho
ancho = base.pivot(index="item", columns="anotador", values="etiqueta").reset_index()
buf = io.BytesIO(); ancho.to_excel(buf, index=False, sheet_name="datos"); 
print("   hojas:", listar_hojas(buf.getvalue()))
df, inf = rd(buf.getvalue(), "d.xlsx", hoja="datos")
r = normalizar(df, OpcionesEstructura("ancho", "item", cols_anotadores=("A1","A2","A3","A4")), inf)
print("2 xlsx ancho:", len(r.tabla), r.informe.resumen["anotadores"]); assert len(r.tabla) == len(base)

# 3) JSON registros, y envuelto en objeto, y anidado
reg = base.to_dict("records")
for nombre, txt, kw in [("registros", json.dumps(reg), {}),
                        ("envuelto", json.dumps({"meta": {"v": 1}, "datos": reg}), {}),
                        ("clave", json.dumps({"a": {"b": reg}}), {"clave_json": "a.b"}),
                        ("jsonl", "\n".join(json.dumps(x) for x in reg), {})]:
    df, inf = rd(txt.encode(), "x.json", **kw)
    r = normalizar(df, OpcionesEstructura("largo", "item", "anotador", "etiqueta"), inf)
    assert len(r.tabla) == len(base), nombre
print("3 json (4 variantes) OK")
anid = [{"item": f"t{i}", "anotaciones": [{"anotador": a, "etiqueta": e} for (it, a, e) in filas if it == f"t{i}"]} for i in range(40)]
df, inf = rd(json.dumps(anid).encode(), "n.json", registro_anidado="anotaciones")
print("   anidado cols:", list(df.columns))
r = normalizar(df, OpcionesEstructura("largo", "meta.item", "anotador", "etiqueta"), inf); assert len(r.tabla) == len(base)

# 4) Multi-etiqueta en lista (texto y JSON), con vacios
ml = pd.DataFrame({"id": ["a","a","b","b","c","c"], "rater": ["x","y","x","y","x","y"],
                   "emo": ["joy, anger", "Joy", "", "[\"anger\",\"joy\"]", "N/A", "anger"]})
df, inf = rd(ml.to_csv(index=False).encode(), "m.csv")
r = normalizar(df, OpcionesEstructura("multietiqueta_lista", "id", "rater", col_etiqueta="emo"), inf)
print("4 lista:", r.etiquetas, "\n", r.tabla.to_string(), "\n", inf.pasos[-3:])
assert list(r.tabla.loc[r.tabla.item=="a","joy"]) == [1,1] and r.tabla.loc[(r.tabla.item=="c")&(r.tabla.anotador=="x"), ["anger","joy"]].sum().sum() == 0

# 5) GoEmotions real (binaria) y comparacion con el calculo anterior
F = "ejemplos/goemotions_muestra.csv"
df, inf = rd(open(F, "rb").read(), "g.csv")
sug = sugerir_columnas(df); print("5 sugerencia:", {k: (v if k != "binarias" else len(v)) for k, v in sug.items()})
r = normalizar(df, OpcionesEstructura("multietiqueta_binaria", sug["item"], sug["anotador"], cols_etiquetas=tuple(sug["binarias"])), inf)
print("   ", r.modo, r.tabla.shape, r.informe.resumen)
assert r.tabla.shape[0] == 70000 and len(r.etiquetas) == 28
from auditoria import calcular_indicadores
ind, K, N, fr = calcular_indicadores(r.tabla, "item", "anotador", r.etiquetas, 30, 30)
print("   indicadores:", {k: round(v, 3) for k, v in ind.items() if v is not None})

# 6) Agregada
ag = pd.DataFrame({"comment_id": ["1.0","2.0","3","3"], "toxicity": ["0,2","0.9","0.5","0.1"], "insult": ["0","1","", ""]})
df, inf = rd(ag.to_csv(index=False).encode(), "ag.csv")
r = normalizar(df, OpcionesEstructura("agregada", "comment_id", cols_etiquetas=("toxicity","insult")), inf)
print("6 agregada:", r.modo, r.agregada.to_dict("list"), inf.avisos, inf.no_calculables)

# 7) Problemas: duplicados, nulos, ids float, mayusculas, espacios
pr = pd.DataFrame({"item": ["1.0","1","2","2","3"," 4 ", None, "5"], "anotador": ["A","A","A","A","B","B","B","B"],
                   "etiqueta": ["Toxic","toxic ","Toxic","neutro","N/A","NEUTRO","toxic","toxic"]})
df, inf = rd(pr.to_csv(index=False).encode(), "p.csv")
for pol in ["primera", "ultima", "eliminar_todas"]:
    r = normalizar(df, OpcionesEstructura("largo", "item", "anotador", "etiqueta", duplicados=pol), inf := Informe())
    print("7", pol, "->", r.tabla.shape[0], "filas;", r.tabla.item.tolist())
print("   pasos:", inf.pasos, "\n   avisos:", inf.avisos)

# 8) Errores esperados
for desc, fn in [("columna inexistente", lambda: normalizar(df, OpcionesEstructura("largo", "item", "anotador", "nope"))),
                 ("una sola etiqueta", lambda: normalizar(pd.DataFrame({"i":["1","2"],"a":["x","y"],"e":["s","s"]}), OpcionesEstructura("largo","i","a","e"))),
                 ("binaria con texto", lambda: normalizar(pd.DataFrame({"i":["1"],"a":["x"],"e1":["maybe"],"e2":["1"]}), OpcionesEstructura("multietiqueta_binaria","i","a",cols_etiquetas=("e1","e2")))),
                 ("JSON malo", lambda: rd(b"{no es json", "x.json")),
                 ("extension rara", lambda: rd(b"x", "x.pdf")),
                 ("sin columnas anotadores", lambda: normalizar(df, OpcionesEstructura("ancho","item",cols_anotadores=("anotador",))))]:
    try: fn(); print("8", desc, "-> SIN ERROR")
    except ErrorNormalizacion as e: print("8", desc, "->", e)
# 9) separador equivocado
df, inf = rd(base.to_csv(sep=";", index=False).encode(), "d.csv", separador=",")
print("9 sep equivocado:", df.shape, inf.avisos)
