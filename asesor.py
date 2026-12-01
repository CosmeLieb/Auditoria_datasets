"""Asesor basado en un LLM con recuperacion de fragmentos de las guias (RAG sencillo).

El modelo NO aprende de las guias: se le entregan, en cada consulta, los fragmentos relevantes y se le
obliga a responder solo con ellos. Esto es lo que se llama generacion aumentada por recuperacion (RAG).
"""
import json
import re

MODELO_POR_DEFECTO = "gemini-3.8-flash"   # el nombre cambia con el tiempo: comprobar en Google AI Studio


def cargar_fragmentos(ruta="base_conocimiento.json"):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)["fragmentos"]


def _palabras(texto):
    return set(re.findall(r"\w{4,}", texto.lower()))


def recuperar(alertas, fragmentos, max_fragmentos=6):
    """Elige fragmentos: primero los etiquetados con el indicador de cada alerta; si faltan,
    los que mas palabras comparten con el mensaje de la alerta."""
    elegidos, vistos = [], set()
    for a in alertas:
        directos = [f for f in fragmentos if a["indicador"] in f["indicadores"]]
        if not directos:
            q = _palabras(a["mensaje"] + " " + a["recomendacion"])
            directos = sorted(fragmentos, key=lambda f: -len(q & _palabras(f["texto"])))[:1]
        for f in directos:
            if f["id"] not in vistos:
                vistos.add(f["id"]); elegidos.append(f)
    return elegidos[:max_fragmentos]


def construir_prompt(indicadores, alertas, fragmentos):
    ind = "\n".join(f"- {k}: {v if v is None else round(v, 3)}" for k, v in indicadores.items())
    al = "\n".join(f"- [{a['id']}] {a['mensaje']} (indicador {a['indicador']} = {round(a['valor'], 3)}, "
                   f"umbral {a['operador']} {a['umbral']})" for a in alertas) or "- (ninguna)"
    fr = "\n".join(f"[{f['id']}] ({f['fuente']}) {f['texto']}" for f in fragmentos)
    return f"""Eres un asistente que ayuda a mejorar la documentacion y la calidad del etiquetado manual de un dataset.

REGLAS:
- Basa tus recomendaciones SOLO en los FRAGMENTOS de guias de abajo y cita su identificador entre corchetes, por ejemplo [F-K1].
- Si los fragmentos no bastan para recomendar algo, di que no hay base en las guias proporcionadas. No inventes citas ni fuentes.
- No afirmes que existe sesgo: indica que el indicador sugiere un problema a revisar y por que podria tener otra explicacion.
- Responde en espanol, con una seccion "Para mejorar el dataset" y otra "Para mejorar la informacion que se da a los usuarios", con vinetas breves.

INDICADORES CALCULADOS:
{ind}

ALERTAS ACTIVAS:
{al}

FRAGMENTOS DE LAS GUIAS:
{fr}
"""


def consultar_gemini(prompt, api_key, modelo=MODELO_POR_DEFECTO):
    """Llama a la API de Gemini. Devuelve (texto, error)."""
    try:
        from google import genai
        cliente = genai.Client(api_key=api_key)
        r = cliente.models.generate_content(model=modelo, contents=prompt)
        return r.text, None
    except Exception as e:                                   # cuota, clave invalida, modelo inexistente...
        return None, f"{type(e).__name__}: {e}"
