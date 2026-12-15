# Auditor de calidad del etiquetado manual (prototipo de TFM)

Prototipo experimental. Los umbrales de `guias.json` son provisionales.

Ejecutar en local: `pip install -r requirements.txt` y `streamlit run app.py`.
Pruebas: `python test_carga.py`.

## Versión 4
- Entrada acotada: solo CSV (comas, UTF-8), una fila por anotación, columnas de ítem y anotador,
  una columna 0/1 por etiqueta y, opcionalmente, una columna de anotaciones «no claras».
  El usuario indica cada columna con selectores.
- Se retira el kappa de Cohen por pares (y el mapa de calor, R1, R4 y sus indicadores).
- Indicadores: `pct_items_una_sola_anotacion`, `anotaciones_por_item_media`, `ratio_desbalance_etiquetas`.

## Versión 4.5: alfa de Krippendorff
- Escala nominal. Datos de una etiqueta por anotación: alfa clásico (`krippendorff`).
- Multietiqueta: un alfa por etiqueta (`krippendorff`) y un alfa global con distancias Hamming,
  Jaccard y MASI (NLTK).
- Se apartan las anotaciones «no claras», las que no tienen etiqueta y los ítems con una sola anotación.
- Nuevo formato de carga: una sola columna con la etiqueta (escala nominal).

## Archivos
| Archivo | Para qué sirve |
|---|---|
| `app.py` | Página principal |
| `ingesta_ui.py` | Subida del CSV y selectores de columnas |
| `carga_csv.py` | Lectura y comprobación del formato (sin Streamlit) |
| `alfa.py` | Alfa de Krippendorff: prepara los datos y llama a `krippendorff` y NLTK |
| `auditoria.py` | Indicadores y evaluación de reglas |
| `graficas.py` | Preparación de datos y dibujo de las gráficas (Altair) |
| `asesor.py` | Recuperación de fragmentos y llamada a Gemini |
| `guias.json` | Reglas (R2, R3) |
| `base_conocimiento.json` | Fragmentos de guías |
| `test_carga.py` | Pruebas de la carga, indicadores y gráficas |
| `test_alfa.py` | Pruebas del alfa (con el ejemplo publicado por Krippendorff: α = 0,743) |
| `ejemplos/goemotions_muestra.csv` | GoEmotions (parte 1) con id, rater_id, example_very_unclear y las 28 emociones |
