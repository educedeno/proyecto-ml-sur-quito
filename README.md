# Predicción de precios de oferta de viviendas — Sur de Quito (Grupo 5)

Proyecto ML 202610 (USFQ). Estimación del **precio de oferta** (USD) de casas y
departamentos en venta en el Sur de Quito a partir de anuncios inmobiliarios en línea.

> Repositorio **privado**. Los datos se usan solo con fines académicos dentro del curso.

## Notebook principal (informe)

**[`notebooks/proyecto_ml_sur_quito.ipynb`](notebooks/proyecto_ml_sur_quito.ipynb)** —
[Abrir en Google Colab](https://colab.research.google.com/github/educedeno/proyecto-ml-sur-quito/blob/main/notebooks/proyecto_ml_sur_quito.ipynb)

Para ejecutarlo en Colab: guardar un token de GitHub con acceso de lectura al repo en **Secretos de Colab** con el nombre
`GITHUB_TOKEN`, y ejecutar todo (≈ 15 min). La primera celda de código clona el repo e instala `optuna`.

## Estructura

```
notebooks/proyecto_ml_sur_quito.ipynb   # INFORME FINAL (se genera uniendo las secciones 00-04)
notebooks/00_intro.py ... 04_cierre.py  # fuentes de cada sección (formato # %%); también hay .ipynb por sección
scraping/plusvalia_scraper.py           # extracción Plusvalía (índice + fichas)
scraping/icasas_scraper.py              # extracción icasas (índice + fichas)
scraping/nuroa_scraper.py               # extracción Nuroa (solo páginas de resultados)
data/raw/                               # salidas del scraper (CSV/JSONL, log)
data/processed/                         # dataset limpio, bitácora, excluidos, partición train/test
data/cache/                             # HTML descargado (NO se versiona, .gitignore)
figures/                                # figuras exportadas por los notebooks
tools/                                  # py2nb.py (script -> notebook), build_final.py (une secciones)
```

Para regenerar el notebook final tras editar una sección: `python tools/build_final.py`.

## 1. Extracción

```bash
pip install -r requirements.txt
python scraping/plusvalia_scraper.py            # índice + fichas, reanudable
python scraping/icasas_scraper.py
python scraping/nuroa_scraper.py
```

Salidas en `data/raw/`:

| Archivo | Contenido |
|---|---|
| `plusvalia_index.csv` | Una fila por anuncio y por búsqueda (tipo × sector × página) |
| `plusvalia_detail.jsonl` | Una línea por anuncio único (ID del portal) con los datos de la ficha |
| `plusvalia_sur_quito_raw.csv` | Lo mismo en CSV (UTF-8) |
| `plusvalia_log.txt` | Bitácora con fechas, conteos y bloqueos |

### Fuente y criterios de búsqueda

- **Fuentes:** plusvalia.com (21 nov. 2026), icasas.ec y nuroa.com.ec (25 nov. 2026) y 47 casas de Facebook Marketplace registradas a mano el 9 dic. 2026 (`data/raw/marketplace_manual.csv`: captura de un integrante con ayuda de IA, bajo volumen, sin datos personales; sus términos prohíben la recolección automatizada, así que no hay scraper ni se puede ampliar de forma automática). MercadoLibre, Properati, Mitula, Trovit y Century 21 se descartaron porque prohíben o bloquean la extracción automatizada (detalle en el notebook, sección "Extracción").
- **Detalle de Plusvalía** (las otras fuentes usan la zona "Sur de Quito" de cada portal):
- **Operación:** venta. **Tipos:** `casas` y `departamentos` (se excluyen arriendos y terrenos desde la URL de búsqueda).
- **Sectores:** zona general `sur-de-quito` del portal + barrios del sur que el portal publica como zona aparte:
  `quitumbe, chillogallo, solanda, la-magdalena, guamani, la-ecuatoriana, la-argelia, san-bartolo, el-recreo, el-pintado, atahualpa`.
  URL de búsqueda: `https://www.plusvalia.com/venta/{tipo}/pichincha/quito/{sector}?page={n}`.
- **Fecha de extracción:** se registra por anuncio (`fecha_extraccion`).

### Extracción responsable

- Se respeta `robots.txt`: solo páginas de resultados 1–5 y fichas `/propiedades/...`; no se usan APIs internas.
- Pausa aleatoria de 4–7 s entre solicitudes.
- Si el sitio presenta un desafío anti-bot (Cloudflare), el scraper **no lo evade**: espera, reintenta una vez y, si persiste, se detiene guardando el progreso.
- No se almacenan nombres de anunciantes, teléfonos, WhatsApp ni correos; en la descripción se reemplazan por `[TEL]` / `[EMAIL]`.
- El HTML original se guarda solo localmente en `data/cache/` para poder reanudar y no se sube al repositorio.

## 2. Limpieza y deduplicación

Notebook: `notebooks/01_limpieza.ipynb` (fuente editable: `notebooks/01_limpieza.py`, formato `# %%`). Integra las cuatro fuentes en un esquema común y elimina la misma vivienda publicada en varios portales.
Salidas en `data/processed/`: `sur_quito_limpio.csv` (dataset final), `bitacora_limpieza.csv`, `registros_excluidos.csv`.

| Paso | Antes | Excluidos | Después |
|---|---|---|---|
| 0. Anuncios únicos por ID de cada fuente (Plusvalía 344 + icasas 189 + Nuroa 468 + Marketplace 47) | 1048 | 0 | 1048 |
| 0b. Nuroa: anuncios que ya están en icasas (mismo ID) | 1048 | 141 | 907 |
| 1. Venta + USD + precio + aviso individual | 907 | 10 | 897 |
| 2. Casa/Departamento; sin terrenos, edificios ni propiedades comerciales | 897 | 77 | 820 |
| 3a. Zona del portal y ubicación textual del sur (fuera Atahualpa, valles, barrios del norte…; Marketplace: sin Puengasí) | 820 | 79 | 741 |
| 3b. Coordenadas dentro del sur (lat −0.400 a −0.215, lng −78.600 a −78.490; Marketplace sin coordenadas se conserva) | 741 | 117 | 624 |
| 4. Precio de oferta entre 15k y 2M USD | 624 | 14 | 610 |
| 5. Deduplicación dentro y entre portales (precio, área, texto, título, distancia) | 610 | 53 | **557** |

Resultado: **557 inmuebles únicos** (385 casas, 172 departamentos; Plusvalía 303, icasas 119, Nuroa 92, Marketplace 43). Los 514 inmuebles de portales son los mismos de la versión anterior. Antes de deduplicar se completan campos faltantes leyendo la descripción (parqueaderos, pisos, dormitorios, áreas, año de construcción), sin leer cantidades de dinero. Los valores imposibles se pasan a `NaN` y el anuncio se conserva. Los pares de duplicados detectados están en `data/processed/pares_duplicados.csv`.

## 3. Análisis exploratorio

Notebook: `notebooks/02_eda.ipynb` (fuente: `notebooks/02_eda.py`). Figuras en `figures/`.
Al inicio se separa el **conjunto de prueba final** (80/20, `GroupShuffleSplit` por `grupo_inmueble`, semilla 42; IDs en `data/processed/split.csv`).
Todo análisis que relaciona variables con el precio, y el t-SNE, usa solo el entrenamiento.

Para regenerar un notebook desde su fuente `.py`: `python tools/py2nb.py notebooks/02_eda.py`.

## 4. Modelado y evaluación

Notebook: `notebooks/03_modelado.ipynb` (fuente: `notebooks/03_modelado.py`; ejecución ≈ 15 min).
Requiere además `scikit-learn`, `scipy`, `optuna`, `matplotlib` y `seaborn`.

* Pipeline: imputación (mediana + indicadores) → escalado / one-hot → `SelectKBest(f_regression)` → modelo, dentro de `TransformedTargetRegressor` (log del precio).
* Optimización con Optuna y `RepeatedKFold` 2 × 5. Comparación Ridge vs Random Forest con `RepeatedKFold` 10 × 10, Wilcoxon y t-test corregido de Nadeau-Bengio.

| Modelo | MAE CV 10×10 (USD) | MAE prueba (USD) | RMSE prueba (USD) | R² prueba |
|---|---|---|---|---|
| Baseline (mediana) | 51.6k | 66.8k | 115.2k | −0.11 |
| **Ridge (final)** | **28.7k** | **35.4k** | **62.9k** | **0.67** |
| Random Forest | 29.3k | 38.5k | 73.8k | 0.55 |

Errores del modelo final: entrenamiento MAPE 18.6 %, validación 23.9 %, prueba 26.6 %. Ridge vs Random Forest: Wilcoxon p = 0.030 (sin corregir), t corregido de Nadeau-Bengio p = 0.52; sin diferencia significativa con el test corregido, se elige el modelo más simple (Ridge). Antes de agregar Marketplace: CV 29.0k, prueba 37.1k (R² 0.64). La validación cruzada solo evalúa en anuncios de portales; la prueba sigue siendo de portales (partición congelada).
El pipeline usa log de las áreas, splines de latitud/longitud y TF-IDF del texto del anuncio (sin cantidades de dinero ni números).

## Diccionario de datos (crudo)

| Columna | Descripción | Unidad |
|---|---|---|
| `posting_id` | ID del anuncio en el portal | — |
| `fuente`, `url` | Portal y URL de la ficha (solo trazabilidad, **no** es predictor) | — |
| `fecha_extraccion` | Fecha de descarga de la ficha | AAAA-MM-DD |
| `dias_publicado`, `fecha_publicacion_aprox` | "Publicado hace N días" y fecha estimada | días / fecha |
| `status`, `posting_type` | Estado del aviso; `PROPERTY` (inmueble) o `DEVELOPMENT` (proyecto con varias unidades) | — |
| `tipo_inmueble` | Casa / Departamento según el portal | — |
| `operacion`, `moneda`, `precio` | Operación, moneda y **precio de oferta** (variable objetivo) | USD |
| `alicuota` | Expensas mensuales si se publican | USD/mes |
| `area_total_m2`, `area_construccion_m2` | Superficie total y cubierta | m² |
| `habitaciones`, `banos`, `medios_banos`, `estacionamientos` | Conteos | unidades |
| `antiguedad_anios` | Antigüedad (0 = a estrenar) | años |
| `ambientes`, `num_pisos` | Ambientes y número de pisos si se publican | unidades |
| `zona_portal`, `direccion_barrio`, `ubicacion_texto`, `ubicacion_jerarquia` | Ubicación según el portal | — |
| `latitud`, `longitud`, `visibilidad_ubicacion` | Coordenadas publicadas y su precisión (`EXACT`/aprox.) | grados |
| `marcado_duplicado_portal` | El portal marca el aviso como duplicado | bool |
| `sectores_busqueda`, `tipos_busqueda` | Búsquedas en las que apareció | — |
| `caracteristicas`, `caracteristicas_valor` | Amenidades (lista) y características con valor (JSON) | — |
| `descripcion` | Texto del anuncio sin teléfonos ni correos | — |

Valor vacío = **no publicado** (faltante), distinto de 0.
