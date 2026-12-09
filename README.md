# Predicción de precios de oferta de viviendas — Sur de Quito (Grupo 5)

Proyecto ML 202610 (USFQ). Estimación del **precio de oferta** (USD) de casas y departamentos en venta
en el Sur de Quito a partir de anuncios inmobiliarios en línea. Repositorio **privado**: los datos se usan
solo con fines académicos dentro del curso.

## Notebook (informe)

[`notebooks/proyecto_ml_sur_quito.ipynb`](notebooks/proyecto_ml_sur_quito.ipynb) —
[Abrir en Google Colab](https://colab.research.google.com/github/educedeno/proyecto-ml-sur-quito/blob/main/notebooks/proyecto_ml_sur_quito.ipynb)

En Colab: guardar un token de GitHub con permiso de lectura de este repositorio en **Secretos de Colab** con el
nombre `GITHUB_TOKEN` y ejecutar todo (≈ 15 min). La primera celda clona el repositorio e instala las dependencias.

## Estructura

```
notebooks/proyecto_ml_sur_quito.ipynb  # informe: limpieza, EDA, modelado, resultados, conclusiones y referencias
scraping/                              # extracción: plusvalia_scraper.py, icasas_scraper.py, nuroa_scraper.py, fotos_portada.py
tools/                                 # procesamiento: extraer_extra.py, enriquecer_osm.py, clip_zero_shot.py
data/raw/                              # salida de los scrapers (CSV)
data/external/                         # puntos de interés de OpenStreetMap
data/processed/                        # dataset limpio, bitácora, excluidos, duplicados y partición train/test
requirements.txt                       # dependencias
```

## Cómo reproducir

```bash
pip install -r requirements.txt

# 1. Extracción (genera data/raw/; reanudable; el HTML descargado queda en data/cache/, que no se sube)
python scraping/plusvalia_scraper.py
python scraping/icasas_scraper.py
python scraping/nuroa_scraper.py

# 2. Variables adicionales (generan data/processed/)
python tools/extraer_extra.py          # datos extra de las fichas ya descargadas
python tools/enriquecer_osm.py         # entorno urbano (OpenStreetMap)
python scraping/fotos_portada.py       # foto principal de cada anuncio (a data/cache/)
python tools/clip_zero_shot.py         # variables de la foto con CLIP

# 3. Limpieza, EDA y modelado
# ejecutar notebooks/proyecto_ml_sur_quito.ipynb
```

## Procedencia de los datos

### Fuentes, criterios de búsqueda y fechas

- **Fuentes:** plusvalia.com (21 nov. 2026), icasas.ec y nuroa.com.ec (25 nov. 2026). Facebook Marketplace, MercadoLibre, Properati, Mitula, Trovit y Century 21 se descartaron porque prohíben o bloquean la extracción automatizada (detalle en el notebook, sección "Extracción").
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

## Limpieza y deduplicación

Se integran las tres fuentes en un esquema común y se elimina la misma vivienda publicada con distintas URL o en
varios portales (comparando precio, área, texto, título y distancia). Detalle en la sección 1 del notebook.

| Paso | Antes | Excluidos | Después |
|---|---|---|---|
| 0. Anuncios únicos por ID de cada fuente (Plusvalía 344 + icasas 189 + Nuroa 468) | 1001 | 0 | 1001 |
| 0b. Nuroa: anuncios que ya están en icasas (mismo ID) | 1001 | 141 | 860 |
| 1. Venta + USD + precio + aviso individual | 860 | 10 | 850 |
| 2. Casa/Departamento; sin terrenos, edificios ni propiedades comerciales | 850 | 76 | 774 |
| 3a. Zona del portal y ubicación textual del sur (fuera Atahualpa, valles, barrios del norte…) | 774 | 76 | 698 |
| 3b. Coordenadas dentro del sur (lat −0.400 a −0.215, lng −78.600 a −78.490) | 698 | 117 | 581 |
| 4. Precio de oferta entre 15k y 2M USD | 581 | 14 | 567 |
| 5. Deduplicación dentro y entre portales (precio, área, texto, título, distancia) | 567 | 53 | 514 |
| 6. Regla de alcance: 3 o más de 7 campos clave faltantes | 514 | 98 | 416 |
| 7. Regla de alcance: área construida > 515 m² (P90 del entrenamiento) | 416 | 43 | **373** |

Resultado: **514 inmuebles únicos** tras deduplicar y **373 dentro del alcance del modelo** (233 casas, 140 departamentos; Plusvalía 274, icasas 93, Nuroa 6): 293 de entrenamiento y 80 de prueba. Antes de deduplicar se completan campos faltantes leyendo la descripción (parqueaderos, pisos, dormitorios, áreas, año de construcción), sin leer cantidades de dinero. Los valores imposibles se pasan a `NaN` y el anuncio se conserva. Los pares de duplicados detectados están en `data/processed/pares_duplicados.csv`.

## Resultados

| Modelo | MAE CV 10×10 (USD) | MAPE CV 10×10 | MAE prueba (USD) | RMSE prueba (USD) | R² prueba | MAPE prueba |
|---|---|---|---|---|---|---|
| Baseline (mediana) | 38.0k | — | 43.7k | 64.0k | −0.06 | 47.9 % |
| **Ridge (final)** | **17.2k** | **16.6 %** | **22.3k** | **38.7k** | **0.61** | **20.2 %** |
| Random Forest | 20.5k | 19.5 % | 25.8k | 45.1k | 0.47 | 22.8 % |

Errores del modelo final (MAPE): entrenamiento 12.2 %, validación 16.6 %, prueba 20.2 %. Ridge vs Random Forest: Wilcoxon p ≈ 2·10⁻¹⁵, t corregido de Nadeau-Bengio p = 0.005; Ridge es significativamente mejor y se elige como modelo final (alpha ≈ 0.006, k = 54).

## Diccionario de datos

### Dataset procesado (`data/processed/sur_quito_limpio.csv`)

| Columna(s) | Descripción | Unidad |
|---|---|---|
| `posting_id`, `fuente`, `url`, `fecha_extraccion` | Identificador, portal, URL y fecha de descarga (solo trazabilidad, **no** son predictores) | — |
| `grupo_inmueble` | Identificador del inmueble tras deduplicar (mantiene juntos sus registros al separar train/test) | — |
| `fecha_publicacion_aprox`, `dias_publicado` | Fecha estimada de publicación y días publicado | fecha / días |
| `titulo`, `descripcion`, `texto_modelo` | Texto del anuncio (sin teléfonos ni correos) y texto normalizado | — |
| `direccion_barrio`, `ubicacion_texto`, `zona_portal`, `latitud`, `longitud` | Ubicación publicada | — / grados |
| `precio` | **Precio de oferta** (variable objetivo) | USD |
| `tipo_inmueble`, `es_casa` | Casa o Departamento (`es_casa` = 1 si es casa) | — |
| `area_total_m2`, `area_construccion_m2` | Superficie del terreno y construida | m² |
| `habitaciones`, `banos`, `medios_banos`, `estacionamientos`, `num_pisos`, `piso_ubicacion` | Conteos | unidades |
| `antiguedad_anios`, `a_estrenar` | Antigüedad (0 = a estrenar) e indicador de a estrenar | años / 0-1 |
| `uso_mixto` | Casa rentera o con locales comerciales | 0-1 |
| `caracteristicas`, `amen_*` | Lista de amenidades e indicadores de amenidades presentes en ambos portales | — / 0-1 |
| `clip_*` | Variables de la foto principal obtenidas con CLIP (zero-shot) | probabilidad 0-1 |
| `osm_dist_*_km`, `osm_*_500m` | Distancia a puntos de interés y número de ellos a 500 m (OpenStreetMap) | km / conteo |
| `n_fotos`, `anunciante_inmobiliaria`, `aviso_destacado`, `anuncios_del_anunciante` | Datos de la ficha del anuncio | conteo / 0-1 |
| `credito_vis_vip`, `ascensor`, `amueblado` | Indicadores leídos de la ficha | 0-1 |
| `frente_m`, `fondo_m` | Frente y fondo del terreno si se publican | m |

Valor vacío = **no publicado** (faltante), distinto de 0.

### Datos crudos (`data/raw/`)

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
