# Predicción de precios de oferta de viviendas — Sur de Quito (Grupo 5)

Proyecto ML 202610 (USFQ).

## Notebook

[`notebooks/proyecto_ml_sur_quito.ipynb`](notebooks/proyecto_ml_sur_quito.ipynb) —
[Abrir en Google Colab](https://colab.research.google.com/github/educedeno/proyecto-ml-sur-quito/blob/main/notebooks/proyecto_ml_sur_quito.ipynb)

El repositorio es privado: en Colab, guardar un token de GitHub con permiso de lectura en **Secretos de Colab**
con el nombre `GITHUB_TOKEN` y ejecutar todo.

## Estructura

```
notebooks/proyecto_ml_sur_quito.ipynb  # informe
scraping/                              # código de extracción
tools/                                 # código de procesamiento
data/raw/                              # datos extraídos
data/processed/                        # dataset procesado y partición train/test
requirements.txt                       # dependencias
```

## Reproducir

```bash
pip install -r requirements.txt

# Extracción (data/raw/)
python scraping/plusvalia_scraper.py
python scraping/icasas_scraper.py
python scraping/nuroa_scraper.py

# Procesamiento (data/processed/)
python tools/extraer_extra.py
python tools/enriquecer_osm.py
python scraping/fotos_portada.py
python tools/clip_zero_shot.py

# Análisis: ejecutar notebooks/proyecto_ml_sur_quito.ipynb
```

## Procedencia

- **Fuentes:** plusvalia.com (21 nov. 2026), icasas.ec y nuroa.com.ec (25 nov. 2026). Facebook Marketplace, MercadoLibre, Properati, Mitula, Trovit y Century 21 se descartaron porque prohíben o bloquean la extracción automatizada (detalle en el notebook, sección "Extracción").
- **Detalle de Plusvalía** (las otras fuentes usan la zona "Sur de Quito" de cada portal):
- **Operación:** venta. **Tipos:** `casas` y `departamentos` (se excluyen arriendos y terrenos desde la URL de búsqueda).
- **Sectores:** zona general `sur-de-quito` del portal + barrios del sur que el portal publica como zona aparte:
  `quitumbe, chillogallo, solanda, la-magdalena, guamani, la-ecuatoriana, la-argelia, san-bartolo, el-recreo, el-pintado, atahualpa`.
  URL de búsqueda: `https://www.plusvalia.com/venta/{tipo}/pichincha/quito/{sector}?page={n}`.
- **Fecha de extracción:** se registra por anuncio (`fecha_extraccion`).

## Deduplicación

Se elimina la misma vivienda publicada con distintas URL o en varios portales (precio, área, texto, título y distancia).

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

Resultado: **514 inmuebles únicos** tras deduplicar y **373 dentro del alcance del modelo** (233 casas, 140 departamentos): 293 de entrenamiento y 80 de prueba.

## Diccionario de datos (`data/processed/sur_quito_limpio.csv`)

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

Valor vacío = no publicado (faltante), distinto de 0.
