# %% [markdown]
# # Predicción del precio de oferta de viviendas en el Sur de Quito
#
# **Proyecto ML 202610 — Machine Learning (USFQ) · Grupo 5: Sur de Quito**
#
# **Integrantes:** _(completar)_
#
# **Repositorio:** _(enlace al repositorio privado de GitHub)_
#
# Este notebook es el informe del proyecto. Contiene la motivación, la extracción de datos, la limpieza, el análisis exploratorio, el modelado, los resultados, las conclusiones y las referencias.

# %% [markdown]
# ## Introducción
#
# Comprar una vivienda es, para la mayoría de los hogares, la decisión financiera más grande de su vida. Aun así, en Quito no existe una fuente pública y actualizada de precios de transacción.
# Compradores y vendedores dependen de los anuncios publicados en portales inmobiliarios, donde el precio lo fija el propio vendedor y varía mucho entre inmuebles aparentemente parecidos.
# Esta **asimetría de información** dificulta saber si un precio pedido es razonable. Puede llevar a pagar de más, o a publicar un inmueble a un precio que no atrae compradores.
#
# El **Sur de Quito** es una de las zonas más pobladas de la ciudad y tiene una oferta de vivienda muy heterogénea. Conviven casas antiguas *renteras* con locales comerciales, conjuntos habitacionales de casas pequeñas y departamentos nuevos en barrios como Quitumbe.
# Por esa diversidad, una regla simple como "precio por metro cuadrado del barrio" describe mal el mercado, y vale la pena un modelo que combine varias características del inmueble.
#
# **Objetivo:** construir un dataset original de anuncios de casas y departamentos en venta en el Sur de Quito, extraído mediante *web scraping*, y entrenar modelos de regresión que estimen el **precio de oferta en USD** a partir de sus características (tamaño, habitaciones, baños, estacionamientos, antigüedad, ubicación y amenidades).
# El protocolo debe ser reproducible y sin fuga de información. Se comparan estadísticamente dos técnicas: regresión lineal regularizada (Ridge) y Random Forest.
#
# **Alcance:** el modelo estima **precios de oferta**, no precios de cierre ni avalúos profesionales. El precio final negociado suele ser distinto del publicado. Sus resultados son válidos solo para el sector y el periodo de los datos.

# %% [markdown]
# ## Configuración del entorno
# En **Google Colab**, esta celda clona el repositorio (privado) e instala las dependencias.
# El repositorio es privado, así que hay que guardar antes un *token* de GitHub con permiso de lectura en los **Secretos de Colab** (ícono de la llave en la barra lateral), con el nombre `GITHUB_TOKEN`.
# En una ejecución local, la celda no hace nada.

# %%
import os
import sys

REPO = "educedeno/proyecto-ml-sur-quito"

if "google.colab" in sys.modules:
    from google.colab import userdata

    token = userdata.get("GITHUB_TOKEN")
    nombre = REPO.split("/")[1]
    if not os.path.exists(nombre):
        os.system(f"git clone -q https://{token}@github.com/{REPO}.git")
    os.chdir(nombre)
    os.system("pip install -q optuna")
print("Directorio de trabajo:", os.getcwd())

# %% [markdown]
# ## Extracción de datos (web scraping)
#
# Hay tres scrapers, uno por fuente: `scraping/plusvalia_scraper.py`, `scraping/icasas_scraper.py` y `scraping/nuroa_scraper.py`. No se vuelven a ejecutar aquí, porque descargar todo con pausas de 4 a 7 s tarda más de una hora.
# Para repetir la extracción, cambie `EJECUTAR_SCRAPER = True` en la celda siguiente.
#
# **Fuentes usadas**
#
# | Portal | Búsqueda | Fecha | Anuncios únicos |
# |---|---|---|---|
# | [plusvalia.com](https://www.plusvalia.com) | zona "Sur de Quito" + 11 barrios del sur que el portal publica por separado. `https://www.plusvalia.com/venta/{tipo}/pichincha/quito/{sector}?page={n}` | 21 nov. 2026 | 344 |
# | [icasas.ec](https://www.icasas.ec) | zona "Sur de Quito" (el portal no tiene barrios del sur por separado). `https://www.icasas.ec/venta/{tipo}/quito/sur-quito/p_{n}` | 25 nov. 2026 | 189 |
# | [nuroa.com.ec](https://www.nuroa.com.ec) (buscador que agrega otros portales) | "quito-sur" + 12 barrios del sur, casas y departamentos. `https://www.nuroa.com.ec/venta/{tipo}-{barrio}?page={n}`. Solo páginas de resultados: su `robots.txt` prohíbe las fichas | 25 nov. 2026 | 468 (141 ya estaban en icasas con el mismo ID) |
#
# En ambos casos: operación *venta*; tipos *casas* y *departamentos* (se excluyen arriendos y terrenos desde la URL).
#
# **Fuentes revisadas y descartadas** (25 nov. 2026). El objetivo inicial eran unos 1000 anuncios, pero solo se usaron fuentes que permiten la extracción automatizada:
#
# | Fuente | Motivo |
# |---|---|
# | Facebook Marketplace (scraper) | Exige iniciar sesión y sus términos prohíben la recolección automatizada, así que no se construyó un scraper. **Excepción posterior:** el 9 dic. 2026 un integrante registró 47 casas del sur (43 usables) con ayuda de IA, en bajo volumen y sin datos personales, para tener más casas de precio medio-alto. Es una captura limitada y los términos de Meta prohíben la recolección automatizada; los vendedores son particulares y casi todas son casas renteras (ver sección 1.0b). |
# | MercadoLibre Ecuador | Su `robots.txt` bloquea explícitamente a los agentes de IA (`ClaudeBot`, `Claude-User`, `GPTBot`...). |
# | Properati / Proppit, RE/MAX, Mitula, Trovit | Responden 403/401 (acceso bloqueado) a solicitudes automatizadas; usar un navegador con sesión para pasar ese bloqueo sería evadirlo. |
# | Century 21 Ecuador | Su `robots.txt` declara `ai-train=no` y bloquea a `ClaudeBot`. |
# | Encuentra24, OLX | No operan en Ecuador. |
# | Plusvalía (ampliación) | Ya se extrajeron todos sus anuncios del sur; al intentar consultar más, el sitio mostró el desafío de Cloudflare y no se evadió. |
#
# **Proceso:** (1) **índice**: recorre las páginas de resultados y guarda el ID y la URL de cada anuncio; (2) **detalle**: visita cada ficha y extrae precio, ubicación, coordenadas, áreas, habitaciones, baños, antigüedad y características.
# En Plusvalía las coordenadas están en el objeto de datos de la página; en icasas, en el botón "Ver mapa".
#
# **Extracción responsable:** se respetó el `robots.txt` de cada portal (en Plusvalía solo las páginas de resultados 1–5 y las fichas; no se usaron APIs internas) y se esperó entre 4 y 7 s entre solicitudes.
# Si aparecía un desafío anti-bot o un bloqueo, el scraper **no lo evadía**: esperaba, reintentaba una vez y, si persistía, se detenía. No se guardaron nombres, teléfonos ni correos de los anunciantes; en las descripciones se reemplazaron por `[TEL]` y `[EMAIL]`.
# El HTML original solo se guarda localmente y no se sube al repositorio.
#
# Como muchas inmobiliarias publican el mismo aviso en los dos portales, la sección 1 elimina los duplicados entre portales.

# %%
from pathlib import Path

import pandas as pd

EJECUTAR_SCRAPER = False
if EJECUTAR_SCRAPER:
    os.system("python scraping/plusvalia_scraper.py")
    os.system("python scraping/icasas_scraper.py")
    os.system("python scraping/nuroa_scraper.py")

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
idx = pd.read_csv(ROOT / "data" / "raw" / "plusvalia_index.csv", dtype=str)
raw = pd.read_csv(ROOT / "data" / "raw" / "plusvalia_sur_quito_raw.csv", dtype={"posting_id": str})
idx_ic = pd.read_csv(ROOT / "data" / "raw" / "icasas_index.csv", dtype=str)
raw_ic = pd.read_csv(ROOT / "data" / "raw" / "icasas_sur_quito_raw.csv", dtype={"posting_id": str})
print("Plusvalía")
print(f"  Filas del índice (anuncio × búsqueda): {len(idx)}")
print(f"  Anuncios únicos por ID del portal:     {idx['posting_id'].nunique()}")
print(f"  Fichas descargadas:                    {len(raw)}")
print("icasas")
print(f"  Filas del índice (anuncio × búsqueda): {len(idx_ic)}")
print(f"  Anuncios únicos por ID del portal:     {idx_ic['posting_id'].nunique()}")
print(f"  Fichas descargadas:                    {len(raw_ic)}")
raw_nu = pd.read_csv(ROOT / "data" / "raw" / "nuroa_sur_quito_raw.csv", dtype={"posting_id": str})
print("Nuroa (solo páginas de resultados)")
print(f"  Anuncios únicos:                       {len(raw_nu)}")
print("\nAnuncios encontrados por búsqueda en Plusvalía:")
idx.groupby(["tipo_busqueda", "sector_busqueda"]).size().unstack(0).fillna(0).astype(int)
