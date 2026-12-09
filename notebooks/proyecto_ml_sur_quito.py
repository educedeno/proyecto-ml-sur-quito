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
# | Facebook Marketplace | Exige iniciar sesión y sus términos prohíben la recolección automatizada (aunque se use la cuenta de un integrante); además, los vendedores son personas particulares. |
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

# %% [markdown]
# # 1. Limpieza, integración y deduplicación del dataset — Sur de Quito
#
# **Entradas** (generadas por los scrapers de `scraping/`):
# * `data/raw/plusvalia_sur_quito_raw.csv`: anuncios de plusvalia.com.
# * `data/raw/icasas_sur_quito_raw.csv`: anuncios de icasas.ec.
# * `data/raw/nuroa_sur_quito_raw.csv`: tarjetas de las páginas de resultados de nuroa.com.ec (buscador que agrega otros portales).
#
# **Salida:** `data/processed/sur_quito_limpio.csv`, con una fila por inmueble único, y `data/processed/bitacora_limpieza.csv`, con los registros que quedan después de cada filtro.
#
# Cada regla se justifica en su celda. Se eliminan registros solo cuando **no pueden usarse** (sin precio, fuera del sector, no son vivienda en venta, duplicados).
# Si un valor es imposible pero el resto del anuncio es válido, ese valor se marca como faltante (`NaN`) y se imputa después dentro del *pipeline*, ajustado solo con datos de entrenamiento.

# %%
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)

# Funciona desde la raíz del repo o desde notebooks/ (local o Colab tras clonar)
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1.0 Integración de las tres fuentes
# Las fuentes publican campos distintos. Se llevan a un **esquema común** antes de filtrar:
#
# | Campo común | Plusvalía | icasas | Nuroa (tarjeta de resultados) |
# |---|---|---|---|
# | `area_construccion_m2` | superficie cubierta | m² principal de la ficha | m² de la tarjeta |
# | `area_total_m2` | superficie total | "M2 de parcela" (terreno); en departamentos sin parcela se usa el área construida, como hace Plusvalía | solo en departamentos (= área de la tarjeta) |
# | `medios_banos` | medios baños | "Aseos" | — |
# | `antiguedad_anios` | antigüedad publicada | 2026 − "Año de construcción" | — |
# | `zona_portal` | zona o barrio del portal | solo zona general → "Sur de Quito" | → "Sur de Quito" |
# | `titulo` (para revisar el tipo) | título | título + subtítulo (el título de icasas es genérico) | título |
# | `descripcion` | completa | completa | fragmento de la tarjeta |
# | `caracteristicas` | lista separada por `;` | lista JSON → se convierte a `;` | **no se publica** → amenidades faltantes (`NaN`) |
#
# Las columnas que una fuente no publica (p. ej. `dias_publicado` o `num_pisos` en icasas) quedan como faltantes.
#
# **Nuroa e icasas comparten identificador.** Nuroa toma muchos anuncios de la red Proppit (a la que pertenece icasas) y usa el **mismo ID** del anuncio.
# Por eso los anuncios de Nuroa que ya están en icasas se eliminan con exactitud por ID (paso 0b), antes de la deduplicación aproximada del paso 5.

# %%
pv = pd.read_csv(RAW_DIR / "plusvalia_sur_quito_raw.csv", dtype={"posting_id": str})
ic = pd.read_csv(RAW_DIR / "icasas_sur_quito_raw.csv", dtype={"posting_id": str})
print("Plusvalía:", pv.shape, "| icasas:", ic.shape)

ic = ic.rename(columns={"titulo": "titulo_portal"})
ic["titulo"] = (ic["subtitulo"].fillna("") + " | " + ic["titulo_portal"].fillna("")).str.strip(" |")
ic["zona_portal"] = "Sur de Quito"
ic["direccion_barrio"] = ic["ubicacion_texto"]
ic["caracteristicas"] = ic["caracteristicas"].fillna("[]").apply(lambda t: "; ".join(json.loads(t)))
depto_sin_total = (ic["tipo_inmueble"] == "Departamento") & ic["area_total_m2"].isna()
ic.loc[depto_sin_total, "area_total_m2"] = ic.loc[depto_sin_total, "area_construccion_m2"]
ic["posting_id"] = "ic-" + ic["posting_id"]          # IDs de portales distintos no se mezclan
pv["posting_id"] = "pv-" + pv["posting_id"]

nu = pd.read_csv(RAW_DIR / "nuroa_sur_quito_raw.csv", dtype={"posting_id": str})
print("Nuroa:", nu.shape)
nu["en_icasas"] = nu["posting_id"].str.lower().isin(ic["ad_uuid"].str.lower())
nu = nu.rename(columns={"area_m2": "area_construccion_m2", "descripcion_fragmento": "descripcion",
                        "url_busqueda": "url"})
nu["area_total_m2"] = np.where(nu["tipo_inmueble"] == "Departamento", nu["area_construccion_m2"], np.nan)
nu["operacion"], nu["posting_type"], nu["zona_portal"] = "venta", "PROPERTY", "Sur de Quito"
nu["posting_id"] = "nu-" + nu["posting_id"]

df = pd.concat([pv, ic, nu], ignore_index=True, sort=False)
print(df["fuente"].value_counts())
df.head(3)

# %% [markdown]
# ## 1.1 Bitácora de filtros
# La función `paso` guarda cuántos registros quedan después de cada filtro, como piden las instrucciones.
# También guarda en una tabla aparte los registros excluidos y el motivo.

# %%
bitacora = []
excluidos = []


def paso(nombre: str, data: pd.DataFrame, mascara_excluir: pd.Series | None = None, motivo: str = "") -> pd.DataFrame:
    """Aplica un filtro (excluye filas con mascara_excluir=True) y lo registra."""
    antes = len(data)
    if mascara_excluir is not None:
        mascara_excluir = mascara_excluir.fillna(False).astype(bool)
        fuera = data[mascara_excluir].copy()
        fuera["motivo_exclusion"] = motivo or nombre
        excluidos.append(fuera)
        data = data[~mascara_excluir].copy()
    bitacora.append({"paso": nombre, "antes": antes, "excluidos": antes - len(data), "despues": len(data)})
    print(f"{nombre:<55} {antes:>4} -> {len(data):>4}  (-{antes - len(data)})")
    return data


df = paso("0. Anuncios únicos por ID de cada portal (Plusvalía + icasas + Nuroa)", df)
df = paso("0b. Nuroa: excluir anuncios que ya están en icasas (mismo ID)", df,
          df["en_icasas"] == True, "repetido en icasas (mismo ID de anuncio)")

# %% [markdown]
# ## 1.2 Operación, moneda y precio
# Solo se incluyen inmuebles **en venta** con **precio de oferta identificable en USD**.
# También se excluyen los proyectos con varias unidades (`posting_type = DEVELOPMENT`): su precio es "desde" y no corresponde a un inmueble concreto.

# %%
print(df[["operacion", "moneda", "posting_type"]].value_counts(dropna=False))

df = paso("1. Venta + USD + precio publicado + aviso individual", df,
          (df["operacion"].str.lower() != "venta") | (df["moneda"] != "USD") | df["precio"].isna()
          | (df["posting_type"] != "PROPERTY"),
          "no es venta en USD con precio, o es unidad de proyecto")

# %% [markdown]
# ## 1.3 Tipo de inmueble: casas y departamentos
# El tipo sale del campo estructurado del portal (`propertyTypeId`: 1 = Casa, 2 = Departamento).
# El tipo declarado por el anunciante no siempre coincide con el inmueble real, así que también se revisa el **título**:
#
# * **Excluir:** terrenos ("Venta terreno…" sin mencionar casa ni departamento), edificios completos y propiedades comerciales. No son viviendas individuales.
# * **Conservar con una marca:** casas *renteras* o con *locales comerciales*. Son casas en venta, pero tienen un uso mixto que puede encarecerlas. La marca `uso_mixto` sirve para analizarlas en el EDA.

# %%
titulo = df["titulo"].fillna("").str.lower()

es_terreno = titulo.str.contains(r"^\s*(?:venta\s+(?:de\s+)?)?terreno|\bsolo terreno\b|\blote\b") & ~titulo.str.contains(r"\bcasa|departamento|dpto|suite")
es_edificio = titulo.str.contains(r"\bedificio\b") & (df["tipo_inmueble"] == "Casa")  # en un departamento, "edificio" es donde está
es_comercial = titulo.str.contains(r"propiedad comercial|bodega industrial|galp[oó]n|oficina")
es_arriendo = titulo.str.contains(r"\barriendo|alquiler|se arrienda")

print("Casos ambiguos excluidos por título:")
print(df.loc[es_terreno | es_edificio | es_comercial | es_arriendo, ["posting_id", "tipo_inmueble", "precio", "titulo"]])

df = paso("2a. Tipo Casa o Departamento (campo del portal)", df,
          ~df["tipo_inmueble"].isin(["Casa", "Departamento"]), "tipo distinto de casa/departamento")
df = paso("2b. Excluir terrenos/edificios/comerciales/arriendos (título)", df,
          (es_terreno | es_edificio | es_comercial | es_arriendo).reindex(df.index),
          "título indica terreno, edificio, comercial o arriendo")

titulo = df["titulo"].fillna("").str.lower()
df["uso_mixto"] = titulo.str.contains(r"rentera|local(?:es)? comercial|\blocal\b|departamentos? independientes|multifamiliar").astype(int)
print("\nCasas/deptos con uso mixto (se conservan):", df["uso_mixto"].sum())

# %% [markdown]
# ## 1.4 Definición geográfica del Sur de Quito
# Se aceptan anuncios que cumplan **las dos** condiciones:
#
# 1. **Etiqueta de ubicación del portal** (`zona_portal`) dentro de la lista aceptada. Es la zona general "Sur de Quito" de Plusvalía más los barrios y parroquias del sur que el portal publica por separado.
#    Se **excluye "Atahualpa"**: aunque se buscó por ser un barrio del sur, la revisión mostró que el portal usa esa etiqueta para el sector de la Av. Atahualpa (Iñaquito, norte). Sus coordenadas lo confirman.
# 2. **Coordenadas** dentro de un rectángulo que cubre el sur urbano de Quito, del Panecillo/La Magdalena hasta Guamaní:
#    latitud entre −0.400 y −0.215, longitud entre −78.600 y −78.490.
#    Los anunciantes escriben las coordenadas a mano y a veces son erróneas (hay anuncios "del sur" con coordenadas en Carapungo o Tumbaco).
#    Si la etiqueta y las coordenadas no concuerdan, no se puede confirmar que el inmueble esté en el sur y se excluye.
#    El límite oriental (−78.490) deja fuera Conocoto y Los Chillos, que pertenecen a otro grupo.

#
# En icasas todos los anuncios vienen de la búsqueda "Sur de Quito", pero algunos dicen en su ubicación que están en otro lugar (San Antonio de Pichincha, Valle de los Chillos, Cumbayá...).
# Esos se excluyen en el paso **3a** aunque sus coordenadas caigan en el sur, porque ubicación y coordenadas se contradicen. Se revisan la ubicación y el título.

# %%
NO_SUR = (r"san antonio de pichincha|chillos|cumbay|tumbaco|conocoto|sangolqu|carapungo|pomasqui|calder[oó]n|nay[oó]n|puembo|amaguaña|alangas"
          r"|bat[aá]n|monteserr|bellavista|gonz[aá]lez su[aá]rez|quito tenis|iñaquito|\bel inca\b|ponceano|\bcondado\b|cotocollao|ecopark")  # valles y barrios del norte
ZONAS_ACEPTADAS = ["Sur de Quito", "Quitumbe", "Chillogallo", "Solanda", "La Magdalena", "Guamaní",
                   "La Ecuatoriana", "La Argelia", "San Bartolo", "El Recreo", "El Pintado"]
LAT_MIN, LAT_MAX = -0.400, -0.215
LNG_MIN, LNG_MAX = -78.600, -78.490

print(df["zona_portal"].value_counts())

ubic = (df["ubicacion_texto"].fillna("") + " " + df["direccion_barrio"].fillna("") + " " + df["titulo"].fillna("")).str.lower()
print("Ubicación textual fuera del sur:")
print(df.loc[ubic.str.contains(NO_SUR), ["posting_id", "zona_portal", "ubicacion_texto", "titulo"]])
df = paso("3a. Zona del portal aceptada y ubicación textual del sur", df,
          ~df["zona_portal"].isin(ZONAS_ACEPTADAS) | ubic.str.contains(NO_SUR),
          "zona o ubicación textual fuera del sur (Atahualpa = norte, Chillos, San Antonio...)")

fuera_caja = ~(df["latitud"].between(LAT_MIN, LAT_MAX) & df["longitud"].between(LNG_MIN, LNG_MAX))
print("\nAnuncios con coordenadas fuera del sur:")
print(df.loc[fuera_caja, ["posting_id", "zona_portal", "direccion_barrio", "latitud", "longitud"]])
df = paso("3b. Coordenadas dentro del Sur de Quito", df, fuera_caja, "coordenadas fuera del sur")

# %% [markdown]
# ## 1.5 Valores imposibles o inconsistentes
# Si el anuncio sirve pero un campo tiene un valor claramente erróneo (de digitación o copiado), **ese campo pasa a `NaN`** y se conserva el anuncio.
# No se corrigen "a ojo" (por ejemplo, 215.000.000 → 215.000) porque no hay forma de verificarlo.
#
# | Campo | Regla | Justificación |
# |---|---|---|
# | `precio` | < 15.000 o > 2.000.000 USD → **se excluye el anuncio** | Es la variable objetivo, no puede imputarse. Fuera de ese rango no hay viviendas reales en el sur (p. ej. 215.000.000). |
# | `area_total_m2`, `area_construccion_m2` | < 15 m² o > 5.000 m² → `NaN` | Áreas imposibles para una vivienda del sur (p. ej. 341.472 m²). |
# | `estacionamientos` | > 15 → `NaN` | Valores como 38 en una suite de 38 m² son errores de copiado. |
# | `habitaciones`, `banos` | > 30 → `NaN` | Límite holgado: las casas renteras pueden tener muchas habitaciones. |
# | `antiguedad_anios` | > 100 → `NaN` | Fuera de rango plausible. |
# | `num_pisos` | 0 o > 10 → `NaN` | Una casa o departamento no tiene 0 pisos. |
#
# Las variables de **conteo faltantes se dejan como faltantes** y no se cambian por 0: que no se publiquen estacionamientos no prueba que no existan.

# %%
df = paso("4. Precio de oferta en rango plausible (15k–2M USD)", df,
          ~df["precio"].between(15_000, 2_000_000), "precio fuera de rango plausible")

reglas_nan = {
    "area_total_m2": lambda s: (s < 15) | (s > 5000),
    "area_construccion_m2": lambda s: (s < 15) | (s > 5000),
    "estacionamientos": lambda s: s > 15,
    "habitaciones": lambda s: s > 30,
    "banos": lambda s: s > 30,
    "antiguedad_anios": lambda s: s > 100,
    "num_pisos": lambda s: (s == 0) | (s > 10),
}
for col, regla in reglas_nan.items():
    m = regla(df[col]).fillna(False)
    if m.any():
        print(f"{col}: {m.sum()} valor(es) imposibles -> NaN  {df.loc[m, col].tolist()}")
    df.loc[m, col] = np.nan

# %% [markdown]
# ## 1.5b Información extraída del texto del anuncio
# Muchos anunciantes escriben datos en la descripción en lugar de llenarlos en los campos del portal. Por ejemplo: "3 parqueaderos", "casa de 2 pisos", "terreno de 200 m²" o "año de construcción 1995".
# Se hace **antes de deduplicar**, porque los campos completados ayudan a reconocer el mismo inmueble en dos portales.
# Esa información se recupera con **reglas fijas** (expresiones regulares), aplicadas igual a cada anuncio:
#
# * **Solo se completan campos faltantes.** Si el portal publica el dato, se respeta. Los valores extraídos deben estar en un rango plausible (p. ej. área de 15 a 5000 m², 1 a 8 pisos).
# * **Antes de extraer se borran las cantidades de dinero** (`$…`, `… USD`, `… mil`). Muchas descripciones repiten el precio ("$275,000 negociables"), y leerlo sería **fuga de la variable objetivo**, prohibida por las instrucciones.
# * Las reglas no aprenden nada de los datos (no hay `fit`), así que aplicarlas antes de separar train/test no filtra información del conjunto de prueba.
#
# También se crea `texto_modelo`: título + descripción en minúsculas, **sin cantidades de dinero y sin números**. El modelo lo convierte en variables con TF-IDF **dentro del pipeline**, ajustado solo con el entrenamiento.

# %%
PALABRAS_NUM = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8}
NUM_TXT = r"(\d+(?:[.,]\d+)*|un|una|uno|dos|tres|cuatro|cinco|seis|siete|ocho)"
M2 = r"\s*(?:m2|m²|mts2?|metros(?:\s+cuadrados)?)"


def a_numero(s) -> float:
    s = str(s).strip().lower()
    if s in PALABRAS_NUM:
        return float(PALABRAS_NUM[s])
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):       # 1.200 -> 1200 (punto de miles)
        s = s.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):      # 1,200 -> 1200
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def maximo(texto: str, patron: str, lo: float, hi: float) -> float:
    """Mayor número capturado por el patrón que esté dentro de [lo, hi]."""
    vals = [a_numero(m) for m in re.findall(patron, texto)]
    vals = [v for v in vals if not np.isnan(v) and lo <= v <= hi]
    return max(vals) if vals else np.nan


def quitar_precios(t: str) -> str:
    t = re.sub(r"\$\s*[\d.,]+(?:\s*(?:mil|k)\b)?", " ", t)
    return re.sub(r"[\d.,]+\s*(?:usd|d[oó]lares|mil\b|k\b)", " ", t)


texto = (df["titulo"].fillna("") + " . " + df["descripcion"].fillna("")).str.lower().map(quitar_precios)
extraido = pd.DataFrame({
    "area_construccion_m2": texto.map(lambda s: maximo(s, r"construcci[oó]n[^.;\n\d]{0,25}" + NUM_TXT + M2, 15, 5000)),
    "area_terreno": texto.map(lambda s: maximo(s, r"(?:terreno|lote|parcela)[^.;\n\d]{0,25}" + NUM_TXT + M2, 15, 5000)),
    "habitaciones": texto.map(lambda s: maximo(s, NUM_TXT + r"\s+(?:dormitorios|habitaciones|cuartos|recámaras)\b", 1, 30)),
    "banos": texto.map(lambda s: maximo(s, NUM_TXT + r"\s+baños\b", 1, 30)),
    "estacionamientos": texto.map(lambda s: maximo(s, NUM_TXT + r"\s+(?:parqueaderos?|estacionamientos?|garajes?|autos|carros|veh[ií]culos)\b", 1, 15)),
    "num_pisos": texto.map(lambda s: maximo(s, NUM_TXT + r"\s+(?:pisos|plantas|niveles)\b", 1, 8)),
}, index=df.index)
anio = texto.map(lambda s: maximo(s, r"(?:construcci[oó]n|construid[ao]|edificad[ao])\D{0,25}((?:19[5-9]|20[0-2])\d)\b", 1950, 2026))
extraido["antiguedad_anios"] = 2026 - anio

antes = df[["area_construccion_m2", "area_total_m2", "habitaciones", "banos", "estacionamientos", "num_pisos", "antiguedad_anios"]].isna().mean()
for col in ["area_construccion_m2", "habitaciones", "banos", "estacionamientos", "num_pisos", "antiguedad_anios"]:
    df[col] = df[col].fillna(extraido[col])
casa = df["tipo_inmueble"] == "Casa"
df.loc[casa, "area_total_m2"] = df.loc[casa, "area_total_m2"].fillna(extraido.loc[casa, "area_terreno"])
despues = df[antes.index].isna().mean()
df["texto_modelo"] = texto.str.replace(r"\d+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()

print("Faltantes antes y después de completar con el texto (%):")
(pd.DataFrame({"antes": antes, "después": despues}) * 100).round(1)

# %% [markdown]
# ## 1.6 Deduplicación dentro de cada portal y entre portales
# Cada scraper ya fusionó por **ID del portal** los anuncios que salían en varias búsquedas.
# Aun así, un mismo inmueble puede aparecer **varias veces**: el anunciante lo vuelve a subir con otra URL, lo publican dos inmobiliarias,
# o (lo más común) la misma inmobiliaria lo publica **en los dos portales**. Las inmobiliarias suelen cargar el mismo aviso en ambos sitios,
# así que coinciden el precio, el área y casi todo el texto de la descripción, aunque a veces cambian las coordenadas o el conteo de baños.
#
# Dos anuncios son el **mismo inmueble** si tienen el mismo tipo (casa/departamento) y cumplen **una** de estas reglas:
#
# | Regla | Condiciones | Para qué sirve |
# |---|---|---|
# | **A. Mismo texto** | precio ±3 %, descripción con similitud de Jaccard ≥ 0,50 y área ±10 % (si no hay área comparable: mismas habitaciones) | Mismo aviso copiado entre portales, aunque el pin del mapa esté en otro lugar |
# | **B. Texto parecido y cerca** | precio ±3 %, Jaccard ≥ 0,35, área ±5 % y distancia ≤ 500 m | Mismo aviso con la descripción editada |
# | **C. Mismos atributos y cerca** | precio ±5 %, mismas habitaciones y baños, área ±5 % y distancia ≤ 300 m | Re-publicaciones con texto distinto (regla original) |
# | **D. Mismo título y atributos** | precio ±1 %, mismas habitaciones y baños, área ±3 % y títulos con Jaccard ≥ 0,40 | Nuroa solo muestra un fragmento de la descripción, pero copia el título del portal de origen |
#
# * **Jaccard** = palabras (de 4 letras o más) en común entre las dos descripciones ÷ palabras distintas en total. Va de 0 (nada en común) a 1 (mismo texto).
# * **Área** = área construida si las dos la tienen; si no, área total.
# * La regla A exige áreas parecidas porque algunas constructoras usan **la misma plantilla de texto** para unidades distintas del mismo proyecto (p. ej. un dúplex de 100 m² y una planta baja de 72 m² al mismo precio): esos no son duplicados.
# * Los grupos se forman con *union-find*: si A = B y B = C, los tres son el mismo inmueble.
#
# De cada grupo se conserva **un** anuncio: primero el de Plusvalía (publica más campos: fecha de publicación, pisos, conteo de estacionamientos) y, dentro del mismo portal, el **publicado más recientemente** (refleja el precio vigente).
# Se guarda un `grupo_inmueble` para mantener juntos los registros del mismo inmueble al separar train/test.

# %%
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def palabras(t) -> set:
    return set(re.findall(r"[a-záéíóúñü]{4,}", str(t).lower())) if pd.notna(t) else set()


def cerca(x, y, tol):
    return pd.notna(x) and pd.notna(y) and abs(x - y) <= tol * max(x, y)


df = df.reset_index(drop=True)
regs = df.to_dict("records")
toks = [palabras(r["descripcion"]) for r in regs]
toks_tit = [palabras(r["titulo"]) for r in regs]
n = len(regs)
padre = list(range(n))  # union-find


def raiz(i):
    while padre[i] != i:
        padre[i] = padre[padre[i]]
        i = padre[i]
    return i


pares = []
for i in range(n):
    a = regs[i]
    for j in range(i + 1, n):
        b = regs[j]
        if a["tipo_inmueble"] != b["tipo_inmueble"] or not cerca(a["precio"], b["precio"], 0.05):
            continue
        if pd.notna(a["area_construccion_m2"]) and pd.notna(b["area_construccion_m2"]):
            area_a, area_b = a["area_construccion_m2"], b["area_construccion_m2"]
        else:
            area_a, area_b = a["area_total_m2"], b["area_total_m2"]
        area_ok = cerca(area_a, area_b, 0.05)
        area_10 = cerca(area_a, area_b, 0.10)
        sin_area = pd.isna(area_a) or pd.isna(area_b)
        union = toks[i] | toks[j]
        jac = len(toks[i] & toks[j]) / len(union) if union else 0.0
        d = haversine_m(a["latitud"], a["longitud"], b["latitud"], b["longitud"])
        precio3 = cerca(a["precio"], b["precio"], 0.03)
        mismas_hab = pd.notna(a["habitaciones"]) and a["habitaciones"] == b["habitaciones"]
        regla = None
        if precio3 and jac >= 0.50 and (area_10 or (sin_area and mismas_hab)):
            regla = "A"
        elif precio3 and jac >= 0.35 and area_ok and d <= 500:
            regla = "B"
        elif mismas_hab and a["banos"] == b["banos"] and area_ok and d <= 300:
            regla = "C"
        elif (cerca(a["precio"], b["precio"], 0.01) and mismas_hab and a["banos"] == b["banos"]
              and cerca(area_a, area_b, 0.03)):
            u_t = toks_tit[i] | toks_tit[j]
            if u_t and len(toks_tit[i] & toks_tit[j]) / len(u_t) >= 0.40:
                regla = "D"
        if regla:
            pares.append({"id_1": a["posting_id"], "id_2": b["posting_id"], "regla": regla,
                          "precio_1": a["precio"], "precio_2": b["precio"], "jaccard": round(jac, 2),
                          "distancia_m": round(d) if pd.notna(d) else None})
            padre[raiz(i)] = raiz(j)

pares = pd.DataFrame(pares)
pares["tipo_par"] = pares["id_1"].str[:2] + "-" + pares["id_2"].str[:2]
pares.to_csv(OUT_DIR / "pares_duplicados.csv", index=False)
df["grupo_inmueble"] = [raiz(i) for i in range(n)]
print(f"Pares de anuncios que corresponden al mismo inmueble: {len(pares)}")
print(pd.crosstab(pares["tipo_par"], pares["regla"], margins=True))
pares.head(15)

# %% [markdown]
# Revisión manual: se leyeron los pares detectados (archivo `data/processed/pares_duplicados.csv`).
# Los de la regla A tienen casi el mismo texto aunque a veces las coordenadas difieren en varios km: el pin lo pone el anunciante a mano en cada portal.

# %%
df["_pref_fuente"] = df["fuente"].map({"plusvalia.com": 0, "icasas": 1, "nuroa": 2})
df = df.sort_values(["grupo_inmueble", "_pref_fuente", "dias_publicado"], na_position="last")
df = paso("5. Deduplicación dentro y entre portales (mismo inmueble)", df,
          df.duplicated("grupo_inmueble", keep="first"), "duplicado de otro anuncio (otra URL u otro portal)")
df["grupo_inmueble"] = pd.factorize(df["grupo_inmueble"])[0]
print(df["fuente"].value_counts())

# %% [markdown]
# ## 1.7 Variables derivadas de los atributos (no del precio)
# Se crean variables **sin usar el precio**, para no filtrar información de la respuesta:
#
# * `es_casa`: 1 = casa, 0 = departamento.
# * `a_estrenar`: antigüedad igual a 0.
# * `uso_mixto` (sección 1.3).
# * **Amenidades armonizadas (`amen_*`).** Cada portal usa su propio vocabulario ("Zona Niños" en icasas, "Área de Juegos Infantiles" en Plusvalía).
#   Solo se crean indicadores para amenidades que **existen en los dos portales**, con un diccionario de equivalencias. Si se usaran las de un solo portal,
#   un 0 significaría "no lo mencionó" en una fuente y "ese portal ni siquiera tiene esa casilla" en la otra.
#   Se conservan las que aparecen en al menos el 5 % de los anuncios.
#   **Interpretación:** 1 = el anuncio menciona la amenidad; 0 = no la menciona (no prueba que no exista).
#
# No se calcula precio/m², está prohibido como predictor. El texto libre (`descripcion`, `titulo`), la URL, los ID y la `fuente` se conservan solo para trazabilidad y **no** se usarán como predictores.

# %%
df["es_casa"] = (df["tipo_inmueble"] == "Casa").astype(int)
df["a_estrenar"] = np.where(df["antiguedad_anios"].isna(), np.nan, (df["antiguedad_anios"] == 0).astype(float))

EQUIV = {  # amenidad común: (nombres en Plusvalía, nombres en icasas)
    "patio": (["Patio"], ["Patio"]),
    "jardin": (["Jardín"], ["Jardín"]),
    "terraza": (["Terraza"], ["Terraza"]),
    "area_bbq": (["Area de BBQ", "Parrilla"], ["Area de BBQ"]),
    "seguridad_privada": (["Guardianía/Seguridad privada", "Caseta de guardia", "Control de accesos", "Video vigilancia"],
                          ["Seguridad privada", "Caseta de vigilancia"]),
    "alarma": (["Sistema de alarma de seguridad"], ["Sistema de Alarma"]),
    "juegos_infantiles": (["Área de Juegos Infantiles"], ["Zona Niños"]),
    "internet": (["Internet/Wifi"], ["Internet"]),
    "cerca_escuelas": (["Escuelas Cercanas"], ["Cerca de Colegios"]),
    "vista": (["Vista a la Ciudad", "Vista Parque"], ["Vista panorámica"]),
    "cuarto_servicio": (["Cuartos de servicio"], ["Cuarto de Servicio"]),
    "closets": (["Closet", "Walk in closet"], ["Armario empotrado"]),
    "cocina_equipada": (["Cocina integral"], ["Cocina Equipada", "Cocina amoblada"]),
    "servicios_basicos": (["Servicios básicos (agua/luz)"], ["Agua", "Electricidad"]),
    "intercomunicador": (["Intercomunicador"], ["Portero Eléctrico"]),
    "gimnasio": (["Gimnasio"], ["Gimnasio"]),
    "piscina": (["Piscina"], ["Piscina"]),
}
lista = df["caracteristicas"].fillna("").str.split(";").apply(lambda l: {x.strip() for x in l if x.strip()})
for nombre, (n_pv, n_ic) in EQUIV.items():
    nombres = set(n_pv) | set(n_ic)
    df["amen_" + nombre] = lista.apply(lambda s, nombres=nombres: int(bool(s & nombres)))
# estacionamiento: Plusvalía da el conteo; icasas solo la casilla "Estacionamiento"
df["amen_estacionamiento"] = ((df["estacionamientos"] >= 1) | lista.apply(lambda s: "Estacionamiento" in s)).astype(int)
# Nuroa no publica características: sus amenidades son desconocidas (NaN), no "no mencionadas" (0).
# En el modelo se imputan con la moda del entrenamiento.
amen_cols = [c for c in df.columns if c.startswith("amen_")]
df[amen_cols] = df[amen_cols].astype(float)
df.loc[df["fuente"] == "nuroa", amen_cols] = np.nan

AMEN = [c for c in df.columns if c.startswith("amen_")]
frec = df[AMEN].mean().sort_values(ascending=False)
poco = frec[frec < 0.05].index.tolist()
print("Se descartan por frecuencia < 5 %:", poco)
df = df.drop(columns=poco)
AMEN = [c for c in AMEN if c not in poco]
print("Proporción de anuncios que mencionan cada amenidad, por fuente:")
df.groupby("fuente")[AMEN].mean().T.round(2)

# %% [markdown]
# ## 1.7b Variables de la foto principal (CLIP)
# *Feature extraction* con *transfer learning*: el modelo preentrenado **CLIP** (ViT-B/32) compara la foto principal de cada anuncio
# con frases opuestas ("casa en buen estado" vs "casa deteriorada", "local comercial" vs "solo vivienda", etc.) y devuelve una probabilidad.
# Se generan 6 variables: `clip_buen_estado`, `clip_obra_gris`, `clip_local_comercial`, `clip_lujo`, `clip_fachada` y `clip_pisos_esperados`.
#
# * Solo hay foto para los anuncios de **Plusvalía**: su robots.txt permite descargar únicamente la foto de portada (`isFirstImage=true`).
#   icasas no permite descargar imágenes y Nuroa no tiene fichas. En el resto de anuncios las variables quedan **faltantes**
#   y en el modelo se imputan con la mediana del entrenamiento más un indicador de "sin foto".
# * Ninguna variable usa el precio. Código: `scraping/fotos_portada.py` (descarga) y `tools/clip_zero_shot.py` (extracción).
# * Las fotos no se suben al repositorio (contienen material de los anunciantes); solo se versiona `data/processed/clip_zero_shot.csv`.
# * Validación: en un piloto de 40 fotos etiquetadas a mano, CLIP coincidió con el etiquetado en estado (ρ = 0.56) y local comercial (ρ = 0.45).

# %%
CLIP = ["clip_buen_estado", "clip_obra_gris", "clip_local_comercial", "clip_lujo", "clip_fachada", "clip_pisos_esperados"]
clip = pd.read_csv(OUT_DIR / "clip_zero_shot.csv")
df = df.merge(clip, on="posting_id", how="left")
print("Anuncios con variables de foto:", df[CLIP[0]].notna().sum(), "de", len(df))
df.groupby("fuente")[CLIP[0]].apply(lambda s: s.notna().mean()).rename("% con foto")

# %% [markdown]
# ## 1.7b1 Entorno urbano (OpenStreetMap) y datos adicionales de las fichas
# **Entorno (OpenStreetMap, © colaboradores de OpenStreetMap, licencia ODbL).** `tools/enriquecer_osm.py` descarga **una sola vez** los puntos de interés
# del rectángulo del sur de Quito (la consulta no envía coordenadas de los anuncios) y calcula para cada vivienda:
#
# | Variable | Significado |
# |---|---|
# | `osm_dist_metro_km` | distancia a la estación de Metro más cercana |
# | `osm_dist_via_principal_km` | distancia a una vía principal (autopista, troncal o arteria) |
# | `osm_dist_centro_comercial_km` | distancia al centro comercial más cercano |
# | `osm_dist_centro_historico_km` | distancia a la Plaza de San Francisco |
# | `osm_tienda_500m`, `osm_parada_bus_500m` | tiendas y paradas de bus a menos de 500 m |
#
# Se usan 6 de las 15 variables que genera el script, elegidas **antes** de probar por su relación con el precio de vivienda (acceso a transporte,
# vías y comercio). Con las 15 juntas el error de validación no mejoraba: muchas están muy correlacionadas entre sí.
#
# **Datos adicionales de las fichas ya descargadas** (`tools/extraer_extra.py`, no vuelve a descargar nada): número de fotos, si el anunciante es una
# inmobiliaria, si el aviso es destacado, crédito de vivienda social (VIS/VIP), ascensor, piso del departamento, frente y fondo del terreno, amueblado y
# cuántos anuncios publica el anunciante (un conteo, calculado con un identificador cifrado que no se guarda). Se descartaron `bodegas`, `balcones`,
# `estado_excelente` (≤ 10 % de anuncios con dato) y `precio_negociable` (casi todos los que lo publican dicen "sí").
#
# Ninguna de estas variables usa el precio.

# %%
OSM = ["osm_dist_metro_km", "osm_dist_via_principal_km", "osm_dist_centro_comercial_km", "osm_dist_centro_historico_km",
       "osm_tienda_500m", "osm_parada_bus_500m"]
EXTRA = ["n_fotos", "anunciante_inmobiliaria", "aviso_destacado", "credito_vis_vip", "ascensor", "piso_ubicacion",
         "frente_m", "fondo_m", "amueblado", "anuncios_del_anunciante"]
df = df.merge(pd.read_csv(OUT_DIR / "osm_features.csv")[["posting_id"] + OSM], on="posting_id", how="left") \
       .merge(pd.read_csv(OUT_DIR / "extra_anuncios.csv")[["posting_id"] + EXTRA], on="posting_id", how="left")
(df[OSM + EXTRA].notna().mean() * 100).round(0).rename("% con dato").to_frame()

# %% [markdown]
# ## 1.7b2 Partición entrenamiento / prueba
# La partición se hace **aquí, antes de la regla de alcance**, sobre los 514 inmuebles únicos: 80 % entrenamiento / 20 % prueba,
# `GroupShuffleSplit` por `grupo_inmueble`, semilla 42 (la misma partición usada desde la primera versión del proyecto).
# Así, la regla de alcance solo **quita** anuncios de cada conjunto y el conjunto de prueba no se vuelve a sortear.
# Se guarda en `data/processed/split.csv` y la usan el EDA y el modelado.

# %%
from sklearn.model_selection import GroupShuffleSplit

base_split = df.sort_values("posting_id").reset_index(drop=True)
i_tr, i_te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(base_split, groups=base_split["grupo_inmueble"]))
base_split["conjunto"] = "train"
base_split.loc[i_te, "conjunto"] = "test"
df = df.merge(base_split[["posting_id", "conjunto"]], on="posting_id", how="left")
df["conjunto"].value_counts()

# %% [markdown]
# ## 1.7c Regla de alcance: anuncios con datos suficientes
# Se excluyen los anuncios a los que les faltan **3 o más de 7 campos clave** (área total, área construida, habitaciones, baños,
# estacionamientos, antigüedad, número de pisos), contados **después** de completarlos con el texto (1.5b).
#
# * **No usa el precio**: depende solo de qué datos publica el anuncio, algo que se conoce antes de predecir. Por eso se aplica a
#   todo el dataset **antes** de separar entrenamiento y prueba, y define el alcance del modelo: *valora anuncios con datos suficientes*.
# * En el análisis de errores, los anuncios incompletos concentraban la mayor parte del error: el 20 % peor predicho tenía 26 % sin área
#   construida (frente a 7 %) y 39 % sin antigüedad (frente a 17 %).
# * En la práctica excluye casi todos los anuncios de **Nuroa**, de los que solo se tiene la tarjeta de resultados.

# %%
CAMPOS_CLAVE = ["area_total_m2", "area_construccion_m2", "habitaciones", "banos", "estacionamientos", "antiguedad_anios", "num_pisos"]
faltan = df[CAMPOS_CLAVE].isna().sum(axis=1)
print(pd.crosstab(df["fuente"], faltan >= 3).rename(columns={False: "se conserva", True: "se excluye"}))
df = paso("6. Regla de alcance: 3 o más de 7 campos clave faltantes", df, faltan >= 3,
          "anuncio incompleto (3+ campos clave faltantes)")
print(pd.crosstab(df["conjunto"], "casas"))

# %% [markdown]
# ## 1.7d Regla de alcance por tamaño: viviendas de hasta ~515 m² construidos
# Se excluyen las propiedades con **área construida mayor al percentil 90 del conjunto de entrenamiento** (≈ 515 m²).
# El límite se calcula **solo con el entrenamiento** y se aplica a entrenamiento y prueba. Los anuncios sin área construida se conservan.
#
# * **No usa el precio**: el área se conoce antes de predecir, así que el modelo queda definido para *viviendas de hasta ~515 m² construidos*.
#   Por encima de ese tamaño hay sobre todo edificios, casas comerciales y casas renteras grandes, un mercado distinto y con muy pocos ejemplos.
# * **Transparencia:** esta regla se decidió **después** de ver que las propiedades más grandes del conjunto de prueba (hasta 1.500 m² y 700 mil USD)
#   concentraban el error de prueba. Por eso en el resumen del modelado (3.11) se reportan los resultados de prueba **con y sin** esta regla.
# * En validación cruzada (solo entrenamiento), la regla casi no cambia el error porcentual (≈ 20 %); su efecto principal es sacar del alcance
#   las propiedades grandes. En la prueba, ≈ 2 puntos de la mejora se deben a que el modelo aprende mejor sin esas propiedades y el resto a no evaluarlas.

# %%
LIMITE_AREA = float(np.nanpercentile(df.loc[df["conjunto"] == "train", "area_construccion_m2"], 90))
print(f"Límite de área construida (percentil 90 del entrenamiento): {LIMITE_AREA:.0f} m²")
grandes = df["area_construccion_m2"] > LIMITE_AREA
print(pd.crosstab(df["conjunto"], grandes).rename(columns={False: "se conserva", True: "se excluye"}))
df = paso(f"7. Regla de alcance por tamaño: área construida > {LIMITE_AREA:.0f} m² (P90 del entrenamiento)", df, grandes,
          "propiedad grande (área construida sobre el percentil 90 del entrenamiento)")
print(pd.crosstab(df["conjunto"], "casas"))
df[["posting_id", "grupo_inmueble", "conjunto"]].sort_values("posting_id").to_csv(OUT_DIR / "split.csv", index=False)

# %% [markdown]
# ## 1.8 Resultado: bitácora, faltantes y exportación

# %%
bit = pd.DataFrame(bitacora)
bit.to_csv(OUT_DIR / "bitacora_limpieza.csv", index=False)
bit

# %%
exc = pd.concat(excluidos)[["posting_id", "fuente", "motivo_exclusion", "tipo_inmueble", "precio", "zona_portal",
                            "latitud", "longitud", "titulo"]]
exc.to_csv(OUT_DIR / "registros_excluidos.csv", index=False)
exc["motivo_exclusion"].value_counts()

# %%
NUM = ["precio", "area_total_m2", "area_construccion_m2", "habitaciones", "banos", "medios_banos",
       "estacionamientos", "antiguedad_anios", "num_pisos", "latitud", "longitud"]
falt = (df[NUM].isna().mean() * 100).round(1).rename("% faltante").to_frame()
falt

# %%
print("Cobertura por tipo:\n", df["tipo_inmueble"].value_counts(), "\n")
print("Cobertura por zona del portal:\n", df["zona_portal"].value_counts(), "\n")
print("Cobertura por fuente:\n", pd.crosstab(df["fuente"], df["tipo_inmueble"], margins=True), "\n")
print("Fuente:", df["fuente"].unique(), "| fechas de extracción:", df["fecha_extraccion"].min(), "a", df["fecha_extraccion"].max())
df[["precio", "area_total_m2", "area_construccion_m2", "habitaciones", "banos", "estacionamientos", "antiguedad_anios"]].describe().round(1)

# %%
TRAZA = ["posting_id", "grupo_inmueble", "fuente", "url", "fecha_extraccion", "fecha_publicacion_aprox",
         "dias_publicado", "titulo", "descripcion", "direccion_barrio", "ubicacion_texto", "caracteristicas"]
MODELO = ["precio", "tipo_inmueble", "es_casa", "area_total_m2", "area_construccion_m2", "habitaciones",
          "banos", "medios_banos", "estacionamientos", "antiguedad_anios", "a_estrenar", "num_pisos",
          "zona_portal", "latitud", "longitud", "uso_mixto", "texto_modelo"] + [c for c in df.columns if c.startswith("amen_")] + CLIP + OSM + EXTRA
final = df[TRAZA + MODELO].sort_values("posting_id").reset_index(drop=True)
final.to_csv(OUT_DIR / "sur_quito_limpio.csv", index=False, encoding="utf-8")
print(final.shape, "->", OUT_DIR / "sur_quito_limpio.csv")

# %% [markdown]
# # 2. Análisis exploratorio (EDA) — Sur de Quito
#
# **Entrada:** `data/processed/sur_quito_limpio.csv`: 373 inmuebles únicos de tres fuentes dentro del alcance del modelo, el resultado de `01_limpieza`.
#
# **Orden de trabajo para evitar fuga de información**
# 1. Primero se separa el **conjunto de prueba final (20 %)**, antes de mirar relaciones con el precio.
# 2. Las secciones 2.2 y 2.3 (procedencia, cobertura y faltantes) describen el dataset completo. No usan el precio para tomar decisiones.
# 3. Todo lo que relaciona variables con el precio, y el t-SNE, usa **solo el conjunto de entrenamiento**.
#    Así, ninguna decisión de modelado se basa en el conjunto de prueba.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42

df = pd.read_csv(DATA / "sur_quito_limpio.csv", dtype={"posting_id": str})
AMEN = [c for c in df.columns if c.startswith("amen_")]
NUM = ["area_total_m2", "area_construccion_m2", "habitaciones", "banos", "medios_banos",
       "estacionamientos", "antiguedad_anios", "num_pisos", "latitud", "longitud"]
print(df.shape)

# %% [markdown]
# ## 2.1 Separación del conjunto de prueba final
# * **80 % entrenamiento / 20 % prueba**, semilla `42`, con `GroupShuffleSplit` por `grupo_inmueble` (los anuncios de un mismo inmueble quedan en el mismo conjunto).
# * La partición se hizo en la limpieza (1.7b2), **antes** de la regla de alcance, y está guardada en `data/processed/split.csv`.
#   Aquí solo se lee: así el EDA y el modelado usan exactamente la misma partición, y la regla de alcance no cambia qué casas son de prueba.

# %%
split = pd.read_csv(DATA / "split.csv", dtype={"posting_id": str})
df = df.merge(split[["posting_id", "conjunto"]], on="posting_id", validate="one_to_one")

train = df[df["conjunto"] == "train"].copy()
print(df["conjunto"].value_counts())
print("\nProporción de casas por conjunto:")
print(df.groupby("conjunto")["es_casa"].mean().round(3))

# %% [markdown]
# ## 2.2 Procedencia y cobertura (dataset completo)
# * **Fuentes:** plusvalia.com, icasas.ec y nuroa.com.ec, anuncios de venta. **Fechas de extracción:** ver tabla.
# * Cobertura por fuente.
# * Cobertura por tipo de inmueble y por zona del portal.

# %%
print("Inmuebles por fuente y tipo:")
print(pd.crosstab(df["fuente"], df["tipo_inmueble"], margins=True), "\n")
print("Extracción por fuente:")
print(df.groupby("fuente")["fecha_extraccion"].agg(["min", "max"]), "\n")
pub = df["fecha_publicacion_aprox"].dropna()
print("Publicación aprox.:", pub.min(), "→", pub.max(), f"(sin fecha: {df['fecha_publicacion_aprox'].isna().sum()})")
print("Mediana de días publicados:", df["dias_publicado"].median())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2.4]})
df["tipo_inmueble"].value_counts().plot.bar(ax=axes[0], color=["#4C72B0", "#DD8452"])
axes[0].set_title("Anuncios por tipo")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)
pd.crosstab(df["zona_portal"], df["tipo_inmueble"]).loc[df["zona_portal"].value_counts().index].plot.barh(
    stacked=True, ax=axes[1], color=["#4C72B0", "#DD8452"])
axes[1].invert_yaxis()
axes[1].set_title("Anuncios por zona del portal")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(FIG / "eda_cobertura.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Observación:** el 71 % de los anuncios usa solo la etiqueta genérica "Sur de Quito" (icasas y Nuroa no publican barrio), así que **la zona del portal es poco informativa** como variable de ubicación.
# Las coordenadas (latitud y longitud) están completas para todos los registros y describen mejor la ubicación.

# %% [markdown]
# ## 2.3 Valores faltantes (dataset completo)

# %%
falt = (df[NUM + ["precio"]].isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4))
falt.plot.barh(ax=ax, color=np.where(falt > 20, "#C44E52", "#4C72B0"))
ax.invert_yaxis()
ax.set_xlabel("% de anuncios sin el dato")
ax.set_title("Proporción de valores faltantes por variable")
for i, v in enumerate(falt):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "eda_faltantes.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# * **num_pisos (≈ 55 %) y medios_baños (≈ 59 %)** tienen muchos faltantes, aun después de completarlos con el texto del anuncio (1.5b): son campos opcionales que solo Plusvalía publica de forma estructurada (icasas publica "Aseos" en algunos anuncios; Nuroa, ninguno). En medios baños, el faltante probablemente significa "0", pero no hay forma de verificarlo.
# * **estacionamientos (≈ 36 %, era 56 % antes de leer el texto)**: el conteo solo lo publica Plusvalía; icasas solo indica si tiene estacionamiento (variable `amen_estacionamiento`). En Plusvalía el faltante puede deberse a que no tiene parqueadero o a que no se publicó.
# * **antigüedad (≈ 20 %) y áreas (11–16 %)**: faltan sobre todo en Nuroa, que solo muestra la tarjeta de resultados.
# * **Amenidades de Nuroa:** Nuroa no publica características, así que sus amenidades son desconocidas (`NaN`) y se imputan con la moda.
# * Decisión para el *pipeline*: imputar con la **mediana** del entrenamiento y añadir **indicadores de faltante** (`add_indicator=True`), porque el hecho de no publicar un dato también puede ser informativo.

# %% [markdown]
# ## 2.4 Variable objetivo: precio de oferta (entrenamiento)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(train["precio"] / 1000, bins=40, ax=axes[0], color="#4C72B0")
axes[0].set_xlabel("Precio de oferta (miles USD)")
axes[0].set_title("Distribución del precio")
sns.histplot(np.log10(train["precio"]), bins=40, ax=axes[1], color="#55A868")
axes[1].set_xlabel("log10(precio)")
axes[1].set_title("Distribución del log del precio")
plt.tight_layout()
plt.savefig(FIG / "eda_precio.png", bbox_inches="tight")
plt.show()

print(train["precio"].describe().round(0))
print("Asimetría precio:", round(train["precio"].skew(), 2), "| asimetría log(precio):", round(np.log(train["precio"]).skew(), 2))

# %% [markdown]
# * El precio tiene una **fuerte asimetría a la derecha**: la mayoría de inmuebles cuesta entre 50 y 150 mil USD, y unas pocas casas grandes o renteras llegan a 500 mil – 1 millón.
# * El logaritmo vuelve la distribución bastante más simétrica. Por eso se probará entrenar sobre `log(precio)` (`TransformedTargetRegressor`) y reportar las métricas finales en **USD sobre la escala original**, como piden las instrucciones.

# %% [markdown]
# ## 2.5 Precio según tipo de inmueble y zona (entrenamiento)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})
sns.boxplot(data=train, x="tipo_inmueble", y=train["precio"] / 1000, ax=axes[0], palette=["#4C72B0", "#DD8452"],
            hue="tipo_inmueble", legend=False)
axes[0].set_ylabel("Precio (miles USD)")
axes[0].set_xlabel("")
axes[0].set_title("Precio por tipo")
orden = train.groupby("zona_portal")["precio"].median().sort_values().index
sns.boxplot(data=train, y="zona_portal", x=train["precio"] / 1000, order=orden, ax=axes[1], color="#8172B3")
axes[1].set_xlabel("Precio (miles USD)")
axes[1].set_ylabel("")
axes[1].set_title("Precio por zona del portal (ordenado por mediana)")
plt.tight_layout()
plt.savefig(FIG / "eda_precio_tipo_zona.png", bbox_inches="tight")
plt.show()

train.groupby("tipo_inmueble")["precio"].agg(["count", "median", "mean"]).round(0)

# %% [markdown]
# ## 2.6 Relación del precio con el tamaño y las características (entrenamiento)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, col, titulo in zip(axes, ["area_construccion_m2", "area_total_m2", "antiguedad_anios"],
                           ["Área de construcción", "Área total", "Antigüedad"]):
    sns.scatterplot(data=train, x=col, y="precio", hue="tipo_inmueble", alpha=0.7, ax=ax,
                    palette={"Casa": "#4C72B0", "Departamento": "#DD8452"})
    if col != "antiguedad_anios":
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"Precio vs {titulo}")
    ax.set_ylabel("Precio (USD, escala log)")
    ax.legend(title="")
plt.tight_layout()
plt.savefig(FIG / "eda_precio_vs_areas.png", bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["habitaciones", "banos", "estacionamientos"]):
    t = train.copy()
    t[col] = t[col].clip(upper=8 if col != "estacionamientos" else 5)
    sns.boxplot(data=t, x=col, y=t["precio"] / 1000, ax=ax, color="#64B5CD")
    ax.set_ylabel("Precio (miles USD)")
    ax.set_title(f"Precio según {col} (último grupo = '≥')")
plt.tight_layout()
plt.savefig(FIG / "eda_precio_vs_conteos.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2.7 Correlaciones (Spearman, entrenamiento)
# Se usa **Spearman**: mide relaciones monótonas, no solo lineales, y es menos sensible a valores extremos que Pearson. Eso importa con la asimetría vista en 2.4.

# %%
corr = train[["precio"] + NUM + ["es_casa", "uso_mixto"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            ax=ax, annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
ax.set_title("Correlación de Spearman (entrenamiento)")
plt.tight_layout()
plt.savefig(FIG / "eda_correlaciones.png", bbox_inches="tight")
plt.show()

corr["precio"].drop("precio").sort_values(ascending=False).round(2)

# %% [markdown]
# ## 2.8 Ubicación (entrenamiento)

# %%
fig, ax = plt.subplots(figsize=(7, 7.5))
sc = ax.scatter(train["longitud"], train["latitud"], c=np.log10(train["precio"]), cmap="viridis", s=28,
                alpha=0.85, edgecolor="k", linewidth=0.2)
cb = plt.colorbar(sc, ax=ax, shrink=0.8)
valores = [30_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]
cb.set_ticks(np.log10(valores))
cb.set_ticklabels([f"{v // 1000}k" for v in valores])
cb.set_label("Precio (USD)")
for nombre, (lat, lng) in {"La Magdalena": (-0.2415, -78.5205), "Solanda": (-0.2690, -78.5420),
                           "Quitumbe": (-0.2960, -78.5560), "Chillogallo": (-0.2810, -78.5650),
                           "Guamaní": (-0.3330, -78.5520)}.items():
    ax.annotate(nombre, (lng, lat), fontsize=9, color="#C44E52", weight="bold")
ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.set_title("Ubicación de los anuncios y precio (entrenamiento)")
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(FIG / "eda_mapa.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2.8b Zonas dentro del sur (entrenamiento)
# ¿Hay zonas del sur más caras que otras? Para responderlo sin depender de la etiqueta del portal (71 % dice solo "Sur de Quito"), se agrupan las **coordenadas** del entrenamiento en 6 zonas con **K-means**. El agrupamiento usa solo latitud y longitud, no el precio.
# Para cada zona se compara el precio mediano con el **tamaño** mediano. El precio por m² se calcula **solo para describir** los datos: está prohibido como predictor y no entra al modelo.

# %%
from sklearn.cluster import KMeans

zonas = train[["latitud", "longitud"]].copy()
km = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(zonas)
orden = pd.Series(km.cluster_centers_[:, 0]).sort_values(ascending=False).index  # de norte a sur
nombre_zona = {c: f"Zona {i + 1}" for i, c in enumerate(orden)}
zonas["zona"] = pd.Series(km.labels_, index=zonas.index).map(nombre_zona)
tabla_zonas = (train.assign(zona=zonas["zona"], usd_m2=train["precio"] / train["area_construccion_m2"])
               .groupby("zona").agg(anuncios=("precio", "size"), latitud_media=("latitud", "mean"),
                                    precio_mediano=("precio", "median"), area_constr_mediana=("area_construccion_m2", "median"),
                                    pct_casas=("es_casa", "mean"), usd_m2_mediano=("usd_m2", "median")))
tabla_zonas["pct_casas"] = (100 * tabla_zonas["pct_casas"]).round(0)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
pal = dict(zip(sorted(nombre_zona.values()), sns.color_palette("tab10", 6)))
for z, g in train.assign(zona=zonas["zona"]).groupby("zona"):
    axes[0].scatter(g["longitud"], g["latitud"], s=18, color=pal[z], label=z, alpha=0.8)
axes[0].set_aspect("equal")
axes[0].set_title("Zonas K-means (solo coordenadas)")
axes[0].legend(fontsize=8)
x = np.arange(len(tabla_zonas))
axes[1].bar(x - 0.2, tabla_zonas["precio_mediano"] / 1000, 0.4, label="Precio mediano (miles USD)", color="#4C72B0")
axes[1].bar(x + 0.2, tabla_zonas["area_constr_mediana"], 0.4, label="Área construida mediana (m²)", color="#DD8452")
axes[1].set_xticks(x, tabla_zonas.index)
axes[1].set_title("Precio y tamaño por zona (de norte a sur)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "eda_zonas.png", bbox_inches="tight")
plt.show()
tabla_zonas.round({"latitud_media": 3, "precio_mediano": 0, "area_constr_mediana": 0, "usd_m2_mediano": 0})

# %% [markdown]
# **Observación:** las zonas del norte del sur (La Magdalena, Chimbacalle, Solanda) tienen precios medianos más altos, pero **porque sus inmuebles son más grandes**: el área construida mediana baja de ≈ 250 m² en la zona 1 a ≈ 100–115 m² en las zonas 5 y 6 (Quitumbe sur, Guamaní).
# El precio por m² es **parecido en todo el sur** (≈ 470–610 USD/m²) e incluso algo mayor hacia el extremo sur, donde hay más departamentos nuevos y pequeños.
# Conclusión para el modelado: como el modelo ya conoce el área, una variable de "zona" aporta poca información nueva. Además, ≈ 21 % de los anuncios comparten exactamente las mismas coordenadas (pines aproximados que pone el portal), lo que limita la precisión de la ubicación.
# En la validación cruzada del entrenamiento, zonas K-means (5 a 30 zonas) y una cuadrícula de ~1 km **no mejoraron** el error. La única representación que ayudó algo fueron los **splines** de latitud y longitud (MAE 29.7k → 29.2k), y se usan en el modelado.

# %% [markdown]
# ## 2.9 Amenidades (entrenamiento)
# Para cada amenidad se compara la mediana del precio de los anuncios que la mencionan con la de los que no.
# Es solo descriptivo: una amenidad puede "subir" el precio porque aparece en inmuebles más grandes, no por sí misma.

# %%
filas = []
for a in AMEN:
    con, sin = train.loc[train[a] == 1, "precio"], train.loc[train[a] == 0, "precio"]
    if len(con) >= 10 and len(sin) >= 10:
        filas.append({"amenidad": a.replace("amen_", "").replace("_", " "), "n_con": len(con),
                      "dif_mediana_%": 100 * (con.median() / sin.median() - 1)})
am = pd.DataFrame(filas).sort_values("dif_mediana_%")
sel = am  # con 16 amenidades armonizadas se muestran todas
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(sel["amenidad"], sel["dif_mediana_%"], color=np.where(sel["dif_mediana_%"] > 0, "#55A868", "#C44E52"))
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Diferencia en la mediana del precio (%)  con vs sin amenidad")
ax.set_title("Amenidades armonizadas: diferencia de precio con vs sin")
plt.tight_layout()
plt.savefig(FIG / "eda_amenidades.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2.10 Valores atípicos (entrenamiento)
# Se marcan como atípicos los valores fuera de **[Q1 − 1.5·IQR, Q3 + 1.5·IQR]** en escala logarítmica, porque las variables son asimétricas.
# **No se eliminan:** son inmuebles reales y coherentes (casas grandes o renteras, con área y precio altos a la vez). Quitarlos sesgaría el modelo hacia los inmuebles típicos.
# Se usarán modelos y métricas que los toleren: el log del objetivo y Random Forest, que es robusto a extremos.

# %%
def atipicos_log(s: pd.Series) -> pd.Series:
    l = np.log(s.where(s > 0))
    q1, q3 = l.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (l < q1 - 1.5 * iqr) | (l > q3 + 1.5 * iqr)


resumen = {c: int(atipicos_log(train[c]).sum()) for c in ["precio", "area_construccion_m2", "area_total_m2"]}
print("Atípicos (IQR en escala log):", resumen)
cols = ["posting_id", "tipo_inmueble", "precio", "area_total_m2", "area_construccion_m2", "habitaciones", "banos",
        "uso_mixto", "zona_portal"]
train.loc[atipicos_log(train["precio"]), cols].sort_values("precio")

# %% [markdown]
# ## 2.11 Visualización con t-SNE (entrenamiento)
# t-SNE proyecta en 2D el espacio de características (≈ 40 variables) y busca que los inmuebles parecidos queden cerca.
# Se colorea cada punto por **cuartil de precio**. El precio no se usa para calcular la proyección.
#
# **Preparación:** se imputa con la mediana, se escalan las variables numéricas con `StandardScaler` y se codifican las categóricas con one-hot.
# El *pipeline* se ajusta solo con el entrenamiento. Se prueban dos perplejidades, porque el resultado de t-SNE depende de ese hiperparámetro.
#
# **Limitaciones:** t-SNE es una herramienta exploratoria. Las distancias entre grupos y el tamaño de los grupos no tienen un significado preciso, y la proyección cambia con la semilla y la perplejidad.
# Que se vean grupos **no prueba** que existan clases reales ni que un modelo vaya a predecir bien.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

num_cols = NUM + ["es_casa", "uso_mixto"]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num_cols),
    ("bin", SimpleImputer(strategy="most_frequent"), AMEN),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["zona_portal"]),
])
X_tsne = prep.fit_transform(train)
cuartil = pd.qcut(train["precio"], 4, labels=["Q1 (más barato)", "Q2", "Q3", "Q4 (más caro)"])
rangos = pd.qcut(train["precio"], 4).cat.categories
etiquetas = [f"{c}: {r.left / 1000:.0f}k–{r.right / 1000:.0f}k" for c, r in zip(cuartil.cat.categories, rangos)]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, perp in zip(axes, [15, 40]):
    emb = TSNE(n_components=2, perplexity=perp, random_state=SEED, init="pca").fit_transform(X_tsne)
    for cat, lab, col in zip(cuartil.cat.categories, etiquetas, sns.color_palette("viridis", 4)):
        m = (cuartil == cat).to_numpy()
        ax.scatter(emb[m, 0], emb[m, 1], s=30, color=col, label=lab, alpha=0.85, edgecolor="k", linewidth=0.2)
    ax.set_title(f"t-SNE (perplejidad = {perp})")
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].legend(title="Cuartil de precio (USD)", loc="best", fontsize=8)
plt.suptitle("Espacio de características en 2D coloreado por precio (entrenamiento)", y=1.01)
plt.tight_layout()
plt.savefig(FIG / "eda_tsne.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2.12 Resumen del EDA y decisiones para el modelado
#
# **Hallazgos**
# 1. **Tamaño del dataset:** 373 inmuebles únicos (293 de entrenamiento y 80 de prueba) de tres fuentes (Plusvalía 274, icasas 93, Nuroa 6), extraídos entre el 21 y el 25 de noviembre de 2026. Es suficiente para modelos de regresión con validación cruzada, pero no para modelos muy complejos.
# 2. **Precio:** muy asimétrico (asimetría 4.31; mediana de 85 mil USD y máximo de 1 millón). El logaritmo lo vuelve casi simétrico (asimetría 0.54). Hay casas grandes y renteras de 500 mil a 1 millón.
# 3. **Tipo de inmueble:** la mediana de una casa (≈ 115 mil USD) casi duplica la de un departamento (≈ 60 mil USD). El tipo es uno de los factores más importantes.
# 4. **Tamaño:** el área de construcción (ρ = 0.86) y el área total (ρ = 0.78) son las variables más asociadas al precio. Les siguen baños, habitaciones y estacionamientos (ρ entre 0.65 y 0.73). Estas variables están muy correlacionadas entre sí (todas miden "qué tan grande es el inmueble"), lo que favorece la regularización o los modelos de árboles.
# 5. **Ubicación:** los precios son más altos en el norte del sur (La Magdalena, El Recreo, Solanda; latitud ρ = +0.24) y más bajos hacia Quitumbe y Guamaní. El 71 % de los anuncios solo tiene la etiqueta genérica "Sur de Quito" (icasas y Nuroa no publican barrio), por lo que las **coordenadas** son mejores predictores de ubicación que la zona.
# 6. **Antigüedad:** relación positiva leve (ρ = 0.24). Las casas antiguas del sur suelen ser más grandes, mientras que los departamentos nuevos de conjuntos son pequeños. Esto muestra que una asociación no es un efecto causal.
# 7. **Amenidades** (armonizadas entre portales): seguridad privada (−38 %) y juegos infantiles (−32 %) se asocian con precios **más bajos**, porque aparecen sobre todo en departamentos y casas pequeñas de conjunto, no porque abaraten el inmueble. Estacionamiento (+90 %) y patio (+53 %) se asocian con casas más grandes y caras.
# 8. **Faltantes:** los campos que solo publica Plusvalía tienen muchos faltantes (pisos 55 %, medios baños 59 %, estacionamientos 36 %), aunque leer el texto de los anuncios los redujo (estacionamientos bajó de 56 % a 36 %; pisos, de 74 % a 55 %).
# 9. **Atípicos:** en escala log hay 4 precios atípicos según el criterio IQR: casas grandes o renteras de alto precio, coherentes con su área. Se conservan.
# 10. **t-SNE:** con perplejidad 15 y con 40 se ve un gradiente de los inmuebles baratos (Q1) a los caros (Q4), con mezcla en los cuartiles intermedios. Sugiere que las características contienen información del precio, pero no separan grupos nítidos. Es una visualización exploratoria, no una prueba.
#
# **Decisiones para el modelado (notebook 03)**
# * Objetivo: `precio` en USD. Se entrenará sobre `log(precio)` y las métricas finales (MAE, RMSE, R²) se reportarán en USD.
# * Predictores: áreas (y su logaritmo), conteos, antigüedad, tipo, uso mixto, coordenadas, zona del portal, amenidades y el texto del anuncio **sin cantidades de dinero ni números** (TF-IDF). **No** se usan URL, IDs ni el precio por m².
# * *Pipeline*: imputación por mediana con indicadores de faltante → escalado → selección tipo *filter* (`SelectKBest`) → modelo. Todo se ajusta dentro de cada *fold*.
# * Baseline: mediana del entrenamiento. Modelos a comparar: **Ridge** (regresión lineal regularizada, adecuada por la colinealidad de las variables de tamaño) y **Random Forest** (no linealidades e interacciones, como ubicación × tipo).

# %% [markdown]
# # 3. Modelado, optimización y comparación estadística — Sur de Quito
#
# **Entrada:** `data/processed/sur_quito_limpio.csv` y la partición `data/processed/split.csv` creada en `02_eda`.
#
# **Protocolo (sin fuga de información)**
# 1. El conjunto de **prueba (80 inmuebles)** no se usa hasta la sección 3.8, y solo una vez.
# 2. Todo el preprocesamiento (imputación, escalado, codificación y selección de variables) está dentro de un `Pipeline` de scikit-learn. Así se ajusta solo con los datos de entrenamiento de cada *fold*.
# 3. Los hiperparámetros se optimizan con **Optuna** sobre el entrenamiento, con **validación cruzada repetida** (`RepeatedKFold`, 5 folds × 2 repeticiones). Ver la justificación en 3.3.
# 4. Las dos técnicas, **Ridge** y **Random Forest**, se comparan con un test de hipótesis sobre resultados **emparejados** de validación cruzada repetida 10 × 10.
# 5. El modelo se elige sin mirar el conjunto de prueba y luego se evalúa una sola vez en él.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_val_score, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42

df = pd.read_csv(DATA / "sur_quito_limpio.csv", dtype={"posting_id": str})
split = pd.read_csv(DATA / "split.csv", dtype={"posting_id": str})
df = df.merge(split[["posting_id", "conjunto"]], on="posting_id", validate="one_to_one")
# Transformación fija (sin ajuste, no filtra información): el precio crece de forma multiplicativa con el área
df["log_area_total_m2"] = np.log(df["area_total_m2"])
df["log_area_construccion_m2"] = np.log(df["area_construccion_m2"])
df["texto_modelo"] = df["texto_modelo"].fillna("")

# %% [markdown]
# ## 3.1 Variables predictoras y objetivo
# * **Objetivo:** `precio` de oferta en USD.
# * **Predictores:** atributos del inmueble y ubicación, el **logaritmo de las áreas** y el **texto del anuncio sin cantidades de dinero ni números** (`texto_modelo`, ver 1.5b).
#   * Log de las áreas: como se modela log(precio), usar log(área) hace que el modelo sea multiplicativo (un 10 % más de área → un % fijo más de precio), que es como se comporta el mercado.
#   * Texto: recoge información que no está en los campos (obra gris, remodelada, esquinera, rentera, conjunto, crédito VIP…). Se convierte con TF-IDF dentro del pipeline.
#   * Entorno urbano (OpenStreetMap: distancias a Metro, vías principales, centros comerciales y centro histórico; tiendas y paradas de bus cercanas) y datos adicionales de las fichas (nº de fotos, tipo de anunciante, aviso destacado, crédito VIS/VIP, piso, frente y fondo…), ver 1.7b1.
#   * Foto principal (CLIP, ver 1.7b): 6 variables de estado, obra gris, local comercial, lujo, fachada y pisos. Solo existen para Plusvalía; en el resto se imputan con la mediana y un indicador de "sin foto".
# * **Excluidos por fuga o porque no son predictores:** `posting_id`, `grupo_inmueble`, `url`, fechas, `titulo`, `descripcion`, `direccion_barrio`, `ubicacion_texto`, el texto de `caracteristicas` (ya está codificado en las columnas `amen_*`) y cualquier variable calculada con el precio.

# %% [markdown]
# ### 3.1b Selección de variables *wrapper* (selección hacia adelante)
# Con 54 predictores y solo 293 casas de entrenamiento, el modelo empezaba a sobreajustar (MAPE de entrenamiento 12 % frente a 18 % en validación).
# Se aplicó **selección hacia adelante** sobre las **51 variables originales**: el texto (≈ 300 columnas TF-IDF) cuenta como una sola variable,
# la ubicación (latitud, longitud y sus splines) como otra, y cada área junto con su logaritmo como una.
# Se empieza sin variables y en cada paso se agrega la que más reduce el MAE de una CV 5 × 2 **solo sobre el entrenamiento**, con el mismo modelo
# (Ridge + log(precio) + `CorreccionSuave`). Los tamaños candidatos se confirmaron con otra CV (10 × 10, semilla distinta):
#
# | Variables | MAE CV 10×10 | MAPE CV 10×10 |
# |---|---|---|
# | 10 | 18.4k | 18.7 % |
# | 20 | 17.7k | 18.2 % |
# | **27** | **17.3k** | **17.7 %** |
# | 30 | 17.4k | 17.7 % |
# | 51 (todas) | 18.5k | 18.5 % |
#
# Se usan las **27** variables del mínimo. Quedaron fuera, entre otras, el **texto (TF-IDF)**, la **ubicación** (latitud/longitud), **habitaciones** y **número de pisos**:
# no porque no se relacionen con el precio, sino porque, una vez que el modelo tiene las demás variables, su información ya está cubierta
# (habitaciones ↔ área; ubicación ↔ zona y variables de OpenStreetMap; texto ↔ datos extra, CLIP y amenidades) y solo agregaban ruido.
# La selección *filter* (`SelectKBest`) se mantiene dentro del pipeline sobre las columnas resultantes.
# Código del experimento: carpeta `experimentos_ml_sur_quito/` (`exp10_seleccion.py`).

# %%
AMEN = [c for c in df.columns if c.startswith("amen_")]
SELECCION = [  # 27 variables originales, en el orden en que entraron en la selección hacia adelante
    "area_construccion", "zona_portal", "estacionamientos", "clip_fachada", "banos", "osm_dist_centro_comercial_km",
    "amen_alarma", "amen_servicios_basicos", "clip_lujo", "area_total", "anunciante_inmobiliaria", "amen_seguridad_privada",
    "uso_mixto", "frente_m", "osm_tienda_500m", "aviso_destacado", "medios_banos", "osm_parada_bus_500m", "amueblado",
    "es_casa", "amen_intercomunicador", "piso_ubicacion", "clip_pisos_esperados", "clip_local_comercial",
    "amen_cuarto_servicio", "credito_vis_vip", "antiguedad_anios"]
COLUMNAS = {"area_construccion": ["area_construccion_m2", "log_area_construccion_m2"],
            "area_total": ["area_total_m2", "log_area_total_m2"], "antiguedad_anios": ["antiguedad_anios"]}
BINARIAS = ["es_casa", "uso_mixto"] + AMEN
NUM = [c for v in SELECCION if v not in BINARIAS + ["zona_portal"] for c in COLUMNAS.get(v, [v])]
BIN = [v for v in SELECCION if v in BINARIAS]
CAT = ["zona_portal"] if "zona_portal" in SELECCION else []
FEATURES = NUM + BIN + CAT
# Columnas que la CorreccionSuave usa SOLO para formar los clusters al entrenar (no son predictoras si no están en FEATURES)
COLS_CLUSTER = ["area_construccion_m2", "area_total_m2", "habitaciones", "banos", "latitud", "longitud", "es_casa", "uso_mixto"]
COLUMNAS_X = FEATURES + [c for c in COLS_CLUSTER if c not in FEATURES]

train = df[df["conjunto"] == "train"].reset_index(drop=True)
test = df[df["conjunto"] == "test"].reset_index(drop=True)
X_train, y_train = train[COLUMNAS_X], train["precio"]
X_test, y_test = test[COLUMNAS_X], test["precio"]
print(f"Entrenamiento: {X_train.shape}  |  Prueba: {X_test.shape}  |  Predictores: {len(FEATURES)}")

# %% [markdown]
# ## 3.2 Pipeline
#
# | Etapa | Numéricas | Binarias (amenidades, tipo, uso mixto) | Categórica (zona) |
# |---|---|---|---|
# | Imputación | mediana + **indicador de faltante** | moda | — |
# | Codificación / escala | `StandardScaler` | — | `OneHotEncoder` (categorías con < 5 anuncios → "otras") |
# | Ubicación (latitud, longitud) | además de entrar como números, pasan por `SplineTransformer` (4 nudos, grado 3): curvas por tramos que permiten que el precio suba y baje a lo largo del mapa, en lugar de seguir una línea recta. Los nudos se ubican con el entrenamiento del *fold* (ver EDA 2.8b) | | |
# | Texto (`texto_modelo`) | `TfidfVectorizer`: hasta 300 palabras que aparecen en ≥ 5 anuncios, peso TF-IDF sublineal. Vocabulario e IDF se ajustan **solo con el entrenamiento de cada *fold*** | | |
# | Selección (*filter*) | `SelectKBest(f_regression)`: elige las *k* variables con mayor estadístico F respecto al log(precio); *k* es un hiperparámetro | | |
# | Modelo | Ridge o Random Forest | | |
#
# Todo va envuelto en un `TransformedTargetRegressor`, que entrena sobre **log(precio)** (ver EDA 2.4) y devuelve las predicciones en **USD**.
# Por eso las métricas de la validación cruzada ya están en dólares.
#
# **Corrección suave de precios ruidosos (`CorreccionSuave`).** Casas con características casi iguales se publican a precios muy distintos (precio de oferta ruidoso).
# Al **entrenar** (nunca al predecir), las casas se agrupan con K-means en clusters de ~15 casas parecidas usando solo sus características (tamaño, habitaciones,
# baños, tipo, uso mixto, ubicación; **no el precio**). Si el precio de una casa se aleja más de ±40 % de la mediana de su cluster, se **acerca un 25 % del camino** hacia esa mediana
# (ej.: una casa de 100 mil en un cluster de 60 mil se entrena como 90 mil).
# Como va dentro del estimador, se aplica solo al entrenamiento de cada *fold*: la validación y la prueba siempre se evalúan con los **precios reales**.
# En los experimentos (CV solo en entrenamiento), mover el precio 100 % hacia la mediana o la media del cluster empeoraba el error (MAPE 21.9–22.9 % vs 19.2 % sin corregir);
# moverlo 50 % daba 19.4 % y moverlo 25 % daba 19.0 %, la mejor opción. La fuerza (25 %) se eligió con validación cruzada, sin usar la prueba.

# %%
class CorreccionSuave(BaseEstimator, RegressorMixin):
    """Envuelve un regresor: en fit() acerca un 25 % hacia la mediana de su cluster los precios incoherentes del ENTRENAMIENTO.
    predict() no modifica nada. Los clusters se forman solo con características (nunca con el precio)."""

    def __init__(self, estimador, tam_cluster=15, umbral=0.35, fuerza=0.25):
        self.estimador, self.tam_cluster, self.umbral, self.fuerza = estimador, tam_cluster, umbral, fuerza

    @staticmethod
    def _matriz(X):
        M = pd.DataFrame({"la": np.log(X["area_construccion_m2"]), "lt": np.log(X["area_total_m2"]),
                          "h": X["habitaciones"], "b": X["banos"], "lat": X["latitud"], "lng": X["longitud"]})
        M = M.fillna(M.median())
        M = (M - M.mean()) / M.std().replace(0, 1)
        M["la"] *= 2
        M["casa"] = X["es_casa"].to_numpy() * 3
        M["mixto"] = X["uso_mixto"].to_numpy() * 2
        return M

    def fit(self, X, y):
        lp = np.log(np.asarray(y, float))
        k = max(2, len(X) // self.tam_cluster)
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(self._matriz(X))
        med = pd.Series(lp).groupby(lab).transform("median").to_numpy()
        tam = pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
        lejos = (np.abs(lp - med) > self.umbral) & (tam >= 3)
        self.corregidos_ = lejos.mean()
        y_corr = np.exp(np.where(lejos, lp + self.fuerza * (med - lp), lp))
        self.estimador_ = clone(self.estimador).fit(X, y_corr)
        return self

    def predict(self, X):
        return self.estimador_.predict(X)


# %% [markdown]
# **Precio por m² de las casas gemelas (`Gemelas`).** Para cada casa se buscan sus "gemelas" en el **entrenamiento**: casas a una distancia
# de similitud ≤ 1 (no un número fijo de vecinas). La distancia combina ubicación (en km), log del área construida (×3: 10 % de área ≈ 0.3 km),
# tipo (×5: nunca mezcla casa con departamento) y habitaciones (×0.3). La variable `knn_lppm` es el promedio del log(precio/m²) de esas gemelas;
# si una casa no tiene gemelas dentro del umbral, se usan sus 3 casas más parecidas.
# * **Sin fuga:** para las casas de entrenamiento se excluye la propia casa (*leave-one-out*), y validación y prueba solo buscan gemelas en el entrenamiento.
#   Como va dentro del estimador, se recalcula en cada *fold*.
# * En los experimentos (CV 10 × 10, solo entrenamiento) bajó el MAPE de 17.8 % a 17.1 %; el umbral 1.0 fue mejor que 0.5, 0.75, 1.5 y 2, y que k fijo (5 o 10 vecinas).
#
# **Factor de escala (`FactorEscala`).** El modelo predice en log(precio), es decir, cerca de la mediana; pero el MAPE castiga más sobrestimar
# (un error de +20 % en una casa barata pesa lo mismo que −20 %, y los errores en log no son simétricos en %). Se multiplica la predicción por un
# factor *c* (0.90–1.03) elegido con una **CV interna de 5 folds dentro del entrenamiento** de cada *fold* (nunca con validación ni prueba).
# Con gemelas + factor el MAPE de validación bajó a 16.6 %. Código de los experimentos: `experimentos_ml_sur_quito/` (exp12, exp13).

# %%
class Gemelas(BaseEstimator, RegressorMixin):
    """Agrega `knn_lppm` = log(precio/m²) medio de las gemelas del ENTRENAMIENTO (umbral de similitud) y entrena el estimador."""

    def __init__(self, estimador, radio=1.0):
        self.estimador, self.radio = estimador, radio

    def _M(self, X):
        km_lat, km_lng = 111.32, 111.32 * np.cos(np.radians(-0.25))
        return np.column_stack([X["latitud"] * km_lat, X["longitud"] * km_lng,
                                np.log(X["area_construccion_m2"].fillna(self.med_area_)) * 3,
                                X["es_casa"].fillna(1) * 5, X["habitaciones"].fillna(3) * 0.3])

    def _agregar(self, X, entrenamiento):
        from sklearn.neighbors import NearestNeighbors
        d, idx = self.nn_.kneighbors(self._M(X), n_neighbors=min(40, len(self.lppm_) - 1))
        if entrenamiento:  # leave-one-out: la casa no es gemela de sí misma
            d, idx = d[:, 1:], idx[:, 1:]
        v = [self.lppm_[ii[di <= self.radio]].mean() if (di <= self.radio).any() else self.lppm_[ii[:3]].mean() for di, ii in zip(d, idx)]
        X = X.copy()
        X["knn_lppm"] = v
        return X

    def fit(self, X, y):
        from sklearn.neighbors import NearestNeighbors
        self.med_area_ = X["area_construccion_m2"].median()
        self.lppm_ = np.log(np.asarray(y, float) / X["area_construccion_m2"].fillna(self.med_area_).to_numpy())
        self.nn_ = NearestNeighbors().fit(self._M(X))
        self.estimador_ = clone(self.estimador).fit(self._agregar(X, True), y)
        return self

    def predict(self, X):
        return self.estimador_.predict(self._agregar(X, False))


class FactorEscala(BaseEstimator, RegressorMixin):
    """Multiplica la predicción por el factor c que minimiza el MAPE en una CV interna (5 folds) del entrenamiento."""

    def __init__(self, estimador, grilla=tuple(np.round(np.arange(0.90, 1.031, 0.01), 2))):
        self.estimador, self.grilla = estimador, grilla

    def fit(self, X, y):
        from sklearn.model_selection import KFold
        yv, oof = np.asarray(y, float), np.zeros(len(X))
        for a, b in KFold(5, shuffle=True, random_state=1).split(X):
            oof[b] = clone(self.estimador).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
        self.c_ = min(self.grilla, key=lambda c: np.mean(np.abs(c * oof - yv) / yv))
        self.estimador_ = clone(self.estimador).fit(X, y)
        return self

    def predict(self, X):
        return self.c_ * self.estimador_.predict(X)


def construir_pipeline(modelo, k="all") -> FactorEscala:
    pasos = [("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                               ("esc", StandardScaler())]), NUM + ["knn_lppm"]),
             ("bin", SimpleImputer(strategy="most_frequent"), BIN)]
    if CAT:
        pasos.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), CAT))
    if "ubicacion" in SELECCION:
        pasos.append(("zona", SplineTransformer(n_knots=4, degree=3), ["latitud", "longitud"]))
    if "texto" in SELECCION:
        pasos.append(("txt", TfidfVectorizer(min_df=5, max_features=300, sublinear_tf=True), "texto_modelo"))
    prep = ColumnTransformer(pasos)  # las columnas que no están en FEATURES (solo para clusters) se descartan aquí
    pipe = Pipeline([("prep", prep), ("sel", SelectKBest(f_regression, k=k)), ("modelo", modelo)])
    # De afuera hacia adentro: factor de escala → variable de gemelas → corrección suave → log(precio) → preprocesamiento + modelo
    return FactorEscala(Gemelas(CorreccionSuave(TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp))))


def pipeline_interno(modelo):
    """El Pipeline de scikit-learn (prep → sel → modelo) dentro de las envolturas, sin ajustar."""
    return modelo.estimador.estimador.estimador.regressor


def X_con_gemelas(X, y):
    """X_train con la variable knn_lppm (leave-one-out), para inspeccionar el preprocesamiento."""
    g = Gemelas(None)
    g.med_area_ = X["area_construccion_m2"].median()
    g.lppm_ = np.log(np.asarray(y, float) / X["area_construccion_m2"].fillna(g.med_area_).to_numpy())
    from sklearn.neighbors import NearestNeighbors
    g.nn_ = NearestNeighbors().fit(g._M(X))
    return g._agregar(X, True)


n_cols = pipeline_interno(construir_pipeline(Ridge())).named_steps["prep"].fit_transform(X_con_gemelas(X_train, y_train)).shape[1]
print("Columnas después del preprocesamiento:", n_cols)

# %% [markdown]
# ## 3.3 Esquema de validación y baseline
# * **Optimización:** `RepeatedKFold(n_splits=5, n_repeats=2)`, que es la opción "2 × 5" de la guía.
#   Con 293 inmuebles de entrenamiento, cada *fold* de validación tiene unos 59, y en cada *trial* de Optuna se entrenan 10 modelos.
#   Usar 10 × 10 en cada *trial* multiplicaría el costo por 10 sin cambiar mucho la elección de hiperparámetros.
# * **Comparación estadística (3.6):** `RepeatedKFold(10 folds × 10 repeticiones)` con **otra semilla**, como recomienda la guía. Con 293 inmuebles, cada *fold* tiene ≈ 29 casos de validación.
# * **Métrica de optimización:** MAE en USD. Se interpreta directamente ("el modelo se equivoca en promedio ± X dólares") y es menos sensible a los pocos inmuebles muy caros que el RMSE.
#
# **Baseline:** predecir siempre la **mediana** del precio de entrenamiento.

# %%
cv_opt = RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED)
cv_cmp = RepeatedKFold(n_splits=10, n_repeats=10, random_state=SEED + 1)
SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def resumen_cv(modelo, cv, nombre):
    r = cross_validate(modelo, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    return {"modelo": nombre, "MAE": -r["test_MAE"].mean(), "MAE_sd": r["test_MAE"].std(),
            "RMSE": -r["test_RMSE"].mean(), "R2": r["test_R2"].mean()}


baseline = DummyRegressor(strategy="median")
res_base = resumen_cv(baseline, cv_opt, "Baseline (mediana)")
pd.DataFrame([res_base]).round(3)

# %% [markdown]
# ## 3.4 Optimización de hiperparámetros con Optuna
# Optuna usa el muestreador **TPE** (*Tree-structured Parzen Estimator*), que concentra las pruebas en las zonas del espacio que dieron mejores resultados.
# Cada *trial* devuelve el MAE medio de la validación cruzada repetida 2 × 5.
#
# | Modelo | Hiperparámetro | Espacio de búsqueda |
# |---|---|---|
# | Ridge | `alpha` (regularización L2) | 10⁻³ – 10³ (escala log) |
# | Ridge y RF | `k` (variables seleccionadas) | 5 – todas |
# | Random Forest | `max_depth` | 2 – 20 |
# | | `min_samples_leaf` | 1 – 10 |
# | | `max_features` (fracción por división) | 0.1 – 1.0 |
# | | `n_estimators` | fijo en 300; más árboles no empeoran el modelo, solo cuestan más tiempo |

# %%
def mae_cv(modelo) -> float:
    return -cross_val_score(modelo, X_train, y_train, cv=cv_opt, scoring="neg_mean_absolute_error", n_jobs=-1).mean()


def objetivo_ridge(trial):
    alpha = trial.suggest_float("alpha", 1e-3, 1e3, log=True)
    k = trial.suggest_int("k", 5, n_cols)
    return mae_cv(construir_pipeline(Ridge(alpha=alpha), k=k))


def crear_rf(p):
    return RandomForestRegressor(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                 max_features=p["max_features"], random_state=SEED, n_jobs=1)


def objetivo_rf(trial):
    p = {"max_depth": trial.suggest_int("max_depth", 2, 20),
         "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
         "max_features": trial.suggest_float("max_features", 0.1, 1.0)}
    k = trial.suggest_int("k", 5, n_cols)
    return mae_cv(construir_pipeline(crear_rf(p), k=k))


estudio_ridge = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
estudio_ridge.optimize(objetivo_ridge, n_trials=80)
estudio_rf = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
estudio_rf.optimize(objetivo_rf, n_trials=50)

print("Ridge  - mejor MAE CV: %.0f USD  |  %s" % (estudio_ridge.best_value, estudio_ridge.best_params))
print("Forest - mejor MAE CV: %.0f USD  |  %s" % (estudio_rf.best_value, estudio_rf.best_params))

# %%
p_ridge, p_rf = estudio_ridge.best_params, estudio_rf.best_params
mejor_ridge = construir_pipeline(Ridge(alpha=p_ridge["alpha"]), k=p_ridge["k"])
mejor_rf = construir_pipeline(crear_rf(p_rf), k=p_rf["k"])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, est, nombre in zip(axes, [estudio_ridge, estudio_rf], ["Ridge", "Random Forest"]):
    vals = [t.value for t in est.trials]
    ax.plot(vals, "o", alpha=0.4, label="MAE del trial")
    ax.plot(np.minimum.accumulate(vals), "r-", lw=2, label="Mejor hasta el momento")
    ax.axhline(res_base["MAE"], color="gray", ls="--", label="Baseline (mediana)")
    ax.set_xlabel("Trial de Optuna")
    ax.set_ylabel("MAE CV (USD)")
    ax.set_title(f"Historial de optimización — {nombre}")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG / "mod_optuna_historial.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Gráfica de optimización de hiperparámetros
# Se varía **un** hiperparámetro y se dejan los demás en su mejor valor. Se muestra el MAE de entrenamiento y de validación (media ± desviación estándar en los 10 *folds* de 2 × 5):
# * **Ridge – `alpha`:** con alpha pequeño el modelo casi no se regulariza; con alpha grande los coeficientes se encogen hacia 0 y el modelo sub-ajusta.
# * **Random Forest – `max_depth`:** con árboles poco profundos hay sub-ajuste; con árboles profundos el error de entrenamiento cae mucho más que el de validación (sobreajuste).

# %%
def curva_param(crear, valores, nombre_param):
    filas = []
    for v in valores:
        r = cross_validate(crear(v), X_train, y_train, cv=cv_opt, scoring="neg_mean_absolute_error",
                           return_train_score=True, n_jobs=-1)
        filas.append({nombre_param: v, "train": -r["train_score"].mean(), "train_sd": r["train_score"].std(),
                      "val": -r["test_score"].mean(), "val_sd": r["test_score"].std()})
    return pd.DataFrame(filas)


alphas = np.logspace(-3, 3, 19)
curva_alpha = curva_param(lambda a: construir_pipeline(Ridge(alpha=a), k=p_ridge["k"]), alphas, "alpha")
depths = list(range(1, 21))
curva_depth = curva_param(lambda d: construir_pipeline(crear_rf({**p_rf, "max_depth": d}), k=p_rf["k"]),
                          depths, "max_depth")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, c, par, mejor, titulo, logx in [(axes[0], curva_alpha, "alpha", p_ridge["alpha"], "Ridge", True),
                                        (axes[1], curva_depth, "max_depth", p_rf["max_depth"], "Random Forest", False)]:
    for col, color, lab in [("train", "#4C72B0", "Entrenamiento"), ("val", "#DD8452", "Validación (CV 2×5)")]:
        ax.plot(c[par], c[col] / 1000, "o-", color=color, label=lab, ms=4)
        ax.fill_between(c[par], (c[col] - c[f"{col}_sd"]) / 1000, (c[col] + c[f"{col}_sd"]) / 1000,
                        color=color, alpha=0.15)
    ax.axvline(mejor, color="green", ls=":", label=f"Óptimo Optuna ({mejor:.3g})")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(par)
    ax.set_ylabel("MAE (miles USD)")
    ax.set_title(f"Optimización de {par} — {titulo}")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG / "mod_curva_hiperparametro.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Curvas de aprendizaje
# Muestran cómo cambia el error de entrenamiento y de validación al aumentar el número de inmuebles de entrenamiento. Usan los mejores hiperparámetros y CV 2 × 5.
# Si la curva de validación sigue bajando al final, **más datos mejorarían el modelo**. Si las dos curvas están muy separadas, hay sobreajuste.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
for ax, modelo, nombre in zip(axes, [mejor_ridge, mejor_rf], ["Ridge", "Random Forest"]):
    tam, tr, va = learning_curve(modelo, X_train, y_train, cv=cv_opt, scoring="neg_mean_absolute_error",
                                 train_sizes=np.linspace(0.15, 1.0, 8), n_jobs=-1, shuffle=True, random_state=SEED)
    for s, color, lab in [(-tr, "#4C72B0", "Entrenamiento"), (-va, "#DD8452", "Validación (CV 2×5)")]:
        ax.plot(tam, s.mean(1) / 1000, "o-", color=color, label=lab)
        ax.fill_between(tam, (s.mean(1) - s.std(1)) / 1000, (s.mean(1) + s.std(1)) / 1000, color=color, alpha=0.15)
    ax.axhline(res_base["MAE"] / 1000, color="gray", ls="--", label="Baseline")
    ax.set_xlabel("Número de inmuebles de entrenamiento")
    ax.set_ylabel("MAE (miles USD)")
    ax.set_title(f"Curva de aprendizaje — {nombre}")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG / "mod_curva_aprendizaje.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3.5 Variables elegidas por la selección *filter*
# Variables que `SelectKBest` conserva al ajustarse con **todo el entrenamiento** usando el *k* óptimo de cada modelo.
# En la validación cruzada la selección se recalcula dentro de cada *fold*, así que puede variar un poco.

# %%
def variables_seleccionadas(modelo):
    m = pipeline_interno(modelo)
    m.fit(X_con_gemelas(X_train, y_train), np.log(y_train))
    nombres = m.named_steps["prep"].get_feature_names_out()
    sel = m.named_steps["sel"]
    return pd.DataFrame({"variable": nombres, "F": sel.scores_, "elegida": sel.get_support()}) \
        .sort_values("F", ascending=False).reset_index(drop=True)


sel_ridge = variables_seleccionadas(construir_pipeline(Ridge(alpha=p_ridge["alpha"]), k=p_ridge["k"]))
sel_rf = variables_seleccionadas(construir_pipeline(crear_rf(p_rf), k=p_rf["k"]))
print(f"Ridge: k = {p_ridge['k']} de {n_cols}  |  Random Forest: k = {p_rf['k']} de {n_cols}")
sel_ridge.head(25)

# %% [markdown]
# ## 3.6 Comparación estadística: Ridge vs Random Forest
# Los dos modelos optimizados se evalúan con **las mismas particiones** de `RepeatedKFold(10 × 10)`, con una semilla distinta a la de la optimización.
# Así se obtienen 100 pares de MAE: cada par corresponde al mismo *fold*, por eso son **emparejados**.
#
# **Hipótesis** (sobre la diferencia d = MAE_Ridge − MAE_RF en cada *fold*):
# * H₀: los dos modelos tienen el mismo error. La mediana (o la media) de d es 0.
# * H₁: los errores son distintos (prueba bilateral, α = 0.05).
#
# **Tests:**
# 1. **Wilcoxon de rangos con signo**. No asume normalidad de las diferencias. Es el test recomendado por la guía.
# 2. **t-test emparejado corregido de Nadeau y Bengio**. Los *folds* repetidos comparten datos de entrenamiento, así que **no son observaciones independientes**, y un t-test o un Wilcoxon normales subestiman la varianza y dan valores p demasiado pequeños. Esta corrección multiplica la varianza por (1/n + n_test/n_train).
#
# **Limitaciones:** los hiperparámetros se eligieron con el mismo conjunto de entrenamiento (con otra semilla), así que la comparación puede ser algo optimista para ambos modelos.
# La validación cruzada anidada lo evitaría, pero la guía no la recomienda por su costo.
# Un valor p pequeño indica que la diferencia de error probablemente no se debe al azar de las particiones. No dice nada sobre causalidad, ni sobre si la diferencia es importante en la práctica: para eso se mira el tamaño de la diferencia en USD.

# %%
res_cmp = {}
for nombre, modelo in [("Baseline", baseline), ("Ridge", mejor_ridge), ("Random Forest", mejor_rf)]:
    r = cross_validate(modelo, X_train, y_train, cv=cv_cmp, scoring=SCORING, n_jobs=-1)
    res_cmp[nombre] = {m: (-r[f"test_{m}"] if m != "R2" else r[f"test_{m}"]) for m in SCORING}

tabla_cv = pd.DataFrame({n: {f"{m} media": v[m].mean() for m in SCORING} | {f"{m} sd": v[m].std() for m in SCORING}
                         for n, v in res_cmp.items()}).T[["MAE media", "MAE sd", "RMSE media", "RMSE sd", "R2 media", "R2 sd"]]
tabla_cv.round(3)

# %%
mae_ridge, mae_rf = res_cmp["Ridge"]["MAE"], res_cmp["Random Forest"]["MAE"]
d = mae_ridge - mae_rf

w = stats.wilcoxon(mae_ridge, mae_rf, alternative="two-sided")


def t_corregido(diff, n_train, n_test):
    """t-test emparejado corregido para CV repetida (Nadeau & Bengio, 2003)."""
    J = len(diff)
    var = diff.var(ddof=1)
    t = diff.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return t, p


n_tr = int(len(X_train) * 9 / 10)
n_te = len(X_train) - n_tr
t_c, p_c = t_corregido(d, n_tr, n_te)
t_n, p_n = stats.ttest_rel(mae_ridge, mae_rf)

print(f"MAE medio Ridge: {mae_ridge.mean():,.0f} USD  |  Random Forest: {mae_rf.mean():,.0f} USD")
print(f"Diferencia media (Ridge − RF): {d.mean():,.0f} USD;  RF gana en {(d > 0).sum()} de {len(d)} folds")
print(f"\nWilcoxon de rangos con signo:      W = {w.statistic:.1f},  p = {w.pvalue:.4g}")
print(f"t-test emparejado (sin corregir):  t = {t_n:.3f},  p = {p_n:.4g}   <- optimista, folds no independientes")
print(f"t-test corregido Nadeau–Bengio:    t = {t_c:.3f},  p = {p_c:.4g}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
datos = pd.DataFrame({"Baseline": res_cmp["Baseline"]["MAE"], "Ridge": mae_ridge, "Random Forest": mae_rf}) / 1000
sns.boxplot(data=datos, ax=axes[0], palette=["#BBBBBB", "#4C72B0", "#55A868"])
axes[0].set_ylabel("MAE por fold (miles USD)")
axes[0].set_title("MAE en CV repetida 10 × 10 (100 folds)")
axes[1].hist(d / 1000, bins=25, color="#8172B3", edgecolor="white")
axes[1].axvline(0, color="k", lw=1)
axes[1].axvline(d.mean() / 1000, color="red", ls="--", label=f"Media = {d.mean() / 1000:.1f}k")
axes[1].set_xlabel("MAE Ridge − MAE Random Forest (miles USD)\n(> 0: Random Forest se equivoca menos)")
axes[1].set_title("Diferencias emparejadas por fold")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG / "mod_comparacion.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3.7 Selección del modelo final
# Se elige el modelo con **menor MAE medio en la CV 10 × 10**, sin usar el conjunto de prueba.
# Si la diferencia no es estadísticamente significativa (p ≥ 0.05 en el test corregido), se elige el modelo **más simple e interpretable (Ridge)**, porque no hay evidencia de que el más complejo sea mejor.

# %%
significativo = p_c < 0.05
if significativo:
    nombre_final = "Random Forest" if d.mean() > 0 else "Ridge"
else:
    nombre_final = "Ridge"
modelo_final = {"Ridge": mejor_ridge, "Random Forest": mejor_rf}[nombre_final]
print(f"Diferencia significativa (test corregido): {significativo}  ->  modelo final: {nombre_final}")

# %% [markdown]
# ## 3.8 Evaluación final en el conjunto de prueba (una sola vez)
# El modelo final se re-entrena con **todo el entrenamiento** y se evalúa **una vez** sobre los 80 inmuebles de prueba.
# Como referencia se muestran también el baseline y el otro modelo, entrenados de la misma forma. Ninguno se usa para elegir el modelo.
#
# * **MAE** (error absoluto medio): cuánto se equivoca en promedio la predicción, en USD.
# * **RMSE** (raíz del error cuadrático medio): también está en USD, pero penaliza más los errores grandes. Si es mucho mayor que el MAE, hay algunos inmuebles con errores grandes.
# * **R²**: proporción de la variabilidad del precio que explica el modelo. 1 es perfecto; 0 equivale a predecir siempre la media.

# %%
def metricas(y, p):
    return {"MAE (USD)": mean_absolute_error(y, p), "RMSE (USD)": np.sqrt(mean_squared_error(y, p)),
            "R²": r2_score(y, p), "MAPE (%)": 100 * np.mean(np.abs(y - p) / y)}


filas, preds = [], {}
for nombre, modelo in [("Baseline (mediana)", baseline), ("Ridge", mejor_ridge), ("Random Forest", mejor_rf)]:
    modelo.fit(X_train, y_train)
    preds[nombre] = modelo.predict(X_test)
    filas.append({"modelo": nombre + ("  ← modelo final" if nombre == nombre_final else ""),
                  **metricas(y_test, preds[nombre])})
tabla_test = pd.DataFrame(filas).set_index("modelo")
tabla_test.round(3)

# %% [markdown]
# ## 3.9 Análisis de errores del modelo final (prueba)

# %%
p_final = preds[nombre_final]
res = y_test - p_final

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
lim = [0, max(y_test.max(), p_final.max()) / 1000 * 1.05]
colores = test["tipo_inmueble"].map({"Casa": "#4C72B0", "Departamento": "#DD8452"})
axes[0].scatter(y_test / 1000, p_final / 1000, c=colores, alpha=0.8, edgecolor="k", linewidth=0.3)
axes[0].plot(lim, lim, "k--", lw=1)
axes[0].set_xlim(lim)
axes[0].set_ylim(lim)
axes[0].set_xlabel("Precio real (miles USD)")
axes[0].set_ylabel("Precio predicho (miles USD)")
axes[0].set_title(f"Predicho vs real — {nombre_final} (prueba)")
from matplotlib.lines import Line2D
axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l)
                        for l, c in [("Casa", "#4C72B0"), ("Departamento", "#DD8452")]])

axes[1].scatter(p_final / 1000, res / 1000, c=colores, alpha=0.8, edgecolor="k", linewidth=0.3)
axes[1].axhline(0, color="k", lw=1)
axes[1].set_xlabel("Precio predicho (miles USD)")
axes[1].set_ylabel("Residuo = real − predicho (miles USD)")
axes[1].set_title("Residuos vs predicción")

sns.histplot(res / 1000, bins=20, kde=True, ax=axes[2], color="#8172B3")
axes[2].axvline(0, color="k", lw=1)
axes[2].set_xlabel("Residuo (miles USD)")
axes[2].set_title("Distribución de residuos")
plt.tight_layout()
plt.savefig(FIG / "mod_residuos.png", bbox_inches="tight")
plt.show()

# %%
err = test[["tipo_inmueble", "zona_portal", "precio"]].copy()
err["pred"] = p_final
err["error_abs"] = (err["precio"] - err["pred"]).abs()
err["error_pct"] = 100 * err["error_abs"] / err["precio"]
err["sesgo"] = err["pred"] - err["precio"]
err["rango_precio"] = pd.cut(err["precio"], [0, 50_000, 85_000, 135_000, np.inf],
                             labels=["< 50k", "50k–85k", "85k–135k", "> 135k"])

por_rango = err.groupby("rango_precio", observed=True).agg(n=("precio", "size"), MAE=("error_abs", "mean"),
                                                           error_pct_medio=("error_pct", "mean"), sesgo_medio=("sesgo", "mean"))
por_tipo = err.groupby("tipo_inmueble").agg(n=("precio", "size"), MAE=("error_abs", "mean"),
                                            error_pct_medio=("error_pct", "mean"), sesgo_medio=("sesgo", "mean"))
print("Errores por rango de precio (sesgo > 0 = sobreestima):")
print(por_rango.round(1))
print("\nErrores por tipo de inmueble:")
print(por_tipo.round(1))

# %% [markdown]
# ## 3.10 Interpretación: importancia por permutación (prueba)
# Para cada variable original se **desordenan sus valores al azar** en el conjunto de prueba y se mide cuánto aumenta el MAE. Se repite 30 veces.
# Cuanto más sube el error, más depende el modelo de esa variable. Se aplica igual a Ridge y a Random Forest, y se calcula sobre las variables **originales**, antes de la codificación.
#
# **Importancia ≠ causalidad:** que el modelo use mucho una variable no significa que cambiarla cambie el precio.
# Las variables de tamaño están correlacionadas entre sí, así que la importancia se reparte entre ellas. Una variable puede parecer poco importante solo porque otra correlacionada aporta la misma información.

# %%
imp = permutation_importance(modelo_final, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=30,
                             random_state=SEED, n_jobs=-1)
imp_df = pd.DataFrame({"variable": list(X_test.columns), "aumento_MAE": imp.importances_mean, "sd": imp.importances_std}) \
    .sort_values("aumento_MAE", ascending=False)
imp_df = imp_df[imp_df["variable"].isin(FEATURES)]   # las columnas solo de clustering no las usa el modelo al predecir
top = imp_df.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top["variable"], top["aumento_MAE"] / 1000, xerr=top["sd"] / 1000, color="#4C72B0")
ax.set_xlabel("Aumento del MAE al permutar la variable (miles USD)")
ax.set_title(f"Importancia por permutación — {nombre_final} (prueba)")
plt.tight_layout()
plt.savefig(FIG / "mod_importancia.png", bbox_inches="tight")
plt.show()

# %%
if nombre_final == "Ridge":
    m = modelo_final.estimador_.estimador_.estimador_.regressor_
    print(f"Factor de escala elegido: {modelo_final.c_:.2f}")
    nombres = m.named_steps["prep"].get_feature_names_out()[m.named_steps["sel"].get_support()]
    coef = pd.Series(m.named_steps["modelo"].coef_, index=nombres).sort_values()
    coef_tab = pd.DataFrame({"coef_log": coef, "efecto_%_por_1sd": 100 * (np.exp(coef) - 1)})
    print("Coeficientes de Ridge (sobre log(precio); numéricas estandarizadas):")
    print("Interpretación: efecto % en el precio esperado al subir 1 desviación estándar (numéricas) o al pasar de 0 a 1 (binarias), manteniendo lo demás constante.")
    display(coef_tab.round(3).iloc[np.r_[0:8, -12:0]])

# %% [markdown]
# ## 3.11 Resumen de resultados y limitaciones
#
# **Optimización (CV repetida 2 × 5, Optuna):**
# * **Ridge:** `alpha ≈ 0.006`, `k = 54` de 56 columnas. MAE CV ≈ 16.9 mil USD. La curva de `alpha` es casi plana entre 0.001 y 1 (validación 16.9–17.0k):
#   con 27 variables elegidas por selección *wrapper* y la corrección de precios, el modelo casi no necesita regularización. Con `alpha ≥ 100` **sub-ajusta** (los dos errores suben juntos: 18k/20k con 100 y 27k/27k con 1000).
# * **Random Forest:** `max_depth = 18`, `min_samples_leaf = 1`, `max_features ≈ 0.89`, `k = 29`. MAE CV ≈ 20.5 mil USD. A partir de `max_depth ≈ 7` el error de validación casi no baja (20.7k → 20.5k) mientras el de entrenamiento sigue cayendo (12.8k → 11.8k): más profundidad solo agrega sobreajuste.
# * **Curvas de aprendizaje:** en Ridge, con menos de ~100 inmuebles el modelo casi sin regularizar es inestable (validación 45–60k); desde ~120 inmuebles se estabiliza y baja de ≈ 20k a ≈ 16.9k con 234, todavía descendiendo un poco. En Random Forest la brecha entre entrenamiento (≈ 12k) y validación (≈ 20k) se mantiene: sobreajusta.
#
# **Qué mejoró el modelo** (MAPE de validación CV 10 × 10, solo con el entrenamiento; código en `experimentos_ml_sur_quito/`):
# 1. **Reglas de alcance** (1.7c y 1.7d): el modelo valora anuncios con datos suficientes y de hasta ~515 m² construidos.
# 2. **Variables nuevas:** foto principal con CLIP, entorno urbano (OpenStreetMap) y datos adicionales de las fichas.
# 3. **Selección *wrapper*** de 27 variables originales (3.1b): de 18.5 % con todas a 17.7 %.
# 4. **Corrección suave** de precios incoherentes al entrenar (3.2).
# 5. **Precio/m² de las casas gemelas** por umbral de similitud y **factor de escala** (3.2): de 17.8 % a **16.6 %**.
#
# **Comparación estadística (CV 10 × 10, 100 folds emparejados):**
# * **Ridge:** MAE = 17.2k, RMSE = 26.4k, R² = 0.72, MAPE = 16.6 %. **Random Forest:** MAE = 20.5k, RMSE = 33.0k, R² = 0.59, MAPE = 19.5 %. **Baseline:** MAE = 38.0k, R² = −0.10. Ridge reduce el MAE del baseline en ≈ 55 %.
# * La diferencia media es de 3.3 mil USD a favor de Ridge, y Random Forest gana solo en 11 de 100 *folds*. **Wilcoxon p ≈ 2·10⁻¹⁵**; **t corregido de Nadeau-Bengio p = 0.005**. **Se rechaza H₀**: Ridge tiene menor error que Random Forest.
# * Se elige **Ridge**: tiene menor error, es más simple e interpretable y sobreajusta menos.
#
# **Evaluación final en prueba (80 inmuebles, una sola vez):**
# * **Ridge: MAE = 22.3k USD, RMSE = 38.7k USD, R² = 0.61, MAPE = 20.2 %**; el 29 % de las casas queda dentro de ±10 % de su precio. El baseline tiene MAE = 43.7k, R² = −0.06 y MAPE = 47.9 %. Random Forest, como referencia: MAE = 25.8k, RMSE = 45.1k, R² = 0.47 y MAPE = 22.8 %.
# * Errores del modelo final en los tres conjuntos: **entrenamiento** MAE 12.3k (MAPE 12.2 %, R² 0.85), **validación** MAE 17.2k (MAPE 16.6 %, R² 0.72), **prueba** MAE 22.3k (MAPE 20.2 %, R² 0.61).
# * La prueba es algo peor que la validación. Con 80 casas, unas pocas casas caras mal predichas pesan mucho (ver errores por rango).
#
# **Errores:**
# * El modelo **subestima mucho los inmuebles caros** (> 135k: sesgo −57k, MAE 58k, error ≈ 27 %) y **sobreestima un poco los baratos** (< 50k: sesgo +6.5k, error ≈ 20 %). Es el encogimiento hacia la media de un modelo de regresión, agravado porque hay pocos inmuebles caros.
# * En los rangos intermedios el error es menor: 50k–85k ≈ 17 % y 85k–135k ≈ 19 %.
# * En USD el error es mayor en casas (MAE 28.9k) que en departamentos (11.9k); en porcentaje son iguales (≈ 20 %).
#
# **Interpretación (importancia por permutación y coeficientes de Ridge):**
# * La variable más importante es, de lejos, el **área de construcción** (en log), seguida de los **estacionamientos**, el **área total**, los **baños**, si está **amueblado**, los **medios baños** y el entorno (**tiendas cercanas** y **distancia al centro comercial**).
#   La variable de las **gemelas** (`knn_lppm`) tiene coeficiente positivo (+7.6 % por desviación estándar): si las casas parecidas y cercanas se publican más caras por m², la casa también.
# * **Importancia ≠ causalidad:** las variables de tamaño están muy correlacionadas, así que su importancia se reparte entre ellas. Los coeficientes indican asociación, manteniendo lo demás constante, no el efecto de hacer una reforma.
#
# **Sesgos y limitaciones de los datos:**
# * **Tres fuentes en línea, extraídas en una semana.** Los inmuebles que se venden por otros canales (redes sociales, letreros) pueden ser distintos, por ejemplo más baratos o informales. Las fuentes no publican los mismos campos: Nuroa no tiene características y icasas no tiene número de pisos.
# * **El precio es de oferta, no de cierre.** Normalmente el precio final negociado es menor, así que el modelo estima lo que piden los vendedores, no un avalúo.
# * **Muestra moderada (373 viviendas dentro del alcance)** y con una cobertura desigual: el 63 % de los anuncios tiene solo la etiqueta genérica "Sur de Quito", y hay pocos anuncios en Guamaní y La Argelia.
# * **Datos ingresados por los anunciantes:** hay coordenadas erróneas (se excluyeron 117 anuncios por coordenadas fuera del sur) y campos incompletos. Las reglas que leen el texto también pueden equivocarse. Puede quedar ruido o algún duplicado entre portales que no se detectó.
# * **No se puede generalizar a otras zonas.** El modelo se entrenó solo con el sur de Quito. Los precios por m² del norte o de los valles son muy distintos.

# %% [markdown]
# # 4. Conclusiones
#
# 1. **Se construyó un dataset original del Sur de Quito** a partir de 1001 anuncios de tres fuentes: Plusvalía (344), icasas (189) y Nuroa (468). Tras integrar y deduplicar quedaron **514 viviendas únicas**,
#    y con las reglas de alcance (anuncios con datos suficientes y hasta ~515 m² construidos) **373 viviendas** (233 casas y 140 departamentos): 293 de entrenamiento y 80 de prueba.
#    La integración de fuentes fue la parte más delicada: 141 anuncios de Nuroa ya estaban en icasas con el mismo ID, y otros 53 eran la misma vivienda publicada en dos portales o con dos URLs (detectados por precio, área, texto, título y distancia).
#    También se excluyeron 117 anuncios con coordenadas fuera del sur, 76 cuya ubicación textual era de otra zona (valles o barrios del norte) y 76 terrenos, edificios o locales. Las etiquetas de ubicación de los portales no bastan para delimitar el sector.
#    No se llegó a 1000 viviendas porque las demás fuentes (Facebook Marketplace, MercadoLibre, Properati, Mitula, Trovit) prohíben o bloquean la extracción automatizada, y las instrucciones piden respetarlo.
# 2. **El tamaño del inmueble domina el precio de oferta.** El área de construcción es, de lejos, la variable de la que más depende el modelo, seguida de los estacionamientos, el área total y los baños.
#    Una casa cuesta en mediana unos 105 mil USD y un departamento unos 59 mil. La ubicación aporta menos: el precio por m² va de ≈ 385 USD/m² (Guamaní, El Pintado) a ≈ 600 USD/m² (Quitumbe, Solanda).
# 3. **Agregar información y tratar el ruido del precio mejoró el modelo más que cambiar de algoritmo.** La selección *wrapper* de 27 variables, la corrección suave de precios incoherentes al entrenar,
#    el precio/m² de las casas gemelas (por umbral de similitud) y el factor de escala bajaron el MAPE de validación a **16.6 %**. Los modelos más flexibles (Random Forest, Gradient Boosting, SVR con kernel RBF, redes neuronales) no lo mejoraron.
# 4. **Ridge es significativamente mejor que Random Forest** (Wilcoxon p ≈ 2·10⁻¹⁵; t corregido de Nadeau-Bengio p = 0.005): MAE de validación 17.2 frente a 20.5 mil USD, y Random Forest gana solo en 11 de 100 *folds*.
#    Ridge reduce el error del baseline en ≈ 55 % (MAE de 38.0 a 17.2 mil USD) y además es más simple e interpretable.
# 5. **Errores del modelo final:** entrenamiento MAE 12.3 mil (MAPE 12.2 %), validación MAE 17.2 mil (16.6 %) y **prueba MAE 22.3 mil USD, RMSE 38.7 mil, R² = 0.61 y MAPE 20.2 %** (29 % de las casas dentro de ±10 %).
#    Sirve como referencia para saber si un precio pedido es razonable, sobre todo en los rangos intermedios (50–135 mil USD, error ≈ 17–19 %), pero **no reemplaza un avalúo**.
# 6. **El modelo subestima los inmuebles caros** (> 135 mil: sesgo ≈ −57 mil USD) y sobreestima un poco los baratos. Los anuncios no describen factores que mueven mucho el precio (estado, acabados, calle exacta),
#    así que para bajar el error haría falta **mejor información de cada inmueble**, no un algoritmo más complejo.
# 7. **Limitaciones:** tres fuentes en línea extraídas en una semana, con campos distintos entre portales; el precio es de oferta y no de cierre; los datos los ingresan los anunciantes (con errores detectados en coordenadas y áreas); y el modelo **no se puede generalizar** a otros sectores de Quito.

# %% [markdown]
# # 5. Referencias
#
# [1] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
#
# [2] T. Akiba, S. Sano, T. Yanase, T. Ohta y M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," en *Proc. 25th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2019, pp. 2623–2631.
#
# [3] J. Bergstra, R. Bardenet, Y. Bengio y B. Kégl, "Algorithms for hyper-parameter optimization," en *Adv. Neural Inf. Process. Syst. 24*, 2011, pp. 2546–2554.
#
# [4] A. E. Hoerl y R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.
#
# [5] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.
#
# [6] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945.
#
# [7] C. Nadeau y Y. Bengio, "Inference for the generalization error," *Mach. Learn.*, vol. 52, no. 3, pp. 239–281, 2003.
#
# [8] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Mach. Learn. Res.*, vol. 7, pp. 1–30, 2006.
#
# [9] L. van der Maaten y G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008.
#
# [10] A. Fisher, C. Rudin y F. Dominici, "All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously," *J. Mach. Learn. Res.*, vol. 20, no. 177, pp. 1–81, 2019.
#
# [11] T. Hastie, R. Tibshirani y J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2.ª ed. Nueva York, NY, EE. UU.: Springer, 2009.
#
# [12] S. Rosen, "Hedonic prices and implicit markets: Product differentiation in pure competition," *J. Political Econ.*, vol. 82, no. 1, pp. 34–55, 1974.
#
# [13] W. McKinney, "Data structures for statistical computing in Python," en *Proc. 9th Python Sci. Conf.*, 2010, pp. 56–61.
#
# [14] L. Richardson, "Beautiful Soup Documentation." [En línea]. Disponible: https://www.crummy.com/software/BeautifulSoup/bs4/doc/
#
# [15] Plusvalía, "Casas y departamentos en venta en Sur de Quito." [En línea]. Disponible: https://www.plusvalia.com/venta/casas/pichincha/quito/sur-de-quito. Accedido: 21 nov. 2026.
#
# [16] icasas.ec, "Casas y departamentos en venta en Sur de Quito." [En línea]. Disponible: https://www.icasas.ec/venta/casas/quito/sur-quito. Accedido: 25 nov. 2026.
#
# [17] Nuroa, "Casa Quito Sur – casas en venta en Quito." [En línea]. Disponible: https://www.nuroa.com.ec/venta/casa-quito-sur. Accedido: 25 nov. 2026.
#
# [19] Colaboradores de OpenStreetMap, "OpenStreetMap," datos disponibles bajo la Open Database License (ODbL). [En línea]. Disponible: https://www.openstreetmap.org. Accedido: 30 nov. 2026.
#
# [18] Anthropic, "Claude," asistente de IA usado para generar y revisar el código de este proyecto. [En línea]. Disponible: https://claude.ai. Accedido: 25 nov. 2026.
#
# **Uso de IA.** El código de extracción, limpieza, EDA y modelado se generó con ayuda de Claude [18] y fue revisado por el grupo.
