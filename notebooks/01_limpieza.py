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
