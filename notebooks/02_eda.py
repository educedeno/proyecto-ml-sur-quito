# %% [markdown]
# # 2. Análisis exploratorio (EDA) — Sur de Quito
#
# **Entrada:** `data/processed/sur_quito_limpio.csv`: 557 inmuebles únicos de cuatro fuentes (portales, Nuroa y Marketplace manual), el resultado de `01_limpieza`.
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
# * **80 % entrenamiento / 20 % prueba**, semilla `42`.
# * Se usa `GroupShuffleSplit` con `grupo_inmueble`, para que los anuncios de un mismo inmueble queden en el mismo conjunto. Tras la deduplicación cada grupo tiene un solo anuncio, pero se mantiene por seguridad.
# * Los IDs de cada conjunto se guardan en `data/processed/split.csv` para que los notebooks siguientes usen exactamente la misma partición.
# * **Partición congelada:** si `split.csv` ya existe, los inmuebles con conjunto asignado lo conservan, así que los 103 inmuebles de prueba originales no cambian al agregar fuentes. Los anuncios de Marketplace (agregados después) van **solo a entrenamiento**.

# %%
SPLIT_CSV = DATA / "split.csv"
df["conjunto"] = np.nan
if SPLIT_CSV.exists():
    # Partición congelada: los inmuebles que ya tenían conjunto lo conservan (la prueba no cambia al agregar datos).
    previo = pd.read_csv(SPLIT_CSV, dtype={"posting_id": str}).set_index("posting_id")["conjunto"]
    df["conjunto"] = df["posting_id"].map(previo)
# Marketplace (captura manual, muestra sesgada a casas renteras) va solo a entrenamiento: la prueba sigue siendo de portales.
df.loc[df["conjunto"].isna() & (df["fuente"] == "marketplace"), "conjunto"] = "train"
nuevos = df["conjunto"].isna()
if nuevos.any():  # sin archivo previo (o filas de portales nuevas): partición 80/20 por grupo, semilla fija
    sub = df[nuevos]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    _, idx_test = next(gss.split(sub, groups=sub["grupo_inmueble"]))
    df.loc[nuevos, "conjunto"] = "train"
    df.loc[sub.index[idx_test], "conjunto"] = "test"
df[["posting_id", "grupo_inmueble", "conjunto"]].to_csv(SPLIT_CSV, index=False)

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
# **Observación:** el 73 % de los anuncios usa solo la etiqueta genérica "Sur de Quito" (icasas y Nuroa no publican barrio), así que **la zona del portal es poco informativa** como variable de ubicación.
# Las coordenadas (latitud y longitud) están completas en portales y Nuroa (no en Marketplace, que casi no las publica) y describen mejor la ubicación.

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
# ¿Hay zonas del sur más caras que otras? Para responderlo sin depender de la etiqueta del portal (73 % dice solo "Sur de Quito"), se agrupan las **coordenadas** del entrenamiento en 6 zonas con **K-means**. El agrupamiento usa solo latitud y longitud, no el precio.
# Para cada zona se compara el precio mediano con el **tamaño** mediano. El precio por m² se calcula **solo para describir** los datos: está prohibido como predictor y no entra al modelo.

# %%
from sklearn.cluster import KMeans

train_ub = train.dropna(subset=["latitud", "longitud"])  # Marketplace casi no trae coordenadas
zonas = train_ub[["latitud", "longitud"]].copy()
km = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(zonas)
orden = pd.Series(km.cluster_centers_[:, 0]).sort_values(ascending=False).index  # de norte a sur
nombre_zona = {c: f"Zona {i + 1}" for i, c in enumerate(orden)}
zonas["zona"] = pd.Series(km.labels_, index=zonas.index).map(nombre_zona)
tabla_zonas = (train_ub.assign(zona=zonas["zona"], usd_m2=train_ub["precio"] / train_ub["area_construccion_m2"])
               .groupby("zona").agg(anuncios=("precio", "size"), latitud_media=("latitud", "mean"),
                                    precio_mediano=("precio", "median"), area_constr_mediana=("area_construccion_m2", "median"),
                                    pct_casas=("es_casa", "mean"), usd_m2_mediano=("usd_m2", "median")))
tabla_zonas["pct_casas"] = (100 * tabla_zonas["pct_casas"]).round(0)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
pal = dict(zip(sorted(nombre_zona.values()), sns.color_palette("tab10", 6)))
for z, g in train_ub.assign(zona=zonas["zona"]).groupby("zona"):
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
# 1. **Tamaño del dataset:** 557 inmuebles únicos (454 de entrenamiento y 103 de prueba) de cuatro fuentes (Plusvalía 303, icasas 119, Nuroa 92 y 43 casas de Marketplace capturadas a mano el 9 de diciembre), extraídos entre el 21 de noviembre y el 9 de diciembre de 2026. Es suficiente para modelos de regresión con validación cruzada, pero no para modelos muy complejos.
# 2. **Precio:** muy asimétrico (asimetría 4.31; mediana de 85 mil USD y máximo de 1 millón). El logaritmo lo vuelve casi simétrico (asimetría 0.54). Hay casas grandes y renteras de 500 mil a 1 millón.
# 3. **Tipo de inmueble:** la mediana de una casa (≈ 115 mil USD) casi duplica la de un departamento (≈ 60 mil USD). El tipo es uno de los factores más importantes.
# 4. **Tamaño:** el área de construcción (ρ = 0.86) y el área total (ρ = 0.78) son las variables más asociadas al precio. Les siguen baños, habitaciones y estacionamientos (ρ entre 0.65 y 0.73). Estas variables están muy correlacionadas entre sí (todas miden "qué tan grande es el inmueble"), lo que favorece la regularización o los modelos de árboles.
# 5. **Ubicación:** los precios son más altos en el norte del sur (La Magdalena, El Recreo, Solanda; latitud ρ = +0.24) y más bajos hacia Quitumbe y Guamaní. El 73 % de los anuncios solo tiene la etiqueta genérica "Sur de Quito" (icasas y Nuroa no publican barrio), por lo que las **coordenadas** son mejores predictores de ubicación que la zona.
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
