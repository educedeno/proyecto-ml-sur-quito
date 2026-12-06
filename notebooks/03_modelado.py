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
