# %% [markdown]
# # 3. Modelado, optimización y comparación estadística — Sur de Quito
#
# **Entrada:** `data/processed/sur_quito_limpio.csv` y la partición `data/processed/split.csv` creada en `02_eda`.
#
# **Protocolo (sin fuga de información)**
# 1. El conjunto de **prueba (103 inmuebles, solo de portales)** no se usa hasta la sección 3.8, y solo una vez.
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
# * **Excluidos por fuga o porque no son predictores:** `posting_id`, `grupo_inmueble`, `url`, fechas, `titulo`, `descripcion`, `direccion_barrio`, `ubicacion_texto`, el texto de `caracteristicas` (ya está codificado en las columnas `amen_*`) y cualquier variable calculada con el precio.

# %%
AMEN = [c for c in df.columns if c.startswith("amen_")]
NUM = ["area_total_m2", "area_construccion_m2", "habitaciones", "banos", "medios_banos", "estacionamientos",
       "antiguedad_anios", "num_pisos", "latitud", "longitud", "log_area_total_m2", "log_area_construccion_m2"]
TXT = "texto_modelo"
BIN = ["es_casa", "uso_mixto"] + AMEN
CAT = ["zona_portal"]
FEATURES = NUM + BIN + CAT + [TXT]

train = df[df["conjunto"] == "train"].reset_index(drop=True)
test = df[df["conjunto"] == "test"].reset_index(drop=True)
X_train, y_train = train[FEATURES], train["precio"]
X_test, y_test = test[FEATURES], test["precio"]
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

# %%
def construir_pipeline(modelo, k="all") -> TransformedTargetRegressor:
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("esc", StandardScaler())]), NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), CAT),
        ("zona", Pipeline([("imp", SimpleImputer(strategy="median")),  # Marketplace casi no trae coordenadas
                           ("spl", SplineTransformer(n_knots=4, degree=3))]), ["latitud", "longitud"]),
        ("txt", TfidfVectorizer(min_df=5, max_features=300, sublinear_tf=True), TXT),
    ])
    pipe = Pipeline([("prep", prep), ("sel", SelectKBest(f_regression, k=k)), ("modelo", modelo)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


n_cols = construir_pipeline(Ridge()).regressor.named_steps["prep"].fit_transform(X_train).shape[1]
print("Columnas después del preprocesamiento:", n_cols)

# %% [markdown]
# ## 3.3 Esquema de validación y baseline
# * **Optimización:** `RepeatedKFold(n_splits=5, n_repeats=2)`, que es la opción "2 × 5" de la guía.
#   Con 411 inmuebles de portales (más 43 de Marketplace que siempre entran al entrenamiento), cada *fold* de validación tiene unos 82, y en cada *trial* de Optuna se entrenan 10 modelos.
#   Usar 10 × 10 en cada *trial* multiplicaría el costo por 10 sin cambiar mucho la elección de hiperparámetros.
# * **Comparación estadística (3.6):** `RepeatedKFold(10 folds × 10 repeticiones)` con **otra semilla**, como recomienda la guía. Con 411 inmuebles de portales, cada *fold* tiene ≈ 41 casos de validación; los 43 de Marketplace se agregan siempre al entrenamiento (función `cv_portales`).
# * **Métrica de optimización:** MAE en USD. Se interpreta directamente ("el modelo se equivoca en promedio ± X dólares") y es menos sensible a los pocos inmuebles muy caros que el RMSE.
#
# **Baseline:** predecir siempre la **mediana** del precio de entrenamiento.

# %%
def cv_portales(n_splits, n_repeats, seed):
    """RepeatedKFold solo sobre los anuncios de portales; los de Marketplace entran siempre al entrenamiento.
    Marketplace (casas renteras de precio medio-bajo) es más fácil de predecir: si estuviera en los folds de
    validación, el error bajaría por la mezcla de datos y no por un mejor modelo."""
    es_mk = (train["fuente"] == "marketplace").to_numpy()
    idx_mk, idx_p = np.where(es_mk)[0], np.where(~es_mk)[0]
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [(np.concatenate([idx_p[a], idx_mk]), idx_p[b]) for a, b in rkf.split(idx_p)]


cv_opt = cv_portales(5, 2, SEED)
cv_cmp = cv_portales(10, 10, SEED + 1)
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
    m = modelo.regressor
    m.fit(X_train, np.log(y_train))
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


n_mk = int((train["fuente"] == "marketplace").sum())
n_port = len(X_train) - n_mk
n_te = n_port - int(n_port * 9 / 10)   # casos de validación por fold (solo portales)
n_tr = len(X_train) - n_te             # entrenamiento por fold (incluye Marketplace)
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
# El modelo final se re-entrena con **todo el entrenamiento** y se evalúa **una vez** sobre los 103 inmuebles de prueba.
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
imp_df = pd.DataFrame({"variable": FEATURES, "aumento_MAE": imp.importances_mean, "sd": imp.importances_std}) \
    .sort_values("aumento_MAE", ascending=False)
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
    m = modelo_final.regressor_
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
# * **Ridge:** `alpha ≈ 2.0`, `k = 265` de 363 columnas (incluye las palabras del TF-IDF y los splines de ubicación). MAE CV ≈ 28.0 mil USD. La curva de `alpha` tiene forma de U (ver figura): con `alpha` muy pequeño el modelo **sobreajusta** (el error de entrenamiento cae y el de validación sube) y con `alpha` muy grande **sub-ajusta** (los dos errores suben juntos). El óptimo está en el punto de equilibrio.
# * **Random Forest:** `max_depth = 17`, `min_samples_leaf = 2`, `max_features ≈ 0.31`, `k = 71`. MAE CV ≈ 28.8 mil USD. En la curva de `max_depth`, el error de validación deja de bajar a partir de profundidades medias mientras el de entrenamiento sigue cayendo: más profundidad solo agrega sobreajuste.
# * **Curvas de aprendizaje:** en Ridge el error de validación todavía desciende al aumentar el número de inmuebles: más datos ayudarían algo. En Random Forest la brecha entre entrenamiento y validación es grande: sobreajusta. (Los valores exactos están en la figura.)
#
# **Mejoras respecto a la versión anterior del modelo** (sin texto, log de las áreas ni splines): el MAE de validación de Ridge bajó de 33.4k a 29.0k USD y el R² subió de 0.46 a 0.57. Después, agregar **Marketplace** (ítem 5) lo dejó en **28.7k USD** y R² **0.58**. Vinieron de **agregar información**, no de cambiar de algoritmo:
# 1. **Completar campos faltantes leyendo la descripción** (1.5b): los estacionamientos faltantes bajaron de 56 % a 36 % y los pisos de 74 % a 55 %.
# 2. **Log de las áreas:** hace que el modelo lineal sea multiplicativo, como el mercado.
# 3. **Texto del anuncio con TF-IDF** (sin cantidades de dinero ni números, para no filtrar el precio): recoge "obra gris", "remodelada", "rentera", "conjunto", etc.
# 4. **Splines de latitud y longitud** (EDA 2.8b): aporte pequeño (MAE de validación ≈ −0.5k). Las zonas K-means y la cuadrícula no mejoraron, porque dentro del sur el precio por m² es parecido y la diferencia entre zonas se explica sobre todo por el tamaño.
# 5. **Marketplace (43 casas, captura manual):** agrega casas de precio medio-alto, que escasean en los portales. En la validación cruzada de 10 × 10 solo se evalúa en anuncios de portales (los de Marketplace siempre están en el entrenamiento), así que la mejora no viene de mezclar datos más fáciles: MAE 29.0k → 28.7k. En prueba (los mismos 103 inmuebles de antes) el MAE de Ridge baja de 37.1k a 35.4k. **Transparencia:** esta fuente se probó mirando también la prueba; la mejora en prueba (≈ 1.7k) está dentro de la variabilidad esperable con 103 inmuebles y debe leerse con cautela. Se descartaron, por no mejorar la validación, las interacciones casa × área, el área de terreno, un modelo por tipo, la recalibración de predicciones y una variable con el número de departamentos de las casas renteras.
#
# **Comparación estadística (CV 10 × 10, 100 folds emparejados):**
# * **Ridge:** MAE = 28.7k, RMSE = 51.8k, R² = 0.58. **Random Forest:** MAE = 29.3k, RMSE = 55.6k, R² = 0.54. **Baseline:** MAE = 51.6k, R² = −0.10. Ambos modelos reducen el error del baseline en ≈ 43–44 %.
# * La diferencia media es de 623 USD a favor de Ridge, y Random Forest gana en 43 de 100 *folds*. **Wilcoxon p = 0.030** (sin corregir por dependencia entre *folds*); **t corregido de Nadeau-Bengio p = 0.52**. El Wilcoxon, que subestima la varianza por la dependencia entre *folds*, sugiere una diferencia pequeña a favor de Ridge, pero el test corregido **no rechaza H₀**: no hay evidencia sólida de que un modelo sea mejor que el otro.
# * Como el test corregido no encuentra diferencia significativa, se elige **Ridge**, el modelo más simple, más interpretable y que sobreajusta menos.
#
# **Evaluación final en prueba (103 inmuebles, una sola vez):**
# * **Ridge: MAE = 35.4k USD, RMSE = 62.9k USD, R² = 0.67**, error porcentual medio ≈ 27 %. El baseline tiene MAE = 66.8k y R² = −0.11. Random Forest, como referencia: MAE = 38.5k, RMSE = 73.8k y R² = 0.55.
# * Errores del modelo final en los tres conjuntos: **entrenamiento** MAE 22.4k (MAPE 18.6 %, R² 0.74), **validación** MAE 28.7k (MAPE 23.9 %, R² 0.58), **prueba** MAE 35.4k (MAPE 26.6 %, R² 0.67). La brecha entre entrenamiento y validación es moderada: el modelo no sobreajusta de forma grave.
# * El MAE de prueba es mayor que el de validación, pero el R² es mejor. La partición de prueba quedó con varias casas muy caras (365k, 499k, 580k y 700k), que en USD pesan mucho en el MAE. En porcentaje (26.6 % vs 23.9 %) los dos conjuntos son parecidos.
# * Nota de transparencia: con la versión del modelo sin splines ni Marketplace la prueba daba MAE 35.5k (R² 0.65) y con splines 37.1k. Los cambios se evaluaron principalmente con la **validación**; las diferencias en prueba (≈ 1–2k) están dentro de la variabilidad esperable con 103 inmuebles.
#
# **Por qué el error no baja más (sesgo, varianza y ruido):** al dar más capacidad a los modelos (menos regularización, polinomios, Gradient Boosting profundo) el error de **entrenamiento** baja hasta casi 0, pero el de **validación** se queda en ≈ 24–26 %.
# No es *underfitting*: es **error irreducible** con las variables disponibles. Inmuebles con las mismas características publicadas tienen precios de oferta muy distintos por factores que los anuncios no describen (estado, acabados, calle exacta, urgencia del vendedor).
# Solo agregar información lo bajó (de 26 % a 24 %). También se probaron, sin mejora: selección *wrapper* (RFE), selección *embedded* (Lasso), Gradient Boosting, *stacking*, distancias al Metro y a centros comerciales, y el precio de los vecinos más cercanos.
#
# **Errores:**
# * El modelo **sobreestima los inmuebles baratos** (< 50k: sesgo +12k, error ≈ 31 %) y **subestima mucho los caros** (> 135k: sesgo −61k, MAE 79k, antes 84k). Es el encogimiento hacia la media de un modelo regularizado, agravado porque hay pocos inmuebles caros.
# * En los rangos intermedios el error es menor: 50k–85k ≈ 23 % y 85k–135k ≈ 21 %, casi sin sesgo.
# * En USD el error es mayor en casas (MAE 44.6k) que en departamentos (18.9k); en porcentaje son parecidos (≈ 25–28 %).
#
# **Interpretación (importancia por permutación y coeficientes de Ridge):**
# * La variable más importante es, de lejos, el **área de construcción** (en log y en m²), seguida del **área total**, la **antigüedad**, el **texto del anuncio**, los **baños** y los **estacionamientos**. La ubicación (latitud y longitud, incluidos sus splines) tiene poca importancia, como anticipaba el EDA 2.8b.
# * **Importancia ≠ causalidad:** las variables de tamaño están muy correlacionadas, así que su importancia se reparte entre ellas. Los coeficientes indican asociación, manteniendo lo demás constante, no el efecto de hacer una reforma.
#
# **Sesgos y limitaciones de los datos:**
# * **Cuatro fuentes en línea, extraídas entre el 21 de noviembre y el 9 de diciembre.** Una de ellas, Marketplace, es una muestra manual de 43 casas (casi todas renteras, de vendedores particulares) que solo entra al entrenamiento. Los inmuebles que se venden por otros canales (redes sociales, letreros) pueden ser distintos, por ejemplo más baratos o informales. Las fuentes no publican los mismos campos: Nuroa no tiene características y icasas no tiene número de pisos.
# * **El precio es de oferta, no de cierre.** Normalmente el precio final negociado es menor, así que el modelo estima lo que piden los vendedores, no un avalúo.
# * **Muestra moderada (557)** y con una cobertura desigual: el 73 % de los anuncios tiene solo la etiqueta genérica "Sur de Quito", y hay pocos anuncios en Guamaní y La Argelia.
# * **Datos ingresados por los anunciantes:** hay coordenadas erróneas (se excluyeron 117 anuncios por coordenadas fuera del sur) y campos incompletos. Las reglas que leen el texto también pueden equivocarse. Puede quedar ruido o algún duplicado entre portales que no se detectó.
# * **No se puede generalizar a otras zonas.** El modelo se entrenó solo con el sur de Quito. Los precios por m² del norte o de los valles son muy distintos.
