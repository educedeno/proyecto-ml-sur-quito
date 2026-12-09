# %% [markdown]
# # 4. Conclusiones
#
# 1. **Se construyó un dataset original de 557 viviendas únicas** del Sur de Quito (385 casas y 172 departamentos) a partir de 1048 anuncios de cuatro fuentes: Plusvalía (344), icasas (189), Nuroa (468) y 47 casas de Marketplace capturadas a mano.
#    La integración de fuentes fue la parte más delicada: 141 anuncios de Nuroa ya estaban en icasas con el mismo ID, y otros 53 eran la misma vivienda publicada en dos portales o con dos URLs (detectados por precio, área, texto, título y distancia).
#    También se excluyeron 117 anuncios con coordenadas fuera del sur, 76 cuya ubicación textual era de otra zona (valles o barrios del norte) y 76 terrenos, edificios o locales. Las etiquetas de ubicación de los portales no bastan para delimitar el sector.
#    No se llegó a 1000 viviendas porque las demás fuentes (MercadoLibre, Properati, Mitula, Trovit) prohíben o bloquean la extracción automatizada, y las instrucciones piden respetarlo. De Marketplace solo se registraron 47 casas a mano, en bajo volumen y sin datos personales; sus términos prohíben la recolección automatizada, por lo que no es una fuente que se pueda ampliar.
# 2. **El tamaño del inmueble domina el precio de oferta.** El área de construcción, el área total, los baños, la antigüedad y los estacionamientos son las variables de las que más depende el modelo.
#    Una casa cuesta en mediana unos 115 mil USD y un departamento unos 60 mil. La ubicación aporta menos, pero de forma clara: los precios son mayores hacia La Magdalena y El Recreo, y menores hacia Quitumbe y Guamaní.
# 3. **Agregar información mejoró el modelo más que cambiar de algoritmo.** Completar campos leyendo la descripción, usar el log de las áreas, el texto del anuncio (TF-IDF, sin cantidades de dinero) y splines de ubicación bajó el MAE de validación de Ridge de 33.4 a 29.0 mil USD y subió el R² de 0.46 a 0.57. Agregar 43 casas de Marketplace (precio medio-alto, validación solo en portales) lo bajó a 28.7 mil USD (R² 0.58) y el MAE de prueba de 37.1 a 35.4 mil USD: una mejora real pero modesta.
#    Las zonas dentro del sur casi no aportan: las zonas más caras lo son porque sus casas son más grandes, y el precio por m² es parecido en todo el sur (≈ 470–610 USD/m²).
#    En cambio, la selección de variables (filter, wrapper o embedded), los ensambles y los modelos más flexibles no redujeron el error de validación.
# 4. **Ridge y Random Forest no se diferencian estadísticamente** (Wilcoxon p = 0.030 sin corregir; t corregido de Nadeau-Bengio p = 0.52, que es el que se usa porque los *folds* no son independientes). Ambos reducen el error del baseline en ≈ 43–44 % (MAE de 51.6 a 28.7 mil USD).
#    Se eligió **Ridge**: es más simple, más interpretable y sobreajusta mucho menos que Random Forest.
# 5. **Errores del modelo final:** entrenamiento MAE 22.4 mil (MAPE 18.6 %), validación MAE 28.7 mil (23.9 %) y **prueba MAE 35.4 mil USD, RMSE 62.9 mil y R² = 0.67 (26.6 %)**.
#    El error de prueba en USD es algo mayor que en validación porque la partición de prueba incluye casas de 499, 580 y 700 mil; en porcentaje son parecidos.
#    Sirve como referencia para saber si un precio pedido es razonable, sobre todo en los rangos intermedios (50–135 mil USD, error ≈ 21–24 %), pero **no reemplaza un avalúo**.
# 6. **El error que queda es sobre todo irreducible con estos datos.** Los modelos más flexibles bajan el error de entrenamiento casi a 0 sin mejorar la validación: no es *underfitting*, sino que los anuncios no describen factores que mueven mucho el precio (estado, acabados, calle exacta).
#    El modelo sobreestima los inmuebles baratos y subestima mucho los caros (> 135 mil: sesgo ≈ −61 mil USD, MAE 79 mil). Para bajar el error haría falta **mejor información de cada inmueble**, no un algoritmo más complejo.
# 7. **Limitaciones:** cuatro fuentes en línea (una de ellas, Marketplace, es una muestra manual pequeña de casas renteras de vendedores particulares) extraídas en una semana, con campos distintos entre portales; el precio es de oferta y no de cierre; los datos los ingresan los anunciantes (con errores detectados en coordenadas y áreas); y el modelo **no se puede generalizar** a otros sectores de Quito.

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
# [18] Anthropic, "Claude," asistente de IA usado para generar y revisar el código de este proyecto. [En línea]. Disponible: https://claude.ai. Accedido: 25 nov. 2026.
#
# **Uso de IA.** El código de extracción, limpieza, EDA y modelado se generó con ayuda de Claude [18] y fue revisado por el grupo.
