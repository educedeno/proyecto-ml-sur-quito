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
