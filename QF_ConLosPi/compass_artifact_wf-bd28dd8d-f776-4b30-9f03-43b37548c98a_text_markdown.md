# Deep Learning para activos financieros: una guía para ingenieros con base en ML

## TL;DR
- **El deep learning sí aporta valor en finanzas, pero el cuello de botella no es la arquitectura: es el ruido.** Los retornos tienen una relación señal/ruido tan baja que predecir su dirección con ~52% de acierto ya es excelente. Gu, Kelly & Xiu (2020) reportan un R² fuera de muestra de ~0.4% mensual con redes neuronales —diminuto pero económicamente valioso: una cartera long-short basada en una red neuronal alcanza un Sharpe anualizado de 1.35 (ponderado por valor) frente a 0.61 del modelo OLS de referencia (más del doble).
- **Las arquitecturas (LSTM, TCN, Transformers, GANs, RL) son herramientas válidas, pero la complejidad no garantiza nada:** modelos simples (DLinear, lineales) igualan o superan a Transformers complejos en forecasting. Lo que más importa es el feature engineering, el etiquetado correcto (triple-barrier), la validación temporal sin fugas (purged CV con embargo) y la métrica adecuada (Sharpe, no accuracy).
- **Predecir no es lo mismo que ser rentable:** costes de transacción, slippage, market impact, no-estacionariedad y la naturaleza adversarial/adaptativa del mercado destruyen la mayoría de estrategias. Renaissance/Medallion demuestra que el alpha existe, pero con ventajas mínimas (acertaban ~50.75% de las operaciones) explotadas a escala masiva.

## Key Findings
- Predecir el "valor" de un activo puede significar **precio, retorno, dirección o volatilidad**; la volatilidad es mucho más predecible que el retorno.
- Los retornos financieros exhiben *stylized facts* (Cont 2001): colas pesadas, ausencia de autocorrelación lineal, clustering de volatilidad, efecto apalancamiento. Esto invalida los supuestos de iid/normalidad que muchos pipelines de ML asumen implícitamente.
- La Hipótesis del Mercado Eficiente (Fama 1970) en su forma débil dice que los precios pasados no predicen los futuros; tiene tres formas (débil, semifuerte, fuerte).
- Los modelos clásicos (ARIMA para la media, ARCH/GARCH para la volatilidad) siguen siendo baselines difíciles de batir.
- LSTM/GRU resuelven el vanishing gradient con compuertas; TCN/WaveNet usan convoluciones dilatadas causales; los Transformers usan atención. El deep RL formula el trading como un MDP.
- Foundation models (TimeGPT, Chronos, Moirai, Lag-Llama) y LLMs financieros (BloombergGPT, FinGPT) son la frontera 2023-2025, pero su valor para predecir *retornos* (más allá de NLP/sentiment) es todavía limitado.

## Details

### 1. Fundamentos del problema financiero

**Qué es un activo y qué significa "predecir su valor".** Un activo financiero es un contrato que otorga derecho a flujos de caja futuros: acciones, bonos, divisas, materias primas, derivados. Cuando hablamos de "predecir su valor" hay que distinguir cuatro objetivos muy distintos:
- **Precio** P_t: nivel absoluto. Casi nunca se modela directamente porque es no estacionario (tiene tendencia y "deriva").
- **Retorno** r_t = (P_t − P_{t−1})/P_{t−1} o log-retorno r_t = ln(P_t/P_{t−1}). Es la variable de elección: más estacionaria y aditiva en el tiempo (los log-retornos se suman).
- **Dirección** sign(r_t): problema de clasificación (sube/baja). Predecir dirección con 52-55% de acierto ya puede ser rentable.
- **Volatilidad** σ_t: la dispersión de los retornos. Es, con diferencia, **la cantidad más predecible** del mercado, por el fenómeno de *volatility clustering*.

**Por qué las series financieras son tan difíciles.** No es falta de datos ni de cómputo; es la naturaleza del fenómeno:
- **Baja relación señal/ruido (SNR).** A diferencia de visión o NLP, donde la señal domina, en retornos diarios la parte predecible es una fracción minúscula de la varianza total. Por eso un R² fuera de muestra de 0.4% mensual (Gu, Kelly & Xiu 2020) se considera un *gran* resultado, no un fracaso.
- **No-estacionariedad y cambios de régimen.** La distribución de los retornos cambia con el tiempo (crisis, burbujas, cambios de política monetaria). Un modelo entrenado en un régimen falla en otro.
- **Colas pesadas (heavy tails).** Los movimientos extremos son mucho más frecuentes de lo que predeciría una gaussiana.
- **Mercado adversarial y adaptativo.** Si una estrategia funciona y se publica, otros la explotan y la señal desaparece (*alpha decay*).

**Stylized facts (Cont 2001, "Empirical properties of asset returns", Quantitative Finance 1(2)).** Hechos estadísticos robustos que se repiten en casi todos los activos:
1. Ausencia de autocorrelación lineal en los retornos (consistente con la EMH débil).
2. Colas pesadas / leptocurtosis.
3. Asimetría ganancia/pérdida (caídas más bruscas que subidas — "One observes large drawdowns in stock prices but not equally large upward movements").
4. Agregación gaussiana: a mayor escala temporal, más normal se ve la distribución.
5. **Clustering de volatilidad:** "large changes tend to be followed by large changes" (Mandelbrot). Aunque los retornos no se autocorrelacionan, los *retornos absolutos o al cuadrado* sí lo hacen, con decaimiento lento tipo ley de potencias (memoria larga).
6. Efecto apalancamiento: la volatilidad correlaciona negativamente con los retornos.

**EMH (Fama).** Eugene Fama formalizó en 1970 ("Efficient Capital Markets: A Review of Theory and Empirical Work", Journal of Finance 25(2)) la Hipótesis del Mercado Eficiente, con raíces en su tesis de 1965 ("Random Walks in Stock Market Prices"). Tres formas, definidas por el conjunto de información que se supone reflejado en el precio:
- **Débil:** los precios reflejan toda la información de precios pasados → el análisis técnico no genera alpha consistente.
- **Semifuerte:** los precios reflejan toda la información pública → ni el análisis fundamental ayuda.
- **Fuerte:** los precios reflejan incluso información privada/privilegiada.
Las críticas vienen de las **finanzas conductuales** (Kahneman, Shiller) y de las **anomalías de mercado** documentadas (momentum, value, small-cap, efecto enero). De hecho, McLean & Pontiff (2016, Journal of Finance 71(1):5-32), estudiando 97 predictores cross-section publicados, encuentran que "los retornos de las carteras son un 26% más bajos fuera de muestra y un 58% más bajos tras la publicación", evidencia directa de que las anomalías se erosionan precisamente *porque* se descubren y se publican.

**Random walk y martingala.** Louis Bachelier, en su tesis *Théorie de la spéculation* (1900), fue el primero en modelar los precios como movimiento browniano, anticipándose 5 años a Einstein. Paul Samuelson (1965) demostró que en un mercado eficiente el precio (debidamente descontado) sigue una **martingala**: E[P_{t+1} | información hasta t] = P_t. La idea clave es que "random" significa *impredecible*, no *irracional*. Burton Malkiel popularizó la idea en *A Random Walk Down Wall Street* (1973).

### 2. Métodos clásicos (los baselines a batir)

**ARIMA** (AutoRegressive Integrated Moving Average) modela la media condicional como combinación de sus rezagos (AR) y de errores pasados (MA), tras diferenciar (I) para inducir estacionariedad. En retornos financieros, el componente predecible de la media es tan débil que ARIMA suele degenerar en "el mejor pronóstico del retorno de mañana es ~0".

**ARCH (Engle 1982) / GARCH (Bollerslev 1986).** Aquí está la verdadera utilidad de la econometría clásica: modelar la *volatilidad*. El GARCH(1,1) modela la varianza condicional:

σ²_t = ω + α·ε²_{t−1} + β·σ²_{t−1}

donde ε_{t−1} es el shock (retorno inesperado) anterior. El término α captura el "efecto ARCH" (un shock grande aumenta la volatilidad inmediata) y β la persistencia ("efecto GARCH"). La condición de estacionariedad es α + β < 1. Esto captura matemáticamente el volatility clustering. Robert Engle ganó el Nobel de Economía 2003 por el ARCH; Bollerslev generalizó el ARCH(q) de Engle, que requería muchos rezagos, igual que un ARMA generaliza un AR.

**Por qué son buenos baselines:** son parsimoniosos, interpretables, robustos, no sobreajustan y tienen justificación teórica. Regla de oro de López de Prado: una red neuronal que no bate a un GARCH/ARIMA bien especificado fuera de muestra probablemente está sobreajustando.

### 3. Arquitecturas de redes neuronales (con intuición matemática)

**MLP / Feedforward.** El más simple: toma un vector de features (precios rezagados, indicadores técnicos) y produce una predicción. Limitación: no tiene noción de orden temporal; trata cada feature como independiente.

**RNN y el vanishing gradient.** Una RNN procesa secuencias con un estado oculto h_t = f(W·x_t + U·h_{t−1} + b). El problema: al hacer *backpropagation through time*, los gradientes se multiplican repetidamente por U; si los autovalores son <1 los gradientes se desvanecen (vanishing) y la red no aprende dependencias largas; si son >1 explotan.

**LSTM (Hochreiter & Schmidhuber 1997, Neural Computation 9(8)).** Resuelve el vanishing gradient con una **celda de memoria** C_t y tres compuertas (gates) con activación sigmoide (valores entre 0 y 1):
- **Forget gate:** f_t = σ(W_f·[h_{t−1}, x_t] + b_f) — decide qué borrar de la memoria.
- **Input gate:** i_t = σ(W_i·[h_{t−1}, x_t] + b_i) y candidato C̃_t = tanh(W_C·[h_{t−1}, x_t] + b_C) — decide qué información nueva añadir.
- **Actualización de celda:** C_t = f_t ⊙ C_{t−1} + i_t ⊙ C̃_t (⊙ = producto elemento a elemento, Hadamard).
- **Output gate:** o_t = σ(W_o·[h_{t−1}, x_t] + b_o), y h_t = o_t ⊙ tanh(C_t).

La intuición clave: si f_t ≈ 1 e i_t ≈ 0, la celda preserva su valor intacto, creando una "autopista" para el gradiente (el *Constant Error Carousel*). La forget gate, hoy estándar, la añadieron Gers, Schmidhuber & Cummins en 1999.

**GRU (Cho et al. 2014).** Versión simplificada: combina forget e input en una sola "update gate" y fusiona estado de celda y oculto. Menos parámetros, rendimiento similar.

**CNN para series temporales: convoluciones 1D, WaveNet, TCN.**
- Una convolución 1D desliza un filtro sobre la serie, capturando patrones locales (igual que en imágenes pero en una dimensión).
- **WaveNet (van den Oord et al. 2016, arXiv:1609.03499)** introdujo las **convoluciones causales dilatadas:** *causales* = la salida en t solo depende de t y anteriores (no hay fuga del futuro); *dilatadas* = el filtro "salta" pasos con dilatación d que crece exponencialmente (1, 2, 4, 8...), de modo que el campo receptivo crece exponencialmente con la profundidad sin perder resolución.
- **TCN (Bai, Kolter & Koltun 2018, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271)** combina convoluciones causales + dilatadas + conexiones residuales. Ventajas sobre RNN: gradientes más estables, cómputo paralelizable, campo receptivo ajustable. El paper mostró que el TCN iguala o supera a LSTM/GRU en muchas tareas de secuencias.

**Transformers y atención.** El mecanismo central (Vaswani et al. 2017, "Attention Is All You Need", NeurIPS 30) es la **scaled dot-product attention:**

Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V

donde Q (queries), K (keys), V (values) son proyecciones lineales aprendidas de la entrada. Intuición: cada posición "pregunta" (Q) qué otras posiciones (K) son relevantes; el producto punto mide similitud, el softmax lo convierte en pesos, y se hace una media ponderada de los valores (V). El factor 1/√d_k evita que los productos punto crezcan demasiado y saturen el softmax (gradientes diminutos), manteniendo la varianza ≈1. Arquitecturas para forecasting financiero:
- **Informer, Autoformer:** atención dispersa / descomposición tendencia-estacionalidad para series largas.
- **Temporal Fusion Transformer (TFT, Lim, Arık, Loeff & Pfister 2021, International Journal of Forecasting 37(4):1748-1764):** combina capas recurrentes para procesamiento local + atención interpretable para dependencias largas, con *variable selection networks* y *gating layers*. Produce pronósticos multi-horizonte por cuantiles (intervalos de incertidumbre, no solo punto), lo que en gestión de riesgo permite decisiones basadas en distribución y no en un único número.

**El debate clave (ver sección 4):** la auto-atención es *permutation-invariant* ("anti-ordering"), lo que pierde información de orden temporal —exactamente lo que importa en una serie.

**Modelos generativos.**
- **GANs para datos sintéticos: QuantGAN (Wiese, Knobloch, Korn & Kretschmer 2020, Quantitative Finance 20(9):1419-1440).** Usa TCN en generador y discriminador para generar series financieras sintéticas que reproducen los stylized facts: clustering de volatilidad, colas pesadas, efecto apalancamiento, autocorrelaciones. Utilidad: aumentar datos, stress-testing, no exponer datos reales.
- **VAEs:** aprenden una representación latente probabilística; útiles para generación de escenarios y detección de anomalías.

**Deep Reinforcement Learning para trading.** Se formula el trading como un Proceso de Decisión de Markov (MDP):
- **Estado s_t:** ventana de precios, indicadores técnicos, posición actual, capital.
- **Acción a_t:** comprar/vender/mantener (discreto) o pesos de portafolio (continuo).
- **Recompensa r_t:** P&L, o mejor, una métrica ajustada por riesgo como el Sharpe diferencial (penalizando volatilidad), neta de costes de transacción.

Algoritmos:
- **Q-learning / DQN:** aprende Q(s,a) = retorno esperado de tomar a en s. Actualización: Q(s_t,a_t) ← Q(s_t,a_t) + α[r_t + γ·max_a' Q(s_{t+1},a') − Q(s_t,a_t)]. DQN usa una red neuronal como aproximador, con *experience replay* y *target network* para estabilizar. Limitación: solo acciones discretas, poco práctico para carteras grandes con pesos continuos.
- **Policy gradient / PPO:** aprende directamente la política π(a|s). PPO (Proximal Policy Optimization) usa un objetivo "recortado" (clipped) que evita que la política nueva se aleje demasiado de la vieja → entrenamiento estable. Es el estándar actual para acciones continuas (gestión de portafolio). Frameworks como FinRL (AI4Finance) implementan DQN, PPO, A2C, DDPG, SAC.

**Modelos híbridos.** CNN-LSTM (la CNN extrae features locales, la LSTM modela la dinámica temporal), CNN-Transformer, etc. **DeepLOB (Zhang, Zohren & Roberts 2019, IEEE Transactions on Signal Processing 67(11):3001-3012)** combina filtros convolucionales (estructura espacial del libro de órdenes) + módulos LSTM, y muestra "universal features" que transfieren a instrumentos no vistos en entrenamiento.

### 4. Conocimiento de frontera (2023-2025)

**Foundation models para series temporales.** Modelos pre-entrenados en miles de millones de puntos para forecasting *zero-shot*:
- **TimeGPT (Nixtla, Garza et al. 2023, arXiv:2310.03589):** transformer entrenado en más de 100 mil millones de puntos de múltiples dominios (finanzas, energía, clima, tráfico...).
- **Chronos (Amazon, Ansari et al. 2024):** "tokeniza" la serie (escala + cuantización a un vocabulario fijo) y reutiliza arquitecturas de LLM (familia T5).
- **Moirai (Salesforce, Woo et al. 2024):** universal, maneja múltiples frecuencias y variables; usa una mezcla de distribuciones para los intervalos. Acompañado del archivo LOTSA (27 mil millones de puntos).
- **Lag-Llama (Rasul et al. 2024, arXiv:2310.08278):** decoder-only, probabilístico univariante, usa features de rezagos.

**Advertencia crítica:** estos modelos son impresionantes en dominios con estructura (energía, tráfico), pero los retornos financieros tienen tan poca señal que el beneficio del zero-shot es dudoso. Sirven más para volatilidad y volumen que para retornos.

**LLMs en finanzas.**
- **BloombergGPT (Wu et al. 2023, arXiv:2303.17564):** 50.600 millones de parámetros (70 capas, 40 cabezas de atención, dimensión oculta 7.680). Entrenado sobre un corpus "FinPile" de 363 mil millones de tokens financieros (51,27%) más 345 mil millones de propósito general (total ≈709 mil millones), usando 1,3 millones de GPU-horas en 512 GPUs NVIDIA A100 de 40GB durante 53 días; el entrenamiento se detuvo tras 569 mil millones de tokens (≈80% de una época). Las estimaciones públicas de coste oscilan entre ~2,67 y ~10 millones de dólares. Tareas: sentiment analysis, NER, clasificación de noticias, QA, generación de su lenguaje de consulta (BQL). Es interno/propietario.
- **FinGPT (AI4Finance, Yang, Liu & Wang 2023, arXiv:2306.06031):** alternativa open-source que hace fine-tuning ligero (LoRA) sobre LLMs existentes (Llama-2, ChatGLM), mucho más barato. Su filosofía: las finanzas son muy dinámicas y reentrenar un modelo como BloombergGPT cada mes es inviable; mejor adaptar de forma ligera y frecuente.
- **Sentiment analysis** sobre noticias y redes sociales (X/Twitter, Reddit) como dato predictivo del movimiento de precios.

**Datos alternativos (alternative data):** noticias, sentiment, datos satelitales (contar coches en parkings, producción de petróleo), datos de tarjetas de crédito, tráfico web. La hipótesis: información no incorporada aún en el precio.

**El debate "¿Son efectivos los Transformers?"** Zeng, Chen, Zhang & Xu (2022/2023, "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv:2205.13504) presentaron **DLinear/NLinear**, modelos lineales de una sola capa "embarazosamente simples" (DLinear descompone la serie en tendencia + residuo y aplica una capa lineal a cada uno), que superan a Transformers complejos (Informer, Autoformer, FEDformer) en la mayoría de benchmarks de forecasting de largo plazo. Argumento: la auto-atención es permutation-invariant y pierde el orden temporal. Réplica (Hugging Face/otros): bajo el mismo presupuesto de parámetros y configuración, los Transformers pueden volver a ganar; gran parte de su ventaja venía de hacer pronóstico directo multi-paso en lugar de autorregresivo. **Lección para el estudiante:** no asumas que más complejidad = mejor. En series con baja SNR, un modelo lineal bien regularizado es un baseline durísimo.

### 5. La pregunta de fondo: ¿se puede realmente predecir?

**Evidencia empírica honesta.** La respuesta matizada es: **sí se puede predecir un poquito, y ese poquito puede bastar a escala.**
- **Gu, Kelly & Xiu (2020, Review of Financial Studies 33(5):2223-2273)**, el estudio de referencia (~30.000 acciones de EEUU, 1957-2016, ~900 predictores): "demostramos grandes ganancias económicas para los inversores usando pronósticos de machine learning, en algunos casos duplicando el rendimiento de las estrategias líderes basadas en regresión... identificamos los métodos con mejor desempeño (árboles y redes neuronales)". Concretamente, una cartera long-short de deciles ordenada por las predicciones de una red neuronal logra un Sharpe anualizado fuera de muestra de **1.35 (ponderado por valor) y 2.45 (equiponderado)**, frente a **0.61 y 0.83** del modelo OLS de referencia. El R² fuera de muestra mensual es diminuto (del orden de 0.4% para las mejores redes), pero positivo y económicamente explotable. Hallazgo notable: la arquitectura óptima fue **NN3 (tres capas ocultas de 32, 16 y 8 neuronas, ReLU)**, dentro de un rango probado de NN1 a NN5 —es decir, las redes *poco profundas* baten a las profundas, al revés que en visión, porque los datos financieros tienen poca señal y las redes profundas sobreajustan.
- **Volatilidad:** mucho más predecible que el retorno (GARCH y sus extensiones funcionan).
- **Microestructura/libro de órdenes:** a muy corto plazo (Sirignano & Cont 2019, "Universal features of price formation in financial markets", Quantitative Finance 19(9):1449-1459) hay estructura predecible y "universal" que transfiere incluso a acciones fuera del conjunto de entrenamiento.

**Predecir ≠ ser rentable.** Aquí muere la mayoría de proyectos:
- **Costes de transacción:** comisiones + spread bid-ask.
- **Slippage:** el precio ejecutado difiere del esperado.
- **Market impact:** tus propias órdenes mueven el precio en tu contra (cuanto más grande el fondo, peor).
Una señal con 0.4% de R² puede ser rentable a alta frecuencia y bajo coste, pero evaporarse tras costes si rotas la cartera demasiado.

**Backtesting y sus trampas (López de Prado, *Advances in Financial Machine Learning*, 2018; "The 10 Reasons Most Machine Learning Funds Fail", Journal of Portfolio Management 44(6):120-133, 2018):**
- **Overfitting / backtest overfitting:** con suficientes pruebas, encuentras una estrategia que parece perfecta en el pasado por puro azar.
- **Look-ahead bias:** usar información que no estaba disponible en el momento (p. ej. datos revisados a posteriori).
- **Survivorship bias:** entrenar solo con empresas que sobrevivieron (las quebradas desaparecen del dataset).
- **Data snooping / p-hacking:** probar miles de configuraciones y reportar la mejor (multiple testing).
- **Solución:** la **Probability of Backtest Overfitting (PBO)** y el **Deflated Sharpe Ratio (Bailey & López de Prado 2014, Journal of Portfolio Management 40(5))**, que corrige el Sharpe por el número de pruebas realizadas, el sesgo de selección y la no-normalidad.

**Casos reales (lo público).**
- **Renaissance Technologies / Medallion (Jim Simons):** según Bradford Cornell (Cornell Capital Group, "Medallion Fund: The Ultimate Counterexample?", 2020), "100 dólares invertidos en Medallion habrían crecido hasta 398,7 millones, un retorno compuesto del 63,3%"; con una desviación estándar del 31,7% en torno a una media aritmética del 66,1%, lo que implica un Sharpe superior a 2.0, y una beta frente al índice CRSP de ≈ −1.0 (es decir, además cubría el riesgo de mercado). El fondo nunca tuvo un año negativo entre 1988 y 2018. Cornell concluye literalmente: "el desempeño del fondo Medallion de Renaissance Technologies constituye el contraejemplo definitivo a la hipótesis de eficiencia del mercado". La clave operativa (Robert Mercer, citado por Cornell): "acertamos el 50,75% de las veces... se pueden ganar miles de millones de esa forma" —ventaja mínima por operación, ejecutada en millones de operaciones con apalancamiento y costes minimizados. Cerrado a externos desde 1993; estrategia secreta.
- **Two Sigma, DE Shaw, Citadel/Citadel Securities:** fondos cuant con miles de empleados, enormes infraestructuras de datos y ejecución de baja latencia. Lo público: usan ML extensivamente, pero combinado con dominio, ejecución óptima y gestión de riesgo rigurosa. No publican sus modelos.

**El mercado es adversarial y adaptativo.** Esta es la lección epistemológica más importante: a diferencia de la física, donde las leyes no cambian cuando las descubres, en los mercados *cuando una estrategia se conoce, deja de funcionar* (los participantes la arbitran). El alpha tiene fecha de caducidad. Esto lo cuantifican McLean & Pontiff (2016): los retornos de los predictores publicados caen un 58% tras la publicación. Por eso Medallion guarda secreto absoluto.

### 6. Consideraciones prácticas y metodológicas

**Feature engineering financiero.** Indicadores técnicos (medias móviles, RSI, MACD, bandas de Bollinger), order flow imbalance, features de volatilidad, microestructura. López de Prado insiste en **fractional differentiation:** diferenciar lo justo para hacer la serie estacionaria *sin borrar toda la memoria* (la diferenciación entera —usar retornos— mata la memoria de la señal, dejando features estacionarias pero "amnésicas").

**Métricas: por qué accuracy engaña.** En clasificación de dirección, una accuracy del 51% puede ser muy rentable o ruina total, dependiendo de *cuándo* aciertas y del tamaño de las ganancias vs pérdidas (asimetría ganancia/pérdida). Métricas correctas:
- **Sharpe ratio:** (retorno medio − tasa libre de riesgo) / desviación estándar de retornos. La métrica central.
- **Sortino, Calmar, maximum drawdown.**
- Accuracy/RMSE solo cuentan parte de la historia y no capturan asimetría ni costes.

**Labeling.**
- **Fixed-time horizon:** etiquetar según el retorno tras N barras fijas. Problema: ignora la volatilidad cambiante (heterocedasticidad) y los stop-loss/take-profit reales; un umbral fijo trata todas las observaciones por igual sin importar su riesgo.
- **Triple-barrier method (López de Prado, *Advances in Financial Machine Learning*, cap. 3):** se ponen tres barreras para cada observación: una superior (take-profit) y una inferior (stop-loss) —ambas escaladas por la volatilidad de la observación— y una vertical (límite temporal). La etiqueta es +1, −1 o 0 según qué barrera se toca primero. Refleja cómo opera realmente un trader. Se complementa con **meta-labeling:** un modelo primario decide el lado (long/short) y un modelo secundario, binario, decide el tamaño / si apostar (mejorando precisión).

**Validación temporal (sin fugas).** El k-fold cross-validation estándar **NO sirve** en finanzas porque mezcla futuro y pasado. Alternativas (López de Prado):
- **Walk-forward:** entrenar en el pasado, testear en el futuro, avanzar la ventana. Ventaja: interpretación histórica clara. Desventaja: un solo camino, dependiente del orden de los regímenes.
- **Purged K-Fold CV:** elimina ("purga") del set de entrenamiento las muestras cuyas etiquetas se solapan temporalmente con el set de test (crítico cuando las etiquetas son forward-looking, como en triple-barrier).
- **Embargo:** añade un buffer temporal tras cada test para evitar fuga por features que usan datos posteriores (h ≈ 0.01·T suele bastar).
- **Combinatorial Purged CV (CPCV):** genera múltiples caminos de backtest para una estimación estadística robusta.

**Riesgo de overfitting y multiple testing.** Cuanto más pruebas, más alta será la máxima performance por puro azar (el máximo de N variables aleatorias crece con N). Hay que corregir por el número de ensayos (Deflated Sharpe Ratio) y, sobre todo, **partir de una hipótesis económica**, no de una búsqueda ciega: "una estrategia de inversión que carece de justificación teórica probablemente es falsa" (López de Prado).

## Recommendations

**Ruta de aprendizaje escalonada para el estudiante de ingeniería:**

1. **Primero, interioriza el dominio y la honestidad estadística (2-4 semanas).** Lee *A Random Walk Down Wall Street* (Malkiel) para la intuición de eficiencia, y "The 10 Reasons Most Machine Learning Funds Fail" (López de Prado, gratis en SSRN). Programa un GARCH(1,1) y un ARIMA como baselines. **Umbral:** si no entiendes por qué un R² de 0.4% mensual puede ser valioso, vuelve aquí.

2. **Construye el pipeline correcto antes que el modelo sofisticado (1-2 meses).** Implementa: log-retornos, fractional differentiation, triple-barrier labeling, purged K-fold CV con embargo, y evalúa con Sharpe + Deflated Sharpe, NUNCA solo con accuracy. Sigue *Advances in Financial Machine Learning* (López de Prado, caps. 2-7) y el repositorio de Stefan Jansen (*Machine Learning for Algorithmic Trading*).

3. **Recién entonces, modelos de deep learning (2-3 meses).** Empieza con un baseline lineal/DLinear, luego LSTM/GRU, luego TCN, luego TFT. **Regla:** cada arquitectura más compleja debe batir a la anterior *fuera de muestra y tras costes*; si no, descártala. Aplica deep RL (FinRL con PPO) solo cuando domines el resto.

4. **Frontera (opcional/investigación).** Experimenta con foundation models (Chronos, Moirai) en zero-shot sobre **volatilidad y volumen** (donde hay más señal que en retornos). Explora sentiment con FinGPT/LLMs sobre datos alternativos.

**Benchmarks que cambian tu decisión:**
- Si tu modelo de DL no bate al GARCH/lineal fuera de muestra → estás sobreajustando, simplifica.
- Si el Sharpe se desploma al pasar de CV estándar a purged CV → tenías fuga de datos.
- Si la estrategia es rentable en backtest pero el Deflated Sharpe es bajo → es probablemente un falso positivo por multiple testing.
- Si añadir costes de transacción realistas mata la rentabilidad → reduce la rotación o abandona la estrategia.

## Lecturas recomendadas

**Libros (con cita completa):**
- Marcos López de Prado, *Advances in Financial Machine Learning*, 1ª ed., John Wiley & Sons, 2018 (ISBN 978-1-119-48208-6). **El libro de referencia.** Triple-barrier, meta-labeling, fractional differentiation, purged CV, PBO.
- Marcos M. López de Prado, *Machine Learning for Asset Managers*, Cambridge University Press, serie *Elements in Quantitative Finance*, 2020 (ISBN 978-1-108-79289-9). Más conciso; teoría, selección de features y *denoising* de matrices de covarianza.
- Stefan Jansen, *Machine Learning for Algorithmic Trading*, 2ª ed., Packt Publishing, 2020 (ISBN 978-1-83921-771-5). Práctico, con código Python; el mejor "manual de laboratorio".
- Burton G. Malkiel, *A Random Walk Down Wall Street*, 13ª ed. (50º aniversario), W. W. Norton & Company, 2023 (original 1973; ISBN 978-1-324-05113-8). La defensa clásica de la eficiencia y la indexación.
- John C. Hull, *Options, Futures, and Other Derivatives*, 11ª ed., Pearson, 2021 (ISBN 978-0-13-693997-9). La biblia de los derivados; imprescindible para entender los activos.
- Ernest P. Chan, *Quantitative Trading: How to Build Your Own Algorithmic Trading Business*, 2ª ed., John Wiley & Sons (Wiley Trading), 2021 (ISBN 978-1-119-80006-4). Práctico para montar una estrategia real (1ª ed. 2008/2009).

**Papers fundacionales y recientes:**
- Bachelier, L. (1900). *Théorie de la spéculation*. Annales scientifiques de l'École Normale Supérieure.
- Fama, E. (1970). "Efficient Capital Markets: A Review of Theory and Empirical Work". Journal of Finance 25(2).
- Engle, R. (1982). "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation". Econometrica 50(4):987-1007.
- Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity". Journal of Econometrics 31(3):307-327.
- Cont, R. (2001). "Empirical properties of asset returns: stylized facts and statistical issues". Quantitative Finance 1(2).
- Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory". Neural Computation 9(8):1735-1780.
- Vaswani et al. (2017). "Attention Is All You Need". NeurIPS 30.
- Bai, S., Kolter, J.Z. & Koltun, V. (2018). "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling". arXiv:1803.01271.
- van den Oord et al. (2016). "WaveNet: A Generative Model for Raw Audio". arXiv:1609.03499.
- Lim, B., Arık, S.Ö., Loeff, N. & Pfister, T. (2021). "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting". International Journal of Forecasting 37(4):1748-1764.
- Zeng, A., Chen, M., Zhang, L. & Xu, Q. (2023). "Are Transformers Effective for Time Series Forecasting?". AAAI 2023; arXiv:2205.13504.
- Wiese, M., Knobloch, R., Korn, R. & Kretschmer, P. (2020). "Quant GANs: deep generation of financial time series". Quantitative Finance 20(9):1419-1440.
- Sirignano, J. & Cont, R. (2019). "Universal features of price formation in financial markets: perspectives from Deep Learning". Quantitative Finance 19(9):1449-1459.
- Zhang, Z., Zohren, S. & Roberts, S. (2019). "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books". IEEE Transactions on Signal Processing 67(11):3001-3012.
- Gu, S., Kelly, B. & Xiu, D. (2020). "Empirical Asset Pricing via Machine Learning". Review of Financial Studies 33(5):2223-2273.
- McLean, R.D. & Pontiff, J. (2016). "Does Academic Research Destroy Stock Return Predictability?". Journal of Finance 71(1):5-32.
- López de Prado, M. (2018). "The 10 Reasons Most Machine Learning Funds Fail". Journal of Portfolio Management 44(6):120-133.
- Bailey, D. & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality". Journal of Portfolio Management 40(5).
- Wu et al. (2023). "BloombergGPT: A Large Language Model for Finance". arXiv:2303.17564.
- Yang, H., Liu, X.-Y. & Wang, C.D. (2023). "FinGPT: Open-Source Financial Large Language Models". arXiv:2306.06031.
- Garza, A. et al. (2023). "TimeGPT-1". arXiv:2310.03589.
- Rasul, K. et al. (2024). "Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting". arXiv:2310.08278.
- Ansari, A.F. et al. (2024). "Chronos: Learning the Language of Time Series". arXiv (Amazon).
- Woo, G. et al. (2024). "Unified Training of Universal Time Series Forecasting Transformers" (Moirai). arXiv:2402.02592.

**Cursos, recursos, datasets, comunidades:**
- Cursos: "Machine Learning for Trading" (Georgia Tech / OMSCS), Hudson & Thames (mlfinlab), QuantInsti (Quantra).
- Frameworks/datasets: FinRL (AI4Finance), Nixtla (TimeGPT), LOBSTER (datos de libro de órdenes de NASDAQ), Yahoo Finance / Quandl, FI-2010 (benchmark LOB).
- Journals: Quantitative Finance, Journal of Portfolio Management, Journal of Financial Econometrics, Review of Financial Studies.
- Comunidades/repositorios: SSRN (Quantitative Finance), arXiv q-fin, conferencia ACM ICAIF.

## Caveats
- **Las cifras de Medallion son no auditadas.** Provienen del libro de Gregory Zuckerman (*The Man Who Solved the Market*, 2019) y del análisis de Cornell (2020); Renaissance no publica resultados desde 1993. Trátalas como la mejor estimación pública disponible, no como dato verificado.
- **Los Sharpe y el R² de Gu-Kelly-Xiu son *cross-sectional*** (ordenar acciones por retorno esperado), no de *market timing*; el R² mensual no es directamente comparable con otros R² de la literatura, y la estrategia equiponderada (Sharpe 2.45) carga más sobre small-caps difíciles de operar.
- **El debate Transformers vs. lineales sigue abierto:** los resultados dependen mucho del benchmark, del presupuesto de parámetros y del horizonte. No hay consenso definitivo.
- **Sesgo de publicación severo en finanzas:** los papers que reportan estrategias rentables abundan, pero muchas dejan de funcionar fuera de muestra o tras su publicación (alpha decay, cuantificado por McLean & Pontiff). Sé escéptico por defecto.
- **Foundation models y LLMs en finanzas son muy recientes (2023-2025):** la evidencia de que aporten alpha real más allá de NLP/sentiment es todavía limitada y preliminar; la estimación de coste de BloombergGPT (~3M$) es aproximada y varía según la fuente (2,67-10M$).
- Este informe da intuición matemática y panorama general; no sustituye el estudio formal de los textos citados ni la validación empírica rigurosa con tus propios datos.