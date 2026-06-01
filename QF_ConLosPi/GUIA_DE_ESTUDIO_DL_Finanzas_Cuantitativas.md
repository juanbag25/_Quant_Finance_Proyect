# Deep Learning para predecir activos financieros
## Guía de estudio e introducción para ingenieros que arrancan de cero en finanzas

> **Para quién es esto.** Asumimos que sabés de machine learning, redes neuronales, CNNs, entrenamiento por gradiente y demás. **No** asumimos absolutamente nada de finanzas. Cada término financiero se define la primera vez que aparece, y cuando un concepto matemático sea clave lo refrescamos en un recuadro. La idea es que termines con intuición sólida del panorama, sepas qué es realista esperar y tengas un camino de lecturas para profundizar.

> **El cambio de mentalidad más importante (leé esto primero).** En visión o NLP estás acostumbrado a que *la señal domina*: una foto de un gato contiene, sin ambigüedad, un gato. En finanzas pasa lo contrario: los datos son **casi todo ruido y una pizca de señal**. Tu modelo de clasificación de imágenes apunta a 99% de acierto; un modelo que predice la dirección del mercado con **52% de acierto** puede ser extraordinario. Si entrás esperando las métricas a las que estás acostumbrado, vas a malinterpretar todo. Toda esta guía gira alrededor de esa idea.

---

## Índice

- [Parte 0 — Cómo usar esta guía](#parte-0--cómo-usar-esta-guía)
- [Parte 1 — El mundo financiero desde cero](#parte-1--el-mundo-financiero-desde-cero)
- [Parte 2 — Refresco matemático](#parte-2--refresco-matemático)
- [Parte 3 — Por qué predecir el mercado es tan difícil](#parte-3--por-qué-predecir-el-mercado-es-tan-difícil)
- [Parte 4 — Los métodos clásicos (los baselines a batir)](#parte-4--los-métodos-clásicos-los-baselines-a-batir)
- [Parte 5 — Redes neuronales aplicadas a finanzas](#parte-5--redes-neuronales-aplicadas-a-finanzas)
- [Parte 6 — La frontera (2023–2025)](#parte-6--la-frontera-20232025)
- [Parte 7 — ¿Se puede predecir de verdad?](#parte-7--se-puede-predecir-de-verdad)
- [Parte 8 — Metodología: cómo no engañarte a vos mismo](#parte-8--metodología-cómo-no-engañarte-a-vos-mismo)
- [Parte 9 — Ruta de estudio escalonada](#parte-9--ruta-de-estudio-escalonada)
- [Glosario rápido](#glosario-rápido)
- [Lecturas recomendadas](#lecturas-recomendadas)

---

## Parte 0 — Cómo usar esta guía

Esta guía está ordenada de forma deliberada. Las Partes 1 y 2 te dan el vocabulario y la matemática que el resto da por sabidos; si ya manejás finanzas o estadística, podés saltearlas. La Parte 3 explica *por qué* el problema es difícil (es la parte conceptual más importante). La Parte 4 cubre los métodos clásicos que vas a tener que batir. La Parte 5 es el corazón técnico: las arquitecturas de redes neuronales, explicadas con la intuición matemática. La Parte 6 es la frontera de investigación. La Parte 7 responde sin vueltas la pregunta "¿se puede predecir?". La Parte 8 es, en la práctica, la más valiosa: cómo evaluar bien y no autoengañarte (acá mueren el 90% de los proyectos). La Parte 9 te da un plan de estudio concreto.

Un consejo: no leas esto como un paper, leelo como un curso. Frená en cada fórmula hasta entender *qué representa*, no solo qué dice.

---

## Parte 1 — El mundo financiero desde cero

### 1.1 Qué es un activo financiero

Un **activo financiero** es, en esencia, un contrato que te da derecho a recibir dinero en el futuro. No es un objeto físico: es una promesa de flujos de caja (cash flows) futuros, y su "valor" hoy es lo que el mercado está dispuesto a pagar por esa promesa. Los tipos principales:

- **Acción (stock / equity).** Una fracción de propiedad de una empresa. Si tenés una acción de una empresa con 1.000.000 de acciones, sos dueño de una millonésima parte. Ganás dinero si la acción sube de precio o si la empresa reparte **dividendos** (parte de sus ganancias).
- **Bono (bond).** Un préstamo. Le prestás dinero a un gobierno o empresa y te prometen devolvértelo con interés. Más predecible que una acción, pero con menor retorno esperado.
- **Divisa (FX, foreign exchange).** El tipo de cambio entre monedas, por ejemplo euro/dólar (EUR/USD). El mercado más grande y líquido del mundo.
- **Materia prima (commodity).** Petróleo, oro, trigo, etc., usualmente negociados como contratos a futuro.
- **Derivado (derivative).** Un contrato cuyo valor *deriva* de otro activo (el "subyacente"). El ejemplo clásico es la **opción**: el derecho (no la obligación) de comprar o vender un activo a un precio fijo en el futuro. Los derivados son la materia del libro de Hull (ver lecturas) y un mundo en sí mismos.

Para esta guía, el caso mental por defecto será **una acción**, porque es lo más intuitivo, pero casi todo aplica a cualquier activo con precio que varía en el tiempo.

### 1.2 Qué significa "predecir el valor": precio, retorno, dirección, volatilidad

Acá hay una distinción que parece trivial y no lo es. "Predecir el valor de un activo" puede significar cuatro cosas muy distintas, y elegir la correcta es media batalla.

**1) El precio $P_t$.** El nivel absoluto en el instante $t$ (por ejemplo, "la acción vale 150 dólares"). Casi **nunca** se modela directamente, porque el precio es *no estacionario*: tiene tendencia, deriva, cambia de escala con el tiempo (lo veremos en la Parte 2). Pedirle a un modelo que prediga el precio es pedirle que prediga un blanco móvil.

**2) El retorno $r_t$.** El cambio porcentual del precio. Esta es la variable que de verdad importa, porque es la que mide cuánto ganaste o perdiste. Se define de dos formas:

$$r_t = \frac{P_t - P_{t-1}}{P_{t-1}} \quad \text{(retorno simple)} \qquad \text{ó} \qquad r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right) \quad \text{(log-retorno)}$$

La segunda forma, el **log-retorno**, es la preferida en cuantitativa por razones matemáticas que explicamos en la Parte 2. Por ahora quedate con que los retornos son más "estables" estadísticamente que los precios.

**3) La dirección $\text{sign}(r_t)$.** Simplemente "¿sube o baja?". Esto convierte el problema en una **clasificación binaria**, terreno conocido para vos. Lo interesante: no necesitás acertar mucho. Predecir la dirección correctamente el 52–55% de las veces ya puede ser muy rentable a escala (más sobre esto en la Parte 7).

**4) La volatilidad $\sigma_t$.** Cuánto "se mueve" el precio, sin importar la dirección. Formalmente, la desviación estándar de los retornos (Parte 2). Dato clave que te va a acompañar toda la guía: **la volatilidad es, de lejos, lo más predecible del mercado.** Es mucho más fácil predecir *cuánto se va a mover* un activo que *hacia dónde*.

> **Regla mental:** si alguien te dice "predije el mercado", la primera pregunta es *¿predijiste qué — precio, retorno, dirección o volatilidad?*. Son problemas con dificultades radicalmente distintas.

### 1.3 El mercado por dentro: cómo se compra y se vende

Cuando querés comprar una acción, no hay un "precio" único. Hay dos:

- **Bid:** el precio máximo que alguien está dispuesto a pagar por comprar.
- **Ask (u offer):** el precio mínimo al que alguien está dispuesto a vender.

El **bid-ask spread** es la diferencia entre ambos. Vos **comprás al ask y vendés al bid**, así que cada vez que entrás y salís de una posición, perdés el spread automáticamente. Si el bid es 99,98 y el ask 100,02, comprás a 100,02 y si vendés inmediatamente recibís 99,98: perdiste 0,04 sin que el precio se haya movido un centímetro.

El **libro de órdenes (order book)** es la lista completa de todas las órdenes de compra y venta pendientes a distintos precios. Es una estructura de datos riquísima y, a muy corto plazo, predecible (lo retomamos en la Parte 5 con DeepLOB).

La **liquidez** es qué tan fácil es comprar o vender sin mover el precio. Una acción muy líquida (Apple) tiene spread chiquito y enormes volúmenes; una ilíquida tiene spread grande y poca profundidad.

### 1.4 Los costes ocultos que arruinan estrategias

Esto es central y casi nadie principiante lo tiene en cuenta. Una estrategia puede "predecir" perfectamente y aun así perder plata, por tres costes:

1. **Comisiones (fees):** lo que cobra el bróker por operar.
2. **Slippage (deslizamiento):** la diferencia entre el precio al que *esperabas* ejecutar y el precio al que *realmente* ejecutaste. Entre que tu modelo decide y la orden llega al mercado, el precio se movió.
3. **Market impact (impacto de mercado):** tus propias órdenes mueven el precio en tu contra. Si querés comprar 1.000.000 de acciones, no las conseguís todas al mismo precio: vas "comiendo" el libro de órdenes y empujás el precio hacia arriba mientras comprás. **Cuanto más grande es el fondo, peor es este problema.** Es la razón por la que estrategias que funcionan con 100.000 dólares mueren con 1.000 millones.

> **Idea para grabarse a fuego:** *predecir no es lo mismo que ser rentable*. Una señal con poquísima ventaja puede ser oro a bajo coste y alta frecuencia, o basura si rotás mucho la cartera y los costes se te comen el margen. Volveremos a esto en las Partes 7 y 8.

### 1.5 Carteras, posiciones long/short, y el vocabulario de los fondos

- **Cartera (portfolio):** el conjunto de activos que tenés, con sus pesos. Si invertís 60% en acciones y 40% en bonos, esos son los pesos de tu cartera.
- **Posición long (larga):** comprás un activo esperando que **suba**. Es lo intuitivo.
- **Posición short (corta):** apostás a que un activo **baje**. Mecánicamente: pedís prestada la acción, la vendés ahora a precio alto, y la recomprás más tarde (con suerte más barata) para devolverla, quedándote con la diferencia. Permite ganar cuando los precios caen.
- **Cartera long-short:** estrategia clásica de los fondos cuantitativos. Te ponés *long* en los activos que tu modelo predice que van a subir y *short* en los que predice que van a bajar. Si construís bien los pesos, la cartera queda **neutral al mercado** (market-neutral): ganás por tu capacidad de *ordenar* activos (los buenos suben más que los malos) sin importar si el mercado entero sube o baja.
- **Deciles:** una forma de evaluar un modelo de ordenamiento. Ordenás todas las acciones según la predicción del modelo y las partís en 10 grupos (deciles). Te ponés long en el decil top (las 10% mejores predicciones) y short en el bottom. Si el modelo sirve, esa cartera long-short gana plata. Es exactamente lo que hace el estudio de Gu, Kelly & Xiu que veremos en la Parte 7.

**Términos que vas a escuchar siempre:**

- **Alpha (α):** el retorno que conseguís *por encima* de lo que se explica por el riesgo de mercado. Es la "habilidad" pura. Generar alpha es el santo grial.
- **Beta (β):** cuánto se mueve tu cartera respecto del mercado. Beta = 1 significa que te movés igual que el mercado; beta = 0 significa que sos indiferente a él (market-neutral); beta negativa significa que te movés al revés.
- **Hedge fund:** un fondo de inversión privado (para inversores grandes) que usa estrategias sofisticadas —apalancamiento, posiciones cortas, derivados— para buscar retornos absolutos. No están tan regulados como un fondo común.
- **Fondo cuantitativo (quant fund):** un hedge fund cuyas decisiones las toman modelos matemáticos y algoritmos, no humanos discrecionales. Renaissance Technologies, Two Sigma, DE Shaw, Citadel son los nombres clásicos (Parte 7).
- **Apalancamiento (leverage):** operar con dinero prestado para amplificar posiciones (y por lo tanto ganancias *y* pérdidas).

---

## Parte 2 — Refresco matemático

No es un curso de probabilidad, es lo mínimo indispensable para que el resto tenga sentido. Si esto te resulta obvio, saltealo.

### 2.1 Variable aleatoria, esperanza, varianza, desviación estándar

Una **variable aleatoria** es una cantidad cuyo valor depende del azar; el retorno de mañana es el ejemplo perfecto. La caracterizamos con dos números:

**Esperanza (media), $E[X]$ o $\mu$:** el promedio que esperaríamos si repitiéramos el experimento infinitas veces. Para datos observados, es simplemente el promedio:

$$\mu = E[X] = \frac{1}{N}\sum_{i=1}^{N} x_i$$

**Varianza, $\text{Var}(X)$ o $\sigma^2$:** cuánto se dispersan los valores alrededor de la media. Es el promedio de las distancias al cuadrado:

$$\sigma^2 = E[(X - \mu)^2] = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2$$

**Desviación estándar, $\sigma$:** la raíz cuadrada de la varianza. Su gracia es que está en las *mismas unidades* que los datos (si los retornos están en %, $\sigma$ también). En finanzas, **la desviación estándar de los retornos ES la volatilidad**, y se usa como medida de riesgo: más dispersión = más incertidumbre = más riesgo.

> **Conexión financiera:** todo el negocio se puede resumir como "maximizar $\mu$ (retorno esperado) por unidad de $\sigma$ (riesgo)". Esa razón tiene nombre —el Sharpe ratio— y aparece en la Parte 8.

### 2.2 La distribución normal y por qué los retornos NO son normales

La **distribución normal** (la campana de Gauss) es la que aparece por todos lados en estadística. Queda completamente descrita por su media $\mu$ y su desviación $\sigma$, y cumple la regla **68–95–99,7**: el 68% de los datos cae dentro de $\pm 1\sigma$ de la media, el 95% dentro de $\pm 2\sigma$, y el 99,7% dentro de $\pm 3\sigma$. Bajo esta regla, un movimiento de $5\sigma$ es tan raro que no debería pasar casi nunca.

El problema: **los retornos financieros no son normales.** Tienen dos desviaciones sistemáticas que necesitás conocer:

**Curtosis y colas pesadas (heavy / fat tails).** La **curtosis** mide cuánto "pesan" las colas de la distribución (los eventos extremos). La normal tiene curtosis = 3 (por convención se habla de *exceso de curtosis* = curtosis − 3, así que la normal tiene exceso 0). Los retornos tienen **exceso de curtosis positivo**: las colas son mucho más gordas que las de una normal. En cristiano: los cracks y los rallies extremos pasan *muchísimo más seguido* de lo que una campana de Gauss predeciría. El "lunes negro" de 1987 fue un movimiento de más de 20 desviaciones estándar — bajo una normal, eso no debería ocurrir ni una vez en la edad del universo. Y sin embargo ocurrió.

**Asimetría (skewness).** La **asimetría** mide si la distribución está "torcida" hacia un lado. Los retornos de acciones suelen tener **asimetría negativa**: las caídas tienden a ser más bruscas y profundas que las subidas (el mercado "baja por la escalera y cae por el ascensor").

> **Por qué te importa como ingeniero de ML:** muchísimos métodos asumen implícitamente normalidad o independencia idéntica (iid). Si aplicás esos métodos a retornos sin pensarlo, vas a subestimar groseramente el riesgo de eventos extremos. La frase de Nassim Taleb sobre los "cisnes negros" va exactamente de esto.

### 2.3 Logaritmos y por qué usamos log-retornos

Refresco veloz: el **logaritmo natural** $\ln(x)$ es la función inversa de la exponencial $e^x$. Su propiedad estrella es que **convierte productos en sumas**: $\ln(a \cdot b) = \ln(a) + \ln(b)$.

¿Por qué importa esto para los retornos? Por dos razones:

**1) Aditividad temporal.** Los retornos simples *no se suman* a lo largo del tiempo, se multiplican. Si un activo sube 10% un día y baja 10% al siguiente, no volvés a cero: $100 \to 110 \to 99$. Pero los **log-retornos sí se suman**: el log-retorno de dos días es la suma de los log-retornos diarios. Esto simplifica enormemente la matemática de agregación temporal.

$$r_{t}^{\text{log}}(\text{2 días}) = \ln\!\left(\frac{P_t}{P_{t-2}}\right) = \ln\!\left(\frac{P_t}{P_{t-1}}\right) + \ln\!\left(\frac{P_{t-1}}{P_{t-2}}\right) = r_t^{\text{log}} + r_{t-1}^{\text{log}}$$

**2) Para cambios chicos, son casi idénticos al retorno simple.** Por la aproximación $\ln(1+x) \approx x$ cuando $x$ es pequeño, un log-retorno de 0,01 equivale a ~1% de retorno simple. Así que no perdés interpretabilidad.

### 2.4 Correlación y autocorrelación

La **correlación** entre dos variables mide qué tan relacionadas están *linealmente*, en una escala de $-1$ a $+1$. Vale $+1$ si se mueven perfectamente juntas, $-1$ si perfectamente al revés, y $0$ si no hay relación lineal. Formalmente es la covarianza normalizada:

$$\rho_{X,Y} = \frac{\text{Cov}(X,Y)}{\sigma_X \, \sigma_Y}, \qquad \text{Cov}(X,Y) = E[(X-\mu_X)(Y-\mu_Y)]$$

La **autocorrelación** es lo mismo, pero de una serie *consigo misma desfasada en el tiempo*. La autocorrelación con desfase (lag) $k$ pregunta: *¿el valor de hoy se parece al de hace $k$ pasos?*

$$\rho_k = \frac{\text{Cov}(r_t,\, r_{t-k})}{\text{Var}(r_t)}$$

La función que da $\rho_k$ para todos los lags se llama **ACF (Autocorrelation Function)**. Es la herramienta básica para detectar memoria en una serie.

> **Dato que define todo el campo:** los retornos financieros tienen autocorrelación lineal **prácticamente nula** (si la tuvieran, sería trivial predecirlos). PERO —y esto es sutil y enorme— los retornos *al cuadrado* o *en valor absoluto* sí tienen autocorrelación fuerte y persistente. Es decir: no podés predecir el *signo*, pero sí podés predecir la *magnitud*. Eso es exactamente el volatility clustering (Parte 2.7 y 3.2).

### 2.5 Estacionariedad

Una serie temporal es **estacionaria** si sus propiedades estadísticas no cambian con el tiempo. La versión que se usa en la práctica (estacionariedad débil o "de covarianza") pide tres cosas:

1. La **media** es constante en el tiempo.
2. La **varianza** es constante en el tiempo.
3. La **autocovarianza** entre dos instantes depende solo de la distancia entre ellos, no del momento absoluto.

¿Por qué te importa? Porque casi todo el instrumental estadístico y de ML asume (implícita o explícitamente) que el patrón que aprendiste en el pasado *sigue valiendo* en el futuro. Si la serie no es estacionaria, esa suposición se rompe.

**El precio no es estacionario** (tiene tendencia, su media y escala cambian: una acción que cotizaba a 5 dólares en 2005 cotiza a 200 en 2025). **El retorno es "más" estacionario**, razón nº1 por la que modelamos retornos y no precios. Decimos "más" porque ni siquiera los retornos son perfectamente estacionarios: su volatilidad cambia con el tiempo (de nuevo, volatility clustering). Esta no-estacionariedad residual es uno de los grandes dolores de cabeza del campo (Parte 3.1).

> **Sutileza importante (López de Prado):** transformar precios en retornos te da estacionariedad pero **borra la memoria** de la serie. La *fractional differentiation* (diferenciación fraccional) busca el punto justo: hacer la serie estacionaria sacrificando *lo mínimo* de memoria. Lo mencionamos de nuevo en la Parte 8.

### 2.6 Procesos estocásticos: random walk, Markov, martingala

Un **proceso estocástico** es simplemente una secuencia de variables aleatorias indexadas por el tiempo: $\{X_1, X_2, X_3, \dots\}$. Una serie de precios *es* un proceso estocástico. Tres conceptos que vas a ver constantemente:

**Random walk (paseo aleatorio).** El modelo más básico de un precio: el de mañana es el de hoy más un shock aleatorio impredecible.

$$P_t = P_{t-1} + \epsilon_t, \qquad \epsilon_t \ \text{ruido aleatorio con media 0}$$

Si esto fuera literalmente cierto, **el mejor pronóstico del precio de mañana sería el precio de hoy**, y predecir el retorno sería imposible por definición (el retorno sería puro ruido $\epsilon_t$).

**Propiedad de Markov.** Un proceso es **markoviano** si el futuro depende solo del *presente*, no de todo el pasado. Formalmente, conocer el estado actual te da toda la información relevante; la historia previa no agrega nada. Esto es clave para el reinforcement learning (Parte 5.8), donde el trading se modela como un proceso de decisión de Markov.

**Martingala.** Una **martingala** es un proceso donde el mejor pronóstico del próximo valor, dada toda la información disponible hasta hoy, es el valor de hoy:

$$E[P_{t+1} \mid \mathcal{F}_t] = P_t$$

donde $\mathcal{F}_t$ ("filtración") representa *toda la información disponible hasta el instante $t$*. Es la formalización matemática de "el mercado ya tiene en cuenta todo lo que se sabe". Paul Samuelson demostró en 1965 que, en un mercado eficiente, los precios descontados se comportan como una martingala. **Punto crucial:** "aleatorio" acá significa *impredecible*, no *irracional*. Un mercado de martingala es perfectamente racional y, justamente por eso, imposible de batir con la información pública.

### 2.7 Volatilidad, formalmente

La **volatilidad** es la desviación estándar de los retornos. Como las finanzas trabajan con distintos horizontes, casi siempre se **anualiza**. Si tenés volatilidad diaria $\sigma_{\text{diaria}}$ y hay ~252 días hábiles bursátiles al año, la volatilidad anual es:

$$\sigma_{\text{anual}} = \sigma_{\text{diaria}} \cdot \sqrt{252}$$

(La raíz cuadrada aparece porque la varianza escala linealmente con el tiempo bajo independencia, y la desviación es su raíz.)

El fenómeno empírico central sobre la volatilidad es el **volatility clustering** (agrupamiento de volatilidad), observado por Mandelbrot ya en 1963: *los grandes cambios tienden a ser seguidos por grandes cambios, y los pequeños por pequeños, sin importar el signo*. Los días turbulentos vienen en tandas; la calma también. Por eso la volatilidad **sí** se puede predecir razonablemente bien (modelos GARCH, Parte 4), aunque la dirección no.

---

## Parte 3 — Por qué predecir el mercado es tan difícil

Esta es la parte conceptual más importante de la guía. Si entendés esto, entendés por qué el campo es como es.

### 3.1 El problema central: la relación señal/ruido (SNR)

En procesamiento de señales, la **relación señal/ruido (SNR)** mide cuánta información útil hay frente a cuánto ruido aleatorio. En visión por computadora la SNR es altísima. En retornos financieros es **bajísima**: la parte predecible es una fracción minúscula de la varianza total; el resto es ruido esencialmente impredecible.

Esto tiene una consecuencia que descoloca a todo el que viene de ML: **un poder predictivo diminuto es un gran resultado.** El estudio de referencia (Gu, Kelly & Xiu 2020) reporta un $R^2$ fuera de muestra de alrededor de **0,4% mensual** con redes neuronales. En cualquier otro dominio dirías "este modelo no sirve". En finanzas, ese 0,4% positivo y consistente es enorme y económicamente explotable (Parte 7).

> **Reencuadre mental:** no busques un modelo que "acierte". Buscá un modelo que tenga una *ventaja estadística minúscula pero real y estable*, y después una infraestructura que la explote a escala y a bajo coste. Ese es el juego.

A esto se le suman tres dificultades estructurales:

- **No-estacionariedad y cambios de régimen.** La distribución de los retornos cambia con el tiempo: una crisis, una burbuja, un cambio de política monetaria alteran las reglas del juego. Un modelo entrenado en un régimen (digamos, tasas de interés bajas) puede fallar feo en otro. El mercado no es un proceso fijo que estás tratando de descubrir.
- **Colas pesadas.** Ya lo vimos: los eventos extremos son frecuentes, y son justo los que te funden la cuenta si tu modelo los ignora.
- **Naturaleza adversarial y adaptativa** (la sección 3.5).

### 3.2 Los hechos estilizados (stylized facts)

Los **stylized facts** son regularidades estadísticas que aparecen una y otra vez en casi todos los activos y mercados. Fueron catalogados por Rama Cont en un paper clásico (*"Empirical properties of asset returns: stylized facts and statistical issues"*, Quantitative Finance, 2001). Conocerlos te da un "test de realidad" para cualquier modelo: si tu modelo generativo no los reproduce, está mal. Los principales:

1. **Ausencia de autocorrelación lineal en los retornos.** Coherente con que los precios sean casi una martingala. Predecir el signo del retorno con los retornos pasados es muy difícil.
2. **Colas pesadas (leptocurtosis).** Exceso de curtosis positivo (ver 2.2).
3. **Asimetría ganancia/pérdida.** Las caídas grandes son más frecuentes que las subidas igual de grandes.
4. **Agregación gaussiana.** Cuanto más largo el horizonte (mensual vs diario vs por minuto), más "normal" se ve la distribución de retornos. El ruido extremo se promedia.
5. **Volatility clustering.** Aunque los retornos no se autocorrelacionan, sus *cuadrados* o *valores absolutos* sí, con decaimiento lento (memoria larga). Esta es la puerta de entrada a predecir la volatilidad.
6. **Efecto apalancamiento (leverage effect).** La volatilidad tiende a subir cuando los precios bajan (correlación negativa entre retorno y volatilidad).

### 3.3 La Hipótesis del Mercado Eficiente (EMH)

La **Hipótesis del Mercado Eficiente** (Eugene Fama, 1970) es la idea de fondo contra la que pelea toda la predicción financiera. Dice, en versión simple: **los precios ya incorporan toda la información disponible**, así que no podés sistemáticamente "ganarle al mercado" usando esa información, porque ya está en el precio. Tiene tres formas, según qué información se supone reflejada:

- **Forma débil:** los precios reflejan toda la información de *precios pasados*. Implicación: el **análisis técnico** (predecir a partir de patrones de precios históricos) no debería generar ganancias consistentes.
- **Forma semifuerte:** los precios reflejan toda la información *pública* (noticias, balances, etc.). Implicación: ni el **análisis fundamental** (estudiar los estados financieros de la empresa) te da ventaja.
- **Forma fuerte:** los precios reflejan *incluso la información privada/privilegiada*. Esta forma casi nadie la defiende en serio (si fuera cierta, el insider trading no sería rentable, y claramente lo es).

**Las críticas** vienen de dos frentes. Las **finanzas conductuales** (behavioral finance, Daniel Kahneman, Robert Shiller) muestran que los inversores no son perfectamente racionales: hay pánicos, burbujas, sesgos sistemáticos. Y las **anomalías de mercado** son patrones documentados que *parecen* contradecir la EMH: el **momentum** (los activos que subieron tienden a seguir subiendo un tiempo), el **value** (las acciones "baratas" según fundamentos tienden a rendir más), el efecto tamaño, el efecto enero, etc.

Pero acá viene el giro que conecta con todo lo demás. McLean & Pontiff (2016, *Journal of Finance*) estudiaron 97 de estos predictores publicados en revistas académicas y encontraron algo brutal: **los retornos de las estrategias caen ~26% fuera de muestra y ~58% después de ser publicadas**. ¿Por qué? Porque cuando una anomalía se descubre y se publica, los inversores la explotan y la hacen desaparecer. Esto nos lleva directo a la idea más importante de toda la guía.

### 3.4 Random walk y martingala aplicados a precios

Ya tenés la matemática (Parte 2.6). La historia intelectual: Louis Bachelier modeló los precios como movimiento browniano en su tesis de 1900 (*Théorie de la spéculation*), adelantándose cinco años al famoso trabajo de Einstein sobre el mismo proceso físico. Samuelson formalizó la conexión con la eficiencia (martingala) en 1965. Y Burton Malkiel popularizó la idea para el gran público en *A Random Walk Down Wall Street* (1973), cuyo argumento central es: si los precios siguen un paseo aleatorio, **un mono tirando dardos a la cartelera elige acciones tan bien como un gestor profesional**, y por lo tanto lo más sensato para el inversor común es comprar un fondo indexado barato y no intentar adivinar.

### 3.5 El mercado es adversarial y adaptativo (la lección epistemológica)

Esta es *la* diferencia entre la física y las finanzas, y conviene que la interiorices antes que cualquier arquitectura de red neuronal:

> **En física, las leyes no cambian cuando las descubrís.** La gravedad funciona igual te hayas dado cuenta o no. **En los mercados, cuando una estrategia se conoce, deja de funcionar.** Los demás participantes la arbitran y la señal se evapora.

Esto se llama **alpha decay** (decaimiento del alpha): toda ventaja tiene fecha de caducidad. Lo cuantificaron McLean & Pontiff (ese 58% de caída post-publicación). Y es la razón por la que los fondos cuantitativos exitosos guardan **secreto absoluto** sobre sus modelos: publicarlos sería destruirlos. Renaissance Technologies (Parte 7) no publica nada desde 1993.

Como ingeniero, pensalo así: estás entrenando un modelo contra un "adversario" (el mercado, es decir, todos los demás participantes incluyendo otros modelos) que *aprende y se adapta a vos*. No es un dataset estático; es un entorno que reacciona. Eso cambia todo.

---

## Parte 4 — Los métodos clásicos (los baselines a batir)

Antes de tirar deep learning al problema, tenés que conocer a los rivales. Estos modelos econométricos son simples, interpretables y sorprendentemente difíciles de superar. **Regla de oro:** una red neuronal que no le gana a un ARIMA/GARCH bien especificado *fuera de muestra* casi seguro está sobreajustando.

### 4.1 ARIMA: modelar la media

**ARIMA** = *AutoRegressive Integrated Moving Average*. Modela el valor actual de una serie como combinación de tres ingredientes:

- **AR (autorregresivo):** el valor de hoy depende linealmente de sus propios valores pasados. Un AR(1) es $X_t = \phi \, X_{t-1} + \epsilon_t$.
- **I (integrado):** se *diferencia* la serie (restar $X_{t-1}$ a $X_t$) las veces necesarias para volverla estacionaria. Diferenciar un precio una vez te da, esencialmente, algo parecido al retorno.
- **MA (media móvil):** el valor de hoy depende de los *errores* (shocks) pasados.

En la práctica, aplicado a retornos financieros, ARIMA suele toparse con la pared de la EMH débil: como los retornos no tienen casi autocorrelación, el modelo termina diciendo, en el fondo, *"el mejor pronóstico del retorno de mañana es cero"*. Lo cual, dicho sea de paso, suele ser un baseline durísimo de batir.

### 4.2 ARCH / GARCH: modelar la volatilidad

Acá es donde la econometría clásica brilla de verdad. Si los retornos son casi impredecibles pero su *volatilidad* se agrupa (clustering), entonces modelemos la volatilidad. Eso hacen ARCH (Robert Engle, 1982, le valió el Nobel de Economía en 2003) y su generalización GARCH (Tim Bollerslev, 1986).

El **GARCH(1,1)**, el caballo de batalla, modela la varianza condicional de hoy así:

$$\sigma_t^2 = \omega + \alpha \, \epsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2$$

Leído en palabras: *la volatilidad esperada para hoy es una constante de fondo ($\omega$), más una parte que reacciona al shock de ayer ($\alpha \, \epsilon_{t-1}^2$ — si ayer hubo un golpe grande, hoy esperás más volatilidad), más una parte que arrastra la volatilidad de ayer ($\beta \, \sigma_{t-1}^2$ — la volatilidad es persistente)*. La condición $\alpha + \beta < 1$ asegura que el sistema sea estable y la volatilidad tienda a volver a su nivel de largo plazo. Esta fórmula tan simple captura matemáticamente el volatility clustering, y por eso GARCH y sus primos siguen siendo el estándar en gestión de riesgo cuatro décadas después.

### 4.3 Por qué son buenos baselines

Son **parsimoniosos** (pocos parámetros), **interpretables**, **robustos**, **no sobreajustan fácilmente** y tienen **justificación teórica**. Todo lo contrario a una red neuronal grande. Por eso son la vara contra la que medir cualquier modelo más complejo. Si tu Transformer de 10 millones de parámetros no le gana a un GARCH(1,1) en datos que nunca vio, el problema no es del GARCH.

---

## Parte 5 — Redes neuronales aplicadas a finanzas

Ahora sí, el corazón técnico. Asumimos que conocés estas arquitecturas; lo que agregamos es **cómo se aplican a series financieras y qué intuición matemática hay detrás**.

### 5.0 Primero: cómo se convierte una serie temporal en un problema de aprendizaje supervisado

Tu modelo necesita pares (entrada, etiqueta). El truco estándar es el **ventaneo deslizante (sliding window)**: tomás una ventana de los últimos $w$ pasos como entrada $X = (r_{t-w+1}, \dots, r_t)$ y como etiqueta $y$ ponés algo del futuro: el retorno del próximo paso (regresión), su signo (clasificación), o una etiqueta más sofisticada (Parte 8.2). Deslizás la ventana un paso y repetís. Así una sola serie larga se convierte en miles de ejemplos.

> **Cuidado nº1 que vas a violar sin querer:** acá es trivial filtrar información del futuro hacia el pasado (*look-ahead bias / data leakage*). Si normalizás con la media de *todo* el dataset, ya metiste el futuro en el entrenamiento. Si tus features usan datos que en ese instante todavía no existían, idem. Esto lo retomamos a fondo en la Parte 8.

### 5.1 MLP / Feedforward

El más simple: un **perceptrón multicapa** toma un vector de features (precios rezagados, indicadores técnicos) y produce una predicción. Su limitación para series es conceptual: **no tiene noción de orden temporal**; trata cada feature de entrada como independiente, igual que trataría los píxeles de una imagen barajada. Sirve como baseline neuronal, pero las arquitecturas que siguen están diseñadas específicamente para secuencias.

### 5.2 RNN y el problema del vanishing gradient

> **Refresco de backprop (lo que necesitás para entender el problema).** Entrenar una red es ajustar sus pesos siguiendo el gradiente del error. Por la **regla de la cadena**, el gradiente respecto de un peso en una capa profunda es un *producto* de muchos factores (las derivadas de cada capa intermedia). Si esos factores son consistentemente menores que 1, el producto tiende a 0 (gradiente que *se desvanece*); si son mayores que 1, explota.

Una **red recurrente (RNN)** procesa una secuencia manteniendo un **estado oculto** $h_t$ que resume lo visto hasta el momento:

$$h_t = f(W x_t + U h_{t-1} + b)$$

Para entrenarla se usa *backpropagation through time*: se "desenrolla" la red a lo largo de todos los pasos temporales y se aplica backprop sobre esa red larguísima. El problema: el gradiente que viaja desde el paso $t$ hasta el paso $t-k$ involucra multiplicar la matriz $U$ por sí misma $k$ veces. Si los **autovalores** de $U$ son menores que 1, ese producto decae exponencialmente y el gradiente se desvanece (la red "olvida" lo lejano); si son mayores que 1, explota. Resultado: las RNN básicas no aprenden dependencias temporales largas. Y en finanzas, las dependencias largas (regímenes, ciclos) son justamente parte de lo que querríamos capturar.

### 5.3 LSTM: la solución con compuertas

La **LSTM** (Long Short-Term Memory; Hochreiter & Schmidhuber, 1997) resuelve el vanishing gradient con dos ideas: una **celda de memoria** $C_t$ que funciona como una "cinta transportadora" de información a través del tiempo, y tres **compuertas (gates)** que regulan qué entra, qué sale y qué se olvida. Cada compuerta es una capa con activación sigmoide $\sigma(\cdot)$, que produce valores entre 0 ("dejá pasar nada") y 1 ("dejá pasar todo"):

**Forget gate** — decide qué borrar de la memoria vieja:
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

**Input gate** — decide qué información nueva incorporar, junto con un candidato $\tilde{C}_t$:
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i), \qquad \tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

**Actualización de la celda** — olvidás una parte de lo viejo y sumás una parte de lo nuevo ($\odot$ es el producto elemento a elemento):
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

**Output gate** — decide qué parte de la memoria sale como salida:
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o), \qquad h_t = o_t \odot \tanh(C_t)$$

**La intuición clave** está en la actualización de $C_t$: si la forget gate da $f_t \approx 1$ y la input gate $i_t \approx 0$, la celda **preserva su valor intacto** de un paso al siguiente. Eso crea una "autopista" por la que el gradiente fluye sin desvanecerse (los autores lo llamaron *Constant Error Carousel*). La red puede así "recordar" información por cientos de pasos cuando le conviene. Las LSTM fueron durante años el estándar para series financieras; la variante **GRU** (Cho et al., 2014) hace lo mismo con menos compuertas (combina forget e input en una sola) y menos parámetros, con rendimiento similar.

### 5.4 CNN para series: convoluciones 1D, causales, dilatadas (WaveNet, TCN)

Sabés cómo funcionan las CNN en imágenes (filtros 2D que detectan patrones locales). Para series temporales se usa la **convolución 1D**: un filtro se desliza a lo largo del eje temporal y detecta patrones locales (un pico, una rampa, un cierto perfil de movimiento). Tres refinamientos importan:

- **Convolución causal:** la salida en el instante $t$ depende *solo* de $t$ y de instantes anteriores, nunca del futuro. Esto es obligatorio en finanzas (no podés usar el futuro para predecir el presente). Se implementa "rellenando" el pasado y prohibiendo que el filtro mire hacia adelante.
- **Convolución dilatada (dilated):** el filtro "saltea" pasos con un factor de dilatación $d$ que crece exponencialmente (1, 2, 4, 8, 16…). Esto hace que el **campo receptivo** (cuánto pasado "ve" la red) crezca exponencialmente con la profundidad, sin disparar el número de parámetros y sin perder resolución temporal.

**WaveNet** (van den Oord et al., 2016, originalmente para generar audio) introdujo justamente las convoluciones causales dilatadas. La **TCN (Temporal Convolutional Network)** (Bai, Kolter & Koltun, 2018) las combina con conexiones residuales y demostró empíricamente que **iguala o supera a las LSTM/GRU** en muchas tareas de secuencias. Ventajas de las TCN sobre las RNN: gradientes más estables (no hay vanishing por recurrencia), cómputo **paralelizable** (las convoluciones se calculan todas a la vez, no paso a paso) y campo receptivo ajustable a gusto.

### 5.5 Transformers y el mecanismo de atención

El **Transformer** (Vaswani et al., 2017, *"Attention Is All You Need"*) reemplazó la recurrencia por **atención**. El mecanismo central es la *scaled dot-product attention*:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

> **Refresco de las piezas (que ya conocés):** el **producto punto** entre dos vectores mide cuán "alineados" están (similitud). El **softmax** convierte un vector de números en una distribución de probabilidad (todos positivos, suman 1).

La intuición, aplicada a una serie temporal: a partir de la entrada se generan tres proyecciones aprendidas — *queries* $Q$, *keys* $K$ y *values* $V$. Cada posición temporal "pregunta" (con su $Q$) cuáles otras posiciones (con sus $K$) le son relevantes; el producto punto $QK^\top$ mide esa relevancia, el softmax la convierte en pesos, y la salida es un **promedio ponderado de los valores** $V$. Así cada instante puede "prestar atención" directamente a cualquier otro instante, por lejano que esté, sin tener que propagar información paso a paso como en una RNN. El factor $1/\sqrt{d_k}$ evita que los productos punto crezcan demasiado y saturen el softmax (lo que daría gradientes diminutos), manteniendo la varianza controlada.

Arquitecturas relevantes para forecasting financiero:

- **Informer, Autoformer:** introducen atención dispersa (sparse) o descomposición tendencia-estacionalidad para manejar series muy largas de forma eficiente.
- **Temporal Fusion Transformer (TFT)** (Lim et al., 2021): combina capas recurrentes para el procesamiento local con atención interpretable para las dependencias largas, e incorpora *variable selection networks* (aprende qué variables importan) y compuertas. Su gran ventaja práctica: produce pronósticos **multi-horizonte por cuantiles**, es decir, te da intervalos de incertidumbre en lugar de un único número. En gestión de riesgo, saber "el retorno estará entre −2% y +3% con 80% de probabilidad" vale muchísimo más que un punto solo.

> **Atención a esto (literal):** la auto-atención es *permutation-invariant* — si barajás el orden de las entradas, da casi lo mismo. Pero en una serie temporal **el orden ES la información**. Por eso los Transformers necesitan "positional encodings" para reinyectar el orden, y por eso —como verás en la Parte 6— a veces un modelo lineal simple les gana en forecasting puro.

### 5.6 Modelos generativos: GANs y VAEs

A veces no querés *predecir* sino *generar* datos financieros sintéticos realistas (para aumentar datasets, hacer stress-testing, o no exponer datos reales).

- **GAN (Generative Adversarial Network):** dos redes compiten —un generador que fabrica series falsas y un discriminador que intenta distinguirlas de las reales—, mejorando ambas. **QuantGAN** (Wiese et al., 2020) usa TCN en generador y discriminador y logra generar series sintéticas que reproducen los stylized facts (clustering de volatilidad, colas pesadas, efecto apalancamiento). Si recordás los stylized facts de la Parte 3.2, eso es exactamente el "examen" que un buen generador debe aprobar.
- **VAE (Variational Autoencoder):** aprende una representación latente probabilística de los datos; útil para generar escenarios y para detección de anomalías.

### 5.7 Deep Reinforcement Learning para trading

Acá el enfoque cambia de raíz: en vez de *predecir* y después decidir, el modelo **aprende directamente a decidir**. El trading se formula como un **Proceso de Decisión de Markov (MDP)** — recordá la propiedad de Markov de la Parte 2.6. Las tres piezas:

- **Estado $s_t$:** lo que el agente "ve" — una ventana de precios, indicadores técnicos, su posición actual, su capital disponible.
- **Acción $a_t$:** lo que puede hacer — comprar / vender / mantener (caso discreto), o directamente elegir los pesos de la cartera (caso continuo).
- **Recompensa $r_t$:** lo que busca maximizar — la ganancia/pérdida (P&L), o mejor aún, una métrica **ajustada por riesgo** (penalizando la volatilidad) y **neta de costes de transacción**. Diseñar bien la recompensa es la mitad del problema.

Algoritmos típicos:

- **Q-learning / DQN.** Aprenden la función $Q(s,a)$ = retorno esperado de tomar la acción $a$ en el estado $s$. La actualización clásica:
$$Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\big[r_t + \gamma \max_{a'} Q(s_{t+1},a') - Q(s_t,a_t)\big]$$
donde $\gamma$ es el factor de descuento (cuánto valés el futuro vs el presente). **DQN** usa una red neuronal para aproximar $Q$, con trucos (*experience replay*, *target network*) para estabilizar el entrenamiento. Limitación: solo maneja bien acciones discretas, poco práctico para carteras grandes con pesos continuos.
- **Policy gradient / PPO.** Aprenden directamente la política $\pi(a \mid s)$ (la regla que mapea estados a acciones). **PPO (Proximal Policy Optimization)** usa un objetivo "recortado" (clipped) que impide que la política nueva se aleje demasiado de la vieja en cada actualización, lo que estabiliza el entrenamiento. Es el estándar actual para acciones continuas (gestión de cartera). El framework **FinRL** (del grupo AI4Finance) implementa DQN, PPO, A2C, DDPG, SAC y demás, listos para experimentar.

> **Advertencia honesta:** el RL para trading es seductor pero traicionero. El entorno es no estacionario y adversarial (Parte 3.5), las recompensas son ruidosísimas, y es facilísimo que el agente "aprenda" a explotar fugas de datos de tu simulador en vez de patrones reales. Dejalo para cuando domines todo lo demás.

### 5.8 Modelos híbridos

Combinar arquitecturas suele ayudar: **CNN-LSTM** (la CNN extrae features locales, la LSTM modela la dinámica temporal), CNN-Transformer, etc. Un caso emblemático es **DeepLOB** (Zhang, Zohren & Roberts, 2019): combina filtros convolucionales (que capturan la estructura espacial del libro de órdenes) con módulos LSTM, y —dato fascinante— aprende "features universales" de formación de precios que **transfieren a instrumentos que no estaban en el entrenamiento**. Es uno de los pocos lugares donde el deep learning muestra una ventaja clara, porque opera a escala de microestructura (milisegundos), donde sí hay señal aprovechable.

---

## Parte 6 — La frontera (2023–2025)

### 6.1 Foundation models para series temporales

Igual que GPT se pre-entrena en texto y después sirve para mil tareas, surgieron **foundation models para series temporales**: modelos gigantes pre-entrenados en miles de millones de puntos de muchísimos dominios, capaces de pronosticar series nuevas en modo **zero-shot** (sin reentrenar). Los principales:

- **TimeGPT** (Nixtla, 2023): Transformer entrenado en más de 100 mil millones de puntos.
- **Chronos** (Amazon, 2024): "tokeniza" la serie (la escala y la cuantiza a un vocabulario fijo) y reaprovecha arquitecturas de LLM (familia T5).
- **Moirai** (Salesforce, 2024): universal, maneja múltiples frecuencias y variables, con distribución de salida para dar intervalos.
- **Lag-Llama** (2024): decoder-only, probabilístico, basado en features de rezagos.

> **Advertencia crítica:** estos modelos son impresionantes en dominios *con estructura* (consumo eléctrico, tráfico, clima). Pero los retornos financieros tienen tan poca señal (Parte 3.1) que el beneficio del zero-shot ahí es dudoso. Donde más prometen es en **volatilidad y volumen**, no en retornos.

### 6.2 LLMs en finanzas

- **BloombergGPT** (Wu et al., 2023): un LLM de ~50.000 millones de parámetros entrenado sobre un corpus mitad financiero, mitad general (~700 mil millones de tokens en total). Sirve para análisis de sentimiento, reconocimiento de entidades, clasificación de noticias, preguntas y respuestas financieras. Es propietario/interno de Bloomberg. (Su entrenamiento costó, según estimaciones públicas, entre ~2,7 y ~10 millones de dólares — cifra aproximada y variable según la fuente.)
- **FinGPT** (AI4Finance, 2023): la alternativa open-source. En vez de entrenar un modelo gigante desde cero (carísimo e imposible de mantener actualizado en un dominio tan dinámico), hace **fine-tuning ligero** (LoRA) sobre LLMs existentes (Llama-2, ChatGLM). Mucho más barato y reentrenable seguido.
- **Análisis de sentimiento** sobre noticias y redes sociales (X/Twitter, Reddit) como señal predictiva del movimiento de precios. Acá los LLMs sí aportan valor real, porque el lenguaje *es* su terreno.

### 6.3 Datos alternativos (alternative data)

La idea: buscar información que todavía no esté incorporada en el precio. Ejemplos: noticias y sentimiento, imágenes satelitales (contar autos en estacionamientos de shoppings, medir producción de petróleo por las sombras de los tanques), datos de gasto con tarjeta de crédito, tráfico web. El supuesto es que esa información te da una ventaja temporal antes de que el mercado la "vea".

### 6.4 El debate clave: ¿los Transformers sirven para forecasting?

En 2022–2023, un paper provocador (Zeng et al., *"Are Transformers Effective for Time Series Forecasting?"*, AAAI 2023) presentó **DLinear/NLinear**: modelos lineales de **una sola capa**, "embarazosamente simples" (DLinear descompone la serie en tendencia + residuo y aplica una capa lineal a cada parte), que **superaron a Transformers complejos** (Informer, Autoformer, FEDformer) en la mayoría de los benchmarks de forecasting de largo plazo. El argumento, como anticipamos en 5.5: la auto-atención es permutation-invariant y pierde el orden temporal, que es justo lo que importa.

Hubo réplica (Hugging Face y otros): bajo el mismo presupuesto de parámetros y configuración justa, los Transformers pueden volver a ganar, y buena parte de su ventaja venía de hacer el pronóstico directo multi-paso en lugar de autorregresivo.

> **La lección para vos, y vale para toda la guía:** **no asumas que más complejidad = mejor.** En problemas de baja relación señal/ruido como las finanzas, un modelo lineal bien regularizado es un baseline durísimo, y la sofisticación arquitectónica muchas veces solo te compra más sobreajuste. Empezá simple. Siempre.

---

## Parte 7 — ¿Se puede predecir de verdad?

La pregunta del millón, respondida sin vender humo ni caer en pesimismo barato.

### 7.1 La respuesta honesta

**Sí, se puede predecir un poquito. Y ese poquito, a la escala correcta, alcanza.**

La evidencia de referencia es **Gu, Kelly & Xiu (2020)**, publicado en la prestigiosa *Review of Financial Studies*. Analizaron ~30.000 acciones de EE.UU. entre 1957 y 2016 con ~900 predictores, comparando métodos de ML. Hallazgos:

- El $R^2$ fuera de muestra mensual de las mejores redes neuronales es de alrededor de **0,4%** — diminuto, pero **positivo y consistente**.
- Más importante que el $R^2$: una cartera **long-short por deciles** (long el 10% top, short el 10% bottom, según la predicción de la red) logró un **Sharpe ratio anualizado de 1,35** (ponderado por valor) frente a **0,61** de un modelo lineal de referencia (OLS). Es decir, **más del doble** de retorno ajustado por riesgo. (El Sharpe se explica en la Parte 8.1; por ahora: más alto es mejor, y duplicarlo es enorme.)
- Detalle revelador para vos como ingeniero: **la mejor arquitectura fue una red poco profunda** (tres capas ocultas de 32, 16 y 8 neuronas). Las redes *más profundas* rindieron *peor*. Al revés que en visión. ¿Por qué? Porque con tan poca señal, las redes profundas sobreajustan el ruido. **La baja SNR castiga la complejidad.**

Otras áreas donde sí hay señal: la **volatilidad** (vía GARCH y derivados) y la **microestructura del libro de órdenes** a muy corto plazo, donde Sirignano & Cont (2019) mostraron patrones predecibles y "universales" que transfieren entre acciones.

### 7.2 Predecir ≠ ser rentable (otra vez, porque es así de importante)

Una señal con $R^2$ de 0,4% puede ser **muy rentable** a alta frecuencia y bajo coste, o **basura total** si la implementás mal. Lo que decide es la fricción del mundo real (Parte 1.4): comisiones, spread, slippage, market impact. Si tu modelo te hace rotar la cartera 50 veces por día, los costes se comen cualquier ventaja minúscula. La rentabilidad vive en la intersección de *señal* + *ejecución barata* + *escala*.

### 7.3 Casos reales: el Medallion de Renaissance

El contraejemplo más famoso a la EMH es el fondo **Medallion** de **Renaissance Technologies**, fundado por el matemático **Jim Simons**. Según el análisis de Bradford Cornell (Cornell Capital Group, 2020), entre 1988 y 2018 Medallion logró un **retorno compuesto cercano al 63% anual** (antes de comisiones, que eran altísimas), **sin un solo año negativo** en tres décadas. Cornell lo califica, textualmente, como el contraejemplo definitivo a la hipótesis de eficiencia.

¿La clave? Una frase atribuida a Robert Mercer, uno de sus científicos: **"acertamos el 50,75% de las veces… pero estamos 100% en lo correcto el 50,75% del tiempo. Se pueden ganar miles de millones así."** Esa es la lección entera en una oración: una ventaja **minúscula** (acertar 50,75% en vez de 50%), explotada en **millones de operaciones**, con costes minimizados y apalancamiento, produce retornos legendarios. No hay una bola de cristal; hay una moneda apenas, apenas cargada, tirada millones de veces.

Otros fondos cuantitativos célebres: **Two Sigma, DE Shaw, Citadel**. Todos usan ML intensivamente, todos combinan los modelos con dominio experto, ejecución de baja latencia y gestión de riesgo rigurosa, y **ninguno publica sus modelos** (alpha decay, Parte 3.5). Medallion está cerrado a inversores externos desde 1993.

### 7.4 Las limitaciones, en una lista para tener presente

- **Baja SNR:** los retornos son casi impredecibles; la ventaja real siempre será chica.
- **No-estacionariedad y cambios de régimen:** lo que funcionó ayer puede dejar de funcionar.
- **Mercado adversarial y adaptativo:** las estrategias decaen al conocerse.
- **Costes:** transacción, slippage, market impact; escalan mal con el tamaño.
- **Sesgo de publicación:** abundan los papers con estrategias "rentables" que mueren fuera de muestra.

---

## Parte 8 — Metodología: cómo no engañarte a vos mismo

En la práctica, **esta es la parte más valiosa de la guía**. La mayoría de los proyectos de ML financiero no fallan por usar el modelo equivocado, sino por evaluarlo mal y autoengañarse. López de Prado tiene un paper entero sobre esto: *"The 10 Reasons Most Machine Learning Funds Fail"*.

### 8.1 Métricas: por qué la accuracy engaña

Tu instinto de ML es mirar accuracy o RMSE. **En trading, eso te miente.** Una accuracy de 51% puede ser oro o ruina, según *cuándo* acertás y *cuánto ganás cuando acertás vs cuánto perdés cuando errás* (recordá la asimetría ganancia/pérdida). Podés acertar el 70% de las veces y aun así fundirte si el 30% de errores son catastróficos.

La métrica central del campo es el **Sharpe ratio**: cuánto retorno extra obtenés por unidad de riesgo asumido.

$$\text{Sharpe} = \frac{E[R_p] - R_f}{\sigma_p}$$

donde $E[R_p]$ es el retorno esperado de tu cartera, $R_f$ es la tasa libre de riesgo (lo que ganarías sin arriesgar nada, p. ej. un bono del tesoro), y $\sigma_p$ es la volatilidad de tu cartera. Se anualiza (multiplicando por $\sqrt{252}$ si trabajás con datos diarios). Como referencia: un Sharpe ~1 es bueno, ~2 es excelente, y el Medallion estaba por encima de 2 de forma sostenida (rarísimo). Variantes útiles: **Sortino** (penaliza solo la volatilidad a la baja, que es la que duele), **Calmar** (retorno sobre la peor caída), y el **maximum drawdown** (la mayor caída pico-a-valle de tu capital — cuánto perdiste en el peor tramo).

### 8.2 Etiquetado (labeling): fixed-horizon vs triple-barrier

¿Cómo definís la etiqueta $y$ que tu modelo va a predecir? Parece trivial; no lo es.

- **Fixed-time horizon (horizonte fijo):** etiquetás según el retorno tras $N$ pasos fijos (p. ej. "¿subió o bajó dentro de 5 días?"). Problema: ignora que la volatilidad cambia (un umbral fijo trata igual a un día tranquilo que a uno turbulento) y no se parece a cómo opera un trader real (que usa stop-loss y take-profit).
- **Triple-barrier method (método de las tres barreras)** (López de Prado): para cada observación ponés **tres barreras**: una superior (take-profit, "tomar ganancia"), una inferior (stop-loss, "cortar pérdida") —ambas escaladas por la volatilidad de *esa* observación— y una vertical (límite temporal). La etiqueta es **+1, −1 o 0** según qué barrera se toca primero. Esto refleja cómo se opera de verdad: salís cuando ganás suficiente, cuando perdés demasiado, o cuando se acaba el tiempo. Se complementa con **meta-labeling**: un primer modelo decide el *lado* (long o short) y un segundo modelo binario decide *si apostar y cuánto* (mejora la precisión y el sizing).

### 8.3 Validación temporal: por qué el k-fold normal te traiciona

Acá viene el error técnico más letal y más común. En ML estás acostumbrado al **k-fold cross-validation**: barajás los datos y los partís en pliegues. **En series temporales financieras eso ESTÁ MAL**, porque baraja futuro con pasado: entrenarías con datos de 2020 para predecir 2019. Es una fuga de información (*data leakage*) garantizada, y te va a dar métricas hermosas que se desploman en producción.

Las alternativas correctas (López de Prado):

- **Walk-forward:** entrenás con el pasado, testeás con el futuro inmediato, avanzás la ventana, repetís. Respeta la flecha del tiempo. Desventaja: es un solo camino histórico, sensible al orden de los regímenes.
- **Purged K-Fold CV:** un k-fold que **"purga"** (elimina) del set de entrenamiento las muestras cuyas etiquetas se *solapan temporalmente* con el set de test. Esto es crítico cuando usás etiquetas que miran al futuro (como triple-barrier): si no purgás, un ejemplo de entrenamiento puede "saber" lo que pasó en el período de test.
- **Embargo:** además de purgar, dejás un pequeño *colchón temporal* después de cada bloque de test, para evitar fugas por features que usan datos posteriores (medias móviles, etc.). Un embargo de ~1% del total suele alcanzar.
- **Combinatorial Purged CV (CPCV):** genera *múltiples* caminos de backtest combinando bloques, dándote una estimación estadística mucho más robusta que un solo walk-forward.

### 8.4 Overfitting y multiple testing: el enemigo silencioso

Este es conceptualmente el más sutil. Si probás **muchas** estrategias o configuraciones, *alguna* va a verse espectacular en el pasado **por puro azar** — igual que si tirás suficientes monedas, alguna saca diez caras seguidas. Esto se llama **backtest overfitting** o **data snooping / p-hacking**. El máximo de $N$ variables aleatorias crece con $N$: cuantas más cosas pruebes, más alto será tu mejor Sharpe *aunque no haya ninguna señal real*.

Las defensas:

- **Probability of Backtest Overfitting (PBO):** estima la probabilidad de que tu "mejor" estrategia sea un espejismo del sobreajuste.
- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014): **corrige el Sharpe** por el número de pruebas que hiciste, por el sesgo de selección y por la no-normalidad de los retornos. Un Sharpe de 2 obtenido tras probar 10.000 estrategias *deflactado* puede quedar en cero.
- **La defensa más poderosa de todas: partí de una hipótesis económica, no de una búsqueda ciega.** En palabras de López de Prado, *"una estrategia que carece de justificación teórica probablemente es falsa"*. Si no tenés una razón de por qué *debería* funcionar antes de mirar los datos, lo más probable es que hayas encontrado ruido disfrazado de señal.

### 8.5 Feature engineering financiero

Algunas familias de features que vas a usar: **indicadores técnicos** (medias móviles, RSI, MACD, bandas de Bollinger), **order flow imbalance** (desbalance entre compras y ventas en el libro), features de **volatilidad**, y de **microestructura**. Y la idea ya mencionada de la **fractional differentiation**: diferenciar la serie *lo justo* para volverla estacionaria sin matar toda su memoria (la diferenciación entera —pasar a retornos— te da estacionariedad pero borra la memoria; la fraccional busca el equilibrio).

---

## Parte 9 — Ruta de estudio escalonada

Un plan concreto, en orden. La tentación va a ser saltar directo al deep learning. **No lo hagas.** El orden importa.

**Etapa 1 — Interiorizá el dominio y la honestidad estadística (2–4 semanas).**
Leé *A Random Walk Down Wall Street* (Malkiel) para la intuición de eficiencia, y el paper gratuito *"The 10 Reasons Most Machine Learning Funds Fail"* (López de Prado, en SSRN). Programá a mano un **ARIMA** y un **GARCH(1,1)** como baselines. **Test de avance:** si todavía no entendés por qué un $R^2$ de 0,4% mensual puede ser valioso, volvé a la Parte 3.1 antes de seguir.

**Etapa 2 — Construí el pipeline correcto ANTES del modelo sofisticado (1–2 meses).**
Implementá, en este orden: log-retornos → fractional differentiation → triple-barrier labeling → purged K-fold CV con embargo → evaluación con **Sharpe + Deflated Sharpe** (nunca solo accuracy). Seguí *Advances in Financial Machine Learning* (López de Prado, caps. 2–7) y el repositorio de código de Stefan Jansen. Esta etapa es la que separa a los que hacen ML financiero de verdad de los que se autoengañan.

**Etapa 3 — Recién ahora, deep learning (2–3 meses).**
Empezá con un baseline **lineal/DLinear**, después **LSTM/GRU**, después **TCN**, después **TFT**. **Regla inquebrantable:** cada arquitectura más compleja tiene que **batir a la anterior fuera de muestra y después de costes**; si no lo hace, descartala. Probá **deep RL** (FinRL con PPO) solo cuando domines todo lo de arriba.

**Etapa 4 — Frontera (opcional / investigación).**
Experimentá con foundation models (Chronos, Moirai) en zero-shot sobre **volatilidad y volumen** (donde hay más señal que en retornos). Explorá análisis de sentimiento con FinGPT/LLMs sobre datos alternativos.

**Señales de alarma que cambian tu decisión (memorizalas):**
- Tu modelo de DL no le gana al GARCH/lineal fuera de muestra → estás sobreajustando, **simplificá**.
- El Sharpe se desploma al pasar de CV estándar a purged CV → tenías **fuga de datos**.
- La estrategia es rentable en backtest pero el Deflated Sharpe es bajo → probablemente es un **falso positivo** por multiple testing.
- Agregar costes de transacción realistas mata la rentabilidad → reducí la rotación o **abandoná** la estrategia.

---

## Glosario rápido

| Término | Definición en una línea |
|---|---|
| **Activo** | Contrato que da derecho a flujos de caja futuros (acción, bono, divisa, etc.). |
| **Retorno** | Cambio porcentual del precio. La variable que de verdad se modela. |
| **Log-retorno** | $\ln(P_t/P_{t-1})$; se suman en el tiempo, por eso se prefieren. |
| **Volatilidad** | Desviación estándar de los retornos; mide riesgo. Lo más predecible del mercado. |
| **Bid-ask spread** | Diferencia entre precio de compra y de venta; lo perdés en cada ida y vuelta. |
| **Slippage** | Diferencia entre el precio esperado y el efectivamente ejecutado. |
| **Market impact** | Cuánto mueven el precio tus propias órdenes (peor cuanto más grande sos). |
| **Long / Short** | Apostar a que sube / apostar a que baja. |
| **Long-short** | Cartera que va long los ganadores y short los perdedores; market-neutral. |
| **Alpha** | Retorno por encima de lo explicado por el riesgo de mercado (la "habilidad"). |
| **Beta** | Sensibilidad de tu cartera al mercado. |
| **Sharpe ratio** | Retorno extra por unidad de riesgo: $(E[R_p]-R_f)/\sigma_p$. |
| **Drawdown** | Mayor caída pico-a-valle de tu capital. |
| **Estacionariedad** | Que las propiedades estadísticas de la serie no cambien con el tiempo. |
| **Autocorrelación** | Correlación de una serie consigo misma desfasada en el tiempo. |
| **Random walk** | $P_t = P_{t-1} + \epsilon_t$; precio impredecible. |
| **Martingala** | $E[P_{t+1}\mid \mathcal{F}_t]=P_t$; el mejor pronóstico del futuro es el presente. |
| **EMH** | Hipótesis del Mercado Eficiente: los precios ya reflejan toda la información. |
| **Stylized facts** | Regularidades estadísticas universales de los retornos (colas pesadas, clustering…). |
| **Volatility clustering** | Los movimientos grandes vienen en tandas; base de la predicción de volatilidad. |
| **GARCH** | Modelo clásico que predice la volatilidad capturando el clustering. |
| **Alpha decay** | Las estrategias pierden efectividad al conocerse/publicarse. |
| **Triple-barrier** | Etiquetado por take-profit / stop-loss / límite temporal. |
| **Purged CV / embargo** | Validación temporal que elimina fugas de información futuro→pasado. |
| **Deflated Sharpe** | Sharpe corregido por el número de pruebas hechas (anti multiple-testing). |
| **Backtest** | Simular una estrategia sobre datos históricos. |
| **SNR** | Relación señal/ruido; en finanzas, bajísima. |

---

## Lecturas recomendadas

### Libros (de mayor a menor prioridad para este objetivo)

- **Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.** *El* libro de referencia. Triple-barrier, meta-labeling, fractional differentiation, purged CV, PBO. Si leés uno solo, es este.
- **Stefan Jansen, *Machine Learning for Algorithmic Trading*, 2ª ed., Packt, 2020.** El "manual de laboratorio": práctico, con código Python, end-to-end.
- **Marcos López de Prado, *Machine Learning for Asset Managers*, Cambridge University Press, 2020.** Más conciso; teoría, selección de features, denoising de matrices de covarianza.
- **Burton G. Malkiel, *A Random Walk Down Wall Street*, 13ª ed., W. W. Norton, 2023 (orig. 1973).** La defensa clásica de la eficiencia y la indexación. Lectura conceptual, sin matemática pesada.
- **Ernest P. Chan, *Quantitative Trading*, 2ª ed., Wiley, 2021.** Cómo montar una estrategia algorítmica real, desde lo práctico.
- **John C. Hull, *Options, Futures, and Other Derivatives*, 11ª ed., Pearson, 2021.** La biblia de los derivados; si vas a tocar opciones/futuros, imprescindible.

### Papers (con cita para que los busques)

*Fundamentos / finanzas:*
- Bachelier, L. (1900). *Théorie de la spéculation*. Annales scientifiques de l'École Normale Supérieure.
- Fama, E. (1970). "Efficient Capital Markets: A Review of Theory and Empirical Work". *Journal of Finance* 25(2).
- Cont, R. (2001). "Empirical properties of asset returns: stylized facts and statistical issues". *Quantitative Finance* 1(2).
- McLean, R.D. & Pontiff, J. (2016). "Does Academic Research Destroy Stock Return Predictability?". *Journal of Finance* 71(1):5–32.

*Econometría clásica:*
- Engle, R. (1982). "Autoregressive Conditional Heteroscedasticity…". *Econometrica* 50(4):987–1007.
- Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity". *Journal of Econometrics* 31(3):307–327.

*Arquitecturas de deep learning:*
- Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory". *Neural Computation* 9(8):1735–1780.
- Vaswani et al. (2017). "Attention Is All You Need". *NeurIPS* 30.
- Bai, S., Kolter, J.Z. & Koltun, V. (2018). "An Empirical Evaluation of Generic Convolutional and Recurrent Networks…". arXiv:1803.01271.
- van den Oord et al. (2016). "WaveNet: A Generative Model for Raw Audio". arXiv:1609.03499.
- Lim, B. et al. (2021). "Temporal Fusion Transformers…". *International Journal of Forecasting* 37(4):1748–1764.
- Zeng, A. et al. (2023). "Are Transformers Effective for Time Series Forecasting?". *AAAI 2023*; arXiv:2205.13504.

*Deep learning aplicado a finanzas:*
- Gu, S., Kelly, B. & Xiu, D. (2020). "Empirical Asset Pricing via Machine Learning". *Review of Financial Studies* 33(5):2223–2273. **(El estudio empírico clave.)**
- Sirignano, J. & Cont, R. (2019). "Universal features of price formation in financial markets…". *Quantitative Finance* 19(9):1449–1459.
- Zhang, Z., Zohren, S. & Roberts, S. (2019). "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books". *IEEE Transactions on Signal Processing* 67(11):3001–3012.
- Wiese, M. et al. (2020). "Quant GANs: deep generation of financial time series". *Quantitative Finance* 20(9):1419–1440.

*Metodología (cómo no autoengañarte):*
- López de Prado, M. (2018). "The 10 Reasons Most Machine Learning Funds Fail". *Journal of Portfolio Management* 44(6):120–133. **(Gratis en SSRN, leelo temprano.)**
- Bailey, D. & López de Prado, M. (2014). "The Deflated Sharpe Ratio…". *Journal of Portfolio Management* 40(5).

*Frontera (2023–2025):*
- Wu et al. (2023). "BloombergGPT: A Large Language Model for Finance". arXiv:2303.17564.
- Yang, H., Liu, X.-Y. & Wang, C.D. (2023). "FinGPT: Open-Source Financial Large Language Models". arXiv:2306.06031.
- Garza, A. et al. (2023). "TimeGPT-1". arXiv:2310.03589.
- Rasul, K. et al. (2024). "Lag-Llama…". arXiv:2310.08278.
- Woo, G. et al. (2024). "Unified Training of Universal Time Series Forecasting Transformers" (Moirai). arXiv:2402.02592.

### Cursos, frameworks, datasets, comunidades

- **Cursos:** "Machine Learning for Trading" (Georgia Tech / OMSCS), Hudson & Thames (`mlfinlab`), QuantInsti (Quantra).
- **Frameworks / datasets:** FinRL (AI4Finance), Nixtla (TimeGPT), LOBSTER y FI-2010 (datos de libro de órdenes), Yahoo Finance / Quandl.
- **Journals:** *Quantitative Finance*, *Journal of Portfolio Management*, *Journal of Financial Econometrics*, *Review of Financial Studies*.
- **Comunidades:** SSRN (sección Quantitative Finance), arXiv `q-fin`, la conferencia ACM ICAIF.

---

## Advertencias finales (caveats)

- Las cifras del **Medallion** son **no auditadas**: provienen del libro de Gregory Zuckerman (*The Man Who Solved the Market*, 2019) y del análisis de Cornell (2020). Renaissance no publica resultados desde 1993. Tomalas como la mejor estimación pública, no como dato verificado.
- Los Sharpe y el $R^2$ de **Gu-Kelly-Xiu** son *cross-sectional* (ordenar acciones), no de *market timing*; y la versión equiponderada (Sharpe 2,45) carga sobre small-caps difíciles de operar en la práctica.
- El debate **Transformers vs lineales** sigue abierto: depende mucho del benchmark, del presupuesto de parámetros y del horizonte. No hay consenso definitivo.
- Hay **sesgo de publicación severo** en finanzas: abundan los papers con estrategias "rentables" que dejan de funcionar fuera de muestra (alpha decay). Sé escéptico por defecto.
- Los **foundation models y LLMs en finanzas** son muy recientes (2023–2025); la evidencia de que aporten alpha real *más allá de NLP/sentiment* es todavía limitada y preliminar.
- Esta guía da intuición y panorama. **No reemplaza** el estudio formal de los textos citados ni —sobre todo— la validación empírica rigurosa con tus propios datos y la metodología de la Parte 8.

> **Una última cosa.** El error más caro en este campo no es técnico, es psicológico: enamorarte de un backtest hermoso. Cultivá la desconfianza. Cuando una estrategia parezca demasiado buena, casi siempre lo es. La honestidad estadística (Parte 8) no es burocracia: es lo único que te separa de perder plata real con elegancia matemática.
