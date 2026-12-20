# 04 — Método y validación: el estándar de prueba de MERIDIANO

Volver al resumen ejecutivo.

Este es el documento más importante del dossier. Las dos vías pueden fracasar por mala estrategia; el
proyecto entero sólo fracasa de una forma: **creerse un número que no significaba nada**.

Todo lo que sigue se construye desde cero para MERIDIANO, sobre fuentes públicas. **Ningún umbral se
importa:** un suelo de ruido o de fricción calibrado en otro mercado no es transferible, porque depende
del instrumento, del tamaño, del horario y de la estructura de costes. Aquí se miden todos otra vez
(01 §4).

---

## 1. Vocabulario

Definido aquí una vez, y usado con este significado en todo el proyecto.

| Término | Definición operativa en MERIDIANO |
|---|---|
| **Hipótesis** | Afirmación falsable sobre el comportamiento de un mercado, con una razón económica escrita **antes** de mirar los datos |
| **Suelo de fricción** | Coste total de una operación completa: comisiones + spread cruzado + deslizamiento medido + financiación |
| **Suelo de ruido** | Diferencia mínima entre dos configuraciones por debajo de la cual no se concluye nada. Se mide; no se hereda |
| **Intento** | Cada configuración evaluada, incluidas las descartadas en segundos. Entra en el registro y cuenta para el Sharpe deflactado |
| **Puerta** | Criterio escrito de antemano que una hipótesis debe pasar para avanzar de escalón |
| **Error de seguimiento** | Diferencia entre lo observado en vivo y lo que el laboratorio predijo para esas mismas operaciones |
| **Candidata a producción** | Hipótesis que ha pasado las seis puertas. No es "una estrategia que funciona" |

---

## 2. El orden correcto de las operaciones

El error estructural del trading algorítmico retail es este orden:

> datos → buscar patrones → encontrar algo → validar → operar

El orden de MERIDIANO invierte las dos partes críticas:

> **medir la fricción → formular hipótesis con razón económica → pre-registrarla → probarla → intentar
> matarla → sólo entonces, operar en pequeño**

1. **La fricción se mide primero.** No es un ajuste del final: es el filtro que elimina la mayoría de las
   ideas antes de programarlas. En el estudio de MNQ eliminó 11 de 14 familias por sí solo.
2. **La hipótesis precede a los datos.** Si buscas en los datos hasta que algo aparece, lo que encuentras
   es el ruido que mejor se disfrazó — y el disfraz mejora con cada intento que haces.

---

## 3. Paso cero: el suelo de fricción

**Antes de probar una sola señal.**

```
suelo_fricción = comisión_entrada + comisión_salida
               + spread_cruzado_medio
               + deslizamiento_medido(tamaño, hora, volatilidad)
               + coste_de_financiación (si hay overnight)
```

Referencias del barrido, como punto de partida a confirmar con mediciones propias:

- **MNQ**: suelo medido en el estudio ≈ **2,0 puntos de índice ≈ 4 $/contrato** ida y vuelta.
- **Cripto spot, taker 0,10 %**: **0,20 %** ida y vuelta, más spread y deslizamiento.
- **Cripto perpetuo, maker 0,02 %**: **0,04 %** ida y vuelta, más selección adversa (que no es comisión
  pero se paga igual).

**Regla de descarte, aplicada antes de escribir código:**

> Si la hipótesis no promete un **bruto ≥ 3 × suelo de fricción** por operación, se descarta sin
> programarla.

El factor 3 deja margen para que el deslizamiento real supere el estimado, para que las comisiones
cambien y para la degradación que toda estrategia sufre al pasar a producción.

**El deslizamiento se mide, no se estima.** En cripto: órdenes reales pequeñas en varias horas del día,
comparando el precio ejecutado con el mejor precio en el instante de la decisión. Cuesta unos euros y
sustituye una suposición por un dato. En futuros, la medición sólo es válida en el entorno donde vas a
operar de verdad.

---

## 4. Las seis puertas de aceptación

Cinco son los criterios del estudio de falsificación sobre MNQ
([arXiv:2605.04004](https://arxiv.org/abs/2605.04004)). Los adopto porque son públicos, explícitos y
sirvieron a su autor para **rechazar sus propias catorce ideas**: la única prueba de que un criterio
tiene dientes. La sexta corrige por selección múltiple.

Una hipótesis pasa a candidata a producción si, y sólo si:

| # | Puerta | Criterio |
|---|---|---|
| 1 | **Significancia neta deflactada** | t ≥ máx(2,0 ; umbral de Šidák para N intentos) sobre retornos **netos** fuera de muestra |
| 2 | **Muestra suficiente** | ≥ 30 operaciones por pliegue fuera de muestra |
| 3 | **Supera la fricción** | Retorno neto positivo después de la fricción **medida** |
| 4 | **Estabilidad temporal** | Misma dirección en cada año natural del periodo, por separado |
| 5 | **No es casualidad** | p < 0,001 en prueba de permutación |
| 6 | **Deflactada por los intentos** | **Sharpe deflactado (DSR) ≥ 0,95**, con el número **real** de configuraciones probadas |

La puerta 4 es la que más candidatas mata y la más difícil de aceptar: una estrategia que gana mucho un
año y poco los dos siguientes **no pasa**, aunque el total sea excelente. Eso no es una estrategia, es
una exposición a un régimen que ya terminó.

### Por qué la puerta 1 también va deflactada

El estudio de MNQ pedía t ≥ 2,0 fijo. Eso es razonable para un puñado de hipótesis y **claramente
insuficiente después de un cribado**: si pruebas N configuraciones y te quedas con la mejor, su t no se
distribuye como el de una sola prueba. Es el mismo sesgo de selección que el DSR corrige en la puerta 6,
y dejarlo sin corregir en la puerta 1 deja la puerta abierta justo por donde entra el sobreajuste.

El umbral que se aplica es el más exigente entre 2,0 y el de **Šidák** para el N real del registro de
intentos, de modo que nunca se relaja por debajo del criterio original:

| Configuraciones probadas | Umbral de t (α = 0,05) | t máximo esperado por puro azar |
|---|---|---|
| 1 | 2,00 *(manda el base)* | — |
| 18 | 2,77 | 1,85 |
| 240 | 3,52 | 2,70 |
| 5.000 | 4,26 | 3,36 |

La columna de la derecha es la que convence: **con sólo 18 configuraciones probadas, el mejor t que
entrega el azar ya ronda 1,85**, a un suspiro del 2,0 que se pedía sin corregir.

### Declarados contra efectivos: el otro lado del mismo error

Deflactar por el recuento bruto comete el error simétrico. Un barrido de rejilla **no son N
experimentos independientes**: probar `umbral = 1,50` y `umbral = 1,51` sobre los mismos datos da casi
lo mismo. Contar los 240 puntos de una rejilla como 240 intentos exige un listón mucho más alto del que
corresponde, y **rechaza edges reales**. Va en dirección contraria al problema habitual del
sobreajuste, y por eso es fácil pasarlo por alto.

Las puertas 1 y 6 deflactan por los intentos **efectivos**, estimados del tiempo de autocorrelación de
la secuencia de Sharpes en el orden de ejecución. Medido sobre el registro de ejemplo:

| | N declarado = 259 | N efectivo = 22 |
|---|---|---|
| `SR0` del DSR | 0,171950 | **0,117231** |
| Umbral de t (α = 0,05) | 3,5427 | **2,8298** |

**Y la condición que lo hace legítimo.** El estimador depende del orden declarado: el orden natural de
una rejilla da pocos intentos efectivos (indulgente) y uno aleatorizado da casi todos (exigente) — con
la misma secuencia, 13 contra 206. Es una palanca que controla el investigador, y apunta a su favor.
Por eso:

1. La secuencia es el **orden real de ejecución**, nunca reordenada.
2. El fichero se **compromete en Git antes** de evaluar las puertas. El histórico es la única garantía
   de que el orden no se eligió después de ver los resultados.
3. Si no se puede garantizar, se deja la columna vacía: la fila cuenta todas sus variantes y el
   resultado sigue siendo honesto, sólo más exigente.

Las dos cifras aparecen **siempre** en el informe de las puertas, y el arnés avisa cuando el efectivo
baja del 10 % del declarado. El formato del fichero está en
[`research/TRIALS.md`](research/TRIALS.md).

### El presupuesto de intentos: cuántas veces puedes mirar

Deflactar el umbral corrige el **nivel** que hay que exigir. No corrige la otra mitad del problema:
que la muestra puede ser demasiado corta para que ese número de intentos signifique algo, por alto
que pongas el umbral.

La longitud mínima de backtest (MinBTL, de Bailey, Borwein, López de Prado y Zhu) pone número a eso.
Son los años de histórico que harían falta para que N intentos no fabriquen solos un Sharpe
anualizado dado. Con SR\* = 1:

| Intentos | Años necesarios |
|---|---|
| 1 (pre-registrada) | **0** |
| 7 | 1,9 |
| 18 | 3,4 |
| 240 | 8,0 |
| 5.000 | 13,6 |

Y al revés, que es la forma en que la pregunta aparece de verdad — el histórico es el que es:

| Histórico | Intentos máximos |
|---|---|
| 1 año | 3 |
| 2 años | **7** |
| 5 años | 45 |
| 10 años | 724 |
| 20 años | 145.785 |

**Siete.** Con dos años de datos y pidiendo un Sharpe anualizado de 1, el presupuesto entero es siete
configuraciones. No setenta ni setecientos, que es el orden de magnitud de cualquier cribado hecho sin
pensar. Lo que hay que leer en esa tabla no son los números sino la curvatura: de 10 a 20 años el
presupuesto se multiplica por 200. No crece con los datos, explota con ellos, y al revés se hunde. Por
eso un cribado amplio sobre pocos años no se arregla con más potencia de cálculo.

**No confundirlo con MinTRL**, que es la otra pregunta: MinTRL dice cuánta muestra hace falta para
tener *potencia* —es sobre el ruido—, y MinBTL cuánta hace falta para que el *sesgo de selección* no
fabrique el resultado —es sobre cuántas veces has mirado—. Con una hipótesis pre-registrada MinBTL es
cero y manda MinTRL. Con un cribado grande, MinBTL puede exigir décadas que no existen, y entonces el
resultado no es interpretable por mucha potencia que tenga.

**Esto se decide antes de empezar y se anota en el registro.** Calcularlo después de ver los
resultados es elegir el umbral a la vista del dato, que es exactamente la trampa que todo este
documento intenta evitar.

En el arnés: `evaluate_gates(..., anos_backtest=...)` lo informa en la puerta 1 **como aviso, no como
criterio**. Se ha dejado así a propósito, porque las seis puertas están fijadas aquí y el código no
cambia su significado por su cuenta: si alguna vez se decide que MinBTL elimine, se cambia primero
este documento y luego el código, no al revés.

---

## 5. La escalera de validación

Cada escalón es más caro y más lento que el anterior. Sólo sube lo que sobreviva.

### Escalón 1 — Cribado (minutos)

`vectorbt`. Miles de variantes. **Único resultado admisible: descartar.** Lo que sobrevive aquí no está
validado; ha ganado el derecho a ser probado en serio.

Trampa: aquí se genera el sobreajuste por selección múltiple. Cada variante **cuenta** para el DSR
posterior, y por eso el escalón 1 exige el registro del §7.

### Escalón 2 — Walk-forward de ventana expansiva (horas)

Entrenar en [t0, t], probar en (t, t+Δ], avanzar. Es el estándar de la industria por su realismo
operativo: reproduce la situación real de reentrenar con lo que sabías entonces. Aquí se aplican las
puertas 1 a 4.

### Escalón 3 — Validación cruzada purgada con embargo (horas)

Problema que resuelve: en series temporales con etiquetas que abarcan varias barras, las filas de
entrenamiento solapan temporalmente con las de prueba y **filtran el futuro**. La solución de López de
Prado (*Advances in Financial Machine Learning*, capítulos 7 y 12):

- **Purgado:** eliminar del entrenamiento las filas cuyo periodo de etiqueta solapa con el de prueba.
- **Embargo:** añadir un margen temporal tras cada bloque de prueba, porque la autocorrelación serial
  filtra información incluso sin solape formal.

### Escalón 4 — CPCV (horas o días)

*Combinatorial Purged Cross-Validation*: múltiples combinaciones de bloques de prueba producen una
**distribución** de resultados en lugar de un único camino, y de ahí se estima la **PBO** (probabilidad
de sobreajuste del backtest) por validación cruzada combinatoriamente simétrica.

Un estudio de 2024 en *Knowledge-Based Systems* compara CPCV con k-fold, k-fold purgado y walk-forward y
la encuentra superior en probabilidad de sobreajuste y en DSR; su limitación reconocida es el **coste
computacional**. ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0950705124011110))

No son alternativas: **walk-forward responde "¿habría funcionado operándolo?" y CPCV responde "¿es real
o me he sobreajustado?"**. Hacen falta las dos.

### Escalón 5 — Sharpe deflactado (minutos, si llevas el registro)

El DSR corrige el Sharpe por el número de configuraciones probadas, por la asimetría y curtosis de los
retornos y por la longitud de la serie. **Sin el recuento de intentos no se puede calcular.**

**Convención de los momentos**, que es donde se esconden los errores silenciosos y donde este proyecto
ya se equivocó una vez. Vive en un solo sitio, `core.validation.metrics.moments_from_returns`:

- Sharpe con desviación típica **poblacional** (`ddof=0`). El `T-1` del denominador del PSR viene de la
  varianza asintótica del *estimador* del Sharpe, no de corregir el sesgo de la desviación típica.
- Asimetría y curtosis **corregidas de sesgo**.
- Curtosis **NO en exceso**: para una normal vale 3, no 0.

**Verificación.** La implementación está contrastada contra
[`purgedcv`](https://github.com/eslazarev/purged-cross-validation), una implementación independiente de
los mismos artículos, con tolerancia **1e-12** y de extremo a extremo desde los retornos
(`tests/test_contraste_purgedcv.py`). Ese contraste es lo que detectó, y corrigió, una desviación de
hasta el 1,9 % en el DSR causada por mezclar convenciones de momentos.

Una advertencia sobre las citas: circula la afirmación de que esa librería reproduce «el ejemplo resuelto
del §7.4.1 de AFML». No publica ningún número de ese ejemplo, y el §7.4 del capítulo 7 es la clase
*Purged K-Fold*, no un ejemplo de DSR. **No uses esa cita como ancla de verificación**; el ancla son las
fórmulas publicadas de Bailey y López de Prado (2014), los invariantes analíticos y el contraste contra
otra implementación.

### Escalón 6 — Forward test en vivo con capital simbólico (semanas)

El tamaño de la muestra se decide **antes** de empezar, a partir de la frecuencia de operaciones y del
suelo de ruido. Lo que se mide aquí no es el beneficio: es el **error de seguimiento**. Si la desviación
excede lo previsto, el fallo está en el modelo de ejecución, no en la suerte.

---

## 6. Higiene de datos: los errores silenciosos

Ordenados por cuántos proyectos hunden.

| Error | Dónde aparece | Cómo se evita |
|---|---|---|
| **Construcción del contrato continuo** | Futuros | Documentar la regla de roll (volumen, interés abierto, días al vencimiento) y el método de ajuste (diferencia o ratio). **Probar la sensibilidad del resultado a la regla de roll**: si cambia con ella, no tienes estrategia |
| **Look-ahead en el cierre de barra** | Las dos vías | Una señal calculada con el cierre de la barra N sólo puede operarse en la apertura de N+1. Verificar en el código, no asumirlo |
| **Interpolación intrabarra del simulador** | Cualquier backtest sobre barras | Un simulador que no tiene el recorrido real dentro de la barra **lo inventa**. De un backtest así sobrevive la **dirección** de una comparación, nunca los importes. Para estrategias con stop y objetivo dentro de la misma barra, hace falta tick o libro |
| **Zonas horarias y cambio de hora** | Futuros sobre todo | CME en ET con DST, el proveedor en otra zona, tu servidor en otra. **UTC internamente siempre**, conversión sólo en los bordes, y pruebas que cubran un cambio de hora |
| **Sesgo de supervivencia** | Cripto, grave | Los tokens deslistados desaparecen de la API. Un universo construido hoy con lo que existe hoy está contaminado: hay que incluir los muertos |
| **Timestamp del evento vs de la recepción** | Las dos | Importa **cuándo lo habrías sabido tú**, no cuándo ocurrió. Guardar las dos marcas, siempre |
| **Funding y su instante exacto** | Cripto | Se paga en momentos concretos; un error de alineación inventa o destruye el rendimiento de la estrategia entera |
| **Revisiones del histórico** | Las dos | Algunos proveedores corrigen datos hacia atrás: un backtest de hace tres meses puede no reproducirse. Fijar la versión del dato con un hash |
| **Barras incompletas** | Las dos | La última barra está en formación; usarla es look-ahead puro |
| **Datos de la plataforma del bróker como fuente de investigación** | Futuros | No son reproducibles, no tienen historia profunda y no puedes auditar su construcción. Investigación **sólo** con datos de un proveedor independiente (02 §7) |

---

## 7. El registro de intentos

El artefacto que hace posible todo el aparato estadístico, y el que nadie lleva.

**Regla:** cada configuración evaluada se registra, **incluidas las descartadas en segundos**. Un fichero
`research/TRIALS.md`, sólo-añadir, versionado en Git.

```
fecha | id_hipótesis | razón_económica | vía | instrumento | periodo | parámetros
      | nº_variantes_probadas | escalón | resultado | decisión
```

Tres razones para la disciplina:

1. **El DSR necesita el número de intentos.** Sin él no se puede calcular, y se infla trivialmente
   "olvidando" los fracasos.
2. **Evita repetir experimentos ya hechos.** Antes de pre-registrar una hipótesis, se busca en el
   registro si ya se midió algo equivalente con otro nombre. Es un paso de la plantilla, no una
   intención.
3. **Hace el proyecto auditable por tu yo de dentro de seis meses**, que no recordará por qué descartó
   algo.

Y la regla de honestidad que da valor al registro: **el número de intentos que declaras incluye los que
hiciste y preferirías no contar.** Si el DSR cae por debajo de 0,95 al contarlos todos, el resultado era
ruido. El histórico de Git hace que no se pueda falsear hacia atrás sin que se note.

---

## 8. Reglas de ruido y de comparación

Estadística estándar, aplicada con disciplina. Son las cuatro que más errores evitan.

- **Una sola variable por comparación.** Dos configuraciones que difieren en más de un parámetro no son
  comparables: no sabes a qué atribuir la diferencia. Conviene que el propio arnés **se niegue** a
  compararlas y que esa negativa no se pueda saltar con un script a mano, porque la negativa *es* la
  comprobación.
- **Suelo de ruido propio, medido antes de comparar.** Se estima por remuestreo: con qué frecuencia dos
  muestras de la misma estrategia difieren en X% sólo por azar. Por debajo de ese umbral, no se concluye.
  **Hay que medirlo para MERIDIANO**: depende de la frecuencia de operaciones, de la varianza por
  operación y del tamaño de muestra, y no se puede tomar prestado de otro sistema.
- **Las comparaciones pareadas están exentas de ese suelo.** Cuando un conjunto es el otro menos un
  subconjunto identificado (cortar una hora concreta, subir un umbral), el error común se cancela y la
  diferencia es real aunque sea pequeña.
- **La muestra mínima se fija antes de mirar la tabla.** Elegir una ventana horaria porque tenía 5
  operaciones favorables y elegirla por intuición son el mismo error con distinta coartada.
- **Cuidado con los estadísticos de máximo.** El peor día, el drawdown máximo y el mejor día son máximos
  de una muestra: tienen mucha más varianza que la media y empeoran sistemáticamente fuera de muestra.
  Nunca dimensionar contra el peor día observado: contra la distribución simulada.

---

## 9. La asimetría de la vía B cambia la función objetivo

En futuros con fondeo hay una propiedad que no se puede promediar: **tocar el suelo del drawdown
dinámico termina la fase definitivamente**. No es una pérdida más dentro de una media; es un absorbente.

De ahí tres consecuencias metodológicas:

1. **La métrica de salida no es la esperanza ni el Sharpe**, sino la probabilidad de incumplir, la
   distribución de días hasta el primer retiro, y los retiros esperados por unidad de tiempo con la
   cuenta viva.
2. **Una mejora que sube la mediana pero hunde el escenario pesimista es una mejora falsa.** Con un
   absorbente, la cola izquierda determina el resultado.
3. **El riesgo de contraparte refuerza lo mismo.** Como el beneficio no retirado es una promesa de una
   empresa y no dinero segregado (06 §2.2), maximizar retiros por unidad de
   tiempo es a la vez la métrica correcta y la postura correcta frente al riesgo de que la firma falle.

El procedimiento concreto —simulación de miles de caminos contra el reglamento exacto, y valor esperado
de la evaluación— está en 02 §9.

---

## 10. Puertas de decisión del proyecto

Escritas **antes** de empezar, para que no se negocien después.

| Puerta | Condición de paso | Si no pasa |
|---|---|---|
| **G0 — Legalidad** | Política de automatización por escrito de la firma; venue cripto autorizado con el producto disponible en mi entidad | La vía se cierra. No se "prueba a ver qué pasa" |
| **G1 — Fricción** | Suelo de fricción medido y al menos una hipótesis con bruto ≥ 3× | No se escribe el motor de ejecución. Se buscan más hipótesis |
| **G2 — Validación** | Las seis puertas del §4, DSR ≥ 0,95 incluido | No hay despliegue. No vale "pero el walk-forward iba bien" |
| **G3 — Paralelo** | Error de seguimiento dentro de lo previsto, en una muestra fijada *a priori* | Se vuelve al laboratorio con el modelo de ejecución, no con la estrategia |
| **G4 — Capital** | G3 superada + reconciliación limpia operación a operación | Se mantiene el tamaño simbólico |
| **G5 — Escalado** | Tres meses de G4 estable y el escalado no degrada la ejecución de forma medible | No se escala. El tamaño es una variable, y cada cambio es un experimento nuevo |

**Condiciones de parada**, también definidas de antemano — es lo que distingue un proyecto de una
apuesta:

- Drawdown real que excede el percentil 95 del simulado → apagar y auditar, no esperar a que vuelva.
- Error de seguimiento persistente entre vivo y laboratorio → apagar. Un modelo mal entendido pierde más
  rápido de lo que se corrige.
- Cambio de reglas de la firma o del exchange que invalide un supuesto del backtest → revalidar antes de
  seguir operando.
- Tres meses sin ninguna hipótesis que pase G2 → revisar la premisa, no generar más variantes de lo mismo.

---

## 11. Reconciliación continua

Un trabajo programado, con su propio informe, que compara lo que opera en vivo con lo que midió el
laboratorio **operación por operación**. Se ejecuta semanalmente y de forma obligatoria antes de
cualquier despliegue en una cuenta con dinero o con reglas.

| Comparación | Frecuencia | Umbral de alarma |
|---|---|---|
| Operación a operación: vivo vs laboratorio | Semanal y antes de cada despliegue | Cualquier operación que el laboratorio no hubiera hecho |
| Deslizamiento realizado vs modelado | Diaria | Media > 1,5 × modelado |
| Comisiones pagadas vs esperadas | Mensual | > 5 % de desviación → nivel de comisiones mal supuesto |
| Funding cobrado vs esperado (vía A) | Diaria | > 10 % de desviación → error de alineación temporal |
| Posiciones del bot vs del exchange o bróker | Cada 30 s | Cualquier discrepancia → veto automático y alerta |
| Reglamento de la firma vs copia archivada | Trimestral | Cualquier cambio → revalidar los supuestos afectados |

El informe se archiva con fecha. Un hallazgo que no queda escrito se vuelve a descubrir dentro de dos
meses, y entre tanto se habrá usado para decidir.
