# Arnés de validación — MERIDIANO

[Método y validación](METODO-Y-VALIDACION.md) · [Registro de intentos](research/TRIALS-EJEMPLO.md)

Implementación de la escalera de validación del documento 04. Ninguna hipótesis
llega a producción sin pasar las seis puertas.

> **Estado: verde.** Más de 500 pruebas pasando en Python 3.13.15 (numpy 2.5.4,
> scipy 1.18.1, pandas 3.0.6, pytest 9.1.1), y los dos ejemplos corren de
> extremo a extremo; el número exacto lo imprime `python tools/comprobar.py`,
> porque una cifra escrita a mano en tres documentos se queda obsoleta a la
> tercera prueba que añades, y hoy pasó seis veces en un día.
> El PSR, el DSR y el MinTRL están contrastados contra una
> implementación independiente (`purgedcv` 0.1.11) **a precisión de máquina**.
> Lo que encontraron la primera ejecución y el contraste está documentado abajo,
> con lo que se cambió a raíz de cada cosa.

---

## Cómo ejecutarlo

```bash
python -m venv .venv && . .venv/Scripts/activate && pip install -r requirements.txt
```

```bash
python -m pytest tests -v
```

```bash
python examples/validar_hipotesis.py
```

```bash
python examples/evaluar_firma.py
```

El ejemplo recorre el arnés completo sobre datos sintéticos con una señal del
orden de la fricción, y **debe terminar en RECHAZADA**. Si aprobara, el arnés
estaría roto: ese es el caso que hay que saber rechazar.

---

## Lo que encontró la primera ejecución

Las pruebas se escribieron antes de que hubiera un intérprete en la máquina, así
que la primera corrida fue también la primera auditoría: de 245 pruebas, 235
pasaron y 10 fallaron. Tres causas, por orden de importancia.

**1. El purgado era menos estricto que su propia comprobación de fuga.** Cuando
la etiqueta de una observación de prueba terminaba **exactamente** en el instante
en que empieza otra observación, el particionador la admitía en entrenamiento
—es lo que hace la implementación de referencia de AFML, con `side="left"` y
`<=`— y `assert_no_temporal_leakage`, que trata los intervalos como cerrados, la
marcaba como solape. Arreglado **endureciendo el purgado**, no relajando la
comprobación: bajar el listón de una verificación de seguridad para que el código
la supere es exactamente al revés. Queda anotado como desviación deliberada del
libro en el docstring de `splitters.py`.

**2. Una prueba mal pensada; el código tenía razón.** Puse una regla de
consistencia del 90 % con un único día de beneficio esperando que permitiera
cobrar. Con todo el beneficio en un día la concentración es del **100 %**, así que
ninguna regla por debajo del 100 % lo admite. No era un error del simulador: es
una propiedad del dominio, y ahora tiene prueba propia
(`test_un_solo_dia_nunca_cumple_una_regla_de_consistencia`). Consecuencia
práctica: con una consistencia del 40 % hacen falta al menos tres días de
beneficio comparable antes de poder cobrar, por mucho que el importe ya esté
cubierto.

**3. Una aserción de texto mal escrita por mí**, que buscaba una frase que el
informe no dice literalmente.

Y dos cosas que salieron al ejecutar los ejemplos, no las pruebas:

- **Simular sólo los cierres sobreestima el valor esperado por 3,4×** en el
  ejemplo del reglamento: 11.822 frente a 3.440. Con trailing intradía, no es un
  matiz.
- **Mi narrativa iba por delante de la medición.** El ejemplo afirmaba que el
  modo del trailing es el parámetro determinante; con sus propios números el
  trailing mueve el valor esperado un 16 % (3.440 contra 4.095) mientras que el
  **límite de pérdida diaria** causa entre el 45 % y el 53 % de todos los
  incumplimientos. El comentario está corregido para remitir a la tabla de
  motivos en lugar de suponer cuál es la regla que ata.

## Qué hay

| Fichero | Contenido |
|---|---|
| [`core/validation/metrics.py`](core/validation/metrics.py) | Sharpe por observación, estadístico t, error típico del Sharpe, PSR, MinTRL, **MinBTL y su inverso**, máximo esperado del Sharpe, DSR |
| [`core/validation/splitters.py`](core/validation/splitters.py) | Purgado, embargo, `PurgedKFold`, `CombinatorialPurgedCV`, reconstrucción de caminos, comprobaciones de fuga, diagnóstico de solape |
| [`core/validation/significance.py`](core/validation/significance.py) | PBO por CSCV, permutación por bloques, longitud mediana de permanencia |
| [`core/validation/trials.py`](core/validation/trials.py) | Lector del registro de intentos, N y varianza de Sharpe |
| [`core/validation/noise.py`](core/validation/noise.py) | Suelo de ruido por bootstrap |
| [`core/validation/compare.py`](core/validation/compare.py) | Guarda de una sola variable, detección de comparaciones pareadas |
| [`core/validation/gates.py`](core/validation/gates.py) | Las seis puertas, fricción, operaciones, pliegues, veredicto e informe |
| [`core/validation/errors.py`](core/validation/errors.py) | Jerarquía de errores |
| [`core/propfirm/rules.py`](core/propfirm/rules.py) | Parámetros del reglamento de una firma, con validación |
| [`core/propfirm/day.py`](core/propfirm/day.py) | Día con excursión intradía, y remuestreo por bloques |
| [`core/propfirm/account.py`](core/propfirm/account.py) | Máquina de estados: trailing, pérdida diaria, consistencia, cobros |
| [`core/propfirm/simulate.py`](core/propfirm/simulate.py) | Monte Carlo de campañas y valor esperado de la evaluación |
| [`tests/`](tests/) | 8 ficheros de pruebas: la especificación real, más el contraste externo |
| [`research/TRIALS.md`](research/TRIALS.md) | Registro de intentos, vacío a propósito |
| [`research/TRIALS-EJEMPLO.md`](research/TRIALS-EJEMPLO.md) | Mismo formato, relleno, con la aritmética de N explicada |
| [`examples/validar_hipotesis.py`](examples/validar_hipotesis.py) | Recorrido completo de extremo a extremo |

---

## Dónde está anclada la verificación del DSR

Esto merece una sección propia porque **el ancla que figuraba en el plan no se
sostiene**, y conviene que quede escrito.

El plan decía "verificado contra el ejemplo de AFML §7.4.1". Esa referencia
venía de la librería `purged-cross-validation`, que afirma textualmente ser
*"numerically exact to the worked example in §7.4.1 of @lopezdeprado2018afml"*.
Al ir a comprobarlo:

- Su documentación **no publica ni un número**: ni Sharpe observado, ni T, ni
  asimetría, ni curtosis, ni número de intentos, ni resultado. La clave de cita
  aparece sin resolver, así que ni siquiera se puede saber a qué edición remite.
- Y el §7.4 del capítulo 7 de AFML es *The Purged K-Fold Class*. El DSR
  pertenece al material de estadísticos de backtest y, sobre todo, al artículo
  de Bailey y López de Prado (2014).

Conclusión: esa cita no sirve como ancla de verificación, y arrastrarla habría
puesto un test llamado "verificado contra AFML" que en realidad no verificaba
nada contra AFML. Lo que se usa en su lugar, por orden de fuerza:

### 1. Invariantes exactos

No dependen de ninguna tabla ni de ninguna fuente, y por eso son el ancla más
fuerte:

| Invariante | Qué detecta |
|---|---|
| `PSR(SR) == 0.5` para todo T, asimetría y curtosis | Errores de signo y de centrado |
| `sharpe_stderr(SR, T, 0, 3) == sqrt((1 + SR²/2)/(T-1))` | El álgebra del error típico, contra el caso normal clásico |
| `expected_max_sharpe(4V, N) == 2 · expected_max_sharpe(V, N)` | Que `sqrt(V)` entra donde debe |
| `PSR(SR, MinTRL(SR, b, c), b) == c` | Cruza dos funciones distintas: si una tiene el álgebra mal, no cuadran |
| `DSR == PSR(0)` cuando `V == 0` | La composición DSR = PSR(SR0) |

### 2. Vectores calculados a mano

Con la aritmética escrita en el propio test, para que se pueda auditar sin
ejecutar nada. Por ejemplo, para `SR = 0,1` y `T = 1001`:

```
numerador = 1 - 0·0,1 + ((3-1)/4)·0,1² = 1,005
stderr    = sqrt(1,005/1000) = 0,03170173
z         = 0,1/0,03170173 = 3,154401
PSR       = Phi(3,1544) ≈ 0,999196
```

Y para el máximo esperado con `V = 1`, `N = 10`, el valor 1,5746 con tolerancia
2·10⁻³ — holgada porque un cuantil está interpolado a mano, pero suficiente para
detectar el error más probable: intercambiar los pesos `(1-γ)` y `γ` daría
1,496, que queda fuera.

### 3. Monotonías y casos límite

El DSR baja al declarar más intentos y al aumentar la dispersión entre ellos;
el máximo esperado crece con N; `N < 2` y varianza negativa levantan excepción;
con `N = 10¹⁷` el resultado sigue siendo finito (de ahí el uso de `norm.isf`
en lugar de `norm.ppf(1-q)`, que para N grande redondea a 1 y pierde la cola).

### 4. Contraste con una implementación independiente — **hecho**

Contra `purgedcv` 0.1.11 (el paquete en PyPI del repositorio
[eslazarev/purged-cross-validation](https://github.com/eslazarev/purged-cross-validation)),
en [`tests/test_contraste_purgedcv.py`](tests/test_contraste_purgedcv.py), con
tolerancia **1e-12** y usando sólo su API pública.

Cubre PSR (con referencia nula y no nula), DSR de extremo a extremo desde los
retornos, N de 1 a 10⁶, varianza de Sharpe de 0 a 0,25, y MinTRL con tres
niveles de confianza. Que cada implementación calcule sus propios momentos es
lo que hace valioso el contraste: si volvieran a divergir, se vería aquí.

Lo que encontró está en [Lo que encontró el contraste](#lo-que-encontró-el-contraste).
La predicción de las trampas probables —`ddof` y los estimadores de los momentos—
resultó ser exactamente el problema.

---

## Lo que encontró el contraste

La fórmula coincidía **a precisión de máquina** desde el principio: alimentando
nuestra fórmula con sus momentos, el DSR cuadraba con una diferencia máxima de
5,6e-16 y el PSR con una de 0,0 exacta. Lo que no coincidía eran los estimadores
de los momentos, y en los dos casos la convención rara era la nuestra.

**1. Desviación típica.** Ellos `ddof=0` (poblacional), nosotros `ddof=1`
(muestral). El `T-1` del denominador del PSR viene de la varianza asintótica del
*estimador* del Sharpe, no de corregir el sesgo de la desviación típica: eran dos
cosas distintas y las habíamos mezclado.

**2. Asimetría y curtosis.** Ellos usan los estimadores corregidos de sesgo de
scipy; nosotros tomábamos la media simple de cubos y cuartas potencias **pero
estandarizando por la desviación `ddof=1`**: un híbrido que no correspondía a
ninguna convención estándar.

Efecto neto sobre el DSR, siempre en dirección de ser más exigentes:

| Caso | Desvío del Sharpe | Desvío de la curtosis | **Desvío del DSR** |
|---|---|---|---|
| normal n=2000 | 0,03 % | 0,19 % | 0,59 % |
| normal n=252 | 0,20 % | 1,69 % | 0,95 % |
| muestra corta n=30 | 1,68 % | **13,72 %** | 1,86 % |

Que el error se inclinara al lado seguro no lo hacía correcto, y crecía al
encoger la muestra, que es donde más importa. Ahora la convención vive en un solo
sitio, `moments_from_returns`, y el contraste impide que vuelva a divergir.

**3. N=1: aquí la razón era suya.** Nuestra versión levantaba excepción con un
solo intento, argumentando que «un único backtest no está validado por nada». El
argumento estaba mal: una hipótesis **pre-registrada** y probada una vez fuera de
muestra es el caso más limpio que existe, no el más débil, y negarse a puntuarla
hacía fallar la puerta 6 justo donde debía aprobar. Ahora `SR0 = 0` y el DSR se
reduce al PSR frente a cero, como el suyo.

**4. MinTRL** devuelve un entero redondeado hacia arriba. El resultado son
observaciones necesarias, y 179,83 observaciones no existen.

### Intentos efectivos: adoptado

Un barrido de rejilla no son N experimentos independientes, así que contar sus
puntos como tales **sobre-deflacta** y puede rechazar un edge real. El estimador
está implementado en `metrics.effective_n_trials` (tiempo de autocorrelación
integrado, regla de la secuencia inicial positiva) y contrastado contra el de
`purgedcv`, con el que coincide en el entero exacto sobre cinco formas de
secuencia.

El registro gana una columna, `sharpes`, con la ruta de un fichero lateral que
contiene la secuencia **ordenada** de Sharpes. Con el registro de ejemplo:

| Fila | Declaradas | Efectivas |
|---|---|---|
| H-001 (sin secuencia) | 1 | 1 |
| H-002 (cribado) | 240 | **13** |
| H-003 | 18 | **8** |
| **Total** | **259** | **22** |

Y el efecto en las dos puertas que deflactan, con la varianza de ese registro:

| | N = 259 | N = 22 |
|---|---|---|
| `SR0` | 0,171950 | **0,117231** |
| Umbral de t (Šidák, α = 0,05) | 3,5427 | **2,8298** |

En el ejemplo `validar_hipotesis.py`, la rejilla de 18 umbrales vale **3**
intentos efectivos: el umbral de t baja de 2,77 a 2,12 y el DSR sube de 0,181 a
0,736. La hipótesis sigue rechazada, pero por mucho menos, y ahora por la razón
correcta.

**Las tres salvaguardas**, porque el número efectivo *relaja* las puertas:

1. **Las dos cifras aparecen siempre** en el informe de las puertas 1 y 6. El
   efectivo no se puede usar sin que se vea el declarado al lado.
2. **Sin secuencia, la fila cuenta completa.** Si la ausencia del fichero
   relajara, bastaría con no escribirlo. El informe avisa de cuántas filas van
   sin secuencia.
3. **Aviso cuando la reducción es extrema** (efectivo < 10 % del declarado): el
   detalle de la puerta pide revisar que la secuencia sea el orden real.

Y la cautela que no se puede resolver con código: el estimador depende del
**orden declarado**. Con la misma secuencia del ejemplo, el orden natural de la
rejilla da 13 intentos efectivos y uno aleatorizado da **206**. Un factor 16 que
decide el investigador, y el orden que le conviene es el natural. De ahí que el
método exija que la secuencia sea el orden real de ejecución y que el fichero
esté comprometido en Git **antes** de evaluar las puertas: el histórico es la
única garantía. `use_effective_n=False` desactiva la corrección cuando eso no se
pueda garantizar.

## Decisiones de diseño

**El arnés falla en voz alta.** Nunca devuelve un valor por defecto cuando le
faltan datos. Un número inventado con apariencia de válido es peor que una
excepción, porque viaja.

**Una puerta que no se puede evaluar NO pasa.** Aparece en el informe como
fallida con el motivo. Sin esta regla, la práctica deriva sola hacia evaluar
sólo las puertas cómodas.

**La fricción se exige con fecha y método.** `Friction` rechaza un valor de cero,
una fecha vacía o un método vacío. Y `evaluate_gates` comprueba que **cada
operación** lleve un coste no inferior a la fricción medida: si el backtest cobra
de menos, levanta `FrictionError` en lugar de dar un resultado peor. No es un
resultado peor, es un resultado inválido.

**El registro de intentos se niega a adivinar.** Si una fila declara 500
variantes y no da su varianza de Sharpe, el lector falla. Omitirla
*infravalora* SR0, lo que *sube* el DSR: el error va siempre en la dirección que
conviene a quien mira el resultado, así que no puede pasar en silencio.

**Guarda de frecuencia.** Las funciones rechazan un Sharpe por observación mayor
que 1 salvo que se pase `allow_extreme=True`. Es el error clásico de mezclar un
Sharpe anualizado con un T de observaciones diarias: el resultado sale
espectacular y no significa nada.

**N es la suma de variantes, no el número de filas.** Está probado
explícitamente, porque confundirlo es la forma más fácil de aprobar la puerta 6
sin mentir en ningún número concreto.

**Dónde el `ddof` no importa, y por qué se deja distinto.** La convención del
proyecto es `ddof=0` para el Sharpe, pero quedan tres sitios con `ddof=1` a
propósito:

- `t_statistic`, que es un contraste t de la media y usa su estimador canónico.
  Por eso `t_statistic(r)` no es `sharpe_ratio(r)·√n`, y hay una prueba que lo
  fija para que nadie lo «arregle».
- El Sharpe interno de la prueba de permutación y el de la vía rápida de la PBO.
  Ahí el Sharpe sólo sirve para **ordenar** configuraciones o para comparar la
  serie observada contra sus permutaciones, siempre con la misma `n`: el factor
  `√(n/(n−1))` es una constante positiva común, así que el orden y el valor p son
  idénticos con cualquiera de las dos convenciones. Cambiarlo no mejoraría nada
  y arriesgaría introducir un fallo donde hoy no hay ninguno.
- El error típico del valor esperado en el Monte Carlo del reglamento, que es una
  desviación típica muestral de verdad.

---

## Qué NO hay, y hace falta

Declarado para que no se confunda con una omisión:

| Falta | Donde iría | Por qué importa |
|---|---|---|
| ~~Intentos efectivos~~ | ~~`trials.py`, `metrics.py`~~ | **Hecho.** `effective_n_trials` + columna `sharpes` del registro. Ver abajo |
| ~~Contraste con implementación independiente~~ | ~~`tests/`~~ | **Hecho.** `tests/test_contraste_purgedcv.py`, tolerancia 1e-12 |
| ~~Deflactar también el estadístico t~~ | ~~`metrics.py`~~ | **Hecho.** Puerta 1 con umbral de Šidák; ver [04 §4](METODO-Y-VALIDACION.md) |
| `minimum_backtest_length` de Bailey | `metrics.py` | Cuántos años de backtest hacen falta antes de que el máximo esperado deje de superar el objetivo. Con 1.000 intentos, ~10,6 años |
| Caminos del CPCV con predicciones reales | `splitters.py` | `reconstruct_paths` devuelve el reparto; falta el pegado de las predicciones de un modelo |
| ~~Simulador del reglamento de la firma~~ | ~~`core/propfirm/`~~ | **Hecho.** Ver [`examples/evaluar_firma.py`](examples/evaluar_firma.py) |
| Parámetros reales de las firmas | reglamento de cada firma | El simulador está, pero sus entradas siguen sin confirmar: sin eso, produce una probabilidad plausible y sin relación con la cuenta real |
| Integración en CI | `.github/workflows/` | Las puertas deben correr en cada cambio de estrategia, no cuando uno se acuerda |

---

## Orden de uso

```python
from core.validation import (
    Friction, PurgedKFold, TrialRegistry, assert_no_temporal_leakage,
    block_permutation_test, bootstrap_noise_floor, evaluate_gates,
    overlap_fraction, probability_of_backtest_overfitting,
)

# 0. La fricción, medida, antes de cualquier señal
friccion = Friction(value=4.0, measured_on="2026-11-01",
                    method="40 órdenes reales de 1 contrato en MNQ, 4 franjas")

# 1. ¿Hace falta purgar? Si el solape es alto, cualquier resultado sin purgar
#    es sospechoso
print(overlap_fraction(label_end))

# 2. Walk-forward purgado, comprobando la fuga en cada pliegue
for split in PurgedKFold(6, embargo=0.01).split(label_end):
    assert_no_temporal_leakage(split, label_end)
    ...

# 3. ¿Es suerte?
perm = block_permutation_test(posiciones, retornos, n_permutations=10_000)
pbo = probability_of_backtest_overfitting(matriz_de_configuraciones)

# 4. ¿Cuánto hace falta para distinguir dos configuraciones?
suelo = bootstrap_noise_floor(retornos_por_operacion)

# 5. Veredicto, con el registro de intentos delante
registro = TrialRegistry.from_markdown("research/TRIALS.md")
veredicto = evaluate_gates(pliegues, friccion, registro, permutation=perm)
print(veredicto.report())
```

---

## Referencias

- Bailey, D. y López de Prado, M. (2012). *The Sharpe Ratio Efficient Frontier*.
  Journal of Risk. — PSR, MinTRL.
- Bailey, D. y López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality*. Journal of
  Portfolio Management. — DSR, máximo esperado del Sharpe.
- Bailey, D., Borwein, J., López de Prado, M. y Zhu, Q. (2014).
  *Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest
  Overfitting on Out-of-Sample Performance*. Notices of the AMS. — MinBTL, y de
  donde sale la cifra de los siete intentos con dos años de datos. Se cita el
  artículo, no una ecuación concreta: la lección del §«qué NO se verificó» vale
  también aquí.
- Bailey, D., Borwein, J., López de Prado, M. y Zhu, Q. (2016). *The Probability
  of Backtest Overfitting*. Journal of Computational Finance. — CSCV, PBO.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  — purgado y embargo (cap. 7), CPCV (cap. 12).
- Mesfin, M. (2026). *Structural Limits of OHLCV-Based Intraday Momentum Signals
  in MNQ Futures: A Systematic Falsification Study*.
  [arXiv:2605.04004](https://arxiv.org/abs/2605.04004). — los cinco criterios de
  aceptación.
