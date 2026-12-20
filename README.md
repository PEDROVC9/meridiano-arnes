# Arnés de validación

[![pruebas](https://github.com/PEDROVC9/meridiano-arnes/actions/workflows/pruebas.yml/badge.svg)](https://github.com/PEDROVC9/meridiano-arnes/actions/workflows/pruebas.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
[![pruebas: 403](https://img.shields.io/badge/pruebas-403-success)](tests/)

**Seis puertas de aceptación para estrategias de trading algorítmico, con las
pruebas que demuestran que cada una mide lo que dice medir.**

El propósito no es encontrar una estrategia rentable: es construir el aparato
que impide creerse una que no lo es. El recorrido completo está en
[`examples/validar_hipotesis.py`](examples/validar_hipotesis.py), que planta una
señal débil en datos sintéticos y la pasa por el arnés entero. **El resultado
esperado es RECHAZADA**, y ese es justamente el punto: un arnés que aprueba una
señal del orden de la fricción no sirve para nada.

<details>
<summary><b>In English</b> — what this repository is</summary>

<br>

A statistical validation harness for quantitative trading strategies: six
rejection gates, each with the tests that prove it measures what it claims to.

The goal is not to find a profitable strategy. It is to build the apparatus
that stops you believing in one that isn't — purged cross-validation with
embargo, combinatorial purged CV, probability of backtest overfitting via CSCV,
the Deflated Sharpe Ratio, block-permutation testing, and minimum track record
length. Five of the six gates are taken from a published falsification study
([arXiv:2605.04004](https://arxiv.org/abs/2605.04004)); the sixth corrects for
multiple selection.

Every formula is verified at four levels, including a cross-check against an
independent implementation the harness never imports. 403 tests, green on Linux
and Windows. This is the method extracted from a private research project — the
hypotheses, the recorded data and the concrete verdicts are deliberately not
included.

Code and documentation are in Spanish; the API is small and the module names
are English.

</details>

## Las seis puertas

Cinco vienen del estudio de falsificación sistemática sobre futuros MNQ de
Mesfin ([arXiv:2605.04004](https://arxiv.org/abs/2605.04004)). Se adoptan
porque son públicos, explícitos y le sirvieron a su autor para **rechazar sus
propias catorce hipótesis**, que es la única prueba de que un criterio tiene
dientes. La sexta corrige por selección múltiple, y es la que obliga a llevar
el registro de intentos.

| Nº | Puerta | Criterio |
|---|---|---|
| 1 | Significancia neta deflactada | `t >= max(2,0, umbral de Šidák para N)` |
| 2 | Muestra suficiente | ≥ 30 operaciones por pliegue |
| 3 | Supera la fricción | neto positivo tras la fricción **medida** |
| 4 | Estabilidad temporal | misma dirección en cada año natural |
| 5 | No es casualidad | `p < 0,001` en permutación por bloques |
| 6 | Deflactada por los intentos | `DSR >= 0,95` con el N real |

La regla de diseño que más disciplina aporta: **una puerta que no se puede
evaluar NO pasa.** No se omite, no se deja en blanco, no se arrastra «para más
adelante»: aparece en el informe como fallida, con el motivo. Sin esto, la
práctica deriva sola hacia evaluar solo las puertas cómodas.

## En treinta segundos

```python
from core.validation import evaluate_gates
from core.validation.gates import Friction
from core.validation.trials import TrialRegistry

friccion = Friction(
    value=2.0,
    measured_on="2026-11-30",
    method="spread medio + comisión sobre ejecuciones reales",
    instrument="MNQ",
)

veredicto = evaluate_gates(
    folds=pliegues,                                       # resultados FUERA de muestra
    friction=friccion,
    registry=TrialRegistry.from_markdown("research/TRIALS.md"),
    permutation=resultado_permutacion,                    # si falta, la puerta 5 falla
)

print(veredicto)   # las seis puertas, cada una con su motivo
```

`Friction` no acepta un número suelto: exige la fecha y el método de medición,
porque una fricción heredada, supuesta o copiada de un foro invalida las
puertas 1, 3 y 6 a la vez, y lo hace sin dar ningún síntoma.

## Estructura

| Dónde | Qué |
|---|---|
| [`core/validation/splitters.py`](core/validation/splitters.py) | Validación cruzada purgada con embargo, y CPCV combinatoria |
| [`core/validation/significance.py`](core/validation/significance.py) | PBO por CSCV, permutación por bloques, longitud mediana de permanencia |
| [`core/validation/metrics.py`](core/validation/metrics.py) | Sharpe deflactado (DSR), t deflactado con umbral de Šidák, MinTRL, máximo esperado bajo la nula |
| [`core/validation/gates.py`](core/validation/gates.py) | El veredicto: las seis puertas, en orden |
| [`core/validation/trials.py`](core/validation/trials.py) | Lector del registro de intentos, y la estimación de intentos **efectivos** |
| [`core/validation/noise.py`](core/validation/noise.py) | Suelo de ruido: qué resultado sale sin ninguna señal |
| [`core/propfirm/`](core/propfirm/) | Simulador del reglamento de una firma de fondeo: el drawdown trailing hace el resultado dependiente del camino, así que la media y el Sharpe son las métricas equivocadas |
| [`examples/`](examples/) | Dos recorridos ejecutables, de principio a fin |
| [`tests/`](tests/) | 403 pruebas: invariantes, vectores a mano, casos límite y contraste externo |
| [`ARNES.md`](ARNES.md) | Cómo está verificado cada cálculo, y qué encontró la verificación |
| [`METODO-Y-VALIDACION.md`](METODO-Y-VALIDACION.md) | El estándar de prueba completo, puerta por puerta |

## La idea que más cambia los números

El Sharpe deflactado depende de **cuántas veces has mirado**, y ese número casi
nunca es el que uno cree. Con tres filas en el registro de intentos pueden
haberse probado 259 configuraciones, no 3. Y las 259 declaradas pueden
equivaler a 22 **efectivas**, porque las variantes de un mismo cribado están
correladas entre sí.

Con la varianza de Sharpe de ese registro, pasar de N=259 a N=22 mueve el banco
de referencia del DSR de 0,1720 a 0,1172, y el umbral de t de la puerta 1 de
3,5427 a 2,8298. La aritmética completa, con los tres casos que hay que saber
anotar, está en
[`research/TRIALS-EJEMPLO.md`](research/TRIALS-EJEMPLO.md).

Confundir esos dos números es la forma más fácil de aprobar una puerta sin
mentir en ninguna cifra concreta. Por eso el registro se escribe **antes** de
medir, y por eso se versiona.

## Puesta en marcha

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
git config core.hooksPath .githooks
.venv/Scripts/python.exe tools/comprobar.py
```

En Linux y macOS, `.venv/bin/python` en lugar de `.venv/Scripts/python.exe`.

La tercera línea no es opcional: `core.hooksPath` vive en `.git/config`, que no
se versiona, así que tras un clon el gancho de pre-commit queda inactivo sin
avisar. Compruébalo con `git config core.hooksPath`.

Una sola definición de «verde», en
[`tools/comprobar.py`](tools/comprobar.py), que ejecutan las tres vías —a mano,
el gancho y la integración continua— para que no puedan discrepar. El gancho
[bloquea el commit](.githooks/pre-commit) si las pruebas fallan, y antes de eso
impide que entren al historial credenciales o datos crudos: un secreto
commiteado no se arregla borrándolo en el commit siguiente.

Las pruebas se ejecutan en Windows y en Linux a propósito. El arnés hace
aritmética de punto flotante con numpy y scipy, y las dos plataformas no siempre
coinciden en el último bit: un invariante comprobado en una sola no está
comprobado.

## Cómo está verificado

Cuatro niveles, porque un arnés en el que se confía sin comprobar es el mismo
error que mide:

1. **Invariantes exactos** — propiedades que deben cumplirse siempre.
2. **Vectores calculados a mano** — valores verificados fuera del código.
3. **Monotonías y casos límite** — qué pasa en los extremos.
4. **Contraste con una implementación independiente** — el PSR, el DSR y el
   MinTRL se comparan contra `purgedcv`, que el arnés no importa nunca.

Lo que encontró ese contraste está en [`ARNES.md`](ARNES.md). Resumen corto: en
dos días este proyecto encontró cinco fallos en su propio código de
verificación, y cuatro los encontró una comprobación automática.

## Qué NO hay aquí, a propósito

Este es el arnés extraído de un proyecto de investigación privado. **Las
hipótesis, los datos grabados y los resultados concretos no están incluidos**:
lo que se publica es el método, no el resultado. El arnés no los necesita —
`core/` no importa nada fuera de la biblioteca estándar, numpy, pandas y scipy,
y el registro de intentos que se incluye está vacío, como debe empezar.

El historial de git empieza aquí a propósito. Borrar las estrategias en un
commit no las quita del historial anterior, así que ese historial no se
reutiliza.

## Referencias

La metodología no es original: viene del trabajo publicado sobre sobreajuste en
investigación financiera. Lo que aporta este repositorio es una implementación
verificada en cuatro niveles, con las pruebas delante.

- Bailey, D. y López de Prado, M. (2014). *The Deflated Sharpe Ratio*.
- Bailey, D., Borwein, J., López de Prado, M. y Zhu, Q. (2016). *The Probability
  of Backtest Overfitting*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Mesfin, M. (2026). *Structural Limits of OHLCV-Based Intraday Momentum Signals
  in MNQ Futures: A Systematic Falsification Study*.
  [arXiv:2605.04004](https://arxiv.org/abs/2605.04004).

La lista completa, con lo que se tomó de cada uno, está en
[`ARNES.md`](ARNES.md#referencias).

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
