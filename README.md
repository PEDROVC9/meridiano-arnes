# Arnés de validación

Seis puertas de aceptación para estrategias de trading algorítmico, con las
pruebas que demuestran que cada una mide lo que dice medir.

El propósito no es encontrar una estrategia rentable: es construir el aparato
que impide creerse una que no lo es. El recorrido completo está en
[`examples/validar_hipotesis.py`](examples/validar_hipotesis.py), que planta una
señal débil en datos sintéticos y la pasa por el arnés entero. **El resultado
esperado es RECHAZADA**, y ese es justamente el punto: un arnés que aprueba una
señal del orden de la fricción no sirve para nada.

## Qué hay

| Dónde | Qué |
|---|---|
| [`core/validation/splitters.py`](core/validation/splitters.py) | Validación cruzada purgada con embargo y CPCV combinatoria |
| [`core/validation/significance.py`](core/validation/significance.py) | PBO por CSCV, permutación por bloques, longitud mediana de permanencia |
| [`core/validation/metrics.py`](core/validation/metrics.py) | Sharpe deflactado (DSR), t deflactado con umbral de Šidák, MinTRL, máximo esperado bajo la nula |
| [`core/validation/gates.py`](core/validation/gates.py) | El veredicto: las seis puertas, en orden |
| [`core/validation/trials.py`](core/validation/trials.py) | Lector del registro de intentos, y la estimación de intentos **efectivos** |
| [`core/propfirm/`](core/propfirm/) | Simulador del reglamento de una firma de fondeo: el drawdown trailing hace el resultado dependiente del camino, así que la media y el Sharpe son las métricas equivocadas |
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

## Referencias

La metodología no es original: viene del trabajo publicado sobre sobreajuste en
investigación financiera (CPCV, PBO, DSR y la deflactación por número de
intentos). Lo que aporta este repositorio es una implementación verificada en
cuatro niveles, con las pruebas delante.
