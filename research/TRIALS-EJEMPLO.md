# Registro de intentos — EJEMPLO

Referencia de formato. **No es el registro real**: el real es
[TRIALS.md](TRIALS.md) y empieza vacío.

Las tres filas ilustran los tres casos que hay que saber anotar:

1. **H-001** — una sola configuración. `sharpe_var` y `sharpes` pueden ir
   vacías: con una variante no hay dispersión interna ni secuencia que estimar.
2. **H-002** — un cribado de 240 variantes **con secuencia**. Aporta el fichero,
   así que el arnés puede estimar sus intentos efectivos.
3. **H-003** — una hipótesis que llegó al CPCV y aun así se descartó. Es la fila
   más valiosa del registro, porque es la que más fácilmente se "olvida" y la
   que más peso tiene en N.

| fecha | id | razon_economica | via | instrumento | periodo | parametros | variantes | sharpe_media | sharpe_var | sharpe_max | sharpes | escalon | resultado | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-02 | H-001 | el desequilibrio del libro en la apertura de cash anticipa la continuacion del primer impulso | B | MNQ | 2021-2025 | umbral=0.6 | 1 | 0.04 |  | 0.04 |  | 2 | t=1.1 neto, no cubre friccion | descartada |
| 2026-11-05 | H-002 | fuerza relativa a 24-96h persiste en perpetuos por flujo de momento | A | 30 perps | 2022-2025 | lookback=24..96 (20) x deciles (12) | 240 | 0.012 | 0.003615 | 0.157228 | sharpes/H-002.csv | 1 | 11 de 240 superan 3x friccion | descartada |
| 2026-11-14 | H-003 | la prima de funding se comprime tras liquidaciones en cascada | A | BTC ETH SOL | 2022-2025 | ventana (6) x umbral (3) | 18 | 0.021 | 0.004337 | 0.131629 | sharpes/H-003.csv | 4 | CPCV: PBO=0.62, DSR=0.41 | descartada |

## Lo que este ejemplo enseña

**El N declarado no es el número de filas.** Con estas tres filas son
1 + 240 + 18 = **259 configuraciones**, no 3. Confundirlo es la forma más fácil
de aprobar la puerta 6 sin mentir en ningún número concreto.

**Y el N efectivo no es el declarado.** Las dos filas con secuencia aportan su
estimación; la primera, al no tener secuencia, cuenta su única variante:

| Fila | Declaradas | Efectivas |
|---|---|---|
| H-001 | 1 | 1 *(sin secuencia: cuenta completa)* |
| H-002 | 240 | **13** |
| H-003 | 18 | **8** |
| **Total** | **259** | **22** |

Pasar de 259 a 22 cambia las dos puertas que deflactan, con la varianza de
Sharpe de este registro (0,003643):

| | N declarado = 259 | N efectivo = 22 |
|---|---|---|
| `SR0` (banco de referencia del DSR) | 0,171950 | **0,117231** |
| Umbral de t de la puerta 1 (Šidák, α = 0,05) | 3,5427 | **2,8298** |

Un 32 % menos de listón en `SR0` y 0,71 menos de t exigido. Esa diferencia es
exactamente lo que separa rechazar un edge real de medirlo bien.

**El orden decide.** Con la misma secuencia de H-002, reordenada al azar, los
intentos efectivos pasan de 13 a **206**. El orden natural de la rejilla es el
que relaja; por eso el método exige que la secuencia sea el orden real de
ejecución y que el fichero esté comprometido en Git **antes** de evaluar. Ver la
sección correspondiente de [TRIALS.md](TRIALS.md).

**Las filas sin secuencia no se castigan ni se premian: se cuentan completas.**
Es la opción exigente, y es a propósito: si la ausencia del fichero relajara las
puertas, bastaría con no escribirlo.
