"""Lector del registro de intentos (``research/TRIALS.md``).

Por qué existe este módulo
--------------------------
El Sharpe deflactado y el umbral deflactado del estadístico t necesitan tres
cosas que no están en los datos de mercado: el **número de configuraciones
probadas**, la **varianza de sus Sharpe** y, si se quiere corregir por la
redundancia de un barrido, la **secuencia ordenada** de esos Sharpe. Sin ellas
no se pueden calcular, y como se pueden "olvidar" los fracasos, es trivial
inflar el resultado sin mentir en ningún número concreto.

De ahí la regla: cada configuración evaluada se registra, incluidas las
descartadas en segundos. Este módulo lee ese registro y **se niega a adivinar**
lo que falte.

Formato
-------
Tabla markdown con esta cabecera exacta:

``| fecha | id | razon_economica | via | instrumento | periodo | parametros |
variantes | sharpe_media | sharpe_var | sharpe_max | sharpes | escalon |
resultado | decision |``

- ``variantes``: cuántas configuraciones se evaluaron en esa fila. Es lo que se
  suma para obtener N.
- ``sharpe_media`` / ``sharpe_var``: media y varianza de los Sharpe **por
  observación** de esas variantes. ``sharpe_var`` puede ir vacía sólo si
  ``variantes == 1`` o si hay fichero lateral.
- ``sharpe_max``: informativo, no entra en ningún cálculo.
- ``sharpes``: ruta de un fichero lateral con la secuencia **ordenada** de
  Sharpes, uno por línea, en el **orden real de ejecución**. Es relativa al
  directorio del propio registro. Déjala vacía si no la tienes.

La asimetría deliberada del dato que falta
------------------------------------------
Cuando hay fichero lateral, el número de intentos **efectivos** se estima de su
autocorrelación y suele ser mucho menor que el declarado, lo que **relaja** las
puertas. Cuando no lo hay, cada fila cuenta sus variantes **completas**, que es
la opción exigente.

Esa dirección es a propósito: si la ausencia del fichero fuese indulgente,
bastaría con no escribirlo para aprobar más fácil. El dato que falta nunca puede
favorecer a quien mira el resultado.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import InsufficientTrialDataError, RegistryFormatError
from .metrics import effective_n_trials

EXPECTED_COLUMNS: tuple[str, ...] = (
    "fecha",
    "id",
    "razon_economica",
    "via",
    "instrumento",
    "periodo",
    "parametros",
    "variantes",
    "sharpe_media",
    "sharpe_var",
    "sharpe_max",
    "sharpes",
    "escalon",
    "resultado",
    "decision",
)


@dataclass(frozen=True)
class Trial:
    """Una fila del registro: una o varias configuraciones evaluadas juntas."""

    fecha: str
    id: str
    razon_economica: str
    via: str
    instrumento: str
    periodo: str
    parametros: str
    variantes: int
    sharpe_media: float | None
    sharpe_var: float | None
    sharpe_max: float | None
    escalon: str
    resultado: str
    decision: str
    linea: int = 0
    #: Celda ``sharpes`` tal como está escrita, para poder citarla en errores.
    sharpes_ref: str = ""
    #: Secuencia ordenada cargada del fichero lateral, si lo hay.
    sharpes: tuple[float, ...] | None = field(default=None)

    @property
    def tiene_secuencia(self) -> bool:
        return self.sharpes is not None

    @property
    def efectivos(self) -> int:
        """Intentos efectivos de **esta** fila.

        Con secuencia, se estiman de su autocorrelación. Sin secuencia, se
        cuentan todas las variantes: la opción exigente.
        """
        if self.sharpes is None:
            return self.variantes
        return effective_n_trials(np.asarray(self.sharpes, dtype=float))

    @property
    def media_real(self) -> float | None:
        """Media de la secuencia si la hay; si no, la declarada."""
        if self.sharpes is not None:
            return float(np.mean(self.sharpes))
        return self.sharpe_media

    @property
    def varianza_real(self) -> float | None:
        """Varianza de la secuencia si la hay; si no, la declarada."""
        if self.sharpes is not None:
            if len(self.sharpes) < 2:
                return 0.0
            return float(np.var(self.sharpes, ddof=1))
        return self.sharpe_var


def _parse_float(raw: str) -> float | None:
    text = raw.strip()
    if text in ("", "-", "—", "n/a", "N/A", "null", "None"):
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError as exc:
        raise RegistryFormatError(f"no se puede leer como número: {raw!r}") from exc


def _parse_int(raw: str, *, line: int) -> int:
    text = raw.strip()
    try:
        value = int(text)
    except ValueError as exc:
        raise RegistryFormatError(
            f"línea {line}: 'variantes' debe ser un entero, llegó {raw!r}"
        ) from exc
    if value < 1:
        raise RegistryFormatError(f"línea {line}: 'variantes' debe ser >= 1, llegó {value}")
    return value


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return all(set(cell) <= set("-: ") and cell for cell in cells)


def _split_tables(texto: str) -> list[list[tuple[int, list[str]]]]:
    """Parte el texto en tablas markdown: bloques contiguos de líneas con ``|``.

    Devuelve, por tabla, la lista de ``(número de línea, celdas)``. Una línea
    que no empieza por ``|`` cierra la tabla en curso, que es la semántica de
    markdown.
    """
    tablas: list[list[tuple[int, list[str]]]] = []
    actual: list[tuple[int, list[str]]] = []
    for numero, linea in enumerate(texto.splitlines(), 1):
        if linea.strip().startswith("|"):
            actual.append((numero, _split_row(linea)))
        elif actual:
            tablas.append(actual)
            actual = []
    if actual:
        tablas.append(actual)
    return tablas


def load_sharpe_sequence(path: str | Path) -> tuple[float, ...]:
    """Carga una secuencia de Sharpes de un fichero lateral.

    Un valor por línea, o varios separados por comas. Se ignoran las líneas en
    blanco y las que empiezan por ``#``, para poder dejar escrito en el propio
    fichero de dónde salió la secuencia y en qué orden.
    """
    path = Path(path)
    if not path.exists():
        raise RegistryFormatError(f"no existe el fichero de secuencia {path}")
    valores: list[float] = []
    for numero, linea in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        texto = linea.strip()
        if not texto or texto.startswith("#"):
            continue
        for trozo in texto.split(","):
            trozo = trozo.strip()
            if not trozo:
                continue
            try:
                valores.append(float(trozo))
            except ValueError as exc:
                raise RegistryFormatError(
                    f"{path}, línea {numero}: no se puede leer como número: {trozo!r}"
                ) from exc
    if not valores:
        raise RegistryFormatError(f"{path}: no contiene ningún valor")
    return tuple(valores)


class TrialRegistry:
    """Registro de intentos cargado en memoria."""

    def __init__(self, trials: list[Trial], *, source: str = "<memoria>") -> None:
        self.trials = trials
        self.source = source

    # -- carga ------------------------------------------------------------

    @classmethod
    def from_markdown(cls, path: str | Path) -> "TrialRegistry":
        path = Path(path)
        if not path.exists():
            raise RegistryFormatError(
                f"no existe el registro de intentos en {path}. Sin registro no hay "
                f"DSR ni umbral deflactado, y sin ellos no se pasan las puertas 1 y 6."
            )
        base = path.parent

        # Un fichero de registro es también documentación, y la documentación
        # lleva tablas explicativas. Así que no se lee "la primera tabla" sino
        # la que tiene LA CABECERA correcta, y las demás se ignoran.
        tablas = _split_tables(path.read_text(encoding="utf-8"))
        candidatas = [
            t for t in tablas if tuple(c.lower() for c in t[0][1]) == EXPECTED_COLUMNS
        ]
        if not candidatas:
            if not tablas:
                raise RegistryFormatError(
                    f"{path}: no se ha encontrado ninguna tabla markdown"
                )
            vistas = "\n".join(
                f"    línea {t[0][0]}: {' | '.join(t[0][1])}" for t in tablas
            )
            raise RegistryFormatError(
                f"{path}: ninguna tabla tiene la cabecera del registro.\n"
                f"  esperada:\n    {' | '.join(EXPECTED_COLUMNS)}\n"
                f"  cabeceras encontradas:\n{vistas}\n"
                f"Si has renombrado una columna, actualiza EXPECTED_COLUMNS en "
                f"lugar de dejar que el lector encaje las columnas mal."
            )
        if len(candidatas) > 1:
            lineas = ", ".join(str(t[0][0]) for t in candidatas)
            raise RegistryFormatError(
                f"{path}: hay {len(candidatas)} tablas con la cabecera del registro "
                f"(líneas {lineas}). Déjalo en una sola: con dos, cuál es el "
                f"registro depende del orden de lectura."
            )

        tabla = candidatas[0]
        trials: list[Trial] = []

        for number, cells in tabla[1:]:
            if _is_separator(cells):
                continue
            if len(cells) != len(EXPECTED_COLUMNS):
                raise RegistryFormatError(
                    f"{path}: la línea {number} tiene {len(cells)} columnas y se "
                    f"esperaban {len(EXPECTED_COLUMNS)}"
                )

            variantes = _parse_int(cells[7], line=number)
            sharpe_var = _parse_float(cells[9])
            sharpes_ref = cells[11]

            secuencia: tuple[float, ...] | None = None
            if sharpes_ref:
                secuencia = load_sharpe_sequence(base / sharpes_ref)
                if len(secuencia) != variantes:
                    raise RegistryFormatError(
                        f"{path}, línea {number} (id={cells[1]!r}): la secuencia "
                        f"{sharpes_ref!r} tiene {len(secuencia)} valores pero la fila "
                        f"declara {variantes} variantes. El registro es incoherente "
                        f"consigo mismo: uno de los dos está mal."
                    )

            if variantes > 1 and sharpe_var is None and secuencia is None:
                raise InsufficientTrialDataError(
                    f"{path}, línea {number} (id={cells[1]!r}): declara "
                    f"{variantes} variantes pero no da 'sharpe_var' ni fichero de "
                    f"secuencia en 'sharpes'.\n"
                    f"Ignorar la varianza interna de un cribado la INFRAVALORA, lo "
                    f"que baja SR0 y sube el DSR: el error va justo en la dirección "
                    f"que conviene al que mira el resultado. Anota la varianza, "
                    f"aporta la secuencia, o declara las variantes en filas "
                    f"separadas."
                )

            trials.append(
                Trial(
                    fecha=cells[0],
                    id=cells[1],
                    razon_economica=cells[2],
                    via=cells[3],
                    instrumento=cells[4],
                    periodo=cells[5],
                    parametros=cells[6],
                    variantes=variantes,
                    sharpe_media=_parse_float(cells[8]),
                    sharpe_var=sharpe_var,
                    sharpe_max=_parse_float(cells[10]),
                    escalon=cells[12],
                    resultado=cells[13],
                    decision=cells[14],
                    linea=number,
                    sharpes_ref=sharpes_ref,
                    sharpes=secuencia,
                )
            )

        return cls(trials, source=str(path))

    # -- agregados --------------------------------------------------------

    @property
    def n_trials(self) -> int:
        """N declarado: **suma de variantes**, no número de filas."""
        return sum(t.variantes for t in self.trials)

    @property
    def n_effective_trials(self) -> int:
        """N efectivo: intentos independientes estimados.

        Las filas con secuencia aportan su estimación; las que no, sus variantes
        completas. Las filas son búsquedas distintas, hechas en momentos
        distintos, así que sumar sus efectivos es lo correcto.
        """
        return sum(t.efectivos for t in self.trials)

    @property
    def n_rows(self) -> int:
        return len(self.trials)

    @property
    def rows_with_sequence(self) -> int:
        return sum(1 for t in self.trials if t.tiene_secuencia)

    @property
    def effective_reduction(self) -> float:
        """Fracción ``n_efectivo / n_declarado``. 1,0 si no hay ninguna secuencia."""
        declarado = self.n_trials
        if declarado == 0:
            return 1.0
        return self.n_effective_trials / declarado

    def sharpe_variance(self) -> float:
        """Varianza de los Sharpe entre **todas** las configuraciones probadas.

        Descomposición estándar de la varianza total, combinando la varianza
        dentro de cada fila con la varianza entre filas:

        .. code::

            V = [ sum (n_i - 1) * v_i  +  sum n_i * (m_i - M)^2 ] / (N - 1)

        con ``M`` la media global ponderada por variantes. Cuando una fila tiene
        fichero de secuencia, ``m_i`` y ``v_i`` se calculan **de la secuencia**:
        los valores declarados en la tabla son un resumen legible, y el fichero
        es la fuente de verdad.
        """
        usable = [t for t in self.trials if t.media_real is not None]
        if not usable:
            raise InsufficientTrialDataError(
                f"{self.source}: ninguna fila tiene 'sharpe_media' ni secuencia. "
                f"El DSR no se puede calcular y el arnés no va a suponer un valor."
            )

        total_n = sum(t.variantes for t in usable)
        if total_n < 2:
            raise InsufficientTrialDataError(
                f"{self.source}: sólo hay {total_n} configuración con Sharpe "
                f"registrado. La varianza entre intentos no está definida."
            )

        grand_mean = sum(t.variantes * t.media_real for t in usable) / total_n
        within = sum((t.variantes - 1) * (t.varianza_real or 0.0) for t in usable)
        between = sum(t.variantes * (t.media_real - grand_mean) ** 2 for t in usable)
        variance = (within + between) / (total_n - 1)
        if variance < 0.0:
            raise RegistryFormatError(
                f"{self.source}: varianza negativa ({variance:.6g}); revisa los "
                f"valores de 'sharpe_var'"
            )
        return float(variance)

    def find(self, substring: str) -> list[Trial]:
        """Filas cuyo id, razón, parámetros o instrumento contienen ``substring``.

        Se usa **antes** de pre-registrar una hipótesis nueva, para no volver a
        medir con otro nombre algo que ya se midió. Es un paso del
        procedimiento, no una buena intención.
        """
        needle = substring.lower()
        return [
            t
            for t in self.trials
            if needle in t.id.lower()
            or needle in t.razon_economica.lower()
            or needle in t.parametros.lower()
            or needle in t.instrumento.lower()
        ]

    def summary(self) -> str:
        """Resumen legible del registro."""
        if not self.trials:
            return f"{self.source}: registro vacío"
        by_stage: dict[str, int] = {}
        for t in self.trials:
            by_stage[t.escalon] = by_stage.get(t.escalon, 0) + t.variantes
        stages = ", ".join(f"{k}={v}" for k, v in sorted(by_stage.items()))
        try:
            variance = f"{self.sharpe_variance():.6f}"
        except InsufficientTrialDataError:
            variance = "no calculable"
        lineas = [
            f"{self.source}",
            f"  filas                      : {self.n_rows} "
            f"({self.rows_with_sequence} con secuencia)",
            f"  configuraciones declaradas : {self.n_trials}",
            f"  configuraciones efectivas  : {self.n_effective_trials} "
            f"({self.effective_reduction:.1%} del declarado)",
            f"  por escalón                : {stages}",
            f"  varianza de Sharpe         : {variance}",
            f"  rango de fechas            : {self.trials[0].fecha} .. {self.trials[-1].fecha}",
        ]
        sin_secuencia = self.n_rows - self.rows_with_sequence
        if sin_secuencia:
            lineas.append(
                f"  AVISO: {sin_secuencia} fila(s) sin secuencia cuentan todas sus "
                f"variantes (opción exigente)"
            )
        return "\n".join(lineas)
