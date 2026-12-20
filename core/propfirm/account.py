"""Máquina de estados del reglamento, día a día.

Es la pieza con más riesgo de todo el proyecto, porque un error aquí no se nota:
produce una probabilidad de incumplimiento plausible y equivocada, y sobre ella
se decide si se compra una evaluación.

Las tres asimetrías que la gobiernan
------------------------------------
1. **Tocar el suelo termina la fase.** No es una pérdida más dentro de una
   media: es un absorbente. Por eso el resultado hay que simularlo como camino
   y no resumirlo en una esperanza.
2. **El suelo sube y no baja.** Cada nuevo máximo lo levanta; ningún retroceso
   lo devuelve. Y un cobro reduce el saldo **sin** bajar el suelo, así que
   retirar consume colchón.
3. **Un día demasiado bueno puede inhabilitarte para cobrar.** La regla de
   consistencia mira la concentración del beneficio, así que el bot necesita
   una regla de *dejar de ganar*: el parámetro ``daily_profit_cap``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .day import DayOutcome
from .errors import AccountError
from .rules import PhaseRules

_TOL = 1e-9


class Status(str, Enum):
    """Estado de la cuenta."""

    ACTIVA = "activa"
    SUPERADA = "superada"
    INCUMPLIDA = "incumplida"


class Breach(str, Enum):
    """Motivo del incumplimiento."""

    LIMITE_DIARIO = "limite_perdida_diaria"
    TRAILING_INTRADIA = "trailing_intradia"
    TRAILING_CIERRE = "trailing_cierre"


@dataclass(frozen=True)
class DayRecord:
    """Lo que pasó en un día. Sólo se guarda si ``track_history=True``."""

    index: int
    opening_balance: float
    net: float
    high: float
    low: float
    closing_balance: float
    floor: float
    status: Status
    event: str
    payout: float = 0.0


@dataclass
class Account:
    """Una cuenta sujeta a las reglas de **una** fase.

    Parameters
    ----------
    rules:
        Reglas de la fase.
    daily_profit_cap:
        Tope de beneficio diario que aplica **el bot**, no la firma: al
        alcanzarlo deja de operar ese día. Es la palanca para cumplir la regla
        de consistencia, y sin ella un día excelente destruye la elegibilidad
        para cobrar.
    track_history:
        Guarda un :class:`DayRecord` por día. Útil para inspeccionar un camino
        concreto; desactivado por defecto porque en un Monte Carlo de 10.000
        caminos sólo gasta memoria.
    """

    rules: PhaseRules
    daily_profit_cap: float | None = None
    track_history: bool = False

    balance: float = field(init=False)
    floor: float = field(init=False)
    status: Status = field(init=False, default=Status.ACTIVA)
    breach_reason: Breach | None = field(init=False, default=None)

    days_elapsed: int = field(init=False, default=0)
    trading_days: int = field(init=False, default=0)
    qualifying_days: int = field(init=False, default=0)
    days_since_last_payout: int = field(init=False, default=0)

    payouts: int = field(init=False, default=0)
    withdrawn_gross: float = field(init=False, default=0.0)
    day_of_first_payout: int | None = field(init=False, default=None)
    day_of_pass: int | None = field(init=False, default=None)

    window_start_balance: float = field(init=False)
    window_withdrawn: float = field(init=False, default=0.0)
    window_best_day: float = field(init=False, default=0.0)

    history: list[DayRecord] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.daily_profit_cap is not None and self.daily_profit_cap <= 0:
            raise AccountError(
                f"daily_profit_cap debe ser positivo o None, llegó "
                f"{self.daily_profit_cap}"
            )
        self.balance = self.rules.account_size
        self.floor = self.rules.initial_floor
        self.window_start_balance = self.rules.account_size

    # -- lecturas ---------------------------------------------------------

    @property
    def profit(self) -> float:
        """Beneficio actual en la cuenta, sin contar lo ya retirado."""
        return self.balance - self.rules.account_size

    @property
    def gross_profit(self) -> float:
        """Beneficio generado, incluyendo lo retirado."""
        return self.profit + self.withdrawn_gross

    @property
    def buffer_to_floor(self) -> float:
        """Distancia del saldo al suelo. Es el colchón real que te queda."""
        return self.balance - self.floor

    @property
    def is_active(self) -> bool:
        return self.status is Status.ACTIVA

    @property
    def window_gross_profit(self) -> float:
        """Beneficio bruto de la ventana de consistencia."""
        return (self.balance - self.window_start_balance) + self.window_withdrawn

    def consistency_ok(self) -> bool:
        """¿Cumple la regla de consistencia ahora mismo?"""
        pct = self.rules.consistency_pct
        if pct is None:
            return True
        bruto = self.window_gross_profit
        if bruto <= 0.0:
            return False
        return self.window_best_day <= pct * bruto + _TOL

    # -- avance -----------------------------------------------------------

    def process_day(self, day: DayOutcome) -> DayRecord:
        """Procesa un día y devuelve su registro.

        El orden de comprobaciones reproduce el de la plataforma de la firma:
        primero el límite de pérdida diaria, luego el trailing, y sólo después
        el cierre, el objetivo y el posible cobro.
        """
        if not self.is_active:
            raise AccountError(
                f"la cuenta está {self.status.value} y no puede seguir operando"
            )

        r = self.rules
        apertura = self.balance
        net, high, low = self._apply_profit_cap(day)

        self.days_elapsed += 1
        if day.n_trades > 0:
            self.trading_days += 1

        # 1) Límite de pérdida diaria, medido desde el saldo de apertura.
        if r.daily_loss_limit is not None and low <= -r.daily_loss_limit + _TOL:
            return self._finish_breach(
                Breach.LIMITE_DIARIO, apertura, net, high, low, apertura + low
            )

        # 2) Trailing drawdown.
        if r.trailing_mode == "intraday":
            if r.intraday_order == "worst":
                # Se supone que el máximo llegó antes del mínimo: el suelo ya
                # había subido cuando llegó la caída. Cota SUPERIOR de P(incumplir).
                suelo_tras_maximo = self._trailed(apertura + high)
                if apertura + low <= suelo_tras_maximo + _TOL:
                    self.floor = suelo_tras_maximo
                    return self._finish_breach(
                        Breach.TRAILING_INTRADIA, apertura, net, high, low, apertura + low
                    )
                self.floor = suelo_tras_maximo
            else:
                # El mínimo llegó antes: el suelo todavía no había subido.
                if apertura + low <= self.floor + _TOL:
                    return self._finish_breach(
                        Breach.TRAILING_INTRADIA, apertura, net, high, low, apertura + low
                    )
                self.floor = self._trailed(apertura + high)
        elif r.eod_breach_on_intraday_low and apertura + low <= self.floor + _TOL:
            # Con trailing al cierre el suelo no sube durante el día, pero sigue
            # estando ahí y el mínimo intradía lo puede tocar.
            return self._finish_breach(
                Breach.TRAILING_CIERRE, apertura, net, high, low, apertura + low
            )

        # 3) Cierre del día.
        self.balance = apertura + net

        # Un día puede devolver desde su máximo más que el drawdown completo:
        # con orden "best" el suelo se levantó con el máximo y el cierre queda
        # por debajo. Esta comprobación es la que recoge ese caso.
        if self.balance <= self.floor + _TOL:
            return self._finish_breach(
                Breach.TRAILING_CIERRE, apertura, net, high, low, self.balance
            )

        self.floor = self._trailed(self.balance)

        # 4) Estadísticas del día.
        if net > self.window_best_day:
            self.window_best_day = net
        if day.n_trades > 0 and net >= r.min_day_profit_to_count - _TOL:
            self.qualifying_days += 1

        self.days_since_last_payout += 1
        evento = "normal"
        cobro = 0.0

        # 5) Objetivo de la fase, o cobro si es la fase financiada.
        objetivo = r.target_balance
        if objetivo is not None:
            if (
                self.balance >= objetivo - _TOL
                and self.qualifying_days >= r.min_trading_days
                and self.consistency_ok()
            ):
                self.status = Status.SUPERADA
                self.day_of_pass = self.days_elapsed
                evento = "superada"
        else:
            cobro = self._try_payout()
            if cobro > 0.0:
                evento = "cobro"

        return self._record(apertura, net, high, low, evento, cobro)

    def run(self, days: list[DayOutcome]) -> None:
        """Procesa días hasta agotarlos o hasta que la cuenta deje de estar activa."""
        for day in days:
            if not self.is_active:
                return
            self.process_day(day)

    # -- internos ---------------------------------------------------------

    def _apply_profit_cap(self, day: DayOutcome) -> tuple[float, float, float]:
        """Aplica el tope de beneficio diario del bot.

        Al alcanzar el tope el bot deja de operar, así que ni el cierre ni el
        máximo del día pueden superarlo. El mínimo no se toca: la caída pudo
        ocurrir antes de llegar al tope.
        """
        cap = self.daily_profit_cap
        if cap is None or day.net <= cap:
            return day.net, day.high, day.low
        return cap, min(day.high, cap) if day.high > cap else day.high, day.low

    def _trailed(self, level: float) -> float:
        """Nuevo suelo tras alcanzar ``level``. Nunca baja; se congela si procede."""
        nuevo = max(self.floor, level - self.rules.trailing_drawdown)
        if self.rules.floor_freeze_level is not None:
            nuevo = min(nuevo, self.rules.floor_freeze_level)
        return nuevo

    def _try_payout(self) -> float:
        """Intenta cobrar. Devuelve el importe bruto retirado de la cuenta."""
        r = self.rules
        if self.days_since_last_payout < r.payout_cadence_days:
            return 0.0
        if self.days_elapsed < r.payout_min_days_in_phase:
            return 0.0
        if self.qualifying_days < r.min_trading_days:
            return 0.0
        if self.profit < r.payout_min_profit - _TOL:
            return 0.0
        if not self.consistency_ok():
            return 0.0

        retirable = self.profit - r.payout_retain_buffer
        if retirable <= _TOL:
            return 0.0
        solicitado = (
            retirable
            if r.payout_cap_per_request is None
            else min(retirable, r.payout_cap_per_request)
        )
        if solicitado <= _TOL:
            return 0.0

        # El saldo baja; el suelo NO. Retirar consume colchón, y es una de las
        # asimetrías que más sorprenden al operar esto por primera vez.
        self.balance -= solicitado
        self.withdrawn_gross += solicitado
        self.window_withdrawn += solicitado
        self.payouts += 1
        self.days_since_last_payout = 0
        if self.day_of_first_payout is None:
            self.day_of_first_payout = self.days_elapsed

        if r.consistency_window == "since_last_payout":
            self.window_start_balance = self.balance
            self.window_withdrawn = 0.0
            self.window_best_day = 0.0

        return solicitado

    def _finish_breach(
        self,
        motivo: Breach,
        apertura: float,
        net: float,
        high: float,
        low: float,
        saldo_final: float,
    ) -> DayRecord:
        self.balance = saldo_final
        self.status = Status.INCUMPLIDA
        self.breach_reason = motivo
        return self._record(apertura, net, high, low, motivo.value, 0.0)

    def _record(
        self,
        apertura: float,
        net: float,
        high: float,
        low: float,
        evento: str,
        cobro: float,
    ) -> DayRecord:
        record = DayRecord(
            index=self.days_elapsed,
            opening_balance=apertura,
            net=net,
            high=high,
            low=low,
            closing_balance=self.balance,
            floor=self.floor,
            status=self.status,
            event=evento,
            payout=cobro,
        )
        if self.track_history:
            self.history.append(record)
        return record

    # -- presentación -----------------------------------------------------

    def summary(self) -> str:
        return "\n".join(
            [
                f"  estado                      : {self.status.value}"
                + (f" ({self.breach_reason.value})" if self.breach_reason else ""),
                f"  días transcurridos          : {self.days_elapsed}",
                f"  días con operaciones        : {self.trading_days} "
                f"(válidos: {self.qualifying_days})",
                f"  saldo                       : {self.balance:,.2f}",
                f"  suelo                       : {self.floor:,.2f}",
                f"  colchón                     : {self.buffer_to_floor:,.2f}",
                f"  beneficio bruto generado    : {self.gross_profit:,.2f}",
                f"  cobros                      : {self.payouts} "
                f"({self.withdrawn_gross:,.2f} retirados)",
                f"  mejor día de la ventana     : {self.window_best_day:,.2f}",
                f"  consistencia                : "
                + ("cumple" if self.consistency_ok() else "NO cumple"),
            ]
        )
