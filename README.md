# meridiano-arnes

[![tests](https://github.com/PEDROVC9/meridiano-arnes/actions/workflows/tests.yml/badge.svg)](https://github.com/PEDROVC9/meridiano-arnes/actions/workflows/tests.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![tests: 403](https://img.shields.io/badge/tests-403-success)](tests/)

**Six acceptance gates for algorithmic trading strategies, each with the tests
that prove it measures what it claims to.**

The goal is not to find a profitable strategy. It is to build the apparatus
that stops you believing in one that is not. The whole path is in
[`examples/validar_hipotesis.py`](examples/validar_hipotesis.py), which plants a
weak signal in synthetic data and puts it through the entire harness. **The
expected outcome is REJECTED**, and that is exactly the point: a harness that
passes a signal the size of the friction is worth nothing.

> The code and the long-form documentation are in Spanish. The API is small and
> the module names are English, so the structure below reads either way.

## The six gates

Five come from a systematic falsification study on MNQ futures by Mesfin
([arXiv:2605.04004](https://arxiv.org/abs/2605.04004)). They are adopted because
they are public, explicit, and because they let their own author **reject all
fourteen of his own hypotheses**, which is the only evidence that a criterion
has teeth. The sixth corrects for multiple selection, and it is the one that
forces you to keep a record of attempts.

| # | Gate | Criterion |
|---|---|---|
| 1 | Deflated net significance | `t >= max(2.0, Šidák threshold for N)` |
| 2 | Enough sample | >= 30 trades per fold |
| 3 | Clears the friction | positive net result after **measured** friction |
| 4 | Stable over time | same direction in every calendar year |
| 5 | Not luck | `p < 0.001` under block permutation |
| 6 | Deflated by the attempts | `DSR >= 0.95` with the real N |

The design rule that imposes the most discipline: **a gate that cannot be
evaluated does NOT pass.** It is not skipped, not left blank, not carried
forward "for later" — it appears in the report as failed, with the reason.
Without this, practice drifts on its own towards evaluating only the
comfortable gates.

## In thirty seconds

```python
from core.validation import evaluate_gates
from core.validation.gates import Friction
from core.validation.trials import TrialRegistry

friccion = Friction(
    value=2.0,
    measured_on="2026-11-30",
    method="average spread + commission on real fills",
    instrument="MNQ",
)

veredicto = evaluate_gates(
    folds=pliegues,                                       # OUT-of-sample results
    friction=friccion,
    registry=TrialRegistry.from_markdown("research/TRIALS.md"),
    permutation=resultado_permutacion,                    # missing: gate 5 fails
)

print(veredicto)   # all six gates, each with its reason
```

`Friction` does not accept a bare number: it demands the date and the method of
measurement, because a friction that was inherited, assumed or copied off a
forum invalidates gates 1, 3 and 6 at once, and does so without a single
symptom.

## Layout

| Where | What |
|---|---|
| [`core/validation/splitters.py`](core/validation/splitters.py) | Purged cross-validation with embargo, and combinatorial purged CV |
| [`core/validation/significance.py`](core/validation/significance.py) | PBO via CSCV, block permutation, median holding length |
| [`core/validation/metrics.py`](core/validation/metrics.py) | Deflated Sharpe (DSR), deflated t with Šidák threshold, MinTRL, expected maximum under the null |
| [`core/validation/gates.py`](core/validation/gates.py) | The verdict: the six gates, in order |
| [`core/validation/trials.py`](core/validation/trials.py) | Reader for the attempt registry, and the estimate of **effective** attempts |
| [`core/validation/noise.py`](core/validation/noise.py) | Noise floor: what result comes out with no signal at all |
| [`core/propfirm/`](core/propfirm/) | Simulator for a prop firm's rulebook: trailing drawdown makes the outcome path-dependent, so the mean and the Sharpe are the wrong metrics |
| [`examples/`](examples/) | Two runnable walkthroughs, end to end |
| [`tests/`](tests/) | 403 tests: invariants, hand-computed vectors, edge cases and an external cross-check |
| [`ARNES.md`](ARNES.md) | How every calculation is verified, and what that verification found |
| [`METODO-Y-VALIDACION.md`](METODO-Y-VALIDACION.md) | The full standard of proof, gate by gate |

## The idea that moves the numbers most

The Deflated Sharpe Ratio depends on **how many times you have looked**, and
that number is almost never the one you think. Three rows in the attempt
registry can mean 259 configurations were tried, not 3. And those 259 declared
can be worth 22 **effective** ones, because the variants of a single sweep are
correlated with each other.

With the Sharpe variance of that registry, going from N=259 to N=22 moves the
DSR benchmark from 0.1720 to 0.1172, and gate 1's t threshold from 3.5427 to
2.8298. The full arithmetic, with the three cases you need to know how to
record, is in
[`research/TRIALS-EJEMPLO.md`](research/TRIALS-EJEMPLO.md).

Confusing those two numbers is the easiest way to pass a gate without lying
about any single figure. That is why the registry is written **before**
measuring, and why it is version-controlled.

## Getting started

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
git config core.hooksPath .githooks
.venv/Scripts/python.exe tools/comprobar.py
```

On Linux and macOS, `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

The third line is not optional: `core.hooksPath` lives in `.git/config`, which
is not version-controlled, so after a clone the pre-commit hook is inactive
without saying so. Check it with `git config core.hooksPath`.

One single definition of "green", in
[`tools/comprobar.py`](tools/comprobar.py), run by all three routes — by hand,
by the hook and by continuous integration — so that they cannot disagree. The
hook [blocks the commit](.githooks/pre-commit) if the tests fail, and before
that it stops credentials or raw data entering the history: a committed secret
is not fixed by deleting it in the next commit.

The tests run on Windows and on Linux deliberately. The harness does
floating-point arithmetic with numpy and scipy, and the two platforms do not
always agree on the last bit: an invariant checked on only one of them is not
checked.

## How it is verified

Four levels, because a harness you trust without checking is the same mistake
it exists to measure:

1. **Exact invariants** — properties that must always hold.
2. **Hand-computed vectors** — values verified outside the code.
3. **Monotonicity and edge cases** — what happens at the extremes.
4. **Cross-check against an independent implementation** — PSR, DSR and MinTRL
   are compared against `purgedcv`, which the harness never imports.

What that cross-check found is in [`ARNES.md`](ARNES.md). Short version: in two
days this project found five faults in its own verification code, and four of
them were found by an automated check.

## What is deliberately NOT here

This is the harness extracted from a private research project. **The
hypotheses, the recorded data and the concrete results are not included**: what
is published is the method, not the result. The harness does not need them —
`core/` imports nothing outside the standard library, numpy, pandas and scipy,
and the attempt registry that ships with it is empty, as it should start.

The git history begins here on purpose. Deleting the strategies in one commit
does not remove them from the history before it, so that history is not reused.

## References

The methodology is not original: it comes from published work on overfitting in
financial research. What this repository adds is an implementation verified at
four levels, with the tests in front of you.

- Bailey, D. and López de Prado, M. (2014). *The Deflated Sharpe Ratio*.
- Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2016). *The
  Probability of Backtest Overfitting*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Mesfin, M. (2026). *Structural Limits of OHLCV-Based Intraday Momentum Signals
  in MNQ Futures: A Systematic Falsification Study*.
  [arXiv:2605.04004](https://arxiv.org/abs/2605.04004).

The full list, with what was taken from each, is in
[`ARNES.md`](ARNES.md#referencias).

## Licence

MIT. See [`LICENSE`](LICENSE).
