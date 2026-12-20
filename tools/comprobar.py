"""Una sola definición de "verde". La ejecutan el gancho, Actions y tú.

Por qué un único punto de entrada
---------------------------------
Si el gancho de pre-commit comprueba una cosa y la integración continua otra,
hay dos definiciones de "está bien" y tarde o temprano discrepan. Entonces la
que discrepa a favor se usa como excusa. Aquí sólo hay una.

Qué comprueba, y por qué cada cosa
----------------------------------
1. **Las pruebas.** Todas, siempre. Tardan unos segundos; no hay razón para
   elegir un subconjunto y acabar confiando en el que no se ejecutó.
2. **Que todo .py compile.** Las pruebas importan casi todo, pero no todo: un
   error de sintaxis en un fichero que nadie importa no aparece hasta el día que
   se ejecuta, que suele ser el peor.

Lo que NO comprueba, y es deliberado: nada que necesite red ni datos grabados.
Una comprobación que falla porque un venue está caído no dice nada sobre el
código, y una que necesita datos locales no se puede ejecutar en Actions.
Verificar los datos es otra cosa y tiene su herramienta:
``python tools/verificar_datos.py``.

Uso
---
::

    python tools/comprobar.py
    python tools/comprobar.py --rapido     # sólo compilar, sin pruebas

Devuelve 0 si todo está verde y 1 si algo falla, con la salida del que falló.
"""

from __future__ import annotations

import argparse
import compileall
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETAS = ("core", "tools", "tests", "examples")


def compilar() -> bool:
    """Todo .py del proyecto, incluidos los que ninguna prueba importa."""
    ok = True
    for nombre in CARPETAS:
        carpeta = RAIZ / nombre
        if not carpeta.is_dir():
            continue
        if not compileall.compile_dir(str(carpeta), quiet=1, force=True):
            ok = False
    for suelto in RAIZ.glob("*.py"):
        if not compileall.compile_file(str(suelto), quiet=1, force=True):
            ok = False
    return ok


def pruebas() -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header"],
        cwd=str(RAIZ), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return r.returncode == 0, (r.stdout or "") + (r.stderr or "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rapido", action="store_true",
                    help="sólo compilar, sin ejecutar las pruebas")
    args = ap.parse_args(argv)

    print("comprobando que todo .py compila...", end=" ", flush=True)
    if not compilar():
        print("FALLA")
        print()
        print("Hay ficheros que no compilan. Las líneas de arriba dicen cuáles.")
        return 1
    print("bien")

    if args.rapido:
        print()
        print("Sólo compilación (--rapido). Las pruebas NO se han ejecutado,")
        print("así que esto no autoriza a creerse ningún número.")
        return 0

    print("ejecutando las pruebas...", end=" ", flush=True)
    bien, salida = pruebas()
    if not bien:
        print("FALLAN")
        print()
        print(salida.rstrip())
        print()
        print("Un número que sale de un árbol con pruebas en rojo no es una")
        print("medición: es una coincidencia. Arregla esto antes de seguir.")
        return 1

    ultima = [l for l in salida.splitlines() if l.strip()]
    print("bien" + (f"  ({ultima[-1].strip()})" if ultima else ""))
    print()
    print("Verde.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
