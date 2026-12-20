"""Hace importable ``core`` sin instalar el paquete.

Permite ejecutar ``pytest`` desde la raíz del repositorio sin un paso previo de
instalación.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
