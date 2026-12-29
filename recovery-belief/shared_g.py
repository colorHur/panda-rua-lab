"""Load the archived public 7F controller and 7E simulator. No simulator is created on import."""

import sys
from pathlib import Path

D = Path(__file__).resolve().parent
F = D.parent / "recovery-composer"
BASE = F / "public" if (F / "public").is_dir() else F
sys.path.insert(0, str(BASE))
E = D.parent / "recovery-horizon"
sys.path.insert(1, str(E / "public" if (E / "public").is_dir() else E))
