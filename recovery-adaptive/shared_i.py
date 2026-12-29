"""Read-only imports of the 7H and 7G controllers."""

from pathlib import Path
import sys

D = Path(__file__).resolve().parent
H = D.parent / "recovery-calibration"
G = D.parent / "recovery-belief"
sys.path.insert(0, str(H))
import shared_h  # noqa: F401
