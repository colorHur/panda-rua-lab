"""Read-only imports of the benchmark and its frozen policy."""

from pathlib import Path
import sys

D = Path(__file__).resolve().parent
G = D.parent / "recovery-belief"
sys.path.insert(0, str(G))
import shared_g  # noqa: F401
