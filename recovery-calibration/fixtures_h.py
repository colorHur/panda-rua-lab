"""Allow the controller tests to run in a source-only checkout."""
from unittest.mock import patch

from shared_h import D, G
from policy_h import baseline
from test_audit_h import synthetic
from test_policy_g import planner


def set_up_models(test):
    """A complete local fit uses real models. A clean checkout uses synthetic fixtures."""
    paths = [D / "fit1/model.npz", G / "fit1/model.npz", G / "legacy/model.npz"]
    if all(p.is_file() for p in paths):
        return
    if any(p.is_file() for p in paths):
        raise RuntimeError("incomplete local fit")
    baseline.cache_clear()
    test.addCleanup(baseline.cache_clear)
    test.enterContext(patch("sensor_h.load_fit", return_value=synthetic()))
    test.enterContext(patch("policy_h.load_fit", return_value=synthetic()))
    test.enterContext(patch("policy_h.Policy", side_effect=planner))
