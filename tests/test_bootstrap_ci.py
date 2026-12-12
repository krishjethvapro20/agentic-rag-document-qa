import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
from bootstrap_ci import bootstrap_ci, paired_ci, wilson_ci, interval


def test_constant_values_give_zero_width_interval():
    ci = bootstrap_ci([1.0] * 20, n_boot=500)
    assert ci["mean"] == 1.0 and ci["ci_low"] == 1.0 and ci["ci_high"] == 1.0


def test_mean_inside_interval_and_deterministic():
    vals = [1.0] * 70 + [0.0] * 30
    a = bootstrap_ci(vals, n_boot=1000)
    b = bootstrap_ci(vals, n_boot=1000)
    assert a == b
    assert a["ci_low"] <= a["mean"] <= a["ci_high"]
    assert 0.55 < a["ci_low"] < 0.70 < a["ci_high"] < 0.85


def test_smaller_sample_gives_wider_interval():
    small = bootstrap_ci([1.0] * 7 + [0.0] * 3, n_boot=1000)
    large = bootstrap_ci([1.0] * 70 + [0.0] * 30, n_boot=1000)
    assert (small["ci_high"] - small["ci_low"]) > (large["ci_high"] - large["ci_low"])


def test_paired_ci_skips_missing_and_detects_difference():
    a = [{"id": str(i), "m": 1.0} for i in range(30)] + [{"id": "x", "m": None}]
    b = [{"id": str(i), "m": 0.0} for i in range(30)] + [{"id": "x", "m": 1.0}]
    ci = paired_ci(a, b, "m")
    assert ci["n"] == 30 and ci["mean"] == 1.0 and ci["ci_low"] == 1.0


def test_wilson_all_pass_is_not_zero_width():
    ci = wilson_ci([1.0] * 86)
    assert ci["ci_high"] == 1.0
    assert 0.95 < ci["ci_low"] < 0.96


def test_wilson_all_fail_has_upper_bound():
    ci = wilson_ci([0.0] * 57)
    assert ci["ci_low"] == 0.0
    assert 0.05 < ci["ci_high"] < 0.07


def test_wilson_known_value_7_of_10():
    ci = wilson_ci([1.0] * 7 + [0.0] * 3)
    assert 0.39 < ci["ci_low"] < 0.41
    assert 0.88 < ci["ci_high"] < 0.90


def test_interval_picks_method():
    assert interval([1.0, 0.0] * 10)["method"] == "wilson"
    assert interval([0.2, 0.5, 0.9])["method"] == "bootstrap"
    assert interval([]) is None


def test_paired_counts_differing_items():
    a = [{"id": str(i), "m": 1.0 if i < 2 else 0.0} for i in range(10)]
    b = [{"id": str(i), "m": 0.0} for i in range(10)]
    assert paired_ci(a, b, "m")["n_differ"] == 2
