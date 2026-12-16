"""Tests for automated A/B testing engine (hashing, SRM, CUPED, and significance)."""

from __future__ import annotations

import numpy as np

from personalization.ab_testing.experiment_engine import (
    apply_cuped,
    assign_variant,
    check_sample_ratio_mismatch,
    evaluate_experiment,
)
from personalization.schemas import ABExperimentRecord


def test_assign_variant_is_deterministic_and_balanced():
    exp = "exp_test_1"
    v1 = assign_variant("u_000042", exp, 0.5)
    v2 = assign_variant("u_000042", exp, 0.5)
    assert v1 == v2

    assignments = [assign_variant(f"u_{i:06d}", exp, 0.5) for i in range(2000)]
    trt_rate = sum(1 for a in assignments if a == "treatment") / len(assignments)
    assert 0.45 < trt_rate < 0.55


def test_srm_detection():
    p_ok, passed_ok = check_sample_ratio_mismatch(1005, 995, 0.5)
    assert passed_ok
    assert p_ok > 0.05

    p_bad, passed_bad = check_sample_ratio_mismatch(1400, 600, 0.5)
    assert not passed_bad
    assert p_bad < 0.001


def test_cuped_reduces_variance():
    rng = np.random.default_rng(7)
    cov = rng.normal(0.1, 0.03, size=1000)
    metric = 0.4 + 2.5 * cov + rng.normal(0.0, 0.02, size=1000)
    adjusted = apply_cuped(metric, cov)
    assert np.var(adjusted) < np.var(metric) * 0.5


def test_evaluate_experiment_promotes_significant_lift():
    rng = np.random.default_rng(12)
    records = []
    for i in range(1000):
        pre = float(rng.uniform(0.04, 0.15))
        variant = "control" if i % 2 == 0 else "treatment"
        base_ndcg = 0.55 + 1.2 * pre + float(rng.normal(0, 0.04))
        ndcg = base_ndcg if variant == "control" else base_ndcg * 1.14
        ctr = 0.08 if variant == "control" else 0.095
        records.append(
            ABExperimentRecord(
                user_id=f"u_{i:06d}",
                variant=variant,
                pre_experiment_ctr=pre,
                ndcg_at_10=ndcg,
                ctr=ctr,
                dwell_time_ms=2500.0,
            )
        )

    report = evaluate_experiment("exp_v2", records)
    assert report.srm_passed
    assert report.statistically_significant
    assert report.decision == "PROMOTE"
    assert report.ndcg_relative_lift_pct > 10.0
