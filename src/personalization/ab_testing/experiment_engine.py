"""Automated A/B testing with deterministic hashing, SRM detection, and CUPED."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
from scipy import stats

from personalization.schemas import ABExperimentRecord, ABReport


def assign_variant(
    user_id: str,
    experiment_id: str,
    treatment_ratio: float = 0.5,
) -> str:
    """Deterministically assign a user to 'control' or 'treatment' via SHA-256 hashing."""
    digest = hashlib.sha256(f"{experiment_id}:{user_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    return "treatment" if bucket < treatment_ratio else "control"


def check_sample_ratio_mismatch(
    control_n: int,
    treatment_n: int,
    expected_treatment_ratio: float = 0.5,
    alpha: float = 0.001,
) -> tuple[float, bool]:
    """Run Pearson chi-square test to detect Sample Ratio Mismatch (SRM)."""
    total = control_n + treatment_n
    if total == 0:
        return 1.0, False
    expected_t = total * expected_treatment_ratio
    expected_c = total * (1.0 - expected_treatment_ratio)
    _, p_value = stats.chisquare(
        f_obs=[control_n, treatment_n],
        f_exp=[expected_c, expected_t],
    )
    return float(p_value), bool(p_value >= alpha)


def apply_cuped(
    metric: np.ndarray,
    covariate: np.ndarray,
) -> np.ndarray:
    """Apply CUPED variance reduction using pre-experiment user engagement covariates."""
    cov_var = float(np.var(covariate, ddof=1)) if len(covariate) > 1 else 0.0
    if cov_var <= 1e-12:
        return metric.copy()
    cov_xy = float(np.cov(metric, covariate, ddof=1)[0, 1])
    theta = cov_xy / cov_var
    return metric - theta * (covariate - float(np.mean(covariate)))


def required_sample_size_per_arm(
    baseline_mean: float,
    baseline_std: float,
    mde_relative_pct: float = 5.0,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute minimum per-arm sample size for a two-sided test at given MDE and power."""
    mde_abs = abs(baseline_mean * (mde_relative_pct / 100.0))
    if mde_abs <= 1e-12 or baseline_std <= 1e-12:
        return 100
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    n = 2.0 * ((z_alpha + z_beta) * baseline_std / mde_abs) ** 2
    return int(np.ceil(n))


def obrien_fleming_alpha(
    information_fraction: float,
    overall_alpha: float = 0.05,
) -> float:
    """Compute O'Brien-Fleming sequential stopping boundary alpha for interim peeks."""
    t = float(np.clip(information_fraction, 0.05, 1.0))
    z_overall = float(stats.norm.ppf(1.0 - overall_alpha / 2.0))
    z_boundary = z_overall / np.sqrt(t)
    return float(2.0 * (1.0 - stats.norm.cdf(z_boundary)))


def evaluate_experiment(
    experiment_id: str,
    records: Sequence[ABExperimentRecord],
    expected_treatment_ratio: float = 0.5,
    alpha: float = 0.05,
) -> ABReport:
    """Evaluate A/B experiment with SRM check, Welch's t-test, CUPED, and rollout decision."""
    ctrl = [r for r in records if r.variant == "control"]
    trt = [r for r in records if r.variant == "treatment"]

    if len(ctrl) < 2 or len(trt) < 2:
        raise ValueError("Need at least 2 observations in both control and treatment.")

    srm_p, srm_ok = check_sample_ratio_mismatch(
        len(ctrl), len(trt), expected_treatment_ratio=expected_treatment_ratio
    )

    c_ndcg = np.array([r.ndcg_at_10 for r in ctrl], dtype=np.float64)
    t_ndcg = np.array([r.ndcg_at_10 for r in trt], dtype=np.float64)
    c_ctr = np.array([r.ctr for r in ctrl], dtype=np.float64)
    t_ctr = np.array([r.ctr for r in trt], dtype=np.float64)

    all_ndcg = np.concatenate([c_ndcg, t_ndcg])
    all_cov = np.array(
        [r.pre_experiment_ctr for r in ctrl] + [r.pre_experiment_ctr for r in trt],
        dtype=np.float64,
    )
    cuped_all = apply_cuped(all_ndcg, all_cov)
    c_cuped = cuped_all[: len(ctrl)]
    t_cuped = cuped_all[len(ctrl) :]

    # Welch's t-tests (do not assume equal variance)
    _, p_ndcg = stats.ttest_ind(t_ndcg, c_ndcg, equal_var=False)
    _, p_cuped = stats.ttest_ind(t_cuped, c_cuped, equal_var=False)
    _, p_ctr = stats.ttest_ind(t_ctr, c_ctr, equal_var=False)

    c_ndcg_mean = float(np.mean(c_ndcg))
    t_ndcg_mean = float(np.mean(t_ndcg))
    ndcg_lift_pct = ((t_ndcg_mean - c_ndcg_mean) / max(c_ndcg_mean, 1e-12)) * 100.0
    cuped_lift_pct = ((float(np.mean(t_cuped)) - float(np.mean(c_cuped))) / max(c_ndcg_mean, 1e-12)) * 100.0

    # 95% confidence interval on CUPED relative lift
    se_diff = float(
        np.sqrt(
            np.var(t_cuped, ddof=1) / len(t_cuped)
            + np.var(c_cuped, ddof=1) / len(c_cuped)
        )
    )
    z_95 = 1.96
    diff_mean = float(np.mean(t_cuped) - np.mean(c_cuped))
    ci_low_pct = ((diff_mean - z_95 * se_diff) / max(c_ndcg_mean, 1e-12)) * 100.0
    ci_high_pct = ((diff_mean + z_95 * se_diff) / max(c_ndcg_mean, 1e-12)) * 100.0

    c_ctr_mean = float(np.mean(c_ctr))
    t_ctr_mean = float(np.mean(t_ctr))
    ctr_lift_pct = ((t_ctr_mean - c_ctr_mean) / max(c_ctr_mean, 1e-12)) * 100.0

    sig = bool(float(p_cuped) < alpha and srm_ok)
    if not srm_ok:
        decision = "ROLLBACK_SRM"
        summary = f"Sample Ratio Mismatch detected (p={srm_p:.4g}); invalid randomization."
    elif sig and cuped_lift_pct > 0:
        decision = "PROMOTE"
        summary = (
            f"Treatment improved NDCG@10 by {ndcg_lift_pct:+.2f}% "
            f"(CUPED {cuped_lift_pct:+.2f}%, p={float(p_cuped):.3e}). Safe to promote."
        )
    elif sig and cuped_lift_pct < 0:
        decision = "ROLLBACK_REGRESSION"
        summary = (
            f"Statistically significant regression detected ({cuped_lift_pct:+.2f}%, "
            f"p={float(p_cuped):.3e}). Rollback recommended."
        )
    else:
        decision = "HOLD"
        summary = (
            f"Difference ({cuped_lift_pct:+.2f}%, p={float(p_cuped):.4f}) is not yet "
            f"statistically significant at alpha={alpha}."
        )

    return ABReport(
        experiment_id=experiment_id,
        control_n=len(ctrl),
        treatment_n=len(trt),
        srm_p_value=round(float(srm_p), 6),
        srm_passed=srm_ok,
        control_ndcg_mean=round(c_ndcg_mean, 5),
        treatment_ndcg_mean=round(t_ndcg_mean, 5),
        ndcg_relative_lift_pct=round(ndcg_lift_pct, 2),
        cuped_ndcg_lift_pct=round(cuped_lift_pct, 2),
        p_value_ndcg=float(p_ndcg),
        cuped_p_value_ndcg=float(p_cuped),
        ci_95_lower_pct=round(ci_low_pct, 2),
        ci_95_upper_pct=round(ci_high_pct, 2),
        control_ctr_mean=round(c_ctr_mean, 5),
        treatment_ctr_mean=round(t_ctr_mean, 5),
        ctr_relative_lift_pct=round(ctr_lift_pct, 2),
        p_value_ctr=float(p_ctr),
        statistically_significant=sig,
        decision=decision,
        summary=summary,
    )
