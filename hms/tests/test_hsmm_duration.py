"""Phase-1 tests for the isolated HMS v2 duration distributions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hms.core.hsmm_duration import (
    DiscreteLogNormalDuration,
    DurationFit,
    fit_discrete_lognormal,
    fit_state_duration,
)


def test_discrete_lognormal_pmf_normalizes_over_positive_integer_support():
    distribution = DiscreteLogNormalDuration(mu=math.log(8.0), sigma=0.55)
    values = distribution.table(20_000)
    assert np.isfinite(values).all()
    assert (values >= 0.0).all()
    # This is a finite prefix of the infinite PMF, not a renormalized table.
    assert values.sum() == pytest.approx(1.0, abs=1e-12)


def test_finite_duration_table_is_not_renormalized():
    distribution = DiscreteLogNormalDuration(mu=math.log(20.0), sigma=0.7)
    short = distribution.table(2)
    assert short.sum() < 1.0
    assert short.sum() == pytest.approx(
        np.exp(distribution.log_pmf(np.array([1, 2]))).sum())
    assert distribution.table(0).shape == (0,)


def test_duration_pmf_matches_half_frame_bin_definition():
    distribution = DiscreteLogNormalDuration(mu=math.log(4.0), sigma=0.6)
    d = 3
    z_lo = (math.log(d - 0.5) - distribution.mu) / distribution.sigma
    z_hi = (math.log(d + 0.5) - distribution.mu) / distribution.sigma
    cdf = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    z_cut = (math.log(0.5) - distribution.mu) / distribution.sigma
    expected = (cdf(z_hi) - cdf(z_lo)) / (1.0 - cdf(z_cut))
    assert distribution.pmf(d) == pytest.approx(expected, rel=1e-12)


def test_duration_log_pmf_is_stable_in_extreme_tails():
    for distribution, duration in [
            (DiscreteLogNormalDuration(mu=-100.0, sigma=0.05), 1),
            (DiscreteLogNormalDuration(mu=100.0, sigma=0.05), 1),
            (DiscreteLogNormalDuration(mu=100.0, sigma=0.05), 10**12)]:
        value = distribution.log_pmf(duration)
        assert math.isfinite(value)
        assert value <= 1e-12
    assert DiscreteLogNormalDuration(-100.0, 0.05).pmf(1) == pytest.approx(1.0)


def test_log_pmf_scalar_vector_shapes_and_validation():
    distribution = DiscreteLogNormalDuration(mu=1.0, sigma=0.4)
    assert isinstance(distribution.log_pmf(1), float)
    result = distribution.log_pmf(np.array([[1, 2], [3, 4]], dtype=np.int64))
    assert result.shape == (2, 2)
    assert np.isfinite(result).all()
    for invalid in (0, -1, 1.5, True, np.nan, np.inf):
        with pytest.raises(ValueError):
            distribution.log_pmf(invalid)
    with pytest.raises(ValueError, match="positive integer"):
        distribution.log_pmf([1, 2, 0])
    with pytest.raises(ValueError, match="sigma"):
        DiscreteLogNormalDuration(0.0, 0.0)


def test_distribution_serialization_roundtrip():
    original = DiscreteLogNormalDuration(mu=1.23, sigma=0.71)
    restored = DiscreteLogNormalDuration.from_dict(original.to_dict())
    assert restored == original
    assert np.array_equal(restored.log_table(100), original.log_table(100))
    with pytest.raises(ValueError, match="unsupported duration family"):
        DiscreteLogNormalDuration.from_dict({"family": "unknown"})


def test_discrete_mle_is_deterministic_and_recovers_synthetic_parameters():
    truth = DiscreteLogNormalDuration(mu=math.log(7.0), sigma=0.45)
    support = np.arange(1, 4001)
    probabilities = truth.table(len(support))
    probabilities /= probabilities.sum()  # sampling truncation is negligible
    rng = np.random.default_rng(384)
    samples = rng.choice(support, size=500, p=probabilities)

    fit1 = fit_discrete_lognormal(samples)
    fit2 = fit_discrete_lognormal(samples)
    assert fit1 == fit2
    assert fit1.mu == pytest.approx(truth.mu, abs=0.25)
    assert fit1.sigma == pytest.approx(truth.sigma, abs=0.2)
    assert np.isfinite(fit1.log_table(500)).all()


def test_mle_handles_degenerate_single_duration_samples():
    fitted = fit_discrete_lognormal([1, 1, 1, 1])
    assert math.isfinite(fitted.mu)
    assert math.isfinite(fitted.sigma)
    assert fitted.sigma >= 0.05
    assert fitted.sigma <= 3.0
    assert fitted.pmf(1) > 0.99


def test_fitter_rejects_invalid_samples_and_bounds():
    for samples in ([], [0, 1], [-1, 2], [1.5, 2], [np.nan, 1]):
        with pytest.raises(ValueError):
            fit_discrete_lognormal(samples)
    with pytest.raises(ValueError, match="sigma bounds"):
        fit_discrete_lognormal([1, 2], min_sigma=0.0)
    with pytest.raises(ValueError, match="grid_size"):
        fit_discrete_lognormal([1, 2], grid_size=2)


def test_sparse_state_requires_explicit_compatible_prior():
    with pytest.raises(ValueError, match="provide a compatible duration prior"):
        fit_state_duration([], min_samples=2)

    prior = DiscreteLogNormalDuration(mu=math.log(5.0), sigma=0.8)
    fit = fit_state_duration([2], prior=prior, min_samples=2)
    assert fit.distribution is prior
    assert fit.count == 1
    assert fit.source == "prior"
    assert fit.effective_local_weight == 0.0


def test_local_state_duration_fit_shrinks_toward_explicit_prior():
    prior = DiscreteLogNormalDuration(mu=math.log(10.0), sigma=0.8)
    fit = fit_state_duration(
        [2, 2, 3], prior=prior, min_samples=2, prior_strength=5.0,
        grid_size=11)
    assert fit.source == "shrunk"
    assert fit.count == 3
    assert fit.effective_local_weight == pytest.approx(3 / 8)
    assert fit.distribution.mu != prior.mu
    # The explicit shrinkage weight moves the local fit toward the prior.
    local = fit_state_duration([2, 2, 3], min_samples=2, grid_size=11)
    assert abs(fit.distribution.mu - prior.mu) < abs(local.distribution.mu - prior.mu)
    assert fit.distribution.sigma > 0.0


def test_zero_strength_uses_local_fit_and_support_is_recorded():
    fit = fit_state_duration([3, 4, 4, 5], prior_strength=0.0, grid_size=11)
    assert fit.source == "local"
    assert fit.count == 4
    assert fit.effective_local_weight == 1.0
    restored = DurationFit.from_dict(fit.to_dict())
    assert restored == fit


def test_sparse_fit_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="min_samples"):
        fit_state_duration([1], prior=DiscreteLogNormalDuration(0.0, 0.5),
                           min_samples=0)
    with pytest.raises(ValueError, match="prior_strength"):
        fit_state_duration([1], prior_strength=-1)
