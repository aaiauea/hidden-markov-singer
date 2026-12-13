"""Explicit state-duration distributions for HMS v2 (Phase 1).

This module is deliberately independent of the v1 ``DurationModel`` and HMM
classes. It implements a positive-integer, rounded-and-truncated log-normal
PMF, a NumPy/Python-standard-library maximum-likelihood fitter, and explicit
caller-supplied prior shrinkage for sparse state samples. It does not make
assumptions about pooling states across phone classes or model tiers; the
caller must choose and pass a structurally compatible prior.

For ``Y ~ LogNormal(mu, sigma)``, integer duration ``d`` receives the mass of
``[d - 1/2, d + 1/2)`` conditional on ``Y >= 1/2``. Consequently the PMF is
normalized over all positive integers, while a finite table is a prefix of the
PMF and is intentionally *not* renormalized.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_SQRT2 = 0.5 * math.log(2.0)
_LOG_HALF = math.log(0.5)


def _logdiffexp(log_x: float, log_y: float) -> float:
    """Return ``log(exp(log_x) - exp(log_y))`` for ``log_x >= log_y``."""
    if log_y > log_x:
        raise ValueError("logdiffexp requires its first argument >= second")
    if log_y == -math.inf:
        return log_x
    if log_x == log_y:
        return -math.inf
    delta = log_y - log_x
    # expm1 preserves precision when the two log probabilities are close.
    return log_x + math.log(-math.expm1(delta))


def _log_normal_sf(z: float) -> float:
    """Stable ``log(1 - Phi(z))`` for finite scalar ``z``.

    ``erfc`` is accurate in the ordinary range. Above 8, use the alternating
    Mills-ratio asymptotic expansion, which avoids erfc underflow and is
    accurate well beyond the precision needed by duration fitting.
    """
    if math.isnan(z):
        return math.nan
    if z < 0.0:
        # Q(z) = 1 - Q(-z); log1p avoids loss when Q(-z) is small.
        log_small = _log_normal_sf(-z)
        if log_small == -math.inf:
            return 0.0
        return math.log1p(-math.exp(log_small))
    if z < 8.0:
        value = 0.5 * math.erfc(z / math.sqrt(2.0))
        return math.log(value) if value > 0.0 else -math.inf
    if math.isinf(z):
        return -math.inf

    inv2 = 1.0 / (z * z)
    # Q(z) = phi(z)/z * (1 - 1/z^2 + 3/z^4 - 15/z^6 + ...).
    correction = 1.0 + inv2 * (-1.0 + inv2 * (3.0 - 15.0 * inv2))
    return -0.5 * z * z - math.log(z) - _LOG_SQRT_2PI + math.log(correction)


def _log_normal_cdf(z: float) -> float:
    """Stable ``log(Phi(z))`` for finite scalar ``z``."""
    if z <= 0.0:
        return _log_normal_sf(-z)
    log_tail = _log_normal_sf(z)
    if log_tail == -math.inf:
        return 0.0
    return math.log1p(-math.exp(log_tail))


def _log_normal_interval(lower: float, upper: float) -> float:
    """Stable log probability for ``lower < Z <= upper``, Z standard normal."""
    if not lower < upper:
        return -math.inf
    if upper <= 0.0:
        return _logdiffexp(_log_normal_cdf(upper), _log_normal_cdf(lower))
    if lower >= 0.0:
        return _logdiffexp(_log_normal_sf(lower), _log_normal_sf(upper))
    # The interval crosses zero. Neither tail is close to one, so the CDF form
    # is well-conditioned; logdiffexp still handles narrow intervals safely.
    return _logdiffexp(_log_normal_cdf(upper), _log_normal_cdf(lower))


def _positive_integer_array(values: Any, name: str) -> np.ndarray:
    """Validate positive integer-valued durations and return int64 values."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain positive integer durations") from exc
    if raw.dtype.kind not in "fiu" or raw.ndim == 0:
        raise ValueError(f"{name} must be an array of positive integer durations")
    if raw.size == 0:
        return np.asarray(raw, dtype=np.int64)
    if raw.dtype.kind in "iu":
        if (raw < 1).any():
            raise ValueError(f"{name} must contain finite positive integers")
        if raw.dtype.kind == "u" and (raw > np.iinfo(np.int64).max).any():
            raise ValueError(f"{name} contains a duration too large for int64")
        return raw.astype(np.int64)
    numeric = np.asarray(raw, dtype=np.float64)
    # 2**63 is exactly representable as float64 whereas int64's maximum is not;
    # reject that boundary before casting to avoid wraparound.
    if (not np.isfinite(numeric).all() or (numeric < 1).any()
            or (numeric != np.floor(numeric)).any()
            or (numeric >= float(2 ** 63)).any()):
        raise ValueError(f"{name} must contain finite positive integers")
    return numeric.astype(np.int64)


@dataclass(frozen=True)
class DiscreteLogNormalDuration:
    """Rounded log-normal PMF on durations ``d = 1, 2, ...``.

    ``mu`` and ``sigma`` parameterize the underlying continuous log-normal,
    not the moments of the resulting integer PMF. The distribution is
    conditional on the continuous variate being at least 0.5 before rounding.
    """

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mu):
            raise ValueError("duration mu must be finite")
        if not np.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("duration sigma must be finite and positive")

    @property
    def log_conditioning_mass(self) -> float:
        """Log probability that the underlying variate is at least 0.5."""
        z = (_LOG_HALF - float(self.mu)) / float(self.sigma)
        return _log_normal_sf(z)

    def _log_mass(self, duration: int) -> float:
        lo = math.log(duration - 0.5)
        hi = math.log(duration + 0.5)
        z_lo = (lo - self.mu) / self.sigma
        z_hi = (hi - self.mu) / self.sigma
        return (_log_normal_interval(z_lo, z_hi) - self.log_conditioning_mass)

    def log_pmf(self, durations: Any) -> Union[float, np.ndarray]:
        """Return log PMF values for one duration or an integer array.

        Inputs must be positive integer-valued. Scalar inputs return a Python
        float; array inputs preserve their shape. Values are never clipped to
        the finite table support.
        """
        raw = np.asarray(durations)
        if raw.ndim == 0:
            value = raw.item()
            if isinstance(value, (bool, np.bool_)):
                raise ValueError("duration must be a positive integer")
            arr = _positive_integer_array(np.asarray([value]), "duration")
            return float(self._log_mass(int(arr[0])))
        arr = _positive_integer_array(raw, "durations")
        out = np.fromiter((self._log_mass(int(d)) for d in arr.flat),
                          dtype=np.float64, count=arr.size)
        return out.reshape(arr.shape)

    def pmf(self, durations: Any) -> Union[float, np.ndarray]:
        """Return PMF values; very small probabilities may underflow to zero."""
        return np.exp(self.log_pmf(durations))

    def log_table(self, max_duration: int) -> np.ndarray:
        """Log PMF prefix for durations ``1..max_duration`` (not renormalized)."""
        if isinstance(max_duration, (bool, np.bool_)) \
                or int(max_duration) != max_duration or max_duration < 0:
            raise ValueError("max_duration must be a non-negative integer")
        if max_duration == 0:
            return np.zeros(0, dtype=np.float64)
        return np.asarray(self.log_pmf(np.arange(1, int(max_duration) + 1)),
                          dtype=np.float64)

    def table(self, max_duration: int) -> np.ndarray:
        """PMF prefix for durations ``1..max_duration`` (not renormalized)."""
        return np.exp(self.log_table(max_duration))

    def to_dict(self) -> Dict[str, Any]:
        return {"family": "discrete_lognormal_v1", "mu": float(self.mu),
                "sigma": float(self.sigma)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DiscreteLogNormalDuration":
        if data.get("family") != "discrete_lognormal_v1":
            raise ValueError(f"unsupported duration family {data.get('family')!r}")
        return cls(float(data["mu"]), float(data["sigma"]))


@dataclass(frozen=True)
class DurationFit:
    """A fitted or prior-backed state-duration model with support metadata."""

    distribution: DiscreteLogNormalDuration
    count: int
    source: str
    effective_local_weight: float

    def __post_init__(self) -> None:
        if isinstance(self.count, (bool, np.bool_)) \
                or int(self.count) != self.count or self.count < 0:
            raise ValueError("duration fit count must be a non-negative integer")
        if self.source not in ("local", "shrunk", "prior"):
            raise ValueError("duration fit source must be local, shrunk, or prior")
        if (not np.isfinite(self.effective_local_weight)
                or not 0.0 <= self.effective_local_weight <= 1.0):
            raise ValueError("effective_local_weight must be within [0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.distribution.to_dict(),
            "count": int(self.count),
            "source": self.source,
            "effective_local_weight": float(self.effective_local_weight),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DurationFit":
        return cls(
            distribution=DiscreteLogNormalDuration.from_dict(data),
            count=int(data["count"]), source=str(data["source"]),
            effective_local_weight=float(data["effective_local_weight"]))


def _duration_log_likelihood(distribution: DiscreteLogNormalDuration,
                             unique: np.ndarray, counts: np.ndarray) -> float:
    values = np.asarray(distribution.log_pmf(unique), dtype=np.float64)
    if not np.isfinite(values).all():
        return -math.inf
    return float(np.dot(counts.astype(np.float64), values))


def fit_discrete_lognormal(
        durations: Sequence[int], *, min_sigma: float = 0.05,
        max_sigma: float = 3.0, grid_size: int = 25,
        refinements: int = 18) -> DiscreteLogNormalDuration:
    """Fit the rounded-lognormal PMF by deterministic discrete-PMF MLE.

    A coarse global grid over ``mu`` and ``log(sigma)`` is followed by a
    deterministic eight-neighbour pattern search. The explicit sigma bounds
    regularize the boundary case where all observations have one duration and
    the unbounded likelihood supremum would otherwise occur as sigma tends to
    zero. This is a lightweight NumPy/Python optimizer, not a claim of a
    general-purpose continuous optimizer.
    """
    samples = _positive_integer_array(durations, "durations")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("duration fitting needs a non-empty 1-D sample")
    if not np.isfinite(min_sigma) or not np.isfinite(max_sigma) \
            or min_sigma <= 0.0 or max_sigma < min_sigma:
        raise ValueError("sigma bounds must satisfy 0 < min_sigma <= max_sigma")
    if isinstance(grid_size, (bool, np.bool_)) or int(grid_size) != grid_size \
            or grid_size < 3:
        raise ValueError("grid_size must be an integer >= 3")
    if isinstance(refinements, (bool, np.bool_)) \
            or int(refinements) != refinements or refinements < 0:
        raise ValueError("refinements must be a non-negative integer")

    unique, counts = np.unique(samples, return_counts=True)
    log_min = math.log(float(unique[0]))
    log_max = math.log(float(unique[-1]))
    # Broad bounds around observed log durations; finite bounds make optimizer
    # behavior defined for degenerate single-valued samples.
    mu_lo = log_min - 4.0 * max_sigma
    mu_hi = log_max + 4.0 * max_sigma
    if mu_hi <= mu_lo:
        mu_hi = mu_lo + 1.0

    mus = np.linspace(mu_lo, mu_hi, int(grid_size))
    if min_sigma == max_sigma:
        log_sigmas = np.array([math.log(min_sigma)])
    else:
        log_sigmas = np.linspace(math.log(min_sigma), math.log(max_sigma),
                                 int(grid_size))

    best_ll = -math.inf
    best_mu = float(mus[0])
    best_log_sigma = float(log_sigmas[0])
    for mu in mus:
        for log_sigma in log_sigmas:
            sigma = math.exp(float(log_sigma))
            ll = _duration_log_likelihood(
                DiscreteLogNormalDuration(float(mu), sigma), unique, counts)
            if ll > best_ll:
                best_ll, best_mu, best_log_sigma = ll, float(mu), float(log_sigma)

    step_mu = (mu_hi - mu_lo) / max(int(grid_size) - 1, 1)
    step_log_sigma = ((float(log_sigmas[-1] - log_sigmas[0])
                       / max(len(log_sigmas) - 1, 1))
                      if len(log_sigmas) > 1 else 0.0)
    for _ in range(int(refinements)):
        center_mu, center_log_sigma = best_mu, best_log_sigma
        candidate = (best_ll, best_mu, best_log_sigma)
        for delta_mu in (-step_mu, 0.0, step_mu):
            for delta_log_sigma in (-step_log_sigma, 0.0, step_log_sigma):
                mu = min(max(center_mu + delta_mu, mu_lo), mu_hi)
                log_sigma = min(max(center_log_sigma + delta_log_sigma,
                                    math.log(min_sigma)), math.log(max_sigma))
                sigma = math.exp(log_sigma)
                ll = _duration_log_likelihood(
                    DiscreteLogNormalDuration(mu, sigma), unique, counts)
                if ll > candidate[0] + 1e-12:
                    candidate = (ll, mu, log_sigma)
        if candidate[0] > best_ll + 1e-12:
            best_ll, best_mu, best_log_sigma = candidate
        else:
            step_mu *= 0.5
            step_log_sigma *= 0.5
        if step_mu < 1e-7 and step_log_sigma < 1e-7:
            break

    return DiscreteLogNormalDuration(best_mu, math.exp(best_log_sigma))


def fit_state_duration(
        durations: Sequence[int], *,
        prior: Optional[DiscreteLogNormalDuration] = None,
        min_samples: int = 2, prior_strength: float = 5.0,
        min_sigma: float = 0.05, max_sigma: float = 3.0,
        grid_size: int = 25) -> DurationFit:
    """Fit one state's duration PMF with explicit sparse-sample behavior.

    ``prior`` must be supplied by the caller from a structurally justified
    source (for example a matching class/topology/state-position pool). When
    support is below ``min_samples``, the prior is used unchanged; without one,
    the function raises instead of fabricating parameters. With enough data,
    local MLE parameters are blended toward the prior in ``mu`` and ``log(sigma)``
    with weight ``n / (n + prior_strength)``. This parameter-space shrinkage is
    an explicit regularizer, not a Bayesian posterior calculation.
    """
    samples = _positive_integer_array(durations, "durations")
    if samples.ndim != 1:
        raise ValueError("state durations must be a 1-D sequence")
    if isinstance(min_samples, (bool, np.bool_)) \
            or int(min_samples) != min_samples or min_samples < 1:
        raise ValueError("min_samples must be an integer >= 1")
    if not np.isfinite(prior_strength) or prior_strength < 0.0:
        raise ValueError("prior_strength must be finite and non-negative")
    if prior is not None and not isinstance(prior, DiscreteLogNormalDuration):
        raise TypeError("prior must be a DiscreteLogNormalDuration")
    if not np.isfinite(min_sigma) or not np.isfinite(max_sigma) \
            or min_sigma <= 0.0 or max_sigma < min_sigma:
        raise ValueError("sigma bounds must satisfy 0 < min_sigma <= max_sigma")
    if isinstance(grid_size, (bool, np.bool_)) \
            or int(grid_size) != grid_size or grid_size < 3:
        raise ValueError("grid_size must be an integer >= 3")

    count = int(samples.size)
    if count < int(min_samples):
        if prior is None:
            raise ValueError(
                f"state has {count} duration sample(s), below min_samples="
                f"{int(min_samples)}; provide a compatible duration prior")
        return DurationFit(prior, count, "prior", 0.0)

    local = fit_discrete_lognormal(
        samples, min_sigma=min_sigma, max_sigma=max_sigma,
        grid_size=grid_size)
    if prior is None or prior_strength == 0.0:
        return DurationFit(local, count, "local", 1.0)

    weight = count / (count + float(prior_strength))
    shrunk = DiscreteLogNormalDuration(
        mu=weight * local.mu + (1.0 - weight) * prior.mu,
        sigma=math.exp(weight * math.log(local.sigma)
                       + (1.0 - weight) * math.log(prior.sigma)))
    return DurationFit(shrunk, count, "shrunk", float(weight))
