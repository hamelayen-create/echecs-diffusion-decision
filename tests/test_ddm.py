import numpy as np
import pytest
from scipy import integrate, stats

from ddm.data import win_probability
from ddm.estimation import fit
from ddm.model import DDMParams, censored_likelihood, first_passage_density, prob_upper, simulate

P = DDMParams(v=0.3, a=3.0, t0=0.5, sv=0.4)


def _mass(p, upper):
    return integrate.quad(lambda t: first_passage_density(np.array([t]), p, upper)[0], 0, np.inf, limit=500)[0]


def test_density_integrates_to_one_and_matches_choice_probability():
    up, lo = _mass(P, True), _mass(P, False)
    assert up + lo == pytest.approx(1.0, abs=1e-6)
    assert up == pytest.approx(prob_upper(P), abs=1e-5)


def test_closed_form_choice_probability_without_variability():
    p = DDMParams(v=0.5, a=2.0, t0=0.0)
    assert _mass(p, True) == pytest.approx((1 - np.exp(-0.5 * 2 * 1.0)) / (1 - np.exp(-2 * 0.5 * 2)), abs=1e-6)


def test_short_and_long_time_series_agree():
    p = DDMParams(v=0.0, a=1.0, t0=0.0)
    f = first_passage_density(np.array([0.999999, 1.000001]), p, False)
    assert f[0] == pytest.approx(f[1], rel=1e-4)


def test_drift_variability_equals_numerical_average():
    t = np.array([0.4, 2.0, 7.0])
    z = np.linspace(-7, 7, 1401)
    w = stats.norm.pdf(z) * (z[1] - z[0])
    num = sum(wi * first_passage_density(t, DDMParams(P.v + P.sv * zi, P.a, 0.0), True) for zi, wi in zip(z, w))
    assert np.allclose(first_passage_density(t, DDMParams(P.v, P.a, 0.0, P.sv), True), num, rtol=1e-5)


def test_symmetry_between_boundaries():
    t = np.linspace(0.1, 10, 50)
    p = DDMParams(v=0.4, a=2.5, t0=0.0, w=0.3)
    q = DDMParams(v=-0.4, a=2.5, t0=0.0, w=0.7)
    assert np.allclose(first_passage_density(t, p, True), first_passage_density(t, q, False))


def test_errors_slower_with_drift_variability():
    """Avec sv > 0, les erreurs sont en moyenne plus lentes (effet classique de Ratcliff)."""
    grid = np.linspace(1e-4, 200, 200001)
    up = first_passage_density(grid, P, True)
    lo = first_passage_density(grid, P, False)
    assert (grid * lo).sum() / lo.sum() > (grid * up).sum() / up.sum()


def test_censored_likelihood_is_a_probability_over_integer_seconds():
    k = np.arange(0, 400, dtype=float)
    total = sum(censored_likelihood(k, np.full(len(k), good), P).sum() for good in (True, False))
    assert total == pytest.approx(1.0, abs=1e-4)


def test_simulation_matches_density():
    rt, good = simulate(DDMParams(0.3, 2.0, 0.2), 20000, np.random.default_rng(0), dt=5e-4)
    assert good.mean() == pytest.approx(prob_upper(DDMParams(0.3, 2.0, 0.2)), abs=0.015)


def test_fit_recovers_parameters_from_rounded_times():
    true = DDMParams(v=0.27, a=6.3, t0=0.3, sv=0.2)
    rt, good = simulate(true, 20000, np.random.default_rng(3), dt=1e-3)
    start = np.random.default_rng(4).uniform(0, 1, len(rt))
    obs = np.floor(start + rt) - np.floor(start)
    f = fit(obs, good)
    for name in ("v", "a", "sv"):
        assert abs(getattr(f.params, name) - getattr(true, name)) < 4 * f.stderr[name] + 0.02 * getattr(true, name)
    assert f.params.t0 == pytest.approx(0.3, abs=0.15)
    assert f.eps < 0.01


def test_win_probability():
    assert win_probability(0.0) == pytest.approx(50.0)
    assert win_probability(3.0) + win_probability(-3.0) == pytest.approx(100.0)
    assert 80 < win_probability(4.0) < 90
