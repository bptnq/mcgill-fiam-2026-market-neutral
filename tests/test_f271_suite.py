"""Rangs de conviction, fenêtre de risque et reprise de f-271."""
import numpy as np
import pytest

from kit import f271_suite as S
from kit import skfolio_f132 as SK


def test_budgets_rangs_et_egalites():
    scores = np.array([2., 1., 2., 3.])
    permnos = np.array([20, 40, 10, 30])
    b = S.budgets_rang(scores, permnos, 1.)
    assert np.array_equal(b, np.array([3., 1., 2., 4.]) / 10)
    racine = S.budgets_rang(scores, permnos, .5)
    assert np.allclose(racine, np.sqrt(np.array([3., 1., 2., 4.])) / np.sqrt(np.arange(1, 5)).sum())
    assert np.isclose(b.sum(), 1.)


def test_fenetre_ignore_avenir():
    R = np.arange(40 * 3, dtype=float).reshape(40, 3) / 10000
    a = SK.fenetre(R, 20, 21, np.array([0, 2]), n=10)[0]
    R[21:] = -100
    b = SK.fenetre(R, 20, 21, np.array([0, 2]), n=10)[0]
    assert np.array_equal(a, b)


def test_budget_uniforme_utilise_f271():
    pytest.importorskip("skfolio")
    R = np.random.default_rng(7).normal(0, .01, (252, 5))
    nobs = np.full(5, 252)
    budget = np.ones(5) / 5
    a = S.poids_budget_conviction(R, nobs, budget)
    b = SK.poids_jambe(SK.BUDGET, R, nobs, np.ones(5))[0]
    assert np.allclose(a, b, atol=1e-10)
