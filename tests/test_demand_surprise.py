"""Tests du module Demand Surprise : rien après la décision, croissance commune du panel retirée."""
import numpy as np
import pandas as pd

from kit import demand_surprise as DS


def _panel_synthetique(n_sem=140, n_tick=40, graine=1):
    rng = np.random.default_rng(graine)
    base = rng.lognormal(10, 1, n_tick)
    X = base * np.exp(rng.normal(0, 0.1, (n_sem, n_tick)).cumsum(axis=0) * 0.1)
    return X


def test_rien_apres_la_semaine_t():
    X = _panel_synthetique()
    t = 110
    V = DS.variables_source(X)
    Xs = X.copy()
    Xs[t + 1:] = 1e12
    Vs = DS.variables_source(Xs)
    for k in ("F1", "F2", "F3"):
        np.testing.assert_allclose(V[k][t], Vs[k][t], equal_nan=True)


def test_croissance_commune_du_panel_retiree():
    X = _panel_synthetique()
    croissance_panel = np.exp(np.linspace(0, 0.8, X.shape[0]))[:, None]   # le panel grossit pour tous
    g1 = DS.croissance(X, 13)
    g2 = DS.croissance(X * croissance_panel, 13)
    np.testing.assert_allclose(g1, g2, atol=2e-3, equal_nan=True)   # exact si le facteur est constant dans la fenêtre


def test_semaine_utilisable_respecte_le_delai():
    sem = pd.date_range("2020-01-03", periods=10, freq="W-FRI")
    # décision le lundi 13/01 : le vendredi 10/01 est publié le 13 (T+3), utilisable ; T+4 ne l'est pas
    assert sem[DS.semaine_utilisable(sem, pd.Timestamp("2020-01-13"), 3)] == pd.Timestamp("2020-01-10")
    assert sem[DS.semaine_utilisable(sem, pd.Timestamp("2020-01-13"), 4)] == pd.Timestamp("2020-01-03")
