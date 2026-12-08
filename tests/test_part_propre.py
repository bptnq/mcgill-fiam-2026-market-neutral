"""Part propre aux titres : régression, différence mensuelle, rang, règle de choix (données synthétiques)."""
import numpy as np
import pandas as pd

from kit import part_propre as P


def _donnees(n=1000, graine=0, alpha=2e-4):
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range("2017-01-02", periods=n)
    F = pd.DataFrame(rng.normal(0, 0.01, (n, len(P.FACTEURS))), index=dates, columns=P.FACTEURS)
    b = rng.normal(0, 0.5, len(P.FACTEURS))
    rf = np.full(n, 5e-5)
    y = alpha + F.to_numpy() @ b + rng.normal(0, 0.0005, n)
    jour = pd.DataFrame({"r_brut": y + rf, "rf": rf}, index=dates)
    return jour, F, b


def test_regression_retrouve_constante_et_expositions():
    jour, F, b = _donnees()
    out, pp = P.regression(jour, F)
    assert abs(out["part_propre_%/an"] - 100 * 252 * 2e-4) < 1.5
    assert abs(out["expo_quality"] - b[P.FACTEURS.index("Quality")]) < 0.05
    assert abs(out["expo_growth"] - b[P.FACTEURS.index("Growth")]) < 0.05
    # part propre quotidienne = rendement moins la part des facteurs : sa moyenne est la constante
    assert abs(pp.mean() * 252 * 100 - out["part_propre_%/an"]) < 1e-9
    assert out["jours"] == len(jour) and out["jours_sans_facteur"] == 0


def test_regression_ignore_les_jours_sans_facteur():
    jour, F, _ = _donnees()
    out, _ = P.regression(jour, F.iloc[10:])
    assert out["jours"] == len(jour) - 10 and out["jours_sans_facteur"] == 10


def test_difference_mensuelle():
    jour, F, _ = _donnees()
    _, a = P.regression(jour, F)
    d, t, n = P.t_difference(a + 1e-4, a)
    assert abs(d - 100 * 12 * 1e-4 * a.groupby(a.index.to_period("M")).size().mean()) < 1e-6
    assert n == a.index.to_period("M").nunique()
    assert np.isnan(P.t_difference(a, a)[1])          # deux séries identiques : t non défini


def test_spearman():
    x = np.arange(10.0)
    assert abs(P.spearman(x, x ** 3) - 1.0) < 1e-12
    assert abs(P.spearman(x, -x) + 1.0) < 1e-12
    assert np.isnan(P.spearman(x, np.ones(10)))


def test_regle_de_choix():
    f03 = pd.Series({"IR_part_propre_apres_frais": -0.3})
    base = {"statut": "variante", "marque": "", "note": "", "IR_part_propre_apres_frais": -0.1, "t_diff_ref": 1.6,
            "beta_quotidien": 0.02, "beta_mensuel": -0.05, "rotation_9.3_%/an": 250.0}
    assert P.eligible(pd.Series(base), f03)[0]
    for cle, val in (("t_diff_ref", 1.4), ("beta_mensuel", -0.11), ("rotation_9.3_%/an", 401.0),
                     ("IR_part_propre_apres_frais", -0.35), ("marque", "2019-2020 seul"), ("statut", "information")):
        assert not P.eligible(pd.Series({**base, cle: val}), f03)[0], cle
