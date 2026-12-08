"""Seconde validation 2017-2018 (règle du 24/10, 14:35) : Ridge sans cible de l'année prévue, pénalité de 2021,
regroupement des deux périodes sans la seconde construction initiale."""
import numpy as np
import pandas as pd
import pytest

from kit import validation_2017_2018 as V


def cles_synthetiques(n=40, k=5, graine=0):
    g = np.random.default_rng(graine)
    eoms = pd.date_range("2015-01-31", "2018-11-30", freq="ME")
    cles = pd.DataFrame({"permno": np.tile(np.arange(n), len(eoms)), "eom": np.repeat(eoms, n)})
    cles["date"] = cles["eom"]
    cles["ret_exc_lead1m"] = g.normal(0, 0.1, len(cles))
    return cles, g.uniform(-1, 1, (len(cles), k)).astype(np.float32)


def test_ridge_ne_voit_aucune_cible_de_l_annee_prevue():
    cles, X = cles_synthetiques()
    p1, info = V.ridge_annee(cles, X, 2017, 10.0)
    cles2 = cles.copy()
    cles2.loc[(cles2["eom"] + pd.offsets.MonthEnd(1)) >= "2017-01-01", "ret_exc_lead1m"] = 9.9
    p2, _ = V.ridge_annee(cles2, X, 2017, 10.0)
    assert np.allclose(p1["ridge"], p2["ridge"])
    assert info["derniere_cible_train"] == "2016-12-31" and info["premier_eom_prevision"] == "2016-12-31"
    assert p1["mois_cible"].min() == pd.Timestamp("2017-01-31") and p1["mois_cible"].max() == pd.Timestamp("2017-12-31")
    assert len(p1) == 12 * 40


def test_penalite_de_l_annee_de_test_2021():
    j = [{"annee_test": 2022, "alpha_ridge": 1.0}, {"annee_test": 2021, "alpha_ridge": 5e7}]
    assert V.penalite(j) == 5e7


def test_regroupement_sans_seconde_construction_initiale():
    def periode(debut, rotations):
        jour = pd.DataFrame({"r_net": 0.0}, index=pd.bdate_range(debut, periods=5))
        return {"jour": jour, "rebal": pd.DataFrame({"rotation": rotations}), "formations": [{"n": 1}] * len(rotations)}
    a, b = periode("2018-12-24", [0.95, 0.1, 0.2]), periode("2019-01-02", [0.95, 0.3])
    r = V.regrouper_series(a, b)
    assert r["rebal"]["rotation"].tolist() == [0.95, 0.1, 0.2, 0.3]     # resume() retire ensuite la première
    assert len(r["jour"]) == 10 and len(r["formations"]) == 5
    with pytest.raises(ValueError):
        V.regrouper_series(b, a)


def test_candidats_figes_par_la_regle():
    assert list(V.LIGNES) == ["F03", "f-015_mv190_k2", "f-015_mv190_k4", "f-015_mv190_k8", "f-016_mv190_b60_k8"]
    assert V.LIGNES["f-016_mv190_b60_k8"] == (8.0, True) and V.LIGNES["F03"] == (None, False)
