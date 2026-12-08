"""Reprise des pistes des qualifications : rangs, mélanges, lissage, nettoyage, cible sur trois mois, règle de choix.

Données synthétiques seulement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import reprise_qualifs as RQ


def test_rang_centile_par_mois_et_manquants():
    """Le rang centile se calcule dans chaque mois ; un manquant reste manquant et ne compte pas."""
    eom = np.array(["a", "a", "a", "b", "b"])
    x = np.array([3.0, 1.0, np.nan, 10.0, 20.0])
    r = RQ.rang_centile(eom, x)
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(0.5) and np.isnan(r[2])
    assert r[3] == pytest.approx(0.5) and r[4] == pytest.approx(1.0)


def test_melange_garde_le_premier_rang_quand_le_second_manque():
    """0,75 / 0,25 des deux rangs ; le rang du Ridge seul là où le second signal manque (nano de l'étape 1)."""
    a = np.array([0.2, 0.8, 0.5])
    b = np.array([1.0, np.nan, 0.1])
    m = RQ.melanger(a, b, 0.75)
    assert m[0] == pytest.approx(0.75 * 0.2 + 0.25 * 1.0)
    assert m[1] == pytest.approx(0.8)
    assert m[2] == pytest.approx(0.75 * 0.5 + 0.25 * 0.1)


def test_lissage_trois_mois_sans_futur():
    """Moyenne des rangs de t, t-1 et t-2 du même titre ; un mois manquant sort de la moyenne ; t+1 ne change rien à t."""
    eom = pd.to_datetime(["2019-01-31", "2019-02-28", "2019-03-31", "2019-04-30", "2019-01-31", "2019-03-31"])
    permno = np.array([1, 1, 1, 1, 2, 2])
    r = np.array([0.1, 0.4, 0.7, 1.0, 0.9, 0.3])
    s = RQ.lisser(eom, permno, r)
    assert s[0] == pytest.approx(0.1)
    assert s[1] == pytest.approx(0.25)
    assert s[2] == pytest.approx(0.4)
    assert s[3] == pytest.approx(0.7)
    assert s[5] == pytest.approx(0.6)        # février manque pour le titre 2 : moyenne de janvier et mars
    r2 = r.copy()
    r2[3] = 0.0
    assert RQ.lisser(eom, permno, r2)[2] == pytest.approx(s[2])


def test_nettoyage_orthogonal_aux_expositions():
    """Le résidu mensuel est orthogonal à la constante et aux expositions dans chaque mois."""
    g = np.random.default_rng(0)
    n = 600
    eom = np.repeat(["m1", "m2", "m3"], n // 3)
    expo = np.column_stack([g.integers(0, 2, n), g.uniform(-1, 1, n)]).astype(float)
    s = 2.0 * expo[:, 0] - expo[:, 1] + g.normal(size=n)
    s[:5] = np.nan
    r = RQ.nettoyer(eom, s, expo)
    assert np.isnan(r[:5]).all() and not np.isnan(r[5:]).any()
    for m in ("m1", "m2", "m3"):
        k = (eom == m) & ~np.isnan(r)
        X = np.column_stack([np.ones(k.sum()), expo[k]])
        assert np.abs(X.T @ r[k]).max() < 1e-8


def test_cible_centree_dans_le_mois():
    """Moyenne nulle par mois parmi les lignes entraînables ; les autres lignes n'ont pas de cible."""
    y = np.array([0.1, 0.3, 5.0, -0.2, 0.0])
    eom = np.array([1, 1, 1, 2, 2])
    ok = np.array([True, True, False, True, True])
    c = RQ.cible_centree(y, eom, ok)
    assert np.isnan(c[2])
    assert c[0] == pytest.approx(-0.1) and c[1] == pytest.approx(0.1)
    assert c[3] == pytest.approx(-0.1) and c[4] == pytest.approx(0.1)


def test_rendement_compose_trois_mois_consecutifs():
    """Composé des cibles de t, t+1 et t+2 du même titre ; un mois absent rend la cible manquante."""
    cles = pd.DataFrame({
        "permno": [1, 1, 1, 1, 2, 2, 2],
        "eom": pd.to_datetime(["2019-01-31", "2019-02-28", "2019-03-31", "2019-04-30",
                               "2019-01-31", "2019-02-28", "2019-04-30"]),
        "ret_exc_lead1m": [0.10, 0.20, -0.10, 0.05, 0.01, 0.02, 0.03],
    })
    y = RQ.rendement_compose(cles, 3)
    assert y[0] == pytest.approx(1.1 * 1.2 * 0.9 - 1)
    assert y[1] == pytest.approx(1.2 * 0.9 * 1.05 - 1)
    assert np.isnan(y[2]) and np.isnan(y[3])
    assert np.isnan(y[4])                    # mars manque pour le titre 2


def test_masque_horizon_ne_deborde_pas():
    """Une ligne n'entre que si le troisième mois de sa cible tombe au plus tard à la fin de la fenêtre."""
    mc = pd.Series(pd.to_datetime(["2018-10-31", "2018-11-30", "2018-12-31"]))
    assert RQ.masque_horizon(mc, "2018-12-31", 3).tolist() == [True, False, False]


def test_moyenne_des_rangs_des_decalages():
    """La prévision de plusieurs décalages est la moyenne de leurs rangs centiles mensuels."""
    a = pd.DataFrame({"permno": [1, 2, 3], "eom": ["m"] * 3, "signal": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"permno": [1, 2, 3], "eom": ["m"] * 3, "signal": [30.0, 10.0, 20.0]})
    p = RQ.moyenne_des_rangs([a, b])
    assert p["signal"].tolist() == pytest.approx([(1 / 3 + 1) / 2, (2 / 3 + 1 / 3) / 2, (1 + 2 / 3) / 2])


def tableau(lignes):
    base = {"beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 300.0, "note": ""}
    return pd.DataFrame([{**base, **x} for x in lignes])


def test_choix_marge_et_filtres():
    """Le meilleur candidat qui passe les filtres remplace la retenue seulement avec 0,10 d'IR net de plus."""
    v = tableau([{"ligne": "retenue", "IR_net": -1.0},
                 {"ligne": "lgbm_8k", "IR_net": 0.5, "beta_mensuel": -0.15},          # sort par le bêta
                 {"ligne": "foret_8k", "IR_net": 0.4, "rotation_9.3_%/an": 410.0},     # sort par la rotation
                 {"ligne": "melange_e1_25", "IR_net": -0.95},
                 {"ligne": "melange_e1_50", "IR_net": -0.85}])
    c = RQ.choisir(v)
    assert c["meilleur_candidat"] == "melange_e1_50" and c["ligne"] == "melange_e1_50"
    v.loc[v["ligne"] == "melange_e1_50", "IR_net"] = -0.91
    c = RQ.choisir(v)
    assert c["meilleur_candidat"] == "melange_e1_50" and c["ligne"] == "retenue"


def test_choix_ignore_un_candidat_refuse_ou_absent():
    """Un candidat refusé par les contrôles (IR vide) ne passe pas ; sans candidat valide, la retenue reste."""
    v = tableau([{"ligne": "retenue", "IR_net": -1.0},
                 {"ligne": "reseau_8k", "IR_net": np.nan, "note": "refusé par les contrôles : test"}])
    c = RQ.choisir(v)
    assert c["ligne"] == "retenue" and c["meilleur_candidat"] is None
    assert c["candidats"]["reseau_8k"]["passe"] is False
