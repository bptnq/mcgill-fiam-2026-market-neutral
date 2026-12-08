"""Sélection et choix gelés de f-320 à f-322."""

import numpy as np
import pandas as pd

from kit import portefeuille as PF
from kit import tampon_asym as TA


def test_origine_reproduit_le_tampon_courant():
    s = np.arange(200, 0, -1, dtype=float)
    elig = np.ones(len(s), bool)
    for sens in (1, -1):
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            deja = rng.random(len(s)) < .25
            a, d = TA.choisir_jambe(s, elig, deja, 20, 5, sens)
            b = PF.choisir_jambe(s, elig, deja, 20, 5, sens)
            assert np.array_equal(a, b) and d == 0


def test_sorties_asymetriques_et_entree_selective():
    s = np.arange(100, 0, -1, dtype=float)
    elig = np.ones(100, bool)
    deja = np.zeros(100, bool)
    deja[[12, 42, 65, 87]] = True
    large, _ = TA.choisir_jambe(s, elig, deja, 10, 8, 1)
    etroit, _ = TA.choisir_jambe(s, elig, deja, 10, 3, 1)
    assert 65 in large and 65 not in etroit
    assert 87 not in large
    assert len(large) == len(etroit) == 10
    a, d = TA.choisir_jambe(s, elig, deja, 10, 5, 1, True, minimum=5)
    assert 5 <= len(a) < 10 and d == 0
    b, d = TA.choisir_jambe(s, elig, np.array([False] * 9 + [True] + [False] * 90),
                            10, 5, 1, True, minimum=9)
    assert len(b) == 9 and d > 0
    assert np.array_equal(TA.choisir_jambe(s, elig, np.zeros(100, bool), 10, 5, 1, True)[0],
                          PF.choisir_jambe(s, elig, np.zeros(100, bool), 10, 5, 1))


def test_choix_independant_du_futur():
    s = np.linspace(1, -1, 250)
    elig = np.ones(250, bool)
    w = np.zeros(250)
    w[[5, 20, 100, 220]] = [1, 1, -1, -1]
    ctx = {"date": pd.Timestamp("2019-01-02"), "seance": 300}
    pp = type("Params", (), {"n_long": 100, "n_short": 100})()
    futur = np.random.default_rng(1).normal(size=(40, 250))
    avant = {}
    for nom in TA.PARAMETRES:
        a = TA.crochet_noms(nom, [])(s, elig.copy(), elig.copy(), w, ctx, pp)
        futur[:] = np.random.default_rng(2).normal(size=futur.shape)
        b = TA.crochet_noms(nom, [])(s, elig.copy(), elig.copy(), w, ctx, pp)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        avant[nom] = a
    assert len(avant) == 4


def test_regle_de_choix():
    lignes = []
    for nom, ir, t in ((TA.ORIGINE, -.63, np.nan), (TA.VARIANTES[0], -.50, 1.6),
                       (TA.VARIANTES[1], -.40, 1.4), (TA.VARIANTES[2], -.51, 1.7)):
        lignes.append({"ligne": nom, "IR_net": ir, "t_diff": t, "beta_quotidien": 0.01,
                       "beta_mensuel": -.02, "rotation_9.3_%/an": 250,
                       "frais_%VL/an": 1.5, "note": ""})
    choix = TA.choisir(pd.DataFrame(lignes))
    assert choix["ligne"] == TA.VARIANTES[0]
    assert not choix["candidats"][TA.VARIANTES[1]]["admissible"]
