"""Contrôles du score et de la construction combinés de f-190."""
import numpy as np
import pandas as pd

from kit import f04 as F4
from kit import f132_suite as S


def test_regle_choix_unique():
    """Les quatre conditions de la règle durcie sont toutes nécessaires."""
    base = {"ligne": "F04", "IR_net": -1.2, "t_diff": np.nan, "beta_quotidien": 0.,
            "beta_mensuel": 0., "rotation_9.3_%/an": 250., "note": ""}
    candidat = {**base, "ligne": S.LIGNE, "IR_net": -1.0, "t_diff": 1.5}
    assert S.choisir(pd.DataFrame([base, candidat]))["ligne"] == S.LIGNE
    for changement in ({"t_diff": 1.49}, {"beta_quotidien": 0.101}, {"beta_mensuel": -0.101},
                       {"rotation_9.3_%/an": 400.}, {"IR_net": -1.101}):
        assert S.choisir(pd.DataFrame([base, {**candidat, **changement}]))["ligne"] == "F04"


def test_contexte_combine_1718():
    """Le contexte conserve le signal de f-132 et reçoit les quatre colonnes de f-172."""
    prep, enrichi, est = S.contexte_f190("v1718")
    f = min(prep["formations"])
    a, b = prep["formations"][f], enrichi["formations"][f]
    assert np.array_equal(a["signal"], b["signal"], equal_nan=True)
    assert b["styles"].shape[1] == a["styles"].shape[1] + 4
    assert b["arcana"].shape[1] == 4 and f in est
    assert f in enrichi["formations"] and prep["dates"][f].year == 2017
    assert F4.params().n_long == 136 and F4.params().n_short == 135
