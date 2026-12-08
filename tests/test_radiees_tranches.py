"""Denbury, novembre 2023 : une tranche ne doit pas rouvrir le titre après sa radiation."""
from dataclasses import replace

import numpy as np
import pandas as pd

from kit import config as C
from kit import moteur_rythmes as MR


def test_denbury_ne_rouvre_pas_a_la_tranche_suivante():
    """Le même ordre archivé T71 rouvre Denbury ; le gel corrigé le supprime."""
    dates = pd.bdate_range("2023-11-01", periods=4)
    contexte = {"fin_info": -1, "adv": np.array([1e9]), "vol": np.array([0.02]),
                "groupe": np.array([1], dtype=np.int8), "me_formation": np.array([1e3])}
    prep = {"dates": dates, "debut": str(dates[0].date()), "R": np.full((4, 1), np.nan),
            "permnos": np.array([19752]), "derniere": np.array([0]), "sortie": np.array([0.0338]),
            "bm": pd.DataFrame({"rf": 0.0, "bench": 0.0, "spx": 0.0}, index=dates)}
    cible = np.array([-0.04])
    poches = [{"part": 1.0, "calendrier": {0: contexte, 1: {**contexte, "fin_info": 0},
                                           2: {**contexte, "fin_info": 0}},
               "regle": lambda ctx, w, nav, pp: (cible.copy(), {"controle_neutralite": False})}]
    mandat = replace(C.MANDAT, n_min=0, n_max=1)
    pp = C.ParamsPortefeuille()
    ancien = MR.simuler({**prep, "exclure_radies": False}, poches, pp, C.ParamsCouts(),
                        fin=str(dates[-1].date()), mandat=mandat)["jour"]
    corrige = MR.simuler({**prep, "exclure_radies": True}, poches, pp, C.ParamsCouts(),
                         fin=str(dates[-1].date()), mandat=mandat)["jour"]
    assert ancien.loc[dates[1], "n"] == 1
    assert corrige.loc[dates[1], "n"] == 0
    assert ancien.loc[dates[2], "n_radies"] == 1
    assert corrige.loc[dates[2], "n_radies"] == 0
    assert ancien.loc[dates[3], "n_radies"] == 1
    assert corrige.loc[dates[3], "n_radies"] == 0
    np.testing.assert_array_equal(cible, [-0.04])
