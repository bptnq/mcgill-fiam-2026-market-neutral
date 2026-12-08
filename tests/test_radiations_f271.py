"""Contrôles de la lecture descriptive des radiations f-271."""

import numpy as np
import pandas as pd

from kit.radiations_f271 import SCENARIOS, relever_sorties


def test_sorties_tenues_et_disponibilite_du_panel():
    dates = pd.date_range("2021-01-04", periods=3, freq="B")
    prep = {"dates": dates, "permnos": np.array([10, 20, 30]),
            "derniere": np.array([0, 1, 0]), "sortie": np.array([np.nan, -0.4, np.nan])}
    lignes = [(1, np.array([0, 1]), np.array([0.02, -0.03]), np.zeros(2)),
              (2, np.array([1, 2]), np.array([-0.025, -0.01]), np.zeros(2))]
    sorties = relever_sorties(prep, lignes)
    assert sorties["permno"].tolist() == [10, 20, 30]
    assert sorties["sens"].tolist() == ["long", "short", "short"]
    assert sorties["rendement_panel"].tolist() == [False, True, False]
    assert sorties["poids_abs"].tolist() == [0.02, 0.025, 0.01]
    assert SCENARIOS == {"moteur": (-0.30, 0.0), "prudente": (-1.0, 0.0), "neutre": (0.0, 0.0)}
