"""Contrôle de la règle descriptive et de l'attribution sans nouveau livre."""

import numpy as np
import pandas as pd

from kit.fusions_f271 import attribution_ir, identifier


def test_seuil_strict_et_manquant():
    assert not identifier(np.nan)
    assert not identifier(0.15)
    assert identifier(0.150001)


def test_retrait_pnl_sur_la_seance_exacte(monkeypatch):
    jours = pd.DataFrame({"r_net": [0.01, 0.02], "nav": [1.01e9, 1.0302e9]},
                         index=pd.to_datetime(["2021-01-04", "2021-01-05"]))
    sorties = pd.DataFrame({"date_sortie": [jours.index[1]], "sens": ["short"],
                            "compatible_opa": [True], "pnl_sortie_usd": [-10.1e6]})
    monkeypatch.setattr("kit.fusions_f271.RP.stats_serie", lambda r, j: {"ir": float(r.iloc[1])})
    resultat = attribution_ir(jours, sorties)
    assert np.isclose(resultat["ir_base"], 0.02)
    assert np.isclose(resultat["ir_sans_short"], 0.03)
    assert np.isclose(resultat["ir_sans_long"], 0.02)


def test_colonne_de_classement_change_seulement_les_sorties_choisies(monkeypatch):
    jours = pd.DataFrame({"r_net": [0.01, 0.02], "nav": [1.01e9, 1.0302e9]},
                         index=pd.to_datetime(["2021-01-04", "2021-01-05"]))
    sorties = pd.DataFrame({"date_sortie": [jours.index[1]], "sens": ["long"],
                            "compatible_opa": [False], "enveloppe_large": [True],
                            "pnl_sortie_usd": [10.1e6]})
    monkeypatch.setattr("kit.fusions_f271.RP.stats_serie", lambda r, j: {"ir": float(r.iloc[1])})
    assert np.isclose(attribution_ir(jours, sorties)["ir_sans_long"], 0.02)
    assert np.isclose(attribution_ir(jours, sorties, "enveloppe_large")["ir_sans_long"], 0.01)
