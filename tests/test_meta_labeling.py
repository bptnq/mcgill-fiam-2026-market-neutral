"""Horloge des étiquettes du méta-modèle de taille."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


CHEMIN = Path(__file__).resolve().parents[1] / "sorties" / "meta_labeling" / "meta_labeling.py"
spec = importlib.util.spec_from_file_location("meta_labeling_experience", CHEMIN)
ml = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml)


def test_etiquette_attend_la_formation_suivante_et_compte_la_radiation():
    prep = {"R_total": np.array([[0.0], [0.10], [np.nan], [0.0]]),
            "derniere": np.array([1]), "sortie": np.array([-0.20])}
    assert ml.rendement_signe(prep, 0, 3, 0, 1) < 0
    assert ml.rendement_signe(prep, 0, 3, 0, -1) > 0


def test_une_etiquette_non_echue_bloque_la_fenetre_de_36_mois():
    dates = pd.bdate_range("2017-01-02", periods=37, freq="BMS")
    lignes = []
    for i, date in enumerate(dates):
        for sens in (-1, 1):
            d = {c: float(i % 4 + sens) for c in ml.COLS}
            d.update(date=date, fin_etiquette=dates[min(i + 1, 36)], etiquette=int(sens == 1))
            lignes.append(d)
    x = pd.DataFrame(lignes)
    x.loc[x["date"] == dates[35], "fin_etiquette"] = dates[36] + pd.Timedelta(days=1)
    p = ml.probabilites(x)
    assert p["p_logistique"].isna().all()
    assert p["p_lightgbm"].isna().all()


def test_multiplicateurs_des_deux_regles_fixes_et_des_modeles():
    t = pd.DataFrame({"j": [0, 1, 2], "vol_63": [0.04, 0.02, 0.03], "vol_252": [0.019, 0.02, np.nan],
                      "vol_63_precedente": [0.03, 0.009, 0.01], "p_logistique": [0.9, 0.2, np.nan],
                      "p_lightgbm": [1.2, -0.3, 0.5]})
    assert list(ml.multiplicateurs(t, ml.FIXE, 4)) == [0.75, 1.0, 1.0, 1.0]
    assert list(ml.multiplicateurs(t, ml.FIXE63, 4)) == [1.0, 0.75, 0.75, 1.0]
    assert np.allclose(ml.multiplicateurs(t, ml.V1, 4), [1.4, 0.7, 1.0, 1.0])
    assert np.allclose(ml.multiplicateurs(t, ml.V2, 4), [1.5, 0.5, 1.0, 1.0])
    avant = t.assign(p_logistique=np.nan)
    assert (ml.multiplicateurs(avant, ml.FIXE, 4) == 1.0).all()


def test_la_regle_tardive_n_est_pas_admissible():
    assert ml.FIXE63 in ml.NON_ADMISSIBLES and ml.FIXE not in ml.NON_ADMISSIBLES
