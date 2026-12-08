"""Tests de kit.sorties_de_cote : cause d'une radiation, séance ex d'une distribution, préparation corrigée."""
from __future__ import annotations

import numpy as np
import pandas as pd

from kit import sorties_de_cote as S


def depots(*lignes):
    t = pd.DataFrame(lignes, columns=["form", "D", "items"])
    t["D"] = pd.to_datetime(t["D"])
    return t


L = pd.Timestamp("2017-12-28")


def test_fusion_par_formulaire_et_par_item_501():
    assert S.classer(depots(("DEFM14A", "2017-07-01", ""), ("8-K", "2017-12-29", "3.01,5.01")), L)[0] == "fusion"
    assert S.classer(depots(("8-K", "2018-01-03", "2.01,3.01,5.01")), L)[0] == "fusion"
    # item 5.01 loin de la clôture : pas une preuve de fusion
    assert S.classer(depots(("8-K", "2017-03-01", "5.01")), L)[0] == "inconnu"
    assert S.classer(depots(("SC 14D9/A", "2017-12-01", "")), L)[0] == "fusion"


def test_la_preuve_la_plus_recente_l_emporte():
    fusion_puis_faillite = depots(("425", "2017-03-01", ""), ("8-K", "2017-11-01", "1.03"))
    assert S.classer(fusion_puis_faillite, L)[0] == "performance"
    avis_puis_fusion = depots(("8-K", "2017-03-01", "3.01"), ("DEFM14A", "2017-09-01", ""))
    assert S.classer(avis_puis_fusion, L)[0] == "fusion"


def test_301_a_la_cloture_et_25nse_seuls():
    # un 8-K item 3.01 à la clôture accompagne une fusion : il ne prouve pas une radiation pour performance
    assert S.classer(depots(("8-K", "2017-12-29", "3.01")), L)[0] == "inconnu"
    assert S.classer(depots(("8-K", "2017-06-01", "3.01")), L)[0] == "performance"
    assert S.classer(depots(("25-NSE", "2017-12-29", "")), L)[0] == "performance"
    assert S.classer(depots(("25-NSE", "2017-12-29", ""), ("425", "2017-10-01", "")), L)[0] == "fusion"


def test_hors_fenetre_spac_et_vide():
    assert S.classer(depots(("DEFM14A", "2016-06-01", "")), L)[0] == "inconnu"
    assert S.classer(depots(("NT 10-Q", "2017-11-14", "")), L, sic="6770")[0] == "liquidation"
    assert S.classer(None, L)[0] == "inconnu"
    assert np.isnan(S.rendement_corrige("liquidation")) and np.isnan(S.rendement_corrige("inconnu"))
    assert S.rendement_corrige("fusion") == 0.0 and S.rendement_corrige("performance") == -0.30


def prep_jouet():
    """Deux mois de séances, trois titres : 0 a une scission le 5 octobre, 1 un petit dividende, 2 est radié."""
    dates = pd.bdate_range("2021-09-01", "2021-10-29")
    nT = len(dates)
    R = np.full((nT, 3), 0.001, dtype=np.float32)
    t_ex = int(np.searchsorted(dates, pd.Timestamp("2021-10-05")))
    R[t_ex, 0] = -0.49
    RT = R.copy()
    fin_oct = nT - 1
    RT[fin_oct, 0] = (1 + R[fin_oct, 0]) * (1 + 0.918) - 1         # résidu mensuel compté en fin de mois
    RT[fin_oct, 1] = (1 + R[fin_oct, 1]) * (1 + 0.008) - 1         # dividende ordinaire : non daté
    R[fin_oct - 3:, 2] = np.nan
    RT[fin_oct - 3:, 2] = np.nan
    return {"dates": dates, "R": R, "R_total": RT, "permnos": np.array([10, 11, 12]), "debut": "2021-10-01",
            "derniere": np.array([fin_oct, fin_oct, fin_oct - 4]), "sortie": np.array([np.nan, np.nan, np.nan]),
            "noms": pd.DataFrame({"ticker": ["A", "B", "C"], "company_name": ["a", "b", "c"]})}, t_ex, fin_oct


def test_distribution_datee_a_la_seance_ex_sans_changer_le_mois():
    prep, t_ex, fin = prep_jouet()
    d = S.distributions(prep)
    x = d[(d["j"] == 0) & (d["mois"] == "2021-10")].iloc[0]
    assert x["datee"] and int(x["seance_ex"]) == t_ex
    assert not d[(d["j"] == 1)]["datee"].any()
    RT0 = prep["R_total"].copy()
    ix = np.flatnonzero(prep["dates"].to_period("M") == "2021-10")
    p2, _, _ = _corriger_sans_edgar(prep)
    assert np.array_equal(prep["R_total"], RT0, equal_nan=True)                    # l'entrée n'est pas modifiée
    avant = np.prod(1 + RT0[ix, 0].astype(float))
    apres = np.prod(1 + p2["R_total"][ix, 0].astype(float))
    assert abs(avant - apres) < 1e-5
    assert abs(p2["R_total"][t_ex, 0] - ((1 - 0.49) * 1.918 - 1)) < 1e-5
    assert abs(p2["R_total"][fin, 0] - prep["R"][fin, 0]) < 1e-7
    assert np.array_equal(p2["R_total"][:, 1], RT0[:, 1], equal_nan=True)          # petit dividende : inchangé


def _corriger_sans_edgar(prep):
    """corriger() sans lire EDGAR : la radiation du titre 2 est classée fusion."""
    vrai = S.radiations
    S.radiations = lambda p, a, b: pd.DataFrame({"j": [2], "classe": ["fusion"]})
    try:
        return S.corriger(prep, "2021-10-01", "2021-10-29")
    finally:
        S.radiations = vrai


def test_sortie_corrigee_seulement_sans_rendement_du_panel():
    prep, _, _ = prep_jouet()
    p2, _, _ = _corriger_sans_edgar(prep)
    assert p2["sortie"][2] == 0.0 and np.isnan(prep["sortie"][2])
    assert np.isnan(p2["sortie"][0]) and np.isnan(p2["sortie"][1])
    prep["sortie"] = np.array([np.nan, np.nan, 0.12])
    S_rad = S.radiations
    # une sortie présente dans le panel n'est jamais une ligne à corriger
    S.radiations = lambda p, a, b: pd.DataFrame({"j": [2], "classe": ["panel"]})
    try:
        p3, _, _ = S.corriger(prep, "2021-10-01", "2021-10-29")
    finally:
        S.radiations = S_rad
    assert p3["sortie"][2] == 0.12


def test_drapeau_desactive_par_defaut():
    assert S.ACTIF is False
