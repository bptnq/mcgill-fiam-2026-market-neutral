"""Univers liquide : définition connue au mois t, rangs refaits dans l'univers, Ridge, lignes et règle de choix."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import univers_liquide as UL


def test_seuil_volume_quatre_lignes_moyennes_du_capital_initial():
    """271 lignes, 190 % de brut sur 1 Md$, 0,25 jour de volume : 28,0 M$ par jour."""
    assert UL.seuil_volume() == pytest.approx(1.90e9 / 271 / 0.25)
    assert 28.0e6 < UL.seuil_volume() < 28.1e6


def table_deux_mois():
    """Deux mois de cinq titres : capitalisations en M$, dollars échangés sur le mois."""
    eom = pd.to_datetime(["2020-01-31"] * 5 + ["2020-02-29"] * 5)
    return pd.DataFrame({"permno": [1, 2, 3, 4, 5] * 2, "eom": eom,
                         "me": [5000, 2500, 1500, 9000, np.nan, 2100, 1900, 8000, 9000, 3000],
                         "dolvol": [600e6, 400e6, 900e6, 100e6, 900e6, 600e6, 900e6, 900e6, 900e6, np.nan]})


def test_definir_univers_capitalisation_volume_et_top():
    t = table_deux_mois()
    seances = pd.Series([20, 19], index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
    u = UL.definir_univers(t, seances, me_min=2000, adv_min=25e6, top_n=2)
    assert u["adv21"].iloc[0] == pytest.approx(600e6 / 20) and u["adv21"].iloc[5] == pytest.approx(600e6 / 19)
    # janvier : 1 passe (30 M$/j), 2 a 20 M$/j, 3 est sous 2 Md$, 4 a 5 M$/j, 5 n'a pas de capitalisation
    assert u["liquide_2md"].tolist()[:5] == [True, False, False, False, False]
    # février : 1 passe, 2 sous 2 Md$, 3 et 4 passent, 5 sans volume
    assert u["liquide_2md"].tolist()[5:] == [True, False, True, True, False]
    assert u["top1000"].tolist()[:5] == [True, False, False, True, False]     # 9 000 et 5 000
    assert u["top1000"].tolist()[5:] == [False, False, True, True, False]     # 9 000 et 8 000


def test_univers_du_mois_t_ne_lit_pas_le_mois_suivant():
    t = table_deux_mois()
    seances = pd.Series([20, 19], index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
    u1 = UL.definir_univers(t, seances, me_min=2000, adv_min=25e6, top_n=2)
    t2 = t.copy()
    t2.loc[5:, ["me", "dolvol"]] = [1e6, 1e12]
    u2 = UL.definir_univers(t2, seances, me_min=2000, adv_min=25e6, top_n=2)
    assert u1.iloc[:5].equals(u2.iloc[:5])


def test_seances_par_mois():
    dates = pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-03"])
    s = UL.seances_par_mois(dates)
    assert s.to_dict() == {pd.Timestamp("2020-01-31"): 2, pd.Timestamp("2020-02-29"): 1}


def test_rangs_dans_l_univers_seulement():
    g = np.random.default_rng(0)
    n = 300
    eom = np.repeat(pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]).to_numpy(), n // 3)
    brut = g.normal(size=(n, 4))
    brut[g.random(size=brut.shape) < 0.1] = np.nan
    brut[:100, 3] = np.nan                                   # une variable vide un mois entier
    masque = g.random(n) < 0.4
    X = UL.rangs_dans(brut, eom, masque)
    assert np.isnan(X[~masque]).all() and not np.isnan(X[masque]).any()
    assert X[masque].min() >= -1 and X[masque].max() <= 1
    assert (X[masque & (np.arange(n) < 100), 3] == 0).all()
    for m in np.unique(eom):
        dans = masque & (eom == m)
        assert np.allclose(X[dans], UL.rang_bloc(brut[dans]))
        assert X[dans, 0].min() == -1 and X[dans, 0].max() == 1
    brut2 = brut.copy()
    brut2[~masque] = 1e9                                     # les titres hors univers ne changent rien
    assert np.array_equal(X[masque], UL.rangs_dans(brut2, eom, masque)[masque])


def test_rang_bloc_comme_le_kit():
    """Médiane du mois pour les trous, rangs denses ramenés dans [-1, 1]."""
    bloc = np.array([[3.0], [np.nan], [1.0], [1.0], [5.0]])
    r = UL.rang_bloc(bloc)[:, 0]
    # médiane de 3, 1, 1, 5 = 2 ; rangs denses de [3, 2, 1, 1, 5] : 2, 1, 0, 0, 3
    assert np.allclose(r, np.array([2, 1, 0, 0, 3]) / 3 * 2 - 1)


def test_ridge_walk_forward_synthetique():
    """Fenêtres du kit sur des lignes quelconques : prévisions de test et de validation, pénalité dans la grille."""
    g = np.random.default_rng(3)
    mois = pd.date_range("2015-01-31", "2026-07-31", freq="ME")
    n = 40
    cles = pd.DataFrame({"permno": np.tile(np.arange(n), len(mois)), "eom": np.repeat(mois.to_numpy(), n)})
    X = g.uniform(-1, 1, size=(len(cles), 5)).astype(np.float32)
    b = np.array([0.02, -0.01, 0.0, 0.015, 0.0])
    y = X @ b + g.normal(scale=0.02, size=len(cles))
    val, test, journal = UL.ridge_walk_forward(cles, X, y, "essai")
    mois_cible = test["eom"] + pd.offsets.MonthEnd(1)
    assert mois_cible.min() == pd.Timestamp("2021-01-31") and test["eom"].max() == pd.Timestamp("2026-07-31")
    assert len(test) == n * len(pd.date_range("2020-12-31", "2026-07-31", freq="ME"))
    vm = val["eom"] + pd.offsets.MonthEnd(1)
    assert vm.min() == pd.Timestamp("2019-01-31") and vm.max() == pd.Timestamp("2020-12-31")
    assert len(journal) == len(C.ANNEES_TEST) and all(x["alpha"] in UL.MP.ALPHAS_RIDGE for x in journal)
    s = test.merge(cles.assign(vrai=X @ b), on=["permno", "eom"])
    assert np.corrcoef(s["signal"], s["vrai"])[0, 1] > 0.8


def signaux():
    """Six lignes : deux dans les deux univers, deux dans liquide_2md seul, deux hors des deux."""
    return pd.DataFrame({"permno": np.arange(6), "eom": pd.Timestamp("2020-01-31"),
                         "actuelle": np.arange(6, dtype=float),
                         "liquide_2md": [1.0, 2.0, 3.0, 4.0, np.nan, np.nan],
                         "top1000": [5.0, 6.0, np.nan, np.nan, np.nan, np.nan],
                         "dans_liquide_2md": [True, True, True, True, False, False],
                         "dans_top1000": [True, True, False, False, False, False]})


def test_signal_de_ligne():
    s = signaux()
    assert UL.signal_de_ligne(s, "retenue")["signal_ligne"].tolist() == list(range(6))
    assert np.isnan(UL.signal_de_ligne(s, "actuelle_dans_top1000")["signal_ligne"].to_numpy()[2:]).all()
    assert UL.signal_de_ligne(s, "actuelle_dans_liquide_2md")["signal_ligne"].tolist()[:4] == [0, 1, 2, 3]
    x = UL.signal_de_ligne(s, "liquide_2md")["signal_ligne"].to_numpy()
    assert x[:4].tolist() == [1, 2, 3, 4] and np.isnan(x[4:]).all()
    assert UL.signal_de_ligne(s, "top1000")["signal_ligne"].notna().sum() == 2


def test_avec_univers_du_kit_ne_change_que_univers_et_styles():
    ctx = {"univers": np.array([True, False]), "styles": np.zeros((2, 4)), "beta_ex_ante": np.ones(2)}
    ctx_kit = {"univers": np.array([True, True]), "styles": np.ones((2, 4)), "beta_ex_ante": np.zeros(2)}
    p = UL.avec_univers_du_kit({"formations": {5: ctx}, "R": "R"}, {"formations": {5: ctx_kit}})
    assert p["R"] == "R" and p["formations"][5]["univers"].all() and (p["formations"][5]["styles"] == 1).all()
    assert (p["formations"][5]["beta_ex_ante"] == 1).all() and not ctx["univers"][1]
    with pytest.raises(ValueError):
        UL.avec_univers_du_kit({"formations": {5: ctx}}, {"formations": {6: ctx_kit}})


def test_capitalisations_medianes_par_jambe():
    dates = pd.to_datetime(["2021-01-04", "2021-01-05"])
    prep = {"permnos": np.array([10, 20, 30]), "dates": dates,
            "formations": {0: {"me_formation": np.array([1000.0, 2000.0, 3000.0])},
                           1: {"me_formation": np.array([4000.0, 5000.0, 6000.0])}}}
    res = {"positions": pd.DataFrame({"date": [dates[0], dates[0], dates[1], dates[1]],
                                      "permno": [10, 30, 20, 30], "poids": [0.01, -0.01, 0.01, -0.02]})}
    assert UL.capitalisations(res, prep) == {"me_mediane_long_M$": 3000.0, "me_mediane_short_M$": 4500.0}


def table_validation(ir_liquide=-1.0, beta_m_top=0.02, rotation_liquide=380.0):
    """Retenue à -1,31 ; une ligne d'information meilleure que tout, qui ne concourt pas."""
    lignes = [("retenue", -1.31, 0.00, -0.01, 390.0), ("liquide_2md", ir_liquide, 0.02, 0.05, rotation_liquide),
              ("top1000", -1.25, 0.01, beta_m_top, 350.0), ("actuelle_dans_liquide_2md", 2.0, 0.0, 0.0, 300.0),
              ("actuelle_dans_top1000", np.nan, np.nan, np.nan, np.nan)]
    return pd.DataFrame(lignes, columns=["ligne", "IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an"])


def test_choisir_regle_du_24_10():
    c = UL.choisir(table_validation())
    assert c["ligne"] == "liquide_2md" and c["candidats_qui_passent"] == ["liquide_2md", "top1000"]
    assert UL.choisir(table_validation(ir_liquide=-1.25))["ligne"] == "retenue"          # 0,06 de mieux seulement
    c = UL.choisir(table_validation(rotation_liquide=410.0))                             # sort par sa rotation
    assert c["ligne"] == "retenue" and c["meilleur_candidat"] == "top1000"
    c = UL.choisir(table_validation(ir_liquide=-1.15, beta_m_top=-0.11))                 # top1000 sort par son bêta
    assert c["candidats_qui_passent"] == ["liquide_2md"] and c["ligne"] == "liquide_2md"
    assert UL.choisir(table_validation(ir_liquide=np.nan, rotation_liquide=np.nan))["ligne"] == "retenue"
