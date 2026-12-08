"""Tests des variables Carbon Arc point dans le temps et du tri du catalogue, sur données factices (sans réseau)."""
import numpy as np
import pandas as pd
import pytest

from kit import carbon_arc_tri as T
from kit import carbon_arc_variables as V
from kit import carbon_arc_variantes as CAV
from kit.carbon_arc_jeux import Tache, correspondance, cle


def jeu(resolution="week", delai=3, type_="flux"):
    return V.Jeu("x", Tache("t", "CA0000", 1, "2015-01-01", resolution=resolution), delai, "valeur", type_)


def test_controle_signale_un_lot_brut_absent(monkeypatch, tmp_path):
    """Un lot absent avertit sans masquer une autre erreur de lecture."""
    monkeypatch.setattr(CAV, "CACHE", tmp_path)
    monkeypatch.setattr(CAV.CV, "JEUX", {"ca0043a": jeu()})
    monkeypatch.setattr(CAV.CV, "formations_panel", lambda: pd.DataFrame())

    def absent(_):
        raise FileNotFoundError("CA0043A : aucun lot téléchargé")

    monkeypatch.setattr(CAV.CV, "serie_longue", absent)
    controle = CAV.controle_point_dans_le_temps(ecrire=False)
    assert controle["ca0043a"]["absent"]
    assert "aucun lot téléchargé" in controle["ca0043a"]["avertissement"]

    def autre_erreur(_):
        raise FileNotFoundError("correspondance manquante")

    monkeypatch.setattr(CAV.CV, "serie_longue", autre_erreur)
    with pytest.raises(FileNotFoundError, match="correspondance manquante"):
        CAV.controle_point_dans_le_temps(ecrire=False)


def long_factice(n=20, debut="2016-01-01", fin="2020-12-31", resolution="week"):
    """Le titre i croît de i % par an ; semaines datées du vendredi."""
    pas = "W-FRI" if resolution == "week" else "ME"
    p = pd.date_range(debut, fin, freq=pas)
    an = (p - p[0]).days / 365.25
    lignes = [pd.DataFrame({"permno": 100 + i, "fin": p, "valeur": 100.0 * (1 + i) * (1.0 + 0.01 * i) ** an})
              for i in range(n)]
    return pd.concat(lignes, ignore_index=True)


def formations_factices(n=20, mois=("2018-06-30", "2019-03-31")):
    lignes = []
    for e in mois:
        e = pd.Timestamp(e)
        lim = e - pd.offsets.BDay(0) if e.weekday() < 5 else e - pd.offsets.BDay(1)
        for i in range(n):
            lignes.append({"permno": 100 + i, "eom": e, "limite": lim, "gics": (45 if i % 2 else 25) * 1_000_000})
    return pd.DataFrame(lignes)


def test_croissance_retrouve_le_taux_annuel():
    v = V.variables_jeu(long_factice(), jeu(), formations_factices())
    g = v[v["eom"] == "2018-06-30"].set_index("permno")["x_croissance"]
    attendu = np.log(1.0 + 0.01 * (g.index - 100))
    assert np.allclose(g.to_numpy(), attendu, atol=2e-3)


def test_parts_somment_a_un_et_accel_nulle_a_taux_constant():
    v = V.variables_jeu(long_factice(), jeu(), formations_factices())
    g = v[v["eom"] == "2018-06-30"]
    assert g["x_part"].sum() == pytest.approx(1.0)
    assert np.allclose(g["x_accel"].to_numpy(), 0.0, atol=2e-3)


def test_insensible_a_ce_qui_suit_la_seance_f_moins_1():
    base = long_factice()
    f = formations_factices()
    v1 = V.variables_jeu(base, jeu(delai=5), f)
    modif = base.copy()
    lim = f["limite"].min()
    apres = modif["fin"] + pd.Timedelta(days=5) > lim
    modif.loc[apres, "valeur"] *= 7.0
    v2 = V.variables_jeu(modif, jeu(delai=5), f)
    a, b = v1[v1["eom"] == f["eom"].min()], v2[v2["eom"] == f["eom"].min()]
    cols = ["x_croissance", "x_accel", "x_part", "x_secteur"]
    assert np.allclose(a[cols].to_numpy(), b[cols].to_numpy(), equal_nan=True)


def test_delai_retarde_la_derniere_periode_lue():
    f = formations_factices(mois=("2018-06-30",))
    v0 = V.variables_jeu(long_factice(), jeu(delai=0), f)
    v9 = V.variables_jeu(long_factice(), jeu(delai=9), f)
    lim = f["limite"].iloc[0]
    assert (v0["dispo_lue"] <= lim).all() and (v9["dispo_lue"] <= lim).all()
    assert v9["periode_lue"].iloc[0] < v0["periode_lue"].iloc[0]


def test_trous_rendent_la_fenetre_invalide():
    base = long_factice(n=6)
    trou = (base["permno"] == 100) & (base["fin"].between("2018-03-01", "2018-06-30"))
    base = base[~trou]
    v = V.variables_jeu(base, jeu(), formations_factices(n=6, mois=("2018-06-30",)))
    assert np.isnan(v.set_index("permno").loc[100, "x_croissance"])


def test_type_niveau_donne_une_difference_sans_part():
    base = long_factice(n=6, resolution="month")
    base["valeur"] = 3.0 + (base["permno"] - 100) * 0.1 * (base["fin"].dt.year - 2016)
    v = V.variables_jeu(base, jeu(resolution="month", type_="niveau"), formations_factices(n=6, mois=("2019-03-31",)))
    assert v["x_part"].isna().all()
    g = v.set_index("permno")["x_croissance"]
    assert g.loc[103] == pytest.approx(0.3, abs=1e-9)


def test_rang_secteur_centre_par_groupe():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, np.nan])
    g = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    r = V.rang_centre_groupes(x, g)
    assert r[0] == -1 and r[4] == 1 and r[5] == -1 and r[9] == 1 and np.isnan(r[10])


def test_debut_historique_du_catalogue():
    assert T.debut_historique("03-2026-Present") == 2026
    assert T.debut_historique("Block: 2009 - Present, Aggregated: 2012 - Present") == 2009
    assert T.debut_historique("None") is None


def test_couverture_compte_les_grandes_valeurs():
    tp = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "permno": [1, 2, 3], "me_max": [5000.0, 100.0, 2500.0]})
    c = T.couverture(["AAA", "BBB", "ZZZ", "ABF LN"], tp)
    assert c == {"tickers_carte": 4, "tickers_us": 3, "permno": 2, "permno_2md": 1}


def test_correspondance_signale_un_ticker_reattribue():
    panel = pd.DataFrame({"permno": [1, 2, 3], "eom": pd.to_datetime(["2016-01-31", "2023-01-31", "2023-01-31"]),
                          "ticker": ["S", "S", "AB"], "me": [3000.0, 3000.0, 600.0], "gics": [5e7, 4.5e7, 2.5e7]})
    carte = [{"label": "S", "carc_id": 10}, {"label": "AB", "carc_id": 11}, {"label": "XX LN", "carc_id": 12}]
    c = correspondance(carte, panel).set_index("T")
    assert bool(c.loc["S", "ticker_multi_permno"].all()) and not bool(c.loc["AB", "ticker_multi_permno"])


def test_cle_de_lot_stable_et_sensible_a_la_requete():
    t = Tache("t", "CA0000", 1, "2015-01-01")
    assert cle(t, ["B", "A"]) == cle(t, ["A", "B"])
    assert cle(t, ["A"]) != cle(Tache("t", "CA0000", 2, "2015-01-01"), ["A"])


def test_evenements_absents_comptent_zero_apres_la_premiere_ligne():
    base = long_factice(n=6)
    base = base[~((base["permno"] == 100) & base["fin"].between("2018-04-01", "2018-05-31"))]
    sans = V.variables_jeu(base, jeu(), formations_factices(n=6, mois=("2018-06-30",))).set_index("permno")
    j0 = V.Jeu("x", Tache("t", "CA0000", 1, "2015-01-01"), 3, "valeur", zeros=True)
    avec = V.variables_jeu(base, j0, formations_factices(n=6, mois=("2018-06-30",))).set_index("permno")
    assert np.isnan(sans.loc[100, "x_croissance"]) and avec.loc[100, "x_croissance"] < sans.loc[101, "x_croissance"]


def test_evenements_sans_ligne_recente_gardent_le_meme_calendrier():
    base = long_factice(n=6)
    base = base[~((base["permno"] == 100) & (base["fin"] > "2018-11-02"))]
    f = formations_factices(n=6, mois=("2019-06-30",))
    j0 = V.Jeu("x", Tache("t", "CA0000", 1, "2015-01-01"), 1, "valeur", zeros=True)
    limite = f["limite"].iloc[0]
    a = V.variables_jeu(base, j0, f).set_index("permno")
    b = V.variables_jeu(base[base["fin"] + pd.Timedelta(days=1) <= limite], j0, f).set_index("permno")
    cols = ["x_croissance", "x_accel", "x_part", "x_secteur"]
    assert np.allclose(a[cols].to_numpy(), b[cols].to_numpy(), equal_nan=True)


def test_f061_garde_le_score_f03_quand_la_variable_est_absente_du_mois():
    p = pd.DataFrame({"permno": [1, 2, 1, 2], "eom": pd.to_datetime(["2020-01-31"] * 2 + ["2020-02-29"] * 2),
                      "ridge": [0.3, -0.1, 0.2, -0.2]})
    v = p[["permno", "eom"]].assign(ca0030_part=[np.nan, np.nan, 0.1, 0.3])
    r = CAV.combiner(p, v, "ca0030_part")
    assert np.array_equal(r.loc[r.eom == "2020-01-31", "ridge"], p.loc[p.eom == "2020-01-31", "ridge"])


def test_lignes_f03_au_rendement_de_prix_et_f04_en_information():
    assert CAV.RENDEMENT_TOTAL_F03 is False
    assert CAV.LIGNES_F04 == {"F04": CAV.REFERENCE, "f-060_ca_bloc_F04": CAV.LIGNE_BLOC}
    assert set(CAV.LIGNES_F04).isdisjoint(CAV.CANDIDATS)


def test_lecture_du_test_f04_refusee_sans_validation_committee(tmp_path, monkeypatch):
    monkeypatch.setattr(CAV, "SORTIE", tmp_path)
    with pytest.raises(SystemExit):
        CAV.test_f04()
