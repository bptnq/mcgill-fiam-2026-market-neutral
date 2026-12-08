"""Postes XBRL trimestriels et variables comptables datées au dépôt (kit.historique.comptables), données synthétiques."""
import numpy as np
import pandas as pd
import pytest

from kit.historique import comptables as K


def _faits():
    """Une société : 10-K 2012, 10-Q du T1 2013 avec le comparatif du T1 2012, bilans aux deux dates."""
    T = pd.Timestamp
    lignes = [
        # (concept, début, fin, valeur, accession, formulaire, dépôt)
        ("Revenues", T("2012-01-01"), T("2012-12-31"), 1000.0, "k12", "10-K", T("2013-02-20")),
        ("Revenues", T("2012-01-01"), T("2012-03-31"), 200.0, "q112", "10-Q", T("2012-05-05")),
        ("Revenues", T("2013-01-01"), T("2013-03-31"), 300.0, "q113", "10-Q", T("2013-05-06")),
        ("NetIncomeLoss", T("2012-01-01"), T("2012-12-31"), 100.0, "k12", "10-K", T("2013-02-20")),
        ("NetIncomeLoss", T("2012-01-01"), T("2012-03-31"), 20.0, "q112", "10-Q", T("2012-05-05")),
        ("NetIncomeLoss", T("2013-01-01"), T("2013-03-31"), 40.0, "q113", "10-Q", T("2013-05-06")),
        ("Assets", pd.NaT, T("2012-03-31"), 4000.0, "q112", "10-Q", T("2012-05-05")),
        ("Assets", pd.NaT, T("2012-12-31"), 5000.0, "k12", "10-K", T("2013-02-20")),
        ("Assets", pd.NaT, T("2013-03-31"), 5500.0, "q113", "10-Q", T("2013-05-06")),
        ("StockholdersEquity", pd.NaT, T("2012-12-31"), 2000.0, "k12", "10-K", T("2013-02-20")),
        ("StockholdersEquity", pd.NaT, T("2013-03-31"), 2100.0, "q113", "10-Q", T("2013-05-06")),
    ]
    f = pd.DataFrame(lignes, columns=["concept", "debut", "fin", "valeur", "accn", "form", "depose"])
    f["cik"] = 42
    return f


def test_flux_sur_douze_mois_glissants_et_trimestre_seul():
    p = K.postes(_faits()).set_index("datadate")
    q1 = p.loc[pd.Timestamp("2013-03-31")]
    assert q1["sale"] == pytest.approx(1000 + 300 - 200)          # exercice + cumul de l'année - cumul de l'an passé
    assert q1["sale_q"] == pytest.approx(300)
    assert q1["ni"] == pytest.approx(100 + 40 - 20)
    assert p.loc[pd.Timestamp("2012-12-31"), "sale"] == pytest.approx(1000)
    assert q1["at"] == pytest.approx(5500)
    assert q1["dispo"] == pd.Timestamp("2013-05-06")


def test_une_cloture_ne_sert_qu_a_partir_du_mois_de_son_depot():
    p = K.postes(_faits())
    v = K.caracteristiques(p)
    me = pd.DataFrame({"permno": 1, "eom": pd.date_range("2013-01-31", "2013-07-31", freq="ME"), "me": 10_000.0})
    me["me_company"] = me["me"]
    lien = me[["permno", "eom"]].assign(cik=42)
    m = K.au_mois(v, me, lien).set_index("eom")
    # le 10-K 2012 est déposé le 20 février : en janvier, seule la clôture de mars 2012 est connue
    assert m.loc[pd.Timestamp("2013-01-31"), "datadate"] == pd.Timestamp("2012-03-31")
    assert m.loc[pd.Timestamp("2013-02-28"), "datadate"] == pd.Timestamp("2012-12-31")
    assert m.loc[pd.Timestamp("2013-04-30"), "datadate"] == pd.Timestamp("2012-12-31")
    # le 10-Q du T1 2013 est déposé le 6 mai : il sert dès la fin de mai
    assert m.loc[pd.Timestamp("2013-05-31"), "datadate"] == pd.Timestamp("2013-03-31")
    # ratio au marché : actifs (millions) / capitalisation (millions)
    assert m.loc[pd.Timestamp("2013-05-31"), "at_me"] == pytest.approx(5500 / 1e6 / 10_000)
    # croissance des actifs sur un an, lue sur la clôture d'un an plus tôt
    assert m.loc[pd.Timestamp("2013-05-31"), "at_gr1"] == pytest.approx(5500 / 4000 - 1)


def test_valeur_d_un_depot_futur_jamais_lue():
    f = _faits()
    # un 10-K/A déposé en 2014 restate 2012 : le premier dépôt reste la valeur, l'amendement n'existe pas encore
    rest = pd.DataFrame([("Revenues", pd.Timestamp("2012-01-01"), pd.Timestamp("2012-12-31"), 9999.0, "ka", "10-K/A",
                          pd.Timestamp("2014-03-01"))], columns=["concept", "debut", "fin", "valeur", "accn", "form", "depose"])
    rest["cik"] = 42
    f2 = pd.concat([f, rest]).sort_values(["cik", "concept", "debut", "fin", "depose"]).drop_duplicates(
        ["cik", "concept", "debut", "fin"], keep="first")             # règle de xbrl.lire : premier dépôt
    p = K.postes(f2).set_index("datadate")
    assert p.loc[pd.Timestamp("2012-12-31"), "sale"] == pytest.approx(1000)
