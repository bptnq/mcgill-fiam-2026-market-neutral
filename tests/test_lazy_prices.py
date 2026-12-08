"""Lazy prices : nettoyage des 10-K, sections, similarités, date d'usage d'un 10-K, seuil de 2 Md$, mélange."""
import numpy as np
import pandas as pd

from kit import lazy_prices as LP
from kit import lazy_textes as LT

HTML = b"""<html><head><title>x</title></head><body>
<ix:header><ix:hidden>secret 123</ix:hidden></ix:header>
<table><tr><td>Item 1A.</td><td>Risk Factors</td></tr></table>
<p>Our business faces competition and regulation.</p>
<table><tr><td>Revenue</td><td>1,234,567</td><td>2,345,678</td></tr></table>
<div>Item 1B.&nbsp;Unresolved Staff Comments</div>
<p>None.</p></body></html>"""


def test_nettoyage_garde_les_titres_et_retire_les_chiffres():
    t = LT.nettoyer(HTML)
    lignes = t.split("\n")
    assert "Item 1A." in lignes and "Risk Factors" in lignes
    assert "1,234,567" not in t and "secret" not in t
    assert "Item 1B. Unresolved Staff Comments" in lignes


def test_section_prend_la_paire_la_plus_longue():
    texte = "\n".join(["Item 1A. Risk Factors", "Item 1B.", "Item 1A.", "risque " * 50, "Item 2. Properties", "x"])
    s = LP.section(texte, "rf")
    assert "risque" in s and s.startswith("Item 1A.") and "Properties" not in s
    assert LP.section("rien ici", "mda") == ""
    # "Item 7A" ne lance pas la section 7
    t7 = "\n".join(["Item 7A. Market risk", "abc", "Item 8."])
    assert LP.section(t7, "mda") == ""


def test_similarites_bornees_et_symetriques():
    v = LP.mots_vides()
    a = LP.compter("the revenue grew strongly revenue margins", v)
    b = LP.compter("revenue fell sharply margins", v)
    assert "the" not in a
    assert np.isclose(LP.cosinus(a, a), 1.0) and np.isclose(LP.jaccard(a, a), 1.0)
    assert 0 < LP.cosinus(a, b) < 1 and np.isclose(LP.cosinus(a, b), LP.cosinus(b, a))
    assert np.isclose(LP.jaccard(a, b), 2 / 6)
    assert np.isnan(LP.cosinus(a, LP.compter("", v)))


def _sim():
    return pd.DataFrame({"cik": [7, 7, 8], "accession": ["a1", "a2", "b1"],
                         "date_depot": pd.to_datetime(["2018-02-20", "2019-02-28", "2018-06-15"]),
                         "precedent": [None, "a1", None], "sim_cos": [np.nan, 0.9, 0.8], "sim_jac": [np.nan, 0.5, 0.4],
                         "sim_rf": [np.nan, 0.95, np.nan], "sim_mda": [np.nan, 0.85, np.nan]})


def test_un_10k_sert_apres_son_depot_et_moins_d_un_an():
    dates = pd.bdate_range("2018-01-01", "2019-12-31")
    cles = pd.DataFrame({"permno": [1, 1, 1, 2, 2], "eom": pd.to_datetime(["2019-01-31", "2019-02-28", "2019-03-31",
                                                                           "2019-05-31", "2019-06-30"])})
    lien = pd.DataFrame({"permno": [1, 1, 1, 2, 2], "eom": cles["eom"], "cik": [7, 7, 7, 8, 8]})
    me = np.array([5000.0, 5000.0, 5000.0, 5000.0, 5000.0])
    v = LP.variables_mensuelles(cles, dates, _sim(), lien, me)
    assert np.isnan(v.loc[0, "sim_cos"])                    # 2019-01 : le 10-K de 2018 n'a pas de précédent
    assert v.loc[1, "sim_cos"] == 0.9                      # déposé le 28/02, f = 01/03 : connu à temps
    assert v.loc[2, "sim_cos"] == 0.9
    assert v.loc[3, "sim_cos"] == 0.8                      # 2018-06-15 -> f = 2019-06-03 : moins de 366 jours
    assert np.isnan(v.loc[4, "sim_cos"])                   # f = 2019-07-01 : plus d'un an, plus rien


def test_depot_le_jour_de_f_attend_le_mois_suivant():
    dates = pd.bdate_range("2019-01-01", "2019-12-31")
    sim = _sim()
    sim.loc[1, "date_depot"] = pd.Timestamp("2019-03-01")  # f de février = 01/03 : pas avant f
    cles = pd.DataFrame({"permno": [1], "eom": pd.to_datetime(["2019-02-28"])})
    lien = pd.DataFrame({"permno": [1], "eom": cles["eom"], "cik": [7]})
    v = LP.variables_mensuelles(cles, dates, sim, lien, np.array([5000.0]))
    assert np.isnan(v.loc[0, "sim_cos"])


def test_rien_sous_deux_milliards():
    dates = pd.bdate_range("2019-01-01", "2019-12-31")
    cles = pd.DataFrame({"permno": [1, 1], "eom": pd.to_datetime(["2019-03-31", "2019-04-30"])})
    lien = pd.DataFrame({"permno": [1, 1], "eom": cles["eom"], "cik": [7, 7]})
    v = LP.variables_mensuelles(cles, dates, _sim(), lien, np.array([1999.0, 2000.0]))
    assert np.isnan(v.loc[0, "sim_cos"]) and v.loc[1, "sim_cos"] == 0.9


def test_melange_a_poids_nul_garde_l_ordre_de_la_prevision():
    rng = np.random.default_rng(1)
    pred = pd.DataFrame({"permno": np.arange(50), "eom": pd.Timestamp("2019-01-31"), "ridge": rng.normal(size=50)})
    v = pd.DataFrame({"permno": np.arange(50), "eom": pd.Timestamp("2019-01-31"),
                      "sim_cos": np.where(rng.uniform(size=50) < 0.3, np.nan, rng.uniform(size=50))})
    s0 = LP.combiner(pred, v, poids=0.0)
    assert (np.argsort(s0["ridge"].to_numpy()) == np.argsort(pred["ridge"].to_numpy())).all()
    s = LP.combiner(pred, v)
    sans = v["sim_cos"].isna().to_numpy()
    from kit import reaction_resultats as RR
    assert np.allclose(s["ridge"].to_numpy()[sans], 0.75 * RR.rang_centre(pred["ridge"].to_numpy())[sans])
