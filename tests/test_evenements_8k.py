"""Événements 8-K d'EDGAR : date publique, rattachement, fenêtres, lignes sans lien, départage des shorts."""
import numpy as np
import pandas as pd

from kit import config as C
from kit import evenements_8k as E8


def _depots():
    return pd.DataFrame({
        "cik": [10, 10, 10, 10, 20, 10],
        "accession": ["a", "b", "c", "d", "e", "f"],
        "form": ["8-K", "8-K", "8-K", "8-K", "8-K", "8-K/A"],
        "date_depot": pd.to_datetime(["2019-03-29", "2019-03-29", "2019-01-15", "2018-10-02", "2019-03-01",
                                      "2019-03-05"]),
        # b : acceptation datée du lendemain du dépôt (UTC), elle passe au mois suivant
        "acceptation": pd.to_datetime(["2019-03-29 15:00", "2019-03-30 01:10", "2019-01-15 12:00",
                                       "2018-10-02 09:00", "2019-03-01 10:00", "2019-03-05 10:00"]),
        "date_rapport": ["", "", "", "", "", ""],
        "items": ["5.02,9.01", "4.02", "2.02,9.01", "1.01,8.01", "3.01", "5.02"],
    })


def _lien():
    eoms = pd.date_range("2015-01-31", "2019-04-30", freq="ME")
    return pd.concat([pd.DataFrame({"permno": 1, "eom": eoms, "cik": 10, "source": "x"}),
                      pd.DataFrame({"permno": 2, "eom": eoms[eoms <= "2019-02-28"], "cik": 20, "source": "x"})],
                     ignore_index=True)


def test_date_publique_items_et_amendements():
    d = E8.depots_8k(_depots())
    assert len(d) == 5                                   # le 8-K/A est exclu
    b = d[d["accession"] == "b"].iloc[0]
    assert b["D"] == pd.Timestamp("2019-03-30") and b["i402"]
    a = d[d["accession"] == "a"].iloc[0]
    assert a["i502"] and a["tot"]
    c = d[d["accession"] == "c"].iloc[0]
    assert not c["tot"]                                  # 2.02 et 9.01 seulement : hors du total


def test_fenetres_et_mois_de_la_date_publique():
    lm = _lien()
    ev = E8.rattacher(E8.depots_8k(_depots()), lm)
    cles = pd.DataFrame({"permno": [1, 1, 1], "eom": pd.to_datetime(["2019-03-31", "2019-04-30", "2018-12-31"])})
    v = E8.variables_mensuelles(cles, ev, lm)
    # mars 2019 : a (5.02) compte ; b, public le 30/03 (samedi), compte aussi dans mars
    assert v.loc[0, "i502_n1"] == 1 and v.loc[0, "i402_n1"] == 1 and v.loc[0, "alerte"] == 1
    assert v.loc[0, "tot_n1"] == 2 and v.loc[0, "tot_n3"] == 2   # c (janvier, 2.02 seul) hors du total
    # avril 2019 : rien dans le mois, tout dans les 3 mois
    assert v.loc[1, "i502_n1"] == 0 and v.loc[1, "i502_p3"] == 1 and v.loc[1, "i402_p3"] == 1
    # décembre 2018 : d (octobre) dans 3 et 6 mois, pas dans 1 ; rien de 2019
    assert v.loc[2, "i101_n1"] == 0 and v.loc[2, "i101_n3"] == 1 and v.loc[2, "i801_p6"] == 1
    assert v.loc[2, "i502_n6"] == 0 and v.loc[2, "alerte"] == 0


def test_ligne_sans_lien_et_avant_2015():
    lm = _lien()
    dep = _depots()
    dep.loc[len(dep)] = [20, "g", "8-K", pd.Timestamp("2014-12-10"), pd.Timestamp("2014-12-10 10:00"), "", "1.02"]
    ev = E8.rattacher(E8.depots_8k(dep), lm)
    assert ((ev["accession"] == "g") & (ev["permno"] == 2)).any()   # 2014 : lien de janvier 2015
    cles = pd.DataFrame({"permno": [2, 2], "eom": pd.to_datetime(["2015-02-28", "2019-03-31"])})
    v = E8.variables_mensuelles(cles, ev, lm)
    assert v.loc[0, "i102_n3"] == 1 and v.loc[0, "lien"] == 1
    assert v.loc[1, "lien"] == 0 and np.isnan(v.loc[1, "i301_n1"]) and np.isnan(v.loc[1, "alerte"])


def test_un_8k_compte_est_connu_a_la_formation():
    dates = pd.bdate_range("2019-01-01", "2019-06-28")
    lm = _lien()
    ev = E8.rattacher(E8.depots_8k(_depots()), lm)
    s1 = np.searchsorted(dates.values, ev["D"].values.astype("datetime64[ns]"), side="right")
    f = np.searchsorted(dates.values, ev["eom"].values.astype("datetime64[ns]"), side="right")
    garde = ev["D"] >= dates[0]
    assert (s1[garde] <= f[garde]).all()


def test_departage_fait_entrer_un_titre_en_alerte():
    pp = C.ParamsPortefeuille(n_long=2, n_short=2, tampon=1.0)
    s = np.array([5.0, 4.0, -1.0, -2.0, -3.0, -4.0, 0.0])
    elig_long = np.ones(7, bool)
    elig_short = np.ones(7, bool)
    ctx = {"alerte": np.array([0, 0, 0, 1.0, 0, 0, 0])}
    w = np.zeros(7)
    longs, shorts = E8.choisir_departage_alerte(s, elig_long.copy(), elig_short.copy(), w, ctx, pp)
    assert set(longs) == {0, 1}
    assert 3 in set(shorts) and len(shorts) == 2
    # sans alerte, les deux plus faibles
    ctx0 = {"alerte": np.zeros(7)}
    _, shorts0 = E8.choisir_departage_alerte(s, elig_long.copy(), elig_short.copy(), w, ctx0, pp)
    assert set(shorts0) == {4, 5}
