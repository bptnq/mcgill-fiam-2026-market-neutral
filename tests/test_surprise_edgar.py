"""Comptes EDGAR : lien par le nom, première valeur déposée, trimestres, SUE, datation, signaux, sur données synthétiques."""
import time

import numpy as np
import pandas as pd

from kit import edgar as ED
from kit import surprise_edgar as S


def fait(cik, concept, debut, fin, valeur, depose, accn, famille="bpa", form="10-Q"):
    return {"cik": cik, "famille": famille, "concept": concept, "debut": pd.Timestamp(debut), "fin": pd.Timestamp(fin),
            "valeur": valeur, "accn": accn, "form": form, "depose": pd.Timestamp(depose)}


# --- lien par le nom ---------------------------------------------------------------------------------------------

def test_normaliser_nom_crsp_et_edgar_donnent_les_memes_mots():
    assert ED.normaliser_nom("PENNEY J C CO INC") == ("PENNEY", "JC")
    assert set(ED.normaliser_nom("J C PENNEY CO INC")) == {"JC", "PENNEY"}
    assert ED.normaliser_nom("PIER 1 IMPORTS INC/DE") == ED.normaliser_nom("PIER 1 IMPORTS INC DE")
    assert ED.normaliser_nom("F 5 NETWORKS INC") == ED.normaliser_nom("F5 Networks, Inc.")


def test_abreviations_crsp_admises_mais_pas_n_importe_quel_prefixe():
    assert ED.abrege("HLDGS", "HOLDINGS") and ED.abrege("STRS", "STORES") and ED.abrege("INTL", "INTERNATIONAL")
    assert ED.abrege("CA", "CALIFORNIA")
    assert not ED.abrege("SM", "SEMPRA")            # « SM ENERGY » n'est pas « SEMPRA ENERGY »
    assert not ED.abrege("ABX", "ADBC")


def test_score_noms_ordre_libre_et_poids_des_mots_rares():
    poids = ED.table_poids([("ENERGY",), ("SEMPRA", "ENERGY"), ("SM", "ENERGY"), ("APPLE",)])
    assert ED.score_noms(("PENNEY", "JC"), ("JC", "PENNEY"), poids) == 1.0
    assert ED.score_noms(("SEMPRA", "ENERGY"), ("SM", "ENERGY"), poids) < 0.5


def test_rapprocher_respecte_les_dates_et_les_depots():
    """Deux sociétés de même nom : celle qui portait le nom et déposait pendant la période l'emporte."""
    noms = pd.DataFrame({"cik": [1, 2], "nom": ["ACME WIDGETS INC", "ACME WIDGETS CORP"],
                         "debut": pd.to_datetime(["2010-01-01", "2021-01-01"]),
                         "fin": pd.to_datetime(["2016-06-30", "2099-12-31"])})
    ent = pd.DataFrame({"cik": [1, 2], "sic": ["3500", "3500"]})
    dep = pd.DataFrame({"cik": [1, 1, 2], "form": ["10-K", "10-Q", "10-K"],
                        "date_depot": pd.to_datetime(["2015-03-01", "2016-05-01", "2022-03-01"])})
    crsp = pd.DataFrame({"permno": [10], "mots": [ED.normaliser_nom("ACME WIDGETS INC")], "debut": [pd.Timestamp("2015-01-31")],
                         "fin": [pd.Timestamp("2016-05-31")], "nom": ["ACME WIDGETS INC"], "sic": [3561.0]})
    r = ED.rapprocher(crsp, noms, ent, dep)
    assert r.loc[0, "cik"] == 1 and r.loc[0, "statut"] == "accepte"


def test_depose_autour():
    per = {7: np.array(["2016-02-01", "2019-05-01"], dtype="datetime64[ns]")}
    ok = ED.depose_autour(np.array([7.0, 7.0, np.nan]), pd.to_datetime(["2016-06-30", "2018-01-31", "2016-06-30"]).values, per)
    assert ok.tolist() == [True, False, False]


def test_limiteur_tient_le_rythme():
    lim = ED.Limiteur(par_seconde=50)
    t0 = time.monotonic()
    for _ in range(11):
        lim.attendre()
    assert time.monotonic() - t0 >= 10 / 50 * 0.95


# --- première valeur, trimestres, SUE ------------------------------------------------------------------------------

def test_une_valeur_restatee_ne_remplace_jamais_la_premiere():
    f = pd.DataFrame([fait(1, "EarningsPerShareDiluted", "2019-01-01", "2019-03-31", 1.00, "2019-05-01", "a1"),
                      fait(1, "EarningsPerShareDiluted", "2019-01-01", "2019-03-31", 0.80, "2020-05-01", "a2")])
    pv = S.premieres_valeurs(f)
    assert len(pv) == 1 and pv.loc[0, "valeur"] == 1.00 and pv.loc[0, "depose"] == pd.Timestamp("2019-05-01")


def test_une_periode_close_apres_son_depot_sort():
    f = pd.DataFrame([fait(1, "EarningsPerShareDiluted", "2020-01-01", "2020-03-31", 1.0, "2019-05-01", "a1")])
    assert len(S.premieres_valeurs(f)) == 0


def test_quatrieme_trimestre_deduit_et_date_du_plus_tardif():
    f = pd.DataFrame([
        fait(1, "Revenues", "2019-01-01", "2019-09-30", 90.0, "2019-11-01", "q3", "ca"),
        fait(1, "Revenues", "2019-01-01", "2019-12-31", 130.0, "2020-02-20", "k", "ca", "10-K"),
        fait(1, "Revenues", "2019-07-01", "2019-09-30", 31.0, "2019-11-01", "q3", "ca"),
    ])
    tr = S.trimestres(S.premieres_valeurs(f))
    q4 = tr[tr["fin"] == pd.Timestamp("2019-12-31")].iloc[0]
    assert q4["deduit"] and q4["valeur"] == 40.0 and q4["depose"] == pd.Timestamp("2020-02-20")
    # un quatrième trimestre déposé directement passe avant le déduit
    f2 = pd.concat([f, pd.DataFrame([fait(1, "Revenues", "2019-10-01", "2019-12-31", 41.0, "2020-02-20", "k", "ca",
                                          "10-K")])])
    tr2 = S.trimestres(S.premieres_valeurs(f2))
    q4b = tr2[tr2["fin"] == pd.Timestamp("2019-12-31")]
    assert len(q4b) == 1 and q4b.iloc[0]["valeur"] == 41.0


def serie_trimestrielle(n=14, cik=1, concept="EarningsPerShareDiluted", famille="bpa", base=1.0, retard=35):
    lignes = []
    fins = pd.date_range("2013-03-31", periods=n, freq="QE")
    for k, fin in enumerate(fins):
        debut = fin - pd.offsets.QuarterBegin(startingMonth=1)
        val = base + 0.1 * k + (0.05 if k % 2 else -0.05)
        lignes.append(fait(cik, concept, debut, fin, val, fin + pd.Timedelta(days=retard), f"a{k}", famille))
    return pd.DataFrame(lignes)


def test_sue_formule_et_datation():
    f = serie_trimestrielle()
    tr = S.trimestres(S.premieres_valeurs(f))
    v = S.variations(tr)
    s = S.sue(v)
    # variation d'un an : 4 x 0,1 = 0,4 exactement (même parité), écart type nul -> aucune SUE
    assert np.allclose(v["variation"], 0.4)
    assert len(s) == 0
    # avec du bruit, la SUE = variation / écart type des 8 précédentes, datée du dépôt du trimestre
    f.loc[f.index % 3 == 0, "valeur"] += 0.07
    v = S.variations(S.trimestres(S.premieres_valeurs(f)))
    s = S.sue(v).set_index("fin")
    q = v.set_index("fin")
    dernier = q.index[-1]
    attendu = q.loc[dernier, "variation"] / q["variation"].iloc[-9:-1].std()
    assert np.isclose(s.loc[dernier, "sue"], attendu)
    assert s.loc[dernier, "connue"] == pd.Timestamp(dernier) + pd.Timedelta(days=35)


def test_variation_sur_le_meme_concept():
    a = serie_trimestrielle(n=8, concept="SalesRevenueNet", famille="ca", base=100.0)
    b = serie_trimestrielle(n=8, concept="Revenues", famille="ca", base=200.0)
    b = b[b["fin"] >= pd.Timestamp("2014-06-01")]          # Revenues n'apparaît qu'en cours de route
    v = S.variations(S.trimestres(S.premieres_valeurs(pd.concat([a, b]))))
    # 2014 T2 et après : Revenues a les deux trimestres pour 2015 seulement ; sinon SalesRevenueNet
    assert set(v["concept"]) <= {"Revenues", "SalesRevenueNet"}
    assert np.allclose(v["variation"], 0.4)                 # jamais un concept contre l'autre


def test_panel_mensuel_lit_la_derniere_valeur_connue_et_fraiche():
    vq = pd.DataFrame({"cik": [5, 5, 5], "variable": ["sue_bpa"] * 3, "fin": pd.to_datetime(["2019-12-31", "2020-03-31", "2020-06-30"]),
                       "valeur": [1.0, 2.0, 3.0], "connue": pd.to_datetime(["2020-02-10", "2020-05-05", "2020-08-04"])})
    panel = pd.DataFrame({"permno": [9] * 4, "eom": pd.to_datetime(["2020-04-30", "2020-05-31", "2020-07-31", "2020-12-31"]),
                          "date": pd.to_datetime(["2020-04-30", "2020-05-29", "2020-07-31", "2020-12-31"]),
                          "me": 5000.0, "gics": "45102010"})
    lien = panel[["permno", "eom"]].assign(cik=5)
    m = S.panel_mensuel(vq, lien, panel).set_index("eom")
    assert m.loc["2020-04-30", "sue_bpa"] == 1.0           # déposée le 10/02
    assert m.loc["2020-05-31", "sue_bpa"] == 2.0           # déposée le 05/05, avant la dernière séance du mois
    assert m.loc["2020-07-31", "sue_bpa"] == 2.0           # le trimestre suivant n'est déposé que le 04/08
    assert np.isnan(m.loc["2020-12-31", "sue_bpa"])        # 149 jours : trop vieille
    assert (m["connue_sue_bpa"].dropna() <= m.loc[m["connue_sue_bpa"].notna(), "date"]).all()


# --- signaux et IC -----------------------------------------------------------------------------------------------------

def test_reordonner_a_poids_nul_ne_change_rien():
    rng = np.random.default_rng(0)
    a, v = rng.normal(size=40), rng.normal(size=40)
    assert np.array_equal(S.reordonner(a, v, 0.0), a)
    b = S.reordonner(a, v, 1.0)
    assert np.allclose(np.sort(b), np.sort(a))              # mêmes valeurs, seulement réparties autrement
    assert pd.Series(b).rank().corr(pd.Series(v).rank()) > 0.999


def test_signal_combine_ne_touche_que_les_grandes_capitalisations_couvertes():
    pred = pd.DataFrame({"permno": range(6), "eom": pd.Timestamp("2020-01-31"), "ridge": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
    m = pd.DataFrame({"permno": range(6), "eom": pd.Timestamp("2020-01-31"), "me": [5000, 5000, 5000, 100, 5000, 5000],
                      "gics": ["45"] * 6, "sue_bpa": [3.0, 2.0, 1.0, 9.0, np.nan, 0.0]})
    s = S.signal_combine(pred, m, "sue_bpa", 1.0, poids=1.0).set_index("permno")["signal"]
    assert s[3] == 0.4 and s[4] == 0.5                     # petite capitalisation et titre sans variable intacts
    assert sorted(s[[0, 1, 2, 5]]) == [0.1, 0.2, 0.3, 0.6]
    assert s[0] == 0.6 and s[5] == 0.1                     # la plus forte SUE prend le plus fort signal


def test_signal_seul_rang_sectoriel_signe():
    m = pd.DataFrame({"permno": range(4), "eom": pd.Timestamp("2020-01-31"), "me": [5000, 5000, 5000, 100],
                      "gics": ["45", "45", "10", "45"], "sue_bpa": [1.0, 2.0, 5.0, 9.0]})
    s = S.signal_seul(m, "sue_bpa", -1.0).set_index("permno")["signal"]
    assert 3 not in s.index
    assert s[0] > s[1]                                     # sens négatif : la plus faible SUE en tête


def test_rendements_futurs_commencent_apres_la_formation():
    R = np.array([[0.10], [0.01], [0.02], [0.60], [np.nan]])
    F = S.rendements_futurs(R, 2)
    assert np.isclose(F[0, 0], 1.01 * 1.02 - 1)            # séances 1 et 2, pas la séance 0
    assert np.isclose(F[2, 0], 1.5 * 1.0 - 1)              # écrêté à 50 %, séance manquante à 0
    assert np.isnan(F[3, 0])
