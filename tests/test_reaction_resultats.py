"""Réaction aux résultats (EAR) : moyenne de secteur, date d'usage d'un EAR, SUE du trimestre, départage, mélange."""
import numpy as np
import pandas as pd

from kit import config as C
from kit import reaction_resultats as RR


def test_ar_nul_en_moyenne_dans_le_secteur():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(5, 8))
    sect = np.array([1, 1, 1, 2, 2, 2, -1, 1])
    vend = np.array([True, True, True, True, True, False, True, True])
    ebar = RR.moyennes_secteur(e, sect, vend)
    ar = e - ebar
    for c in (1, 2):
        cols = (sect == c) & vend
        assert np.allclose(ar[:, cols].sum(1), 0.0)
    # sans secteur : moyenne de tous les vendables
    assert np.allclose(ebar[:, 6], e[:, vend].mean(1))
    # un rendement manquant ne compte pas dans la moyenne
    e2 = e.copy()
    e2[0, 0] = np.nan
    assert np.isclose(RR.moyennes_secteur(e2, sect, vend)[0, 1], np.mean(e[0, [1, 2, 7]]))


def _dates():
    return pd.bdate_range("2018-09-03", "2019-06-28")


def test_un_ear_ne_sert_qu_apres_sa_seance_plus_un():
    dates = _dates()
    eom = pd.Timestamp("2019-03-31")
    lim = int(np.searchsorted(dates.values, eom.to_datetime64(), side="right")) - 1
    ev = pd.DataFrame({"n_ev": [0, 1, 2], "permno": [1, 2, 3], "i0": [lim - 1, lim, lim - 70],
                       "ear": [0.05, 0.07, 0.02]})
    ev["jour0"] = dates.values[ev["i0"]]
    cles = pd.DataFrame({"permno": [1, 2, 3], "eom": [eom] * 3})
    v = RR.variables_mensuelles(cles, dates, ev)
    assert v.loc[0, "ear"] == 0.05                         # séance +1 = f - 1 : connu à temps
    assert np.isnan(v.loc[1, "ear"])                       # séance +1 = f : trop tard pour ce mois
    assert np.isnan(v.loc[2, "ear"])                       # plus de 90 jours
    assert np.isclose(v.loc[0, "ear_dec"], 0.05 * (1 - v.loc[0, "age"] / 90))
    # le mois suivant, la publication de 2 sert
    v2 = RR.variables_mensuelles(pd.DataFrame({"permno": [2], "eom": [pd.Timestamp("2019-04-30")]}), dates, ev)
    assert v2.loc[0, "ear"] == 0.07


def test_sue_choisie_parmi_celles_deja_deposees():
    dates = _dates()
    eom = pd.Timestamp("2019-04-30")
    lim = int(np.searchsorted(dates.values, eom.to_datetime64(), side="right")) - 1
    i0 = lim - 10
    ev = pd.DataFrame({"n_ev": [0, 1, 2], "permno": [1, 2, 3], "cik": [10, 20, 30], "i0": [i0] * 3,
                       "ear": [-0.04, -0.04, 0.03]})
    ev["jour0"] = dates.values[ev["i0"]]
    j0, jl = pd.Timestamp(dates[i0]), pd.Timestamp(dates[lim])
    d = pd.Timedelta(days=1)
    sue = pd.DataFrame({"cik": [10, 10, 20, 30, 30],
                        "fin": [j0 - 200 * d, j0 - 30 * d, j0 - 30 * d, j0 - 110 * d, j0 - 20 * d],
                        "valeur": [5.0, -2.0, 1.5, -1.0, 4.0],
                        "connue": [j0 - 150 * d, j0 + 3 * d, jl + 5 * d, j0 - 60 * d, jl + 2 * d]})
    cand = RR.candidats_sue(ev, sue)
    assert set(cand.loc[cand["n_ev"] == 0, "sue"]) == {-2.0}        # hors de la fenêtre de 120 jours : exclue
    v = RR.variables_mensuelles(pd.DataFrame({"permno": [1, 2, 3], "eom": [eom] * 3}), dates, ev, cand)
    assert np.isclose(v.loc[0, "ear_sue"], 0.04)                     # -0,04 x signe(-2)
    assert np.isnan(v.loc[1, "ear_sue"])                             # seule SUE déposée après f - 1
    # une SUE déposée plus tard ne masque pas celle déjà connue (point dans le temps)
    assert np.isclose(v.loc[2, "ear_sue"], -0.03)
    v_tronque = RR.variables_mensuelles(pd.DataFrame({"permno": [3], "eom": [eom]}), dates, ev,
                                        RR.candidats_sue(ev, sue[sue["connue"] <= jl]))
    assert np.isclose(v_tronque.loc[0, "ear_sue"], v.loc[2, "ear_sue"])


def test_melange_a_poids_nul_garde_l_ordre_de_la_prevision():
    rng = np.random.default_rng(1)
    pred = pd.DataFrame({"permno": np.arange(50), "eom": pd.Timestamp("2019-01-31"), "ridge": rng.normal(size=50)})
    v = pd.DataFrame({"permno": np.arange(50), "eom": pd.Timestamp("2019-01-31"),
                      "ear": np.where(rng.uniform(size=50) < 0.3, np.nan, rng.normal(size=50))})
    s0 = RR.combiner(pred, v, poids=0.0)
    assert (np.argsort(s0["ridge"].to_numpy()) == np.argsort(pred["ridge"].to_numpy())).all()
    s = RR.combiner(pred, v)
    sans = v["ear"].isna().to_numpy()
    assert np.allclose(s["ridge"].to_numpy()[sans], 0.75 * RR.rang_centre(pred["ridge"].to_numpy())[sans])


def test_departage_garde_les_longs_et_permute_les_shorts():
    rng = np.random.default_rng(2)
    n = 600
    pp = C.ParamsPortefeuille(n_long=20, n_short=20, tampon=1.0)
    s = rng.normal(size=n)
    elig_long = np.ones(n, bool)
    elig_short = rng.uniform(size=n) < 0.8
    w = np.zeros(n)
    from kit import portefeuille as PF
    ref_longs = PF.choisir_jambe(s, elig_long, w > 0, 20, 1.0, +1)
    ctx = {"ear": rng.normal(size=n)}
    longs, shorts = RR.choisir_departage_ear(s, elig_long.copy(), elig_short.copy(), w, ctx, pp)
    assert set(longs) == set(ref_longs)
    assert not set(shorts) & set(longs)
    E = elig_short.copy()
    E[longs] = False
    groupe = np.flatnonzero(E)[np.argsort(s[E])][:40]
    assert set(shorts) <= set(groupe) and len(shorts) == 20
