"""Calendrier des 2.02, fenêtres de résultats, décroissance et étude d'événement, sur données synthétiques."""
import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import evenements as E


def seances(debut="2020-01-01", n=200):
    return pd.bdate_range(debut, periods=n)


def test_dedoublonner_retire_les_complements_a_moins_de_30_jours():
    dep = pd.DataFrame({
        "permno": [1, 1, 1, 2, 2],
        "filing_date": pd.to_datetime(["2020-01-10", "2020-01-25", "2020-04-15", "2020-02-03", "2020-02-03"]),
    })
    d = E.dedoublonner(dep)
    assert d[d["permno"] == 1]["filing_date"].dt.strftime("%m-%d").tolist() == ["01-10", "04-15"]
    assert len(d[d["permno"] == 2]) == 1


def test_un_depot_n_est_exploitable_qu_a_la_seance_suivante():
    s = seances("2020-01-06", 10)                    # lundi 6 au vendredi 17 janvier
    i0, ie = E.jours_evenement(pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-08"]), s)
    # vendredi : jour 0 vendredi, exploitable lundi ; samedi : jour 0 et exploitable lundi ; mercredi : jeudi
    assert [s[i].strftime("%a %d") for i in i0] == ["Fri 10", "Mon 13", "Wed 08"]
    assert [s[i].strftime("%a %d") for i in ie] == ["Mon 13", "Mon 13", "Thu 09"]
    assert (s[ie] > pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-08"])).all()


def test_prevision_d_un_an_garde_le_jour_de_la_semaine():
    cal = pd.DataFrame({"permno": [7, 7, 7, 8],
                        "date_depot": pd.to_datetime(["2019-02-07", "2019-05-02", "2020-02-11", "2020-02-11"])})
    out = E.prevoir_dates(cal)
    assert out.loc[2, "date_prevue"] == pd.Timestamp("2020-02-06")
    assert out.loc[2, "erreur_prevision_jours"] == 5
    assert out["date_prevue"].isna().tolist() == [True, True, False, True]


def test_matrices_fenetres():
    fen, connu = E.matrices_fenetres(np.array([10, 2]), np.array([0, 1]), nT=40, nJ=3, largeur=2, horizon=5)
    assert np.flatnonzero(fen[:, 0]).tolist() == [8, 9, 10, 11, 12]
    assert np.flatnonzero(fen[:, 1]).tolist() == [0, 1, 2, 3, 4]       # coupée au début du fichier
    assert np.flatnonzero(connu[:, 0]).tolist() == list(range(5, 16))
    assert not fen[:, 2].any() and not connu[:, 2].any()


def faux_resultat(nT=30, nJ=4):
    """Un livre synthétique : titre 0 long, titre 1 short, rendements et coûts connus."""
    dates = seances("2021-01-04", nT)
    rf = np.full(nT, 0.0001)
    lignes, emprunts = [], []
    w = np.array([0.6, -0.4])
    idx = np.array([0, 1])
    for t in range(1, nT):
        r = np.array([0.01, -0.005]) if t % 2 else np.array([-0.002, 0.003])
        lignes.append((t, idx, w.copy(), r))
        emprunts.append((np.array([1]), np.array([0.4 * 0.003 / 252])))
    prep = {"dates": dates, "permnos": np.arange(100, 100 + nJ),
            "bm": pd.DataFrame({"rf": rf, "spx": 0.002}, index=dates),
            "formations": {0: {"beta_ex_ante": np.array([1.5, 0.5, 1.0, 1.0])}}}
    rebal = pd.DataFrame({"date": [dates[1], dates[11]], "motif": ["programme", "programme"],
                          "rotation": [0.5, 0.1], "cout_frac": [0.002, 0.0005], "n_ordres": [2, 2]})
    ordres = [(np.array([0, 1]), np.array([300.0, 100.0])), (np.array([0, 1]), np.array([50.0, 50.0]))]
    positions = pd.DataFrame({"date": [dates[1], dates[1], dates[11], dates[11]], "permno": [100, 101, 100, 101],
                              "poids": [0.6, -0.4, 0.6, -0.4]})
    jour = pd.DataFrame({"r_brut": 0.0}, index=dates[1:])
    return {"lignes": lignes, "rebal": rebal, "positions": positions, "jour": jour}, prep, ordres, emprunts


def test_part_fenetres_retombe_sur_les_totaux_et_classe_par_jambe():
    res, prep, ordres, emprunts = faux_resultat()
    nT, nJ = len(prep["dates"]), 4
    fen = np.zeros((nT, nJ), bool)
    connu = np.zeros((nT, nJ), bool)
    fen[1:6, 0] = True          # le long est en fenêtre des séances 1 à 5
    connu[:, 0] = True          # le short n'a pas de calendrier
    tab, pa = E.part_fenetres(res, prep, fen, connu, ordres, emprunts)
    rf = prep["bm"]["rf"].to_numpy()
    ans = len(res["jour"]) / 252
    attendu = sum(float(w @ (r - rf[t])) for t, _, w, r in res["lignes"])
    assert tab["brut_pct_an"].sum() == pytest.approx(100 * attendu / ans)
    marche = sum(float(w @ np.array([1.5, 0.5])) * (0.002 - rf[t]) for t, _, w, _ in res["lignes"])
    assert tab["anormal_pct_an"].sum() == pytest.approx(100 * (attendu - marche) / ans)
    long_fen = sum(0.6 * (r[0] - rf[t]) for t, _, _, r in res["lignes"] if 1 <= t <= 5)
    x = tab.set_index(["jambe", "classe"])
    assert x.loc[("long", "fenetre"), "brut_pct_an"] == pytest.approx(100 * long_fen / ans)
    assert x.loc[("short", "sans_calendrier"), "part_du_brut"] == pytest.approx(1.0)
    assert x.loc[("short", "fenetre"), "brut_pct_an"] == 0
    assert tab["emprunt_pct_an"].sum() == pytest.approx(100 * 29 * 0.4 * 0.003 / 252 / ans)
    assert x.loc[("long", "fenetre"), "cout_transaction_pct_an"] == pytest.approx(100 * 0.002 * 0.75 / ans)
    assert x.loc[("short", "sans_calendrier"), "cout_transaction_pct_an"] == pytest.approx(
        100 * (0.002 * 0.25 + 0.0005 * 0.5) / ans)
    assert x.loc[("long", "hors_fenetre"), "cout_transaction_pct_an"] == pytest.approx(100 * 0.0005 * 0.5 / ans)
    livre = E.ajouter_livre(tab).set_index(["jambe", "classe"]).loc["livre"]
    assert livre["brut_pct_an"].sum() == pytest.approx(tab["brut_pct_an"].sum())
    assert livre.loc["fenetre", "net_pct_an"] == pytest.approx(x.loc[("long", "fenetre"), "net_pct_an"]
                                                              + x.loc[("short", "fenetre"), "net_pct_an"])
    assert livre["part_de_l_exposition"].sum() == pytest.approx(1.0)


def test_decroissance_d_un_livre_connu():
    nT = 80
    dates = seances("2021-01-04", nT)
    R = np.zeros((nT, 3), dtype=np.float32)
    R[:, 0] = 0.01                                   # le titre acheté gagne 1 % par séance
    R[:, 1] = np.nan                                 # le titre vendu ne cote pas : rendement compté nul
    prep = {"R": R, "dates": dates, "permnos": np.array([10, 11, 12]),
            "bm": pd.DataFrame({"rf": 0.0, "spx": 0.0}, index=dates),
            "formations": {2: {"beta_ex_ante": np.array([1.0, 1.0, 1.0])}}}
    res = {"positions": pd.DataFrame({"date": [dates[2], dates[2]], "permno": [10, 11], "poids": [0.5, -0.5]})}
    d = E.decroissance(res, prep, horizons=(1, 5, 21)).set_index("seances")
    for h in (1, 5, 21):
        assert d.loc[h, "long_cumule_pct"] == pytest.approx(100 * 0.5 * (1.01 ** h - 1), rel=1e-5)
        assert d.loc[h, "short_cumule_pct"] == pytest.approx(0.0)
        assert d.loc[h, "alpha_cumule_pct"] == pytest.approx(d.loc[h, "livre_cumule_pct"])
    assert d.loc[5, "long_marginal_pct"] == pytest.approx(100 * 0.5 * (1.01 ** 5 - 1.01), rel=1e-5)


def test_t_newey_west_sans_retard_est_le_t_simple():
    x = np.random.default_rng(1).normal(0.1, 1, 200)
    t_simple = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert E.t_newey_west(x, 0) == pytest.approx(t_simple)


def evenements_synthetiques(n_mois=24, par_mois=40, derive=0.001, graine=0):
    """Événements dont la réaction des jours 0-1 a un signe, suivie d'une dérive de même signe à partir de +2."""
    g = np.random.default_rng(graine)
    dates = seances("2019-01-01", 21 * n_mois + 120)
    n = n_mois * par_mois
    i0 = np.repeat(np.arange(n_mois) * 21 + 30, par_mois)
    R = g.normal(0, 0.01, (len(dates), n)).astype(np.float32)
    signe = np.where(g.random(n) < 0.5, 1.0, -1.0)
    for e in range(n):
        R[i0[e], e] += 0.03 * signe[e]
        R[i0[e] + 2:i0[e] + 64, e] += derive * signe[e]
    ev = pd.DataFrame({"i0": i0, "j": np.arange(n), "jour0": dates[i0], "permco": np.arange(n),
                       "size_grp_prec": "large"})
    return dates, R, ev


def test_etude_trouve_une_derive_plantee_et_ignore_la_seance_plus_2():
    dates, R, ev = evenements_synthetiques()
    zero = np.zeros(len(dates))
    k, ar, ar_u = E.rendements_anormaux(ev["i0"].to_numpy(), ev["j"].to_numpy(), np.ones(len(ev)), R, zero, zero, zero)
    tab, desc, traj = E.etudier(ev, k, ar, ar_u, dates, ("2019-01-01", "2021-12-31"), C.ParamsCouts())
    d21 = tab[(tab["mesure"] == "derive") & (tab["horizon"] == 21)].iloc[0]
    assert d21["ecart"] == pytest.approx(2 * 0.001 * 19, abs=0.004)
    assert d21["t"] > 2
    assert E.verdict(tab)["jambe_de_derive"]
    # la séance +2 n'est pas exploitable : la changer ne change pas la dérive
    R2 = R.copy()
    R2[ev["i0"].to_numpy() + 2, ev["j"].to_numpy()] += 0.05
    _, ar2, _ = E.rendements_anormaux(ev["i0"].to_numpy(), ev["j"].to_numpy(), np.ones(len(ev)), R2, zero, zero, zero)
    tab2, _, _ = E.etudier(ev, k, ar2, ar_u, dates, ("2019-01-01", "2021-12-31"), C.ParamsCouts())
    assert tab2.loc[tab2["mesure"] == "derive", "ecart"].tolist() == pytest.approx(
        tab.loc[tab["mesure"] == "derive", "ecart"].tolist())


def test_aucune_fenetre_ne_depasse_la_fin_de_la_periode():
    dates, R, ev = evenements_synthetiques()
    zero = np.zeros(len(dates))
    k, ar, ar_u = E.rendements_anormaux(ev["i0"].to_numpy(), ev["j"].to_numpy(), np.ones(len(ev)), R, zero, zero, zero)
    fin = dates[int(ev["i0"].iloc[-1]) + 30]
    tab, _, _ = E.etudier(ev, k, ar, ar_u, dates, (str(dates[0].date()), str(fin.date())), C.ParamsCouts())
    n = tab[tab["mesure"] == "derive"].set_index("horizon")[["n_pos", "n_neg"]].sum(axis=1)
    assert n[5] > n[42] > n[63]                      # les événements trop proches de la fin sortent aux longs horizons
    assert n[5] == len(ev)


def test_rendement_manquant_compte_zero_et_ecretage():
    dates = seances("2020-01-01", 120)
    R = np.zeros((120, 1), dtype=np.float32)
    R[60, 0] = 15.0                                  # erreur de données à +1 500 %
    R[61, 0] = np.nan
    spx = np.full(120, 0.01)
    k, ar, _ = E.rendements_anormaux(np.array([60]), np.array([0]), np.array([1.0]), R, spx, np.zeros(120), np.zeros(120))
    assert ar[0, k == 0][0] == pytest.approx(E.ECRETAGE - 0.01)
    assert ar[0, k == 1][0] == 0.0
    assert ar[0, k == -1][0] == pytest.approx(-0.01)


def test_source_par_cle_datee_suit_un_ticker_reattribue():
    pub = pd.DataFrame({"ticker": ["ABC", "ABC", "ABC", "XYZ"],
                        "filing_date": ["2018-05-02", "2021-08-03", "2019-12-31", "2020-01-05"]})
    lien = pd.DataFrame({"ticker": ["ABC", "ABC"], "permno": [11, 22], "permco": [1, 2],
                         "debut": ["2015-01-01", "2020-06-01"], "fin": ["2019-03-31", "2026-08-31"]})
    d = E.source_par_cle_datee(pub, lien, "ticker")
    assert list(zip(d["permno"], d["filing_date"].dt.strftime("%Y-%m-%d"))) == [(11, "2018-05-02"), (22, "2021-08-03")]
    with pytest.raises(ValueError):
        lien2 = pd.concat([lien, lien.iloc[[0]].assign(permno=33)])
        E.source_par_cle_datee(pub, lien2, "ticker")


def test_verifier_source_impose_l_interface():
    with pytest.raises(ValueError):
        E.verifier_source(pd.DataFrame({"permno": [1]}))
    d = E.verifier_source(pd.DataFrame({"permno": [5, 5], "filing_date": ["2020-02-03 16:05", "2020-01-02"]}))
    assert d["permco"].tolist() == [5, 5]
    assert d["filing_date"].dt.strftime("%Y-%m-%d").tolist() == ["2020-01-02", "2020-02-03"]
