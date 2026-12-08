"""Momentum résiduel (règle du 25/10, commit eb7dfaa) : régressions, point dans le temps, facteurs, mélange."""
import numpy as np
import pandas as pd

from kit import momentum_residuel as MR

SECTEURS = ("10101010", "20101010", "30101010")


def facteurs_synthetiques(tous: pd.DatetimeIndex, graine: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    m = MR.mois_entier(pd.Series(tous))
    return pd.DataFrame({"mkt": rng.normal(0.008, 0.04, len(m)), "smb": rng.normal(0.0, 0.02, len(m)),
                         "hml": rng.normal(0.0, 0.02, len(m)), "rf": np.full(len(m), 0.002)}, index=m)


def panel_synthetique(n: int = 60, graine: int = 0):
    """Panel mensuel 2015-01 à 2026-08 : rendement = rf + bêtas x facteurs + choc de secteur + bruit propre ;
    seas_1_1an = rendement de t - 11. Renvoie (panel, R, mois, facteurs)."""
    rng = np.random.default_rng(graine)
    tous = pd.date_range("2014-01-31", "2026-08-31", freq="ME")
    ff = facteurs_synthetiques(tous)
    F = ff[["mkt", "smb", "hml"]].to_numpy()
    choc = rng.normal(0.0, 0.03, (len(tous), len(SECTEURS)))
    B = rng.normal([1.0, 0.3, 0.0], 0.3, (n, 3))
    R = 0.002 + F @ B.T + choc[:, [j % 3 for j in range(n)]] + rng.normal(0.0, 0.06, (len(tous), n))
    eoms = tous[12:]
    lignes = []
    for i, e in enumerate(eoms):
        it = i + 12
        for j in range(n):
            lignes.append({"permno": 10_000 + j, "eom": e, "ret": R[it, j], "seas_1_1an": R[it - 11, j],
                           "gics": SECTEURS[j % 3]})
    return pd.DataFrame(lignes), R, tous, ff


def ligne_du(s: pd.DataFrame, eom: str, permno: int) -> pd.Series:
    return s[(s["eom"] == pd.Timestamp(eom)) & (s["permno"] == permno)].iloc[0]


def calcul_direct(p, R, tous, ff, eom: str, j: int, secteur: bool):
    """Régression d'un titre écrite à la main : 36 mois finissant à t, secteur = moyenne écrêtée des autres titres."""
    it = list(tous).index(pd.Timestamp(eom))
    rend = MR.table_rendements(p)
    m0 = int(rend["mois"].min()) - MR.mois_entier(pd.Series([tous[0]]))[0]
    rows = range(max(m0, it - 35), it + 1)
    f = ff.iloc[list(rows)]
    y = R[list(rows), j] - f["rf"].to_numpy()
    cols = [np.ones(len(y)), f["mkt"].to_numpy(), f["smb"].to_numpy(), f["hml"].to_numpy()]
    if secteur:
        pairs = [k for k in range(R.shape[1]) if k % 3 == j % 3 and k != j]
        moy = []
        for r_ in rows:
            x = R[r_, :]
            lo, hi = np.quantile(x, MR.ECRETAGE)
            moy.append(np.clip(x[pairs], lo, hi).mean())
        cols.append(np.array(moy) - f["rf"].to_numpy())
    X = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    em = e[-12:-1]
    return em.sum() / em.std(ddof=1), -e[-1]


def test_lecture_facteurs_premier_bloc_seulement():
    txt = ("This file was created\n\n,Mkt-RF,SMB,HML,RF\n201912,   2.77,   0.68,   1.78,   0.14\n"
           "202001,  -0.11,  -3.13,  -6.25,   0.13\n\n Annual Factors: January-December \n,Mkt-RF,SMB,HML,RF\n"
           "2019,  28.28,  -6.11, -10.34,   2.15\n")
    f = MR.lire_ff_mensuels(txt)
    assert list(f.index) == [2019 * 12 + 11, 2020 * 12]
    assert np.isclose(f.loc[2020 * 12, "hml"], -0.0625) and np.isclose(f.loc[2019 * 12 + 11, "rf"], 0.0014)


def test_signal_egal_au_calcul_direct():
    p, R, tous, ff = panel_synthetique()
    s = MR.signal_residuel(p, MR.table_rendements(p), ff)
    for eom, j in (("2017-06-30", 4), ("2023-03-31", 17)):
        x = ligne_du(s, eom, 10_000 + j)
        m5, r5 = calcul_direct(p, R, tous, ff, eom, j, secteur=True)
        m3, r3 = calcul_direct(p, R, tous, ff, eom, j, secteur=False)
        assert np.isclose(x["M"], m5) and np.isclose(x["Rev"], r5)
        assert np.isclose(x["M_ff3"], m3) and np.isclose(x["Rev_ff3"], r3)
        assert x["n_obs"] == 36


def test_minimum_24_mois_et_debut_2014_02():
    p, R, tous, ff = panel_synthetique()
    s = MR.signal_residuel(p, MR.table_rendements(p), ff)
    # la table commence en 2014-02 (seas_1_1an de 2015-01) : 24 mois au plus tôt en 2016-01
    assert s.loc[s["eom"] <= pd.Timestamp("2015-12-31"), "M"].isna().all()
    assert s.loc[s["eom"] == pd.Timestamp("2016-01-31"), "M"].notna().all()
    assert (s.loc[s["eom"] == pd.Timestamp("2016-01-31"), "n_obs"] == 24).all()


def test_point_dans_le_temps_futur_perturbe():
    p, _, _, ff = panel_synthetique()
    for eom in ("2016-05-31", "2019-11-30", "2024-02-29"):
        fin = pd.Timestamp(eom)
        t = MR.mois_entier(pd.Series([fin]))[0]
        a = MR.signal_residuel(p[p["eom"] == fin], MR.table_rendements(p[p["eom"] <= fin]), ff[ff.index <= t])
        q = MR.perturber_apres(p, fin)
        ff2 = ff.copy()
        ff2.loc[ff2.index > t] = 0.3
        b = MR.signal_residuel(q[q["eom"] == fin], MR.table_rendements(q), ff2)
        cols = ["M", "Rev", "M_ff3", "Rev_ff3", "n_obs"]
        A = a.sort_values("permno")[cols].to_numpy()
        X = b.sort_values("permno")[cols].to_numpy()
        assert np.allclose(A, X, equal_nan=True, rtol=0, atol=1e-12)


def test_mois_manquant_dans_la_fenetre_de_momentum():
    p, _, _, ff = panel_synthetique()
    trou = p[~((p["permno"] == 10_005) & (p["eom"] == pd.Timestamp("2019-03-31")))]
    s = MR.signal_residuel(trou, MR.table_rendements(trou), ff)
    # 2019-03 est dans t - 11 .. t - 1 de 2019-06 : M manque, Rev existe (35 mois dans la fenêtre)
    x = ligne_du(s, "2019-06-30", 10_005)
    assert np.isnan(x["M"]) and np.isfinite(x["Rev"]) and x["n_obs"] == 35
    # 2019-03 est le mois t de la ligne 2019-03 : absente du panel, pas de signal
    assert ((s["permno"] == 10_005) & (s["eom"] == pd.Timestamp("2019-03-31"))).sum() == 0


def test_rev_suit_le_choc_propre_du_dernier_mois():
    p, R, tous, ff = panel_synthetique()
    fin = pd.Timestamp("2022-09-30")
    it = list(tous).index(fin)
    q = p.copy()
    k = (q["permno"] == 10_011) & (q["eom"] == fin)
    q.loc[k, "ret"] = q.loc[k, "ret"] + 0.40
    a = ligne_du(MR.signal_residuel(p[p["eom"] == fin], MR.table_rendements(p), ff), "2022-09-30", 10_011)
    b = ligne_du(MR.signal_residuel(q[q["eom"] == fin], MR.table_rendements(q), ff), "2022-09-30", 10_011)
    assert b["Rev"] < a["Rev"] - 0.3 and it > 0


def test_melange_poids_nul_identique():
    p, _, _, ff = panel_synthetique(n=40)
    s = MR.signal_residuel(p, MR.table_rendements(p), ff)
    rng = np.random.default_rng(3)
    k = s[["permno", "eom"]].copy()
    k["ridge"] = rng.normal(0, 0.01, len(k))
    for col in ("M", "Rev"):
        m = MR.melanger(k, s, col, poids=0.0)
        assert np.array_equal(m["ridge"].to_numpy(), k["ridge"].to_numpy())
        m = MR.melanger(k, s, col, poids=0.25)
        for _, g in m.groupby("eom"):
            assert np.allclose(np.sort(g["ridge"].to_numpy()),
                               np.sort(k.loc[g.index, "ridge"].to_numpy()))
