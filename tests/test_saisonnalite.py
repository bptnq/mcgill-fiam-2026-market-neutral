"""Saisonnalité des rendements (règle du 25/10, 00:03:26) : signal, point dans le temps, mélange en rang."""
import numpy as np
import pandas as pd
import pytest

from kit import saisonnalite as SA

SANS_ECRETAGE = (0.0, 1.0)


def panel_synthetique(n: int = 30, graine: int = 0):
    """Panel mensuel 2015-01 à 2026-08 cohérent : seas_1_1an = rendement de t - 11, seas_2_5an = moyenne des années 2
    à 5 quand l'historique (depuis 2014-01) les contient. Renvoie (panel, R, mois) avec R[i, j] le rendement du mois i."""
    rng = np.random.default_rng(graine)
    tous = pd.date_range("2014-01-31", "2026-08-31", freq="ME")
    eoms = tous[12:]
    R = rng.normal(0.01, 0.08, (len(tous), n))
    lignes = []
    for i, e in enumerate(eoms):
        it = i + 12
        for j in range(n):
            lags = [it + 1 - 12 * k for k in range(2, 6)]
            s25 = float(np.mean([R[x, j] for x in lags])) if min(lags) >= 0 else np.nan
            lignes.append({"permno": 10_000 + j, "eom": e, "ret": R[it, j], "seas_1_1an": R[it - 11, j],
                           "seas_2_5an": s25, "gics": f"{10 + 10 * (j % 3)}101010"})
    return pd.DataFrame(lignes), R, tous


def ligne_du(s: pd.DataFrame, eom: str, permno: int) -> pd.Series:
    return s[(s["eom"] == pd.Timestamp(eom)) & (s["permno"] == permno)].iloc[0]


def test_table_rendements_avant_le_panel_portee_par_la_ligne_m_plus_11():
    p, R, tous = panel_synthetique()
    t = SA.table_rendements(p, SANS_ECRETAGE)
    m = SA.mois_entier(pd.Series([pd.Timestamp("2014-07-31")]))[0]
    x = t[(t["permno"] == 10_003) & (t["mois"] == m)].iloc[0]
    assert x["connu"] == m + 11 and np.isclose(x["r"], R[6, 3])
    assert SA.mois_entier(pd.Series([pd.Timestamp("2014-01-31")]))[0] not in set(t["mois"])


def test_signal_moyenne_par_annee_avec_annees_6_a_10():
    p, R, tous = panel_synthetique()
    s = SA.signal_saison(p, SA.table_rendements(p, SANS_ECRETAGE), SANS_ECRETAGE)
    it = list(tous).index(pd.Timestamp("2023-03-31"))
    j = 7
    a1 = R[it - 11, j]
    a25 = np.mean([R[it + 1 - 12 * k, j] for k in range(2, 6)])
    v610 = [R[it + 1 - 12 * k, j] for k in range(6, 11) if it + 1 - 12 * k >= 1]
    attendu = (a1 + 4 * a25 + sum(v610)) / (5 + len(v610))
    x = ligne_du(s, "2023-03-31", 10_000 + j)
    assert len(v610) == 4 and x["n610"] == 4
    assert np.isclose(x["S"], attendu) and x["n_annees"] == 9


def test_annees_2_a_5_tirees_de_la_table_sans_seas_2_5an():
    p, R, tous = panel_synthetique()
    s = SA.signal_saison(p, SA.table_rendements(p, SANS_ECRETAGE), SANS_ECRETAGE)
    it = list(tous).index(pd.Timestamp("2017-06-30"))
    x = ligne_du(s, "2017-06-30", 10_002)
    assert np.isnan(x["a25"])
    assert np.isclose(x["S"], (R[it - 11, 2] + R[it + 1 - 24, 2] + R[it + 1 - 36, 2]) / 3) and x["n_annees"] == 3


def test_minimum_deux_annees():
    p, _, _ = panel_synthetique()
    s = SA.signal_saison(p, SA.table_rendements(p, SANS_ECRETAGE), SANS_ECRETAGE)
    assert s.loc[s["eom"] == pd.Timestamp("2015-01-31"), "S"].isna().all()
    assert s.loc[s["eom"] == pd.Timestamp("2016-06-30"), "S"].notna().all()


def test_point_dans_le_temps_futur_perturbe():
    p, _, _ = panel_synthetique()
    for eom in ("2016-05-31", "2019-11-30", "2024-02-29"):
        fin = pd.Timestamp(eom)
        a = SA.signal_saison(p[p["eom"] == fin], SA.table_rendements(p[p["eom"] <= fin]))
        q = SA.perturber_apres(p, fin)
        b = SA.signal_saison(q[q["eom"] == fin], SA.table_rendements(q))
        assert b.attrs["rendements_futurs_ecartes"] == 0
        cols = ["S", "S_sect", "rho_sect", "a610"]
        np.testing.assert_array_equal(a[cols].to_numpy(), b[cols].to_numpy())


def test_un_rendement_porte_plus_tard_est_ecarte():
    p, _, _ = panel_synthetique()
    rend = SA.table_rendements(p, SANS_ECRETAGE)
    rend.loc[rend["mois"] < SA.mois_entier(pd.Series([pd.Timestamp("2015-01-31")]))[0], "connu"] += 100
    s = SA.signal_saison(p[p["eom"] == pd.Timestamp("2016-06-30")], rend, SANS_ECRETAGE)
    assert s.attrs["rendements_futurs_ecartes"] > 0


def test_rang_et_moyenne_dans_le_secteur():
    p, _, _ = panel_synthetique()
    s = SA.signal_saison(p, SA.table_rendements(p))
    g = s[s["eom"] == pd.Timestamp("2022-08-31")]
    for _, h in g.groupby("secteur"):
        assert np.allclose(h["S_sect"], h["S"].mean()) and np.allclose(h["S_intra"], h["S"] - h["S"].mean())
        r = (h["S"].rank() - (len(h) + 1) / 2) / ((len(h) - 1) / 2)
        assert np.allclose(h["rho_sect"], r)


def test_ecretage_aux_centiles():
    x = np.concatenate([np.linspace(0, 1, 99), [50.0]])
    y = SA.ecreter(x, np.zeros(len(x), dtype=int))
    assert y.max() < 2 and y.min() >= 0


def test_melange_poids_nul_identique_et_valeurs_gardees():
    rng = np.random.default_rng(3)
    n = 50
    pred = pd.DataFrame({"permno": np.arange(n), "eom": pd.Timestamp("2019-03-31"), "ridge": rng.normal(size=n)})
    x = pd.DataFrame({"permno": np.arange(n), "eom": pd.Timestamp("2019-03-31"), "S": rng.normal(size=n)})
    x.loc[:4, "S"] = np.nan
    m0 = SA.melanger(pred, x, "S", poids=0.0)
    assert np.array_equal(m0["ridge"].to_numpy(), pred["ridge"].to_numpy())
    m = SA.melanger(pred, x, "S", poids=0.25)
    assert np.allclose(np.sort(m["ridge"]), np.sort(pred["ridge"]))
    from kit import reaction_resultats as RR
    c = 0.75 * RR.rang_centre(pred["ridge"].to_numpy()) + 0.25 * np.nan_to_num(RR.rang_centre(x["S"].to_numpy()))
    assert (pd.Series(m["ridge"]).rank().to_numpy() == pd.Series(c).rank(method="first").to_numpy()).all()


def test_melange_secteur_utilise_le_rang_tel_quel():
    pred = pd.DataFrame({"permno": [1, 2, 3], "eom": pd.Timestamp("2019-03-31"), "ridge": [0.1, 0.2, 0.3]})
    x = pd.DataFrame({"permno": [1, 2, 3], "eom": pd.Timestamp("2019-03-31"), "rho_sect": [1.0, 0.0, -1.0]})
    m = SA.melanger(pred, x, "rho_sect", poids=0.9, deja_rang=True)
    assert m["ridge"].tolist() == [0.3, 0.2, 0.1]


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
