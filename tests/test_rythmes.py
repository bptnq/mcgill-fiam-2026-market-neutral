"""Rythmes de rééquilibrage : une décision en t ne lit rien d'après la clôture de t, et s'exécute au plus tôt en t+1.

Données synthétiques : pour chaque rythme, on prend des séances de décision de son calendrier, on change tout ce qui
suit la clôture de t (rendements, dépôts acceptés plus tard, lignes du panel des mois suivants) et on vérifie que le
score, le déclencheur et la liste des exécutions jusqu'à t+1 ne bougent pas ; puis que le contexte du livre formé en
f ne lit rien d'après f ; enfin que le moteur refuse une décision qui lit sa propre séance d'exécution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import controles as K
from kit import moteur_rythmes as MR
from kit import rythmes as RY

N = 40
CARACS = RY.RECALCULEES + ["age", "be_me", "dolvol_126d", "ret_60_12"]
RYTHMES = ["mensuel", "hebdo", "bihebdo", "mimois", "quotidien", "evenements", "deux_demi"]


def _base(graine: int = 1) -> dict:
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range("2014-01-02", "2016-09-30")
    T = len(dates)
    permnos = np.arange(10001, 10001 + N)
    R = rng.normal(0.0005, 0.02, size=(T, N)).astype(np.float32)
    R[:300, -3:] = np.nan                         # trois titres arrivent plus tard
    fac = pd.DataFrame({"mktrf": rng.normal(0, 0.01, T), "smb_ff": rng.normal(0, 0.005, T),
                        "hml": rng.normal(0, 0.005, T), "rf": np.full(T, 0.0001),
                        "smb_hxz": rng.normal(0, 0.005, T), "inv": rng.normal(0, 0.005, T),
                        "roe": rng.normal(0, 0.005, T)}, index=dates)
    eoms = pd.date_range("2015-01-31", "2016-09-30", freq="ME")
    lignes = []
    for e in eoms:
        for i, p in enumerate(permnos):
            d = {"permno": int(p), "eom": e, "date": e, "me": float(rng.uniform(300, 5e4)),
                 "prc": float(rng.uniform(5, 200)), "dolvol_126d": float(rng.uniform(1e6, 5e8)),
                 "rvol_21d": float(rng.uniform(0.01, 0.04)), "size_grp": "large", "gics": "45102010",
                 "ret_12_1": float(rng.normal()), "ivol_capm_252d": float(rng.uniform(0.01, 0.03)),
                 "be_me": float(rng.uniform(0.1, 2)), "ret_exc_lead1m": float(rng.normal(0, 0.1))}
            for c in CARACS:
                d.setdefault(c, float(rng.normal()))
            d["market_equity"] = d["me"]
            lignes.append(d)
    panel = pd.DataFrame(lignes)
    mois, dernier, connu = RY.calendrier_mois(dates)
    premier = np.full(N, T, dtype=np.int64)
    ok = ~np.isnan(R)
    premier[ok.any(0)] = np.argmax(ok[:, ok.any(0)], axis=0)
    depots = pd.DataFrame({"permno": rng.choice(permnos, 400),
                           "accession": [f"a{i}" for i in range(400)],
                           "acceptation": pd.to_datetime(rng.choice(dates[400:], 400))
                           + pd.to_timedelta(rng.integers(6 * 3600, 22 * 3600, 400), unit="s")})
    depots["seance"] = RY.seance_connue(depots["acceptation"], dates)
    spx = rng.normal(0.0004, 0.01, T)
    bm = pd.DataFrame({"rf": 0.0001, "bench": 0.0003, "spx": spx}, index=dates)
    return {"dates": dates, "permnos": permnos, "R": R, "derniere": np.full(N, T - 1), "bm": bm, "fac": fac,
            "panel": panel, "caracs": CARACS, "j_de": {int(p): i for i, p in enumerate(permnos)}, "mois": mois,
            "mois_connu": connu, "derniere_seance": {int(m): int(np.flatnonzero(mois == m)[-1]) for m in np.unique(mois)},
            "premier": premier, "depots": depots}


def _modele() -> dict:
    k = len(CARACS)
    rng = np.random.default_rng(7)
    return {"mu": np.zeros(k), "sd": np.ones(k), "b": rng.normal(0, 0.01, k), "ymoy": 0.001}


def _perturber(bs: dict, t: int, graine: int) -> dict:
    """Tout ce qui suit la clôture de t change : rendements, dépôts acceptés après, lignes des mois suivants."""
    rng = np.random.default_rng(graine)
    R2 = bs["R"].copy()
    R2[t + 1:] = rng.normal(0, 0.08, size=R2[t + 1:].shape).astype(np.float32)
    d = bs["depots"].copy()
    futur = d["seance"] > t
    d.loc[futur, "permno"] = rng.permutation(d.loc[futur, "permno"].to_numpy())
    d.loc[futur, "acceptation"] = d.loc[futur, "acceptation"] + pd.Timedelta(hours=1)
    d["seance"] = RY.seance_connue(d["acceptation"], bs["dates"])
    p = bs["panel"].copy()
    m_connu = RY.eom_de(int(bs["mois_connu"][t]))
    apres = p["eom"] > m_connu
    for c in CARACS + ["me", "prc", "dolvol_126d", "rvol_21d"]:
        p.loc[apres, c] = rng.normal(size=int(apres.sum()))
    return {**bs, "R": R2, "depots": d, "panel": p}


def _calendrier(bs: dict, rythme: str) -> list[int]:
    s0 = int(np.searchsorted(bs["dates"], pd.Timestamp("2015-06-01")))
    s1 = len(bs["dates"]) - 5
    r = {"evenements": "quotidien", "deux_demi": "mimois"}.get(rythme, rythme)
    return RY.calendrier(bs["dates"], s0, s1, r)


@pytest.mark.parametrize("rythme", RYTHMES)
def test_decision_ne_lit_rien_apres_t(rythme):
    bs = _base()
    mod = _modele()
    cal = _calendrier(bs, rythme)
    s0 = cal[0]
    for f in (cal[1], cal[len(cal) // 2], cal[-1]):
        t = f - 1
        bs2 = _perturber(bs, t, graine=f)
        a, b = RY.score_a(bs, t, mod, RY.RECALCULEES), RY.score_a(bs2, t, mod, RY.RECALCULEES)
        assert np.isfinite(a).sum() > N // 2
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(RY.touches(bs, t), RY.touches(bs2, t))
        r = {"evenements": "quotidien", "deux_demi": "mimois"}.get(rythme, rythme)
        c1 = [x for x in RY.calendrier(bs["dates"], s0, len(bs["dates"]) - 5, r) if x <= t + 1]
        c2 = [x for x in RY.calendrier(bs2["dates"], s0, len(bs2["dates"]) - 5, r) if x <= t + 1]
        assert c1 == c2 and f in c1


@pytest.mark.parametrize("rythme", RYTHMES)
def test_livre_forme_en_f_ne_lit_rien_apres_f(rythme):
    bs = _base(2)
    mod = _modele()
    cal = _calendrier(bs, rythme)
    for f in (cal[1], cal[-1]):
        s = RY.score_a(bs, f - 1, mod, RY.RECALCULEES)
        bs3 = _perturber(bs, f, graine=f)
        c1, c3 = RY.contexte(bs, f, s), RY.contexte(bs3, f, s)
        assert c1["fin_info"] == f - 1
        for k in ("signal", "me_formation", "beta_ex_ante", "styles", "cote", "univers", "adv", "vol"):
            np.testing.assert_array_equal(np.asarray(c1[k]), np.asarray(c3[k]))


def test_score_change_quand_t_change():
    """Contre-épreuve : changer le rendement de la séance t elle-même change le score de t."""
    bs = _base(3)
    mod = _modele()
    t = 500
    R2 = bs["R"].copy()
    R2[t] = R2[t] + 0.2
    a, b = RY.score_a(bs, t, mod, RY.RECALCULEES), RY.score_a({**bs, "R": R2}, t, mod, RY.RECALCULEES)
    assert not np.array_equal(a, b)


def test_depot_apres_la_cloture_compte_le_lendemain():
    dates = pd.bdate_range("2020-01-06", "2020-01-17")
    acc = pd.Series(pd.to_datetime(["2020-01-07 15:59:00", "2020-01-07 16:00:00", "2020-01-07 16:01:00",
                                     "2020-01-11 10:00:00", "2020-01-10 21:30:00"]))
    s = RY.seance_connue(acc, dates)
    assert [dates[i].strftime("%m-%d") for i in s] == ["01-07", "01-07", "01-08", "01-13", "01-13"]


def test_calendriers():
    dates = pd.bdate_range("2019-01-02", "2019-03-29")
    s0, s1 = 1, len(dates) - 1
    h = RY.calendrier(dates, s0, s1, "hebdo")
    assert h[0] == s0 and all(dates[x].weekday() == 0 for x in h[1:])
    b = RY.calendrier(dates, s0, s1, "bihebdo")
    assert b[0] == s0 and b[1:] == h[2::2]
    m = RY.calendrier(dates, s0, s1, "mimois")
    assert m[0] == s0 and all(dates[x].day > 15 and dates[x - 1].day <= 15 for x in m[1:])
    assert len(RY.calendrier(dates, s0, s1, "quotidien")) == s1 - s0 + 1


def test_moteur_refuse_une_decision_du_jour():
    dates = pd.bdate_range("2020-01-02", "2020-01-31")
    nJ = 3
    prep = {"dates": dates, "R": np.zeros((len(dates), nJ), dtype=np.float32), "derniere": np.full(nJ, len(dates)),
            "bm": pd.DataFrame({"rf": 0.0, "bench": 0.0, "spx": 0.0}, index=dates), "debut": "2020-01-02",
            "sortie": np.full(nJ, np.nan)}
    ctx = {"fin_info": 5, "adv": np.ones(nJ), "vol": np.ones(nJ), "groupe": np.zeros(nJ, dtype=np.int8)}
    poches = [{"part": 1.0, "calendrier": {5: ctx}, "regle": lambda c, w, nav, pp: (w, {"execution": False})}]
    with pytest.raises(K.Violation):
        MR.simuler(prep, poches, C.ParamsPortefeuille(), C.ParamsCouts(), fin="2020-01-31")


def test_echanges_limites():
    """B : sous le seuil une ligne continue garde son poids, au-dessus elle fait la moitié du chemin ; C : touchées seules."""
    w = np.array([0.02, 0.02, 0.0, -0.02, 0.01])
    cible = np.array([0.021, 0.04, 0.01, 0.0, -0.01])
    plafond = np.full(5, 0.05)
    wb, ech = RY.echanges_limites(w, cible, plafond, 0.25, None)
    np.testing.assert_allclose(wb, [0.02, 0.03, 0.01, 0.0, -0.01])
    assert ech.tolist() == [False, True, True, True, True]
    wb, ech = RY.echanges_limites(w, cible, plafond, None, np.array([False, True, False, False, True]))
    np.testing.assert_allclose(wb, [0.02, 0.03, 0.0, -0.02, -0.01])
    assert ech.tolist() == [False, True, False, False, True]


def test_correction_ne_bouge_pas_un_short_sous_le_plancher():
    """La correction souple laisse en place un short dont la capitalisation du jour est sous 500 M$."""
    rng = np.random.default_rng(4)
    n = 200
    w = np.r_[np.full(100, 0.0095), np.full(100, -0.0095)]
    ctx = {"beta_ex_ante": rng.uniform(0.8, 1.2, n), "styles": rng.normal(size=(n, 4)),
           "me_formation": np.r_[np.full(n - 1, 5e3), 300.0], "me_eom": np.full(n, 5e3), "adv": np.full(n, 1e12)}
    echange = np.ones(n, dtype=bool)
    wc, passe = RY.corriger_souple(w, echange, ctx, w, 1e9, C.ParamsPortefeuille())
    assert passe in (1, 2)
    assert wc[-1] == w[-1]
    assert np.abs(RY.BP.expositions(ctx, "facteurs") @ wc).max() <= 1e-3
