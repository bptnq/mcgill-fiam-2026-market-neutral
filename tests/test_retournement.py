"""Poche hebdomadaire de retournement (kit.retournement) et moteur à deux poches (kit.moteur_hebdo)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import controles as K
from kit import moteur_hebdo as MH
from kit import retournement as RT

NT, NJ = 420, 90


def donnees(graine=0):
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range("2019-01-01", periods=NT)
    spx = rng.normal(0, 0.01, NT)
    beta = rng.uniform(0.5, 1.5, NJ)
    R = (beta[None, :] * spx[:, None] + rng.normal(0, 0.02, (NT, NJ))).astype(np.float32)
    R[rng.random((NT, NJ)) < 0.01] = np.nan
    R[100, 3] = 5.0                                    # rendement aberrant, écrêté par le signal
    return dates, R, spx


def mois(dates, f, graine=0):
    """Un mois de panel synthétique dont la dernière séance précède f de quelques jours."""
    rng = np.random.default_rng(graine)
    si = f - 3
    return {"eom": dates[si], "date_info": dates[si], "seance_info": si,
            "me_eom": rng.uniform(1500, 50000, NJ), "adv": rng.uniform(5e7, 5e8, NJ),
            "vol": rng.uniform(0.01, 0.04, NJ), "groupe": np.ones(NJ, dtype=np.int8),
            "secteur": np.repeat([10, 20, 45], NJ // 3).astype(np.int16)}


def ctx_de(R, spx, dates, f):
    return RT.contexte(R, RT.ecreter(R), spx, dates, f, mois(dates, f))


def test_quotas_prorata_et_plafond():
    q = RT.quotas(np.array([40, 30, 3, 1]), 30)
    assert q.sum() == 30 and (q <= np.array([20, 15, 1, 0])).all()
    assert RT.quotas(np.array([4, 2]), 50).sum() == 3     # au plus la moitié de chaque secteur


def test_contexte_ne_lit_rien_apres_f_moins_1():
    dates, R, spx = donnees()
    f = 300
    a = ctx_de(R, spx, dates, f)
    R2 = R.copy()
    R2[f:] = np.where(np.isnan(R[f:]), np.nan, 9.0)    # la séance f et tout ce qui suit changent, pas les trous
    b = ctx_de(R2, spx, dates, f)
    assert a["fin_info"] == f - 1
    for cle in ("signal_5", "signal_10", "beta_ex_ante", "me_formation"):
        assert np.array_equal(a[cle], b[cle], equal_nan=True), cle
    # le signal à f+1 voit bien le rendement de f : le test n'est pas vide
    c = ctx_de(R, spx, dates, f + 1)
    d = ctx_de(R2, spx, dates, f + 1)
    assert not np.array_equal(c["signal_5"], d["signal_5"], equal_nan=True)


def test_panel_daté_de_f_refusé():
    dates, R, spx = donnees()
    pm = mois(dates, 300)
    pm["date_info"] = dates[300]
    with pytest.raises(K.Violation):
        RT.contexte(R, RT.ecreter(R), spx, dates, 300, pm)


def test_cible_neutre_dollar_beta_secteur():
    dates, R, spx = donnees()
    ctx = ctx_de(R, spx, dates, 300)
    w, info = RT.cibles_poche(ctx, 1e9, 0.5, 5, n=12)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    assert info["n_long"] == 12 and info["n_short"] == 12
    assert abs(w.sum()) < 1e-6 and abs(w @ b) < 1e-4
    for g in (10, 20, 45):
        assert abs(w[ctx["secteur"] == g].sum()) < 1e-4
    assert np.abs(w).sum() == pytest.approx(0.5, abs=1e-4)
    # perdants en long, gagnants en short, dans chaque secteur
    s = ctx["signal_5"]
    for g in (10, 20, 45):
        dans = ctx["secteur"] == g
        assert s[dans & (w > 0)].max() < s[dans & (w < 0)].min()


def prep_synthetique(R, spx, dates):
    bm = pd.DataFrame({"rf": 0.0001, "bench": 0.0001 + 0.04 / 252, "spx": spx}, index=dates)
    return {"dates": dates, "permnos": np.arange(NJ) + 10000, "R": R, "derniere": np.full(NJ, NT - 1),
            "bm": bm, "debut": str(dates[270].date()), "formations": {}, "sortie": np.full(NJ, np.nan)}


def simuler_synthetique(R, spx, dates):
    prep = prep_synthetique(R, spx, dates)
    heb = {f: ctx_de(R, spx, dates, f) for f in RT.seances_hebdo(dates, prep["debut"], str(dates[-1].date()))}
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar")
    mandat = replace(C.MANDAT, n_min=20)
    cibles = lambda ctx, nav: RT.cibles_poche(ctx, nav, 0.5, 5, n=12)     # noqa: E731
    ancien = C.MANDAT
    try:
        C.MANDAT = mandat
        MH.C.MANDAT = mandat
        res = MH.simuler(prep, pp, C.ParamsCouts(), hebdo=heb, cibles_hebdo=cibles, part_mensuelle=0.0,
                         fin=str(dates[-1].date()))
    finally:
        C.MANDAT = ancien
        MH.C.MANDAT = ancien
    return res, heb


def test_moteur_aucune_donnee_de_t_plus_1():
    dates, R, spx = donnees()
    a, heb = simuler_synthetique(R, spx, dates)
    t0 = sorted(heb)[4]
    R2 = R.copy()
    R2[t0 + 1:] = np.where(np.isnan(R[t0 + 1:]), np.nan, -R[t0 + 1:] * 3)
    b, _ = simuler_synthetique(R2, spx, dates)
    pa, pb = a["positions"], b["positions"]
    avant = lambda p: p[p["date"] <= dates[t0]].reset_index(drop=True)     # noqa: E731
    pd.testing.assert_frame_equal(avant(pa), avant(pb))
    assert not avant(pa).empty
    apres = lambda p: p[p["date"] > dates[t0]].reset_index(drop=True)      # noqa: E731
    assert not apres(pa).equals(apres(pb))
    # le livre formé à la clôture de t0 gagne d'abord le rendement de t0+1
    ja, jb = a["jour"], b["jour"]
    assert np.allclose(ja.loc[:dates[t0], "nav"], jb.loc[:dates[t0], "nav"])
    assert ja.loc[dates[t0 + 1], "nav"] != jb.loc[dates[t0 + 1], "nav"]


def test_moteur_refuse_une_formation_qui_lit_sa_seance():
    dates, R, spx = donnees()
    prep = prep_synthetique(R, spx, dates)
    f = RT.seances_hebdo(dates, prep["debut"], str(dates[-1].date()))[0]
    ctx = ctx_de(R, spx, dates, f)
    ctx["fin_info"] = f
    with pytest.raises(K.Violation):
        MH.simuler(prep, C.ParamsPortefeuille(), C.ParamsCouts(), hebdo={f: ctx},
                   cibles_hebdo=lambda c, nav: RT.cibles_poche(c, nav, 0.5, 5, n=12), part_mensuelle=0.0)


def ligne(nom, ir, bq=0.0, bm=0.0, rend=10.0, cout=2.0):
    return {"variante": nom, "IR_net": ir, "beta_quotidien": bq, "beta_mensuel": bm,
            "rend_avant_frais_%/an": rend, "cout_trading_%VL/an": cout, "refus": ""}


def test_choisir_regle():
    base = [ligne(n, -2.0) for n in RT.LIGNES]
    v = pd.DataFrame(base)
    v.loc[v["variante"] == "F03", "IR_net"] = -1.17
    assert RT.choisir(v)["variante"] == "F03"
    v.loc[v["variante"] == "f-009_retour5_part40", "IR_net"] = -1.00     # 0,17 de mieux, poche à 40 % ok
    assert RT.choisir(v)["variante"] == "f-009_retour5_part40"
    v.loc[v["variante"] == "poche5_a40", "cout_trading_%VL/an"] = 6.0    # frais > moitié du rendement de sa poche
    assert RT.choisir(v)["variante"] == "F03"
    v.loc[v["variante"] == "poche5_a40", "cout_trading_%VL/an"] = 2.0
    v.loc[v["variante"] == "f-009_retour5_part40", "beta_mensuel"] = -0.15
    assert RT.choisir(v)["variante"] == "F03"
    v.loc[v["variante"] == "f-009_retour5_part40", "beta_mensuel"] = 0.0
    v.loc[v["variante"] == "f-009_retour5_part40", "IR_net"] = -1.10     # 0,07 de mieux : sous la marge
    assert RT.choisir(v)["variante"] == "F03"
    v.loc[v["variante"] == "poche5_a40", "rend_avant_frais_%/an"] = -1.0
    v.loc[v["variante"] == "f-009_retour5_part40", "IR_net"] = 0.5
    assert RT.choisir(v)["variante"] == "F03"                             # rendement avant frais négatif


def test_plancher_des_shorts_les_jours_sans_formation_hebdomadaire():
    """Un jour de formation mensuelle seule, les shorts de la poche hebdomadaire gardent la capitalisation de la leur."""
    dates, R, spx = donnees()
    prep = prep_synthetique(R, spx, dates)
    f0 = RT.seances_hebdo(dates, prep["debut"], str(dates[-1].date()))[0]
    rng = np.random.default_rng(3)
    me = rng.uniform(600, 50000, NJ)
    ctx_m = {"signal": rng.normal(size=NJ), "cote": np.ones(NJ, bool), "adv": np.full(NJ, 1e9), "me_formation": me,
             "me_eom": me, "beta_ex_ante": np.ones(NJ), "vol": np.full(NJ, 0.02), "groupe": np.ones(NJ, np.int8),
             "styles": np.zeros((NJ, 4))}
    prep["formations"] = {f0 + 2: ctx_m}                 # formation mensuelle seule, deux séances après la poche
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", n_long=10, n_short=10, brut_cible=1.0)
    mandat = replace(C.MANDAT, n_min=20)
    ancien = C.MANDAT
    try:
        C.MANDAT = mandat
        res = MH.simuler(prep, pp, C.ParamsCouts(), hebdo={f0: ctx_de(R, spx, dates, f0)},
                         cibles_hebdo=lambda c, nav: RT.cibles_poche(c, nav, 0.5, 5, n=12), part_mensuelle=0.5,
                         fin=str(dates[f0 + 3].date()))
    finally:
        C.MANDAT = ancien
    mot = [f["motif"] for f in res["formations"]]
    assert mot == ["programme_hebdo", "programme_mensuel"]
    assert res["formations"][1]["me_min_short"] >= 600


def test_repartir_ne_cree_aucune_ligne():
    rng = np.random.default_rng(5)
    w_h = np.where(rng.random(50) < 0.5, rng.normal(0, 0.01, 50), 0.0)
    w_m = np.where(rng.random(50) < 0.5, rng.normal(0, 0.01, 50), 0.0)
    w_g = (w_m + w_h) * 0.97
    nm, nh = MH.repartir(w_m, w_h, w_g)
    assert ((nm != 0) <= (w_m != 0)).all() and ((nh != 0) <= (w_h != 0)).all()
    assert np.allclose(nm + nh, w_g, atol=1e-15)
    nm0, nh0 = MH.repartir(np.zeros(50), w_h, w_h * 0.97)       # une seule poche : exactement w_g, rien ailleurs
    assert (nm0 == 0).all() and np.array_equal(nh0, w_h * 0.97)
