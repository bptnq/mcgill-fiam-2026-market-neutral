"""Neutralité aux expositions Arcana estimées (règle du 25/10, 00:30) : estimation, point dans le temps, visées.

(a) La régression glissante retrouve des coefficients connus ; un titre sous 63 séances n'a pas d'estimation.
(b) Rendements des titres, des facteurs et taux sans risque remplacés par du bruit à partir de la formation :
    expositions identiques.
(c) Rétrécissement n / (n + 63), zéro sous 63 séances ; colonnes à l'écart type 1, sans centrage, zéro hors univers.
(d) Sans visée, ajuster_facteurs, bande_poids.corriger et f04.equilibrer rendent exactement les mêmes poids.
(e) f-172 : chaque tranche reste à 0,05 au plus de la visée et la dernière atteint la cible ; une tranche dont la
    colonne Arcana est portée par des lignes gelées est refusée.
(f) Construction partielle : part = 0 redonne F04, part = 1 redonne la neutralisation complète, part = 0,5 garde la
    moitié de l'exposition du livre pondéré comme F04.
(g) Choix : (a) d'abord, sinon (b), sinon F04 ; export à la meilleure part propre quand rien n'est désigné.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import bande_poids as BP
from kit import config as C
from kit import controles as K
from kit import expositions_arcana as EA
from kit import f04 as F
from kit import portefeuille as PF

NJ = 300
PP = C.ParamsPortefeuille(neutralite="facteurs")


def _donnees(rng, nT: int = 400, nJ: int = 40):
    F_ = rng.normal(0, 0.004, (nT, 14))
    B = rng.normal(0, 1, (nJ, 14))
    rf = np.full(nT, 1e-4)
    R = (F_ @ B.T + rf[:, None] + rng.normal(0, 1e-5, (nT, nJ))).astype(np.float64)
    R[:300, 0] = np.nan          # 100 séances avant f = 400 : estimation partielle
    R[:360, 1] = np.nan          # 40 séances : pas d'estimation
    R[100:120, 2] = np.nan       # suspension hors fenêtre
    R[200:210, 3] = np.nan       # suspension dans la fenêtre
    return R, rf, F_, B


def test_regression_retrouve_les_coefficients():
    R, rf, F_, B = _donnees(np.random.default_rng(1))
    Bh, n = EA.estimer(R, rf, F_, 400)
    assert n[0] == 100 and n[1] == 40 and n[2] == 252 and n[3] == 242
    assert np.isnan(Bh[1]).all()
    ok = np.ones(len(B), bool)
    ok[1] = False
    assert np.allclose(Bh[ok], B[ok], atol=2e-2)


def test_donnees_futures_sans_effet():
    rng = np.random.default_rng(2)
    R, rf, F_, _ = _donnees(rng)
    f = 330
    B1, n1 = EA.estimer(R, rf, F_, f)
    R2, F2, rf2 = R.copy(), F_.copy(), rf.copy()
    R2[f:] = rng.normal(0, 0.1, R2[f:].shape)
    F2[f:] = rng.normal(0, 0.1, F2[f:].shape)
    rf2[f:] = 0.3
    B2, n2 = EA.estimer(R2, rf2, F2, f)
    assert np.array_equal(B1, B2, equal_nan=True) and np.array_equal(n1, n2)
    F3 = F_.copy()
    F3[f - 1, 0] = np.nan                  # une séance de la fenêtre sans facteur : refus
    with pytest.raises(ValueError):
        EA.estimer(R, rf, F3, f)


def test_retrecissement_et_colonnes():
    B = np.ones((4, 14))
    n = np.array([10, 63, 252, 126])
    s = EA.retrecir(B, n)
    assert np.allclose(s[:, 0], [0.0, 0.5, 0.8, 126 / 189])
    rng = np.random.default_rng(3)
    nJ = 500
    B = rng.normal(0.4, 1.0, (nJ, 14))
    n = np.full(nJ, 252)
    n[:20] = 30
    U = np.ones(nJ, bool)
    U[-30:] = False
    cols, ech, brut = EA.colonnes(B, n, U, ("Quality", "Growth"))
    ok = U & (n >= 63)
    assert np.allclose(cols[ok].std(axis=0), 1.0) and (cols[~ok] == 0).all() and (brut[~ok] == 0).all()
    assert cols[ok].mean(axis=0).min() > 0.2              # pas de centrage
    assert np.allclose(cols[ok] * ech, brut[ok])


def test_visees_nulles_redonnent_les_poids():
    rng = np.random.default_rng(4)
    w0 = np.concatenate([np.full(50, 0.01), np.full(50, -0.01)])
    A = rng.normal(0, 1, (6, 100))
    pl = np.full(100, 0.05)
    assert np.array_equal(PF.ajuster_facteurs(w0, A, pl, 1.0), PF.ajuster_facteurs(w0, A, pl, 1.0, vise=np.zeros(6)))
    wb = w0 * rng.uniform(0.8, 1.2, 100)
    fig = rng.random(100) < 0.3
    a1, p1 = BP.corriger(wb, w0, fig, A, pl)
    a2, p2 = BP.corriger(wb, w0, fig, A, pl, vise=np.zeros(6))
    assert p1 == p2 and np.array_equal(a1, a2)
    fixes = np.zeros(100, bool)
    fixes[:5] = True
    assert np.array_equal(F.equilibrer(wb, fixes, A, pl), F.equilibrer(wb, fixes, A, pl, vise=np.zeros(6)))
    v = np.array([0, 0, 0, 0, 0, 0.3])
    assert np.allclose(A @ F.equilibrer(wb, fixes, A, pl, vise=v), v, atol=1e-3)
    assert np.allclose(A @ PF.ajuster_facteurs(w0, A, pl, 1.0, vise=v), v, atol=1e-3)


def _contexte(rng, colonnes: int = 8) -> dict:
    return {"formation": True, "seance": 0, "date": pd.Timestamp("2019-03-01"),
            "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, colonnes)),
            "me_formation": np.full(NJ, 5e4), "me_eom": np.full(NJ, 5e4), "adv": np.full(NJ, 1e10),
            "vol": np.full(NJ, 0.02), "groupe": np.zeros(NJ, dtype=np.int8)}


def _cible(ctx, rng, vise_arcana: np.ndarray) -> np.ndarray:
    o = rng.permutation(NJ)
    c = np.zeros(NJ)
    c[o[:135]] = 0.95 / 135
    c[o[135:270]] = -0.95 / 135
    tenus = np.flatnonzero(c)
    A = F.matrice_expositions(ctx)[:, tenus]
    v = np.concatenate([np.zeros(EA.NB_BASE), vise_arcana])
    c[tenus] = PF.ajuster_facteurs(c[tenus], A, np.full(len(tenus), 0.05), float(np.abs(c).sum()), vise=v)
    return c


def test_tranches_ramenees_a_la_visee():
    rng = np.random.default_rng(5)
    ctx_f = _contexte(rng)
    w0 = _cible(ctx_f, np.random.default_rng(6), np.array([0.6, -0.5, 0.4, -0.3]))
    cible = _cible(ctx_f, np.random.default_rng(7), np.array([0.3, -0.25, 0.2, -0.15]))
    A = F.matrice_expositions(ctx_f)
    assert np.abs(A[:EA.NB_BASE] @ cible).max() < 0.01 and np.abs(A[EA.NB_BASE:] @ cible).min() > 0.1
    obj = EA.EtaleVise(3, lambda c, w, nav, pp: (cible.copy(), {}))
    w = w0.copy()
    for k in (1, 2, 3):
        ctx = ctx_f if k == 1 else {**ctx_f, "formation": False, "seance": k - 1}
        w, info = obj.regle(ctx, w, 1e9, PP)
        assert info["execution"] and np.abs(A @ w - obj.vise).max() <= C.TOLERANCE_NEUTRALITE + 1e-9
    assert np.allclose(w, cible) and [k for _, k, _ in obj.expo_elargie] == [1, 2, 3]


def test_tranche_hors_visee_refusee():
    rng = np.random.default_rng(8)
    ctx_f = _contexte(rng)
    ctx_f["styles"][:] = 0.0
    ctx_f["beta_ex_ante"][:] = 0.0
    gele = np.arange(10)
    ctx_f["styles"][gele, 4] = 1.0                       # colonne Quality portée par les seules lignes gelées
    ctx_f["me_formation"][gele] = 100.0
    w0 = np.zeros(NJ)
    w0[gele] = -0.02
    w0[10:200] = 0.005
    cible = np.zeros(NJ)
    cible[gele] = -0.01
    cible[10:200] = 0.004
    ctx = {**ctx_f, "formation": False, "seance": 1}
    obj = EA.EtaleVise(3, lambda c, w, nav, pp: (cible.copy(), {}))
    obj.cible, obj.k, obj.ctx_f = cible, 1, ctx_f
    obj.vise = EA.visee(F.matrice_expositions(ctx_f), cible)
    with pytest.raises(K.Violation):
        obj.regle(ctx, w0.copy(), 1e9, PP)


def _contexte_complet(rng, nJ: int = 900) -> dict:
    styles = rng.normal(0, 1, (nJ, 4))
    arcana = rng.normal(0, 1, (nJ, 4)) + 0.5 * rng.normal(0, 1, (nJ, 1))
    signal = rng.normal(0, 1, nJ) + 0.4 * arcana[:, 0] - 0.3 * arcana[:, 1]
    return {"formation": True, "seance": 0, "date": pd.Timestamp("2019-03-01"), "signal": signal,
            "beta_ex_ante": rng.uniform(0.5, 1.5, nJ), "styles_f04": styles, "arcana": arcana,
            "styles": np.column_stack([styles, arcana]), "univers": np.ones(nJ, bool), "cote": np.ones(nJ, bool),
            "me_formation": np.full(nJ, 5e4), "me_eom": np.full(nJ, 5e4), "adv": np.full(nJ, 1e10),
            "vol": rng.uniform(0.01, 0.03, nJ), "groupe": np.zeros(nJ, dtype=np.int8),
            "secteur": np.zeros(nJ, dtype=np.int16)}


def test_construction_partielle():
    ctx = _contexte_complet(np.random.default_rng(9))
    pp = F.params()
    w_act = np.zeros(len(ctx["signal"]))
    base = {k: v for k, v in ctx.items() if k not in ("styles_f04", "arcana")}
    f04, _ = PF.cibles({**base, "styles": ctx["styles_f04"]}, w_act, 1e9, pp)
    plein, _ = PF.cibles(base, w_act, 1e9, pp)
    w0, _ = EA.cibles_partielles(ctx, w_act, 1e9, pp, part=0.0)
    w1, _ = EA.cibles_partielles(ctx, w_act, 1e9, pp, part=1.0)
    wm, info = EA.cibles_partielles(ctx, w_act, 1e9, pp, part=0.5)
    assert np.allclose(w0, f04, atol=1e-6) and np.allclose(w1, plein, atol=1e-6)
    Aa, A0 = ctx["arcana"].T, np.vstack([np.nan_to_num(ctx["beta_ex_ante"], nan=1.0), ctx["styles_f04"].T])
    assert np.abs(A0 @ wm).max() < 1e-3 and np.abs(Aa @ w1).max() < 1e-3 and np.abs(Aa @ f04).min() > 0.05
    # moitié de l'exposition du même livre pondéré comme F04 (noms de la version partielle)
    tenus = np.flatnonzero(wm)
    w_ref = np.zeros_like(wm)
    s = np.sign(wm[tenus])
    inv = 1.0 / ctx["vol"][tenus]
    w_ref[tenus[s > 0]] = PF.plafonner(inv[s > 0], np.full((s > 0).sum(), 0.05), pp.brut_cible / 2)
    w_ref[tenus[s < 0]] = -PF.plafonner(inv[s < 0], np.full((s < 0).sum(), 0.05), pp.brut_cible / 2)
    w_ref[tenus] = PF.ajuster_facteurs(w_ref[tenus], A0[:, tenus], np.full(len(tenus), 0.05),
                                       float(np.abs(w_ref).sum()))
    assert np.allclose(Aa @ wm, 0.5 * (Aa @ w_ref), atol=1e-3)
    assert info["n_long"] == pp.n_long and info["n_short"] == pp.n_short


def _table(**valeurs) -> pd.DataFrame:
    base = {"IR_net": -1.21, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 262.0, "t_diff": np.nan,
            "R2_%_14": 45.0, "part_propre_%/an_14": 0.5, "expo_elargie_max": 0.0, "note": ""}
    lignes = [{"ligne": "F04", **base}]
    for n in EA.CANDIDATS:
        lignes.append({"ligne": n, **base, **valeurs.get(n, {})})
    return pd.DataFrame(lignes)


def test_choix_suit_la_regle():
    n0, n1, n2 = EA.CANDIDATS
    ch = EA.choisir(_table(**{n0: {"IR_net": -1.05, "t_diff": 1.6}, n1: {"IR_net": -1.00, "t_diff": 1.7}}))
    assert ch["ligne"] == n1 and ch["statut"].startswith("désignée") and ch["export"] == n1
    ch = EA.choisir(_table(**{n0: {"IR_net": -1.05, "t_diff": 1.2, "R2_%_14": 34.0},
                              n1: {"IR_net": -1.28, "R2_%_14": 30.0}, n2: {"IR_net": -1.40, "R2_%_14": 20.0}}))
    assert ch["ligne"] == n1 and ch["statut"].startswith("candidate produit") and ch["export"] == n1
    ch = EA.choisir(_table(**{n0: {"R2_%_14": 30.0, "beta_mensuel": -0.15, "part_propre_%/an_14": 2.0},
                              n1: {"R2_%_14": 25.0, "rotation_9.3_%/an": 400.0, "part_propre_%/an_14": 1.0},
                              n2: {"R2_%_14": 20.0, "part_propre_%/an_14": 3.0, "note": "refusé par les contrôles : x"}}))
    assert ch["ligne"] == "F04" and ch["export"] == n0 and ch["candidats"][n2]["refuse"]
