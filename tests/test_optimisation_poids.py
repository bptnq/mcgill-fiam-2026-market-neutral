"""Optimisation moyenne-variance des poids (règle du 24/10, 14:10) : modèle de risque sans futur, coût du kit,
contraintes du problème, dichotomie de λ, crochet de portefeuille.cibles."""
from dataclasses import replace

import numpy as np

from kit import config as C
from kit import couts as CO
from kit import optimisation as O
from kit import portefeuille as PF

N = 1200


def ctx_synthetique(graine=0):
    g = np.random.default_rng(graine)
    me = g.uniform(600, 9e4, N)
    return {"signal": g.normal(size=N), "me_eom": me, "me_formation": me.copy(), "adv": g.uniform(5e7, 5e8, N),
            "beta_ex_ante": g.uniform(0.6, 1.4, N), "cote": np.ones(N, dtype=bool), "univers": np.ones(N, dtype=bool),
            "styles": g.normal(size=(N, 4)), "vol": g.uniform(0.01, 0.04, N),
            "groupe": g.integers(0, 2, N).astype(np.int8), "secteur": (np.arange(N) % 6 * 10 + 10).astype(np.int16)}


def rendements(graine=1, T=300):
    g = np.random.default_rng(graine)
    R = g.normal(0, 0.02, size=(T, N)).astype(np.float32)
    R[:40, :50] = np.nan                       # titres entrés tard : moins de 60 séances pour certains
    R[:250, 50:60] = np.nan
    return R


def params():
    return replace(C.ParamsPortefeuille(), n_long=136, n_short=135, max_jours_adv=0.25)


def probleme(ctx, R, f=280, nav=1e9, w0=None):
    rm = O.modele_risque(R, f, ctx)
    s = O.signal_neutre(ctx)
    el, es = O.eligibles(ctx, s, nav, params())
    w0 = np.zeros(N) if w0 is None else w0
    longs, shorts = O.preselection(s, el, es, w0)
    d = O.donnees_probleme(ctx, s, rm, O.alpha(ctx, s, rm), longs, shorts, nav, w0, C.ParamsCouts())
    return rm, d


def test_modele_de_risque_sans_futur():
    ctx, R = ctx_synthetique(), rendements()
    f = 280
    rm = O.modele_risque(R, f, ctx)
    R2 = R.copy()
    R2[f + 1:] = np.random.default_rng(9).normal(0, 0.3, size=R2[f + 1:].shape)
    rm2 = O.modele_risque(R2, f, ctx)
    assert np.array_equal(rm["F"], rm2["F"]) and np.array_equal(rm["omega2"], rm2["omega2"])
    assert rm["premiere_seance"] == f - O.FENETRE + 1 and rm["derniere_seance"] == f
    # rendements de 2 % par séance : risque spécifique mensuel proche de 0,02² x 21
    assert 0.5 < np.median(rm["omega2"]) / (0.02 ** 2 * 21) < 1.5
    # un titre avec moins de 60 séances prend la médiane
    assert np.allclose(rm["omega2"][50:60], np.median(rm["omega2"][60:]), rtol=0.05)


def test_cout_du_probleme_egal_au_bareme_du_kit():
    ctx, R = ctx_synthetique(), rendements()
    nav = 1.3e9
    rm, d = probleme(ctx, R, nav=nav)
    g = np.random.default_rng(3)
    dw = g.uniform(-0.01, 0.01, len(d["idx"]))
    formule = d["c_lin"] @ np.abs(dw) + d["c_imp"] @ np.abs(dw) ** 1.5
    kit = CO.cout_ordres(np.abs(dw) * nav, ctx["adv"][d["idx"]], ctx["vol"][d["idx"]], ctx["groupe"][d["idx"]],
                         C.ParamsCouts()).sum() / nav
    assert np.isclose(formule, kit, rtol=1e-10)


def test_solution_tient_les_contraintes():
    ctx, R = ctx_synthetique(), rendements()
    rm, d = probleme(ctx, R)
    lam = O.calibrer_lambda(d)
    x, passe = O.resoudre(d, 0.0, None, lam)
    assert passe == 1
    assert d["sens"] @ x >= O.BRUT - O.TOL_BRUT - 1e-6         # λ calé : tout le brut est employé
    assert np.abs(d["A"] @ x).max() < 1e-6
    sx = d["sens"] * x
    assert (sx >= d["plancher"] - 1e-7).all() and (sx <= d["cap"] + 1e-7).all()
    assert (np.abs(x) > O.SEUIL_ZERO).sum() >= 200
    x2, _ = O.resoudre(d, 0.0, None, lam * 3)
    assert d["sens"] @ x2 < O.BRUT - O.TOL_BRUT                 # plus averse : le brut n'est plus atteint
    # avec frais, partir d'un livre tenu fait moins échanger qu'en partir de zéro
    d0 = {**d, "w0": x}
    xk, _ = O.resoudre(d0, 2.0, None, lam)
    assert np.abs(xk - x).sum() < 1e-3
    # contrainte de volatilité
    v = np.sqrt(12 * O.risque_mensuel(d, x))
    xv, _ = O.resoudre(d, 0.0, v / 2, lam)
    assert np.sqrt(12 * O.risque_mensuel(d, xv)) <= v / 2 * 1.01


def test_crochet_remplace_la_construction():
    ctx = ctx_synthetique()
    attendu = np.arange(N, dtype=float)
    ctx["cibles"] = lambda c, w, nav, pp, m: (attendu, {"crochet": True})
    w, info = PF.cibles(ctx, np.zeros(N), 1e9, params())
    assert w is attendu and info == {"crochet": True}


def test_cibles_optimisees_passent_les_controles():
    from kit import controles as K
    ctx, R = ctx_synthetique(), rendements()
    rm, d = probleme(ctx, R)
    rm["lambda"] = O.calibrer_lambda(d)
    ctx["risque"] = rm
    w, info = O.cibles_optimisees(ctx, np.zeros(N), 1e9, params(), kappa=1.0, vol_max=None, pc=C.ParamsCouts())
    K.verifier_livre(w, ctx["me_formation"], "2020-01-02")
    K.verifier_neutralite(w, ctx, "facteurs", "2020-01-02")
    assert info["passe"] == 1 and 200 <= (w != 0).sum() <= 500
    # livre vide : construction initiale sans pénalité, donc le même livre qu'à κ = 0
    w0, _ = O.cibles_optimisees(ctx, np.zeros(N), 1e9, params(), kappa=0.0, vol_max=None, pc=C.ParamsCouts())
    assert info["initiale"] and np.allclose(w, w0, atol=1e-6)
    # livre tenu : la pénalité joue et le livre bouge moins
    w_tenu = 0.5 * w0
    wk, ik = O.cibles_optimisees(ctx, w_tenu, 1e9, params(), kappa=8.0, vol_max=None, pc=C.ParamsCouts())
    assert not ik["initiale"] and np.abs(wk - w_tenu).sum() < np.abs(w0 - w_tenu).sum()
