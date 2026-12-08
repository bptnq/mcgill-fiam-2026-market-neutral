"""Seconde série d'optimisation (règle du 24/10, 14:52) : modèle statistique sans futur et qui voit un facteur caché,
Ledoit-Wolf, alpha au rang, mélange remis aux contraintes, ancrage sur les noms de F03, noms des lignes."""
import numpy as np

from kit import config as C
from kit import controles as K
from kit import optimisation as O
from kit import optimisation_v2 as V

from test_optimisation_poids import N, ctx_synthetique, params, probleme, rendements


def annotation(ctx, R, f=280):
    rm, d = probleme(ctx, R, f=f)
    rm["lambda"] = O.calibrer_lambda(d)
    stat = V.modele_statistique(R, f, ctx)
    s = O.signal_neutre(ctx)
    pp, pc = params(), C.ParamsCouts()
    return {"rm17": rm, "stat": stat,
            "lambda_stat": {k: V.lambda_calibre(ctx, s, rm, stat[k], False, pp, pc) for k in V.COMPOSANTES},
            "lambda_rang": V.lambda_calibre(ctx, s, rm, rm, True, pp, pc)}


def test_modele_statistique_sans_futur():
    ctx, R = ctx_synthetique(), rendements()
    f = 280
    a = V.modele_statistique(R, f, ctx)
    R2 = R.copy()
    R2[f + 1:] = np.random.default_rng(9).normal(0, 0.3, size=R2[f + 1:].shape)
    b = V.modele_statistique(R2, f, ctx)
    for k in V.COMPOSANTES:
        assert np.array_equal(a[k]["F"], b[k]["F"]) and np.array_equal(a[k]["omega2"], b[k]["omega2"])
        assert np.array_equal(a[k]["X"], b[k]["X"])
        assert a[k]["X"].shape[1] == O.expositions(ctx, np.flatnonzero(ctx["univers"])).shape[1] + k


def test_modele_statistique_voit_un_facteur_cache():
    ctx = ctx_synthetique()
    g = np.random.default_rng(4)
    T = 300
    charge = g.normal(size=N)
    R = (g.normal(0, 0.01, size=(T, N)) + np.outer(g.normal(0, 0.01, T), charge)).astype(np.float32)
    w = np.zeros(N)
    w[np.argsort(charge)[-100:]] = 0.01
    w[np.argsort(charge)[:100]] = -0.01
    f = 280
    reel = float(np.std(R[f - 251:f + 1].astype(np.float64) @ w) * np.sqrt(252))
    v17 = O.vol_ex_ante(w, O.modele_risque(R, f, ctx))
    v20 = O.vol_ex_ante(w, V.modele_statistique(R, f, ctx)[20])
    assert v17 < 0.6 * reel and 0.7 < v20 / reel < 1.3


def test_ledoit_wolf():
    g = np.random.default_rng(2)
    fr = g.normal(size=(252, 8)) * np.arange(1, 9)
    p = np.full(252, 1 / 252)
    S, rho = V.ledoit_wolf(fr, p)
    assert 0.0 <= rho <= 1.0 and np.all(np.linalg.eigvalsh(S) > 0)
    d = fr - p @ fr
    assert np.allclose(np.diag(S), np.diag((d * p[:, None]).T @ d))     # les variances ne bougent pas
    assert rho > 0.5                                                       # facteurs indépendants : fort rétrécissement


def test_alpha_au_rang():
    ctx, R = ctx_synthetique(), rendements()
    rm = O.modele_risque(R, 280, ctx)
    s = O.signal_neutre(ctx)
    a = V.alpha_rang(ctx, s, rm)
    u = a / (O.IC * np.median(np.sqrt(rm["omega2"])))
    assert abs(np.std(u) - 1) < 1e-3 and abs(np.mean(u)) < 1e-9
    assert np.corrcoef(np.argsort(np.argsort(s)), u)[0, 1] > 0.9999       # proportionnel au rang du score


def preparer():
    ctx, R = ctx_synthetique(), rendements()
    ctx["annotation"] = annotation(ctx, R)
    ctx["risque"] = ctx["annotation"]["rm17"]
    return ctx


def test_trois_familles_a_preselection_tiennent_les_contraintes():
    ctx = preparer()
    for fam, K_ in (("f015", None), ("A", 20), ("D", None)):
        w, info = V.cibles_preselection(ctx, np.zeros(N), 1e9, params(), famille=fam, kappa=2.0,
                                        pc=C.ParamsCouts(), K_=K_)
        assert info["passe"] == 1 and abs(np.abs(w).sum() - O.BRUT) < 1e-3, (fam, info)
        K.verifier_livre(w, ctx["me_formation"], "2020-01-02")
        K.verifier_neutralite(w, ctx, "facteurs", "2020-01-02")


def test_melange_remis_aux_contraintes():
    ctx = preparer()
    wF, _ = V.cibles_preselection(ctx, np.zeros(N), 1e9, params(), famille="D", kappa=2.0, pc=C.ParamsCouts())
    wO, _ = V.cibles_preselection(ctx, np.zeros(N), 1e9, params(), famille="f015", kappa=2.0, pc=C.ParamsCouts())
    w, info = V.cibles_melange(ctx, np.zeros(N), 1e9, params(), w_f03=wF, w_opt=wO, quand="2020-01-02")
    assert info["passe"] == 1 and (w != 0).sum() <= 500 and abs(np.abs(w).sum() - O.BRUT) < 1e-3
    assert set(np.flatnonzero(w)) <= set(np.flatnonzero(wF) | np.flatnonzero(wO))
    assert np.all(np.sign(w[w != 0]) == np.sign((wF + wO)[w != 0]))


def test_ancrage_garde_les_noms_et_tend_vers_f03():
    ctx = preparer()
    from dataclasses import replace
    from kit import portefeuille as PF
    wF, _ = PF.cibles(ctx, np.zeros(N), 1e9, replace(params(), neutralite="facteurs", taille_risque=True))
    for ancre in (0.25, 0.75, 0.999):
        w, info = V.cibles_ancre(ctx, np.zeros(N), 1e9, params(), kappa=0.0, ancre=ancre, w_f03=wF,
                                 pc=C.ParamsCouts())
        assert info["passe"] in (1, 2), info
        assert set(np.flatnonzero(w)) == set(np.flatnonzero(wF))
        assert np.all(np.sign(w[w != 0]) == np.sign(wF[w != 0])) and abs(np.abs(w).sum() - O.BRUT) < 1e-3
        K.verifier_neutralite(w, ctx, "facteurs", "2020-01-02")
        if ancre == 0.25:
            e25 = info["ecart_l1_f03"]
    assert info["ecart_l1_f03"] < 0.5 * e25


def test_noms_des_lignes():
    assert len(V.CANDIDATS) == 18 and len(V.LIGNES) == 22
    assert V.CANDIDATS[:2] == ["f-017_stat10_k2", "f-017_stat10_k4"]
    assert "f-019_ancre50_k8" in V.CANDIDATS and "f-020_rang_k8" in V.CANDIDATS
    assert set(V.ETAGE_2) == {n for n in V.CANDIDATS if n.startswith(("f-018", "f-019"))}
