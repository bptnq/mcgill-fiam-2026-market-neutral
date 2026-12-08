"""Variantes du Ridge : le calcul par sommes mensuelles redonne le Ridge direct, cible en rang, fenêtre, nettoyage."""
import numpy as np
import pandas as pd

from kit import variantes_ridge as VR


def _donnees(n=600, p=5, mois=6, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n, p)).astype(np.float32)
    y = Z.astype(np.float64) @ rng.normal(size=p) * 0.1 + rng.normal(size=n)
    mc = np.repeat(np.arange(np.datetime64("2015-02", "M"), np.datetime64("2015-02", "M") + np.timedelta64(mois, "M")), n // mois)
    return Z, y, mc


def _ridge_direct(Z, y, w, alpha):
    mu = (Z * w[:, None]).sum(0) / w.sum()
    sd = np.sqrt((w[:, None] * (Z - mu) ** 2).sum(0) / w.sum())
    X = (Z - mu) / sd
    ym = (w * y).sum() / w.sum()
    b = np.linalg.solve(X.T @ (X * w[:, None]) + alpha * np.eye(Z.shape[1]), X.T @ (w * (y - ym)))
    return mu, sd, ym, b


def test_sommes_redonnent_le_ridge_direct():
    Z, y, mc = _donnees()
    for w in (np.ones(len(y)), np.random.default_rng(1).uniform(0.5, 2, len(y))):
        S = VR.Sommes(Z, y, w, mc, taille=37)
        mod = VR.ajuster(S.total(mc.min(), mc.max()), alpha=3.0)
        mu, sd, ym, b = _ridge_direct(Z.astype(np.float64), y, w, 3.0)
        assert np.allclose(mod["mu"], mu) and np.allclose(mod["sd"], sd) and np.isclose(mod["ym"], ym)
        assert np.allclose(mod["b"], b, atol=1e-10)


def test_choix_de_la_penalite_par_erreur_quadratique():
    Z, y, mc = _donnees(n=1200, mois=12)
    S = VR.Sommes(Z, y, np.ones(len(y)), mc)
    tr, va = S.total(mc.min(), mc[599]), S.total(mc[600], mc.max())
    mod = VR.ajuster(tr, va)
    Zf = Z.astype(np.float64)
    mse = []
    for a in VR.ALPHAS:
        mu, sd, ym, b = _ridge_direct(Zf[:600], y[:600], np.ones(600), a)
        mse.append(np.mean((y[600:] - ((Zf[600:] - mu) / sd @ b + ym)) ** 2))
    assert mod["alpha"] == VR.ALPHAS[int(np.argmin(mse))]
    assert np.isclose(mod["mse_val"], min(mse))


def test_cible_en_rang_centree():
    y = np.array([0.3, -0.1, np.nan, 2.0, 0.0, 0.0, 5.0, -3.0])
    eom = np.array(["a"] * 4 + ["b"] * 4)
    u = VR.cible_rang(y, eom)
    assert np.isnan(u[2])
    assert np.allclose(u[[0, 1, 3]], [0.0, -1.0, 1.0])
    assert np.isclose(np.nanmean(u[4:]), 0.0) and u[4] == u[5] and np.nanmax(u) == 1.0 and np.nanmin(u) == -1.0


def test_fenetre_de_cinq_ans():
    assert VR.debut_fenetre(np.datetime64("2019-12", "M"), "fenetre5") == np.datetime64("2015-02", "M")
    assert VR.debut_fenetre(np.datetime64("2020-12", "M"), "fenetre5") == np.datetime64("2016-01", "M")
    assert VR.debut_fenetre(np.datetime64("2020-12", "M"), "annuel") == np.datetime64("2015-02", "M")


def test_nettoyage_8k_orthogonal_a_la_presence():
    rng = np.random.default_rng(2)
    eom = np.repeat(["a", "b"], 50)
    couvert = rng.integers(0, 2, 100).astype(float)
    s = rng.normal(size=100) + 2 * couvert
    r = VR.residu_mensuel(eom, s, couvert)
    for g in ("a", "b"):
        k = eom == g
        assert abs(r[k].sum()) < 1e-9 and abs(r[k] @ couvert[k]) < 1e-9


def test_poids_par_capitalisation():
    me = np.array([100.0, 400.0, np.nan, 900.0])
    w = VR.poids_cap(me, np.array(["a"] * 4), np.array([True, True, True, False]))
    assert np.isclose(w[:3].mean(), 1.0) and w[2] == w[1]
    assert np.allclose(w[[0, 1, 3]] / w[0], [1, 2, 3])


def test_rangs_dans_un_groupe_comme_le_kit():
    bloc = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan], [2.0, np.nan]])
    r = VR.rangs_groupe(bloc)
    assert np.allclose(r[:, 0], [-1.0, 1.0, 0.0, 0.0]) and np.allclose(r[:, 1], 0.0)


def test_lignes_du_registre():
    assert VR.REFERENCE == "F03" and len(VR.CANDIDATS) == 8
    assert all(n.startswith(("f-021", "f-022", "f-023", "f-024", "f-025", "f-026", "f-027")) for n in VR.CANDIDATS)
    assert pd.Series(list(VR.LIGNES)).is_unique
