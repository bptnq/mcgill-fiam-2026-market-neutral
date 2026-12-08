"""Tests synthétiques de kit.skfolio_f132 (poids par skfolio dans les jambes de f-132, f-270 à f-272).

Les tests qui demandent skfolio sont sautés sans elle ; ils passent avec `uv run --with skfolio==1.8.1 pytest -q`.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kit import controles as K
from kit import skfolio_f132 as SK

PP = SimpleNamespace(vol_risque="vol", neutralite="facteurs")


def rendements(T=300, N=40, graine=0, manquants=True):
    rng = np.random.default_rng(graine)
    F = rng.normal(0, 0.01, (T, 2))
    B = rng.normal(1, 0.4, (N, 2))
    X = F @ B.T + rng.normal(0, 0.02, (T, N)) * rng.uniform(0.5, 2.0, N)
    R = X.astype(np.float32)
    if manquants:
        R[:200, 3] = np.nan          # entrée en cote récente : 100 rendements sur 252 dans la fenêtre de fin 299
        R[250:260, 5] = np.nan       # suspension de dix séances
        R[:290, 7] = np.nan          # dix rendements seulement : pas d'estimation
    return R


def test_fenetre_refuse_la_seance_de_decision():
    R = rendements()
    with pytest.raises(K.Violation):
        SK.fenetre(R, 299, 299, np.arange(4))
    X, nobs = SK.fenetre(R, 299, 300, np.arange(10))
    assert X.shape == (252, 10)
    assert nobs[3] == 100 and nobs[5] == 242 and nobs[0] == 252


def test_fenetre_ne_lit_que_les_252_seances_avant():
    R = rendements()
    Rb = R.copy()
    Rb[300:] = 9.0
    Rb[:48] = -9.0
    a, _ = SK.fenetre(np.vstack([R, R[:5]]), 299, 300, np.arange(10))
    b, _ = SK.fenetre(np.vstack([Rb, Rb[:5] + 1]), 299, 300, np.arange(10))
    assert np.array_equal(a, b)


def test_fenetre_manquants_centres_et_remis_a_l_echelle():
    R = rendements()
    X, nobs = SK.fenetre(R, 299, 300, np.arange(10))
    brut = R[48:300, 3].astype(np.float64)
    obs = brut[np.isfinite(brut)]
    assert np.isclose(np.mean(X[:, 3] ** 2), np.var(obs))          # variance gardée
    assert np.isclose(X[:, 3].sum(), 0.0, atol=1e-12)                 # colonne centrée
    assert (X[~np.isfinite(brut), 3] == 0).all()
    plein = R[48:300, 0].astype(np.float64)
    assert np.allclose(X[:, 0], plein - plein.mean())                  # colonne complète : seulement centrée


def test_crochet_controle_egal_a_la_formule_de_cibles():
    rng = np.random.default_rng(1)
    vol = rng.uniform(0.0, 0.05, 50)
    vol[:3] = 0.0
    ctx = {"vol": vol, "fin_info": 299, "seance": 300, "date": pd.Timestamp("2019-01-02")}
    w = SK.crochet(SK.CONTROLE, rendements(N=50), PP, [])(np.zeros(50), np.arange(10), np.arange(10, 20), ctx)
    assert np.array_equal(w, 1.0 / np.maximum(vol, 1e-4))


def test_conviction_plancher_comme_f005():
    c = np.array([2.0, 1.0, 0.5, -0.3, 0.05])
    out = SK.conviction(c)
    assert np.allclose(out, [2.0, 1.0, 0.5, 0.05, 0.05])
    assert np.array_equal(SK.conviction(np.array([-1.0, -2.0, 0.5])), np.ones(3))
    from kit import paquet_signaux as PS
    assert PS.PLANCHER_CONVICTION == SK.PLANCHER_CONVICTION


def test_noms_sans_estimation_prennent_la_mediane(monkeypatch):
    monkeypatch.setattr(SK, "poids_hrp", lambda X: np.arange(1, X.shape[1] + 1, dtype=float))
    X, nobs = SK.fenetre(rendements(), 299, 300, np.arange(10))
    w, info = SK.poids_jambe(SK.HRP, X, nobs, np.ones(10))
    assert info["noms_sans_estimation"] == 1 and info["noms_courts"] == 3
    assert np.isclose(w.sum(), 1.0) and (w > 0).all()
    assert np.isclose(w[7], np.median(np.delete(w, 7)))


def test_repli_jambe_si_skfolio_echoue(monkeypatch):
    def casse(X):
        raise ValueError("solveur")
    monkeypatch.setattr(SK, "poids_budget", casse)
    rng = np.random.default_rng(2)
    vol = rng.uniform(0.01, 0.05, 40)
    ctx = {"vol": vol, "fin_info": 299, "seance": 300, "date": pd.Timestamp("2019-01-02")}
    journal = []
    longs, shorts = np.arange(10), np.arange(10, 20)
    w = SK.crochet(SK.BUDGET, rendements(), PP, journal)(np.linspace(1, -1, 40), longs, shorts, ctx)
    iv = 1.0 / vol
    assert np.allclose(w[longs], iv[longs] / iv[longs].sum())
    assert [d["repli_jambe"] for d in journal] == [1, 1]


def test_repli_formation_si_cible_refusee(monkeypatch):
    n = 40
    ctx = {"beta_ex_ante": np.zeros(n), "styles": np.zeros((n, 4)), "me_formation": np.full(n, 1e4),
           "date": pd.Timestamp("2019-01-02"), "seance": 300, "poids_depart": lambda *a: None}

    def cibles(c, w, nav, pp):
        x = np.zeros(n)
        if "poids_depart" in c:
            x[:3] = 0.3                      # trois lignes : hors du mandat
        else:
            x[:20], x[20:] = 0.0475, -0.0475
        return x, {}
    monkeypatch.setattr(SK.PF, "cibles", cibles)
    origine = K.verifier_livre
    monkeypatch.setattr(SK.K, "verifier_livre", lambda w, me, quand: origine(w, me, quand, SK.C.Mandat(n_min=40)))
    journal = []
    cible, _ = SK.cibler_avec_repli(journal)(ctx, np.zeros(n), 1e9, PP)
    assert (cible != 0).sum() == 40 and journal[0]["repli_formation"] == 1


def test_hrp_et_budget_de_risque():
    pytest.importorskip("skfolio")
    X, nobs = SK.fenetre(rendements(N=60, manquants=False), 299, 300, np.arange(60))
    w = SK.poids_hrp(X)
    assert (w > 0).all() and np.isclose(w.sum(), 1.0)
    from skfolio.moments import LedoitWolf
    S = LedoitWolf().fit(X).covariance_
    b = SK.poids_budget(X)
    rc = b * (S @ b)
    rc = rc / rc.sum()
    assert (b > 0).all() and np.isclose(b.sum(), 1.0)
    assert np.max(np.abs(rc * 60 - 1.0)) < 0.05


def test_debruitage_refait_comme_skfolio():
    pytest.importorskip("skfolio")
    X, _ = SK.fenetre(rendements(N=60, manquants=False), 299, 300, np.arange(60))
    d = SK.debruiter(X)
    assert d["ecart"] <= SK.TOL_DEBRUITAGE
    assert 1 <= d["k"] < 60
    v = d["variance_specifique"]
    assert (v > 0).all() and (v <= np.diag(d["cov"]) * (1 + 1e-12)).all()
    w, k = SK.poids_specifique(X, np.ones(60))
    assert k == d["k"] and np.allclose(w / w.sum(), (1 / v) / (1 / v).sum())


def test_poids_jambe_des_trois_variantes():
    pytest.importorskip("skfolio")
    X, nobs = SK.fenetre(rendements(N=60), 299, 300, np.arange(60))
    for v in SK.CANDIDATS:
        w, info = SK.poids_jambe(v, X, nobs, np.linspace(2, 0.1, 60))
        assert np.isclose(w.sum(), 1.0) and (w >= SK.PLANCHER_NUMERIQUE * 0.99).all()
        assert info["noms_sans_estimation"] == 1
