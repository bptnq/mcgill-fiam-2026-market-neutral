"""Consensus des estimations pour la jambe courte (règle du 25/10, commit b08f03d) : contrôles synthétiques.

(a) Le tiers se compte en entiers (rang au plus ceil(n / 3)) et le seuil de 100 % garde tout.
(b) Le consensus porte sur les estimations disponibles : une, deux ou trois colonnes, les colonnes absentes ignorées.
(c) Le score court de f-252 vaut la moyenne des rangs de vente moins la moitié de leur écart type (ddof 0) ; avec une
    seule estimation, il classe comme elle ; à moyenne égale, le désaccord est pénalisé.
(d) Avec les filtres à 100 %, le crochet rend exactement les poids de portefeuille.cibles sans crochet, livre vide ou
    livre tenu (tampon) ; avec le tiers, chaque short est dans le tiers inférieur des vendables pour chaque estimation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kit import config as C
from kit import portefeuille as PF
from kit import shorts_consensus as S

NJ = 900
PP = C.ParamsPortefeuille(neutralite="facteurs", n_long=60, n_short=60, tampon=5.0, taille_risque=True,
                          bande="partielle", bande_valeur=0.5)


def _contexte(rng, k: int = 3, bruit: float = 0.3) -> dict:
    """Contexte de formation synthétique ; k estimations corrélées dont la moyenne est le signal."""
    base = rng.normal(0, 1, NJ)
    E = np.full((NJ, 3), np.nan)
    for c in range(k):
        E[:, c] = base + bruit * rng.normal(0, 1, NJ)
    signal = np.nanmean(E[:, :k], axis=1)
    me = np.where(rng.uniform(size=NJ) < 0.7, 5e4, 100.0)        # 30 % des titres sous le plancher des shorts
    ctx = {"formation": True, "seance": 10, "date": pd.Timestamp("2019-03-01"), "fin_info": 9, "signal": signal,
           "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, 4)),
           "me_formation": me, "me_eom": me, "adv": np.full(NJ, 1e10), "vol": rng.uniform(0.01, 0.04, NJ),
           "groupe": np.zeros(NJ, dtype=np.int8), "cote": np.ones(NJ, dtype=bool), "univers": np.ones(NJ, dtype=bool),
           "secteur": np.zeros(NJ, dtype=np.int16)}
    N = np.full_like(E, np.nan)
    for c in range(k):
        N[:, c] = PF.neutraliser_signal(E[:, c], ctx, styles=True)
    ctx["estimations_neutres"] = N
    return ctx


def test_tiers_en_entiers():
    assert S.nombre_garde(1500, S.TIERS) == 500
    assert S.nombre_garde(1501, S.TIERS) == 501
    assert S.nombre_garde(2, S.TIERS) == 1
    assert S.nombre_garde(1234, S.CENT) == 1234


def test_consensus_une_deux_trois_estimations():
    rng = np.random.default_rng(1)
    E = np.full((300, 3), np.nan)
    masque = rng.uniform(size=300) < 0.8
    idx = np.flatnonzero(masque)
    n = S.nombre_garde(len(idx), S.TIERS)
    bas = []
    for k in range(3):
        E[:, k] = rng.normal(0, 1, 300)
        b = np.zeros(300, dtype=bool)
        b[idx[np.argsort(E[idx, k], kind="stable")[:n]]] = True
        bas.append(b)
        attendu = np.logical_and.reduce(bas)
        E_k = E.copy()
        E_k[:, k + 1:] = np.nan                                  # estimations absentes : colonnes en NaN
        assert np.array_equal(S.consensus(E_k, masque, S.TIERS, bas=True), attendu)
    assert not (S.consensus(E, masque, S.TIERS, bas=True) & ~masque).any()
    assert np.array_equal(S.consensus(E, masque, S.CENT, bas=True), masque)
    haut = S.consensus(E[:, :1], masque, S.TIERS, bas=False)
    attendu = np.zeros(300, dtype=bool)
    attendu[idx[np.argsort(-E[idx, 0], kind="stable")[:n]]] = True
    assert np.array_equal(haut, attendu)


def test_score_court():
    rng = np.random.default_rng(2)
    masque = np.ones(200, dtype=bool)
    E = np.full((200, 3), np.nan)
    E[:, 0] = rng.normal(0, 1, 200)
    sc = S.score_court(E, masque, S.COEF)
    assert np.array_equal(np.argsort(-sc, kind="stable"), np.argsort(E[:, 0], kind="stable"))
    assert np.isclose(sc.max(), 1.0) and np.isclose(sc.min(), 1 / 200)
    E[:, 1] = E[:, 0]
    E[:, 2] = E[:, 0]
    assert np.allclose(S.score_court(E, masque, S.COEF), sc)        # accord parfait : écart type nul
    # deux titres de même rang moyen : l'un d'accord partout, l'autre en désaccord
    rangs = np.array([[5, 5, 5], [1, 6, 8], [2, 1, 1], [3, 2, 2], [4, 3, 3], [6, 4, 4], [7, 7, 6], [8, 8, 7],
                      [9, 9, 9]], dtype=float)
    sc = S.score_court(rangs, np.ones(9, dtype=bool), S.COEF)
    v = (9 - rangs + 1) / 9
    assert np.allclose(sc, v.mean(axis=1) - 0.5 * v.std(axis=1))
    assert np.isclose(v[0].mean(), v[1].mean()) and sc[1] < sc[0]


def _cibles(ctx, w, regle=None):
    c = dict(ctx)
    if regle is not None:
        journal = []
        c["choix_jambes"] = lambda *a: S.choisir_jambes(regle, journal, *a)
    return PF.cibles(c, w, 1e9, PP)[0]


def test_filtre_a_cent_pour_cent_egal_choix_habituel():
    rng = np.random.default_rng(3)
    ctx = _contexte(rng)
    w0 = _cibles(ctx, np.zeros(NJ))
    for regle in S.CONTROLES.values():
        assert np.array_equal(_cibles(ctx, np.zeros(NJ), regle), w0)
    # livre tenu, puis nouveau mois : le tampon garde des lignes, le crochet aussi
    ctx2 = _contexte(np.random.default_rng(4))
    w1 = _cibles(ctx2, w0)
    for regle in S.CONTROLES.values():
        assert np.array_equal(_cibles(ctx2, w0, regle), w1)


def test_filtre_du_tiers():
    rng = np.random.default_rng(5)
    for k in (1, 2, 3):
        ctx = _contexte(rng, k=k)
        vend = ctx["univers"] & (ctx["me_formation"] >= C.MANDAT.plancher_short_me)
        idx = np.flatnonzero(vend)
        n = S.nombre_garde(len(idx), S.TIERS)
        w = _cibles(ctx, np.zeros(NJ), S.VARIANTES["f-250_shorts_consensus"])
        shorts = np.flatnonzero(w < 0)
        assert len(shorts) == PP.n_short
        for c in range(k):
            tiers = idx[np.argsort(ctx["estimations_neutres"][idx, c], kind="stable")[:n]]
            assert np.isin(shorts, tiers).all()
        # f-251 : longs dans le tiers supérieur des éligibles longs pour chaque estimation
        w2 = _cibles(ctx, np.zeros(NJ), S.VARIANTES["f-251_deux_consensus"])
        longs = np.flatnonzero(w2 > 0)
        el = np.flatnonzero(ctx["univers"])
        nl = S.nombre_garde(len(el), S.TIERS)
        for c in range(k):
            haut = el[np.argsort(-ctx["estimations_neutres"][el, c], kind="stable")[:nl]]
            assert np.isin(longs, haut).all()
        # f-252 : avec une seule estimation, mêmes shorts que f-132
        if k == 1:
            w3 = _cibles(ctx, np.zeros(NJ), S.VARIANTES["f-252_shorts_desaccord"])
            assert np.array_equal(np.flatnonzero(w3 < 0), np.flatnonzero(_cibles(ctx, np.zeros(NJ)) < 0))
