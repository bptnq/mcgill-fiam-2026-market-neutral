"""Neutralité élargie sur F04 (règle du 24/10, 23:56) : tranches contrôlées sur toutes les colonnes, et règle de choix.

(a) Une colonne ajoutée (qualité, rendement des bénéfices ou secteur) portée par les seules lignes gelées ne se corrige
    pas : f-110 la laisse passer (il ne contrôle que le bêta et les quatre styles), la variante la refuse.
(b) Livre de départ exposé sur six colonnes, cible neutre : chaque tranche reste dans la tolérance sur les six
    colonnes et la dernière atteint la cible.
(c) Choix : (a) d'abord au meilleur IR net, sinon (b) à la plus forte baisse du R², sinon F04 ; un refus écarte.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import controles as K
from kit import f04 as F
from kit import f04_neutralite as FN
from kit import portefeuille as PF

NJ = 300
PP = C.ParamsPortefeuille(neutralite="facteurs")


def _contexte(rng, colonnes: int = 6) -> dict:
    return {"formation": True, "seance": 0, "date": pd.Timestamp("2019-03-01"),
            "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, colonnes)),
            "me_formation": np.full(NJ, 5e4), "me_eom": np.full(NJ, 5e4), "adv": np.full(NJ, 1e10),
            "vol": np.full(NJ, 0.02), "groupe": np.zeros(NJ, dtype=np.int8)}


def _cible_neutre(ctx, rng) -> np.ndarray:
    o = rng.permutation(NJ)
    c = np.zeros(NJ)
    c[o[:135]] = 0.95 / 135
    c[o[135:270]] = -0.95 / 135
    tenus = np.flatnonzero(c)
    A = F.matrice_expositions(ctx)[:, tenus]
    c[tenus] = PF.ajuster_facteurs(c[tenus], A, np.full(len(tenus), 0.05), float(np.abs(c).sum()))
    return c


def test_colonne_ajoutee_sur_lignes_gelees_refusee():
    rng = np.random.default_rng(11)
    ctx_f = _contexte(rng)
    ctx_f["styles"][:] = 0.0
    ctx_f["beta_ex_ante"][:] = 0.0
    gele = np.arange(10)
    ctx_f["styles"][gele, 4] = 1.0                           # seules les lignes gelées portent la colonne qmj
    ctx_f["me_formation"][gele] = 100.0                      # sous le plancher de 500 M$ : gelées
    w0 = np.zeros(NJ)
    w0[gele] = -0.02
    w0[10:200] = 0.005
    cible = np.zeros(NJ)
    cible[gele] = -0.01
    cible[10:200] = 0.004
    ctx = {**ctx_f, "formation": False, "seance": 1}
    ancien = F.EtaleEquilibre(3, lambda c, w, nav, pp: (cible.copy(), {}))
    ancien.cible, ancien.k, ancien.ctx_f = cible, 1, ctx_f
    wn, info = ancien.regle(ctx, w0.copy(), 1e9, PP)     # f-110 ne regarde que le bêta et les quatre styles
    assert info["execution"] and FN.expo_max(wn, ctx_f) > C.TOLERANCE_NEUTRALITE
    nouveau = FN.EtaleElargi(3, lambda c, w, nav, pp: (cible.copy(), {}))
    nouveau.cible, nouveau.k, nouveau.ctx_f = cible, 1, ctx_f
    with pytest.raises(K.Violation):
        nouveau.regle(ctx, w0.copy(), 1e9, PP)


def test_tranches_neutres_sur_toutes_les_colonnes():
    rng = np.random.default_rng(12)
    ctx_f = _contexte(rng)
    w0 = _cible_neutre(ctx_f, np.random.default_rng(13))
    w0[w0 > 0] *= 1.2
    w0[w0 < 0] *= 0.8
    cible = _cible_neutre(ctx_f, np.random.default_rng(14))
    assert FN.expo_max(w0, ctx_f) > 0.15 and FN.expo_max(cible, ctx_f) < 0.01
    obj = FN.EtaleElargi(3, lambda c, w, nav, pp: (cible.copy(), {}))
    w = w0.copy()
    for k in (1, 2, 3):
        ctx = ctx_f if k == 1 else {**ctx_f, "formation": False, "seance": k - 1}
        w, info = obj.regle(ctx, w, 1e9, PP)
        assert info["execution"] and FN.expo_max(w, ctx_f) <= C.TOLERANCE_NEUTRALITE + 1e-9
    assert np.allclose(w, cible)
    assert [k for _, k, _ in obj.expo_elargie] == [1, 2, 3]


def _table(**valeurs) -> pd.DataFrame:
    base = {"IR_net": -1.21, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 262.0, "t_diff": np.nan,
            "R2_%_14": 45.0, "expo_elargie_max": 0.0, "note": ""}
    lignes = [{"ligne": "F04", **base}]
    for n in FN.CANDIDATS:
        lignes.append({"ligne": n, **base, **valeurs.get(n, {})})
    return pd.DataFrame(lignes)


def test_choix_suit_la_regle():
    n0, n1, n2 = FN.CANDIDATS
    # (a) passe pour deux variantes : le meilleur IR net
    ch = FN.choisir(_table(**{n0: {"IR_net": -1.05, "t_diff": 1.6}, n1: {"IR_net": -1.00, "t_diff": 1.7}}))
    assert ch["ligne"] == n1 and ch["statut"].startswith("désignée")
    # (a) manque le t, (b) passe : la plus forte baisse du R²
    ch = FN.choisir(_table(**{n0: {"IR_net": -1.05, "t_diff": 1.2, "R2_%_14": 34.0},
                              n1: {"IR_net": -1.28, "R2_%_14": 30.0}, n2: {"IR_net": -1.40, "R2_%_14": 20.0}}))
    assert ch["ligne"] == n1 and ch["statut"].startswith("candidate produit") and ch["export"] == n1
    # bêta mensuel hors bornes ou rotation au plafond : rien, F04 reste, export = plus forte baisse non refusée
    ch = FN.choisir(_table(**{n0: {"R2_%_14": 30.0, "beta_mensuel": -0.15}, n1: {"R2_%_14": 25.0, "rotation_9.3_%/an": 400.0},
                              n2: {"R2_%_14": 20.0, "note": "refusé par les contrôles : x"}}))
    assert ch["ligne"] == "F04" and ch["export"] == n1 and ch["candidats"][n2]["refuse"]
