"""Rotation de f-172 (règle du 25/10, 01:40) : lissage, point dans le temps, visée aux trois quarts, choix.

(a) Lissage : poids 4/7, 2/7, 1/7 ; renormalisés sur les dates où le titre a 63 séances ; zéro sans 63 séances à f.
(b) Sans écart entre les trois dates, les colonnes lissées redonnent expositions_arcana.colonnes.
(c) Rendements des titres, des facteurs et taux sans risque remplacés par du bruit à partir de la formation :
    colonnes lissées identiques ; la dernière date lue est f - 1, la première f - 294.
(d) f-181 : visée des colonnes Arcana aux trois quarts de l'exposition du livre pondéré comme F04.
(e) Contextes : f-182 n'ajoute que Quality et Growth ; f-180 lit les estimations décalées ; construction partielle.
(f) Choix : (a), sinon (b), sinon F04 ; f-172 jamais désignée ; aucune position exportée sans désignation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kit import expositions_arcana as EA
from kit import f04 as F
from kit import f172_raffine as R
from kit import portefeuille as PF


def test_lissage_poids_et_renormalisation():
    nJ = 4
    Bs = [np.full((nJ, 14), v) for v in (1.0, 2.0, 4.0)]
    n_plein = np.full(nJ, 252)
    lam = 252 / (252 + 63)
    s = R.lisser(Bs, [n_plein] * 3, ("Quality",))
    assert np.allclose(s[:, 0], lam * (4 * 1 + 2 * 2 + 1 * 4) / 7)
    n1 = np.array([252, 252, 252, 40])          # titre 3 sans 63 séances à f : zéro
    n2 = np.array([252, 40, 252, 252])          # titre 1 sans 63 séances à f - 21 : poids 4 et 1
    n3 = np.array([30, 252, 252, 252])          # titre 0 sans 63 séances à f - 42 : poids 4 et 2
    s = R.lisser(Bs, [n1, n2, n3], ("Quality", "Growth"))
    assert np.allclose(s[0], lam * (4 * 1 + 2 * 2) / 6)
    assert np.allclose(s[1], lam * (4 * 1 + 1 * 4) / 5)
    assert np.allclose(s[2], lam * 12 / 7) and np.allclose(s[3], 0.0)


def test_sans_ecart_redonne_les_colonnes_de_f172():
    rng = np.random.default_rng(1)
    nJ = 500
    B = rng.normal(0.3, 1.0, (nJ, 14))
    n = np.full(nJ, 252)
    n[:15] = 50
    n[15:30] = 100
    U = np.ones(nJ, bool)
    U[-25:] = False
    ref = EA.colonnes(B, n, U, EA.QUATRE)
    lis = R.colonnes_depuis(R.lisser([B] * 3, [n] * 3, EA.QUATRE), n, U)
    for a, b in zip(ref, lis):
        assert np.allclose(a, b)


def _donnees(rng, nT: int = 420, nJ: int = 60):
    F_ = rng.normal(0, 0.004, (nT, 14))
    B = rng.normal(0, 1, (nJ, 14))
    rf = np.full(nT, 1e-4)
    Rm = F_ @ B.T + rf[:, None] + rng.normal(0, 2e-3, (nT, nJ))
    Rm[:330, 0] = np.nan           # 90 séances avant f = 420 : estimable à f, pas à f - 42
    Rm[:380, 1] = np.nan           # 40 séances : zéro
    return Rm, rf, F_


def test_point_dans_le_temps_des_colonnes_lissees():
    rng = np.random.default_rng(2)
    Rm, rf, F_ = _donnees(rng)
    f = 400
    U = np.ones(Rm.shape[1], bool)
    c1, e1, _ = R.colonnes_formation(Rm, rf, F_, f, U, EA.QUATRE)
    R2, F2, rf2 = Rm.copy(), F_.copy(), rf.copy()
    R2[f:] = rng.normal(0, 0.1, R2[f:].shape)
    F2[f:] = rng.normal(0, 0.1, F2[f:].shape)
    rf2[f:] = 0.3
    c2, e2, _ = R.colonnes_formation(R2, rf2, F2, f, U, EA.QUATRE)
    assert np.array_equal(c1, c2) and np.array_equal(e1, e2)
    assert (c1[1] == 0).all() and (c1[0] != 0).any()
    F3 = F_.copy()
    F3[f - 1, 0] = np.nan                    # séance f - 1 lue : refus
    with pytest.raises(ValueError):
        R.colonnes_formation(Rm, rf, F3, f, U, EA.QUATRE)
    F4_ = F_.copy()
    F4_[f - 294, 0] = np.nan                 # séance f - 294 lue (fenêtre de f - 42) : refus
    with pytest.raises(ValueError):
        R.colonnes_formation(Rm, rf, F4_, f, U, EA.QUATRE)
    F5 = F_.copy()
    F5[f - 295, 0] = np.nan                  # f - 295 n'est pas lue
    c5, _, _ = R.colonnes_formation(Rm, rf, F5, f, U, EA.QUATRE)
    assert np.array_equal(c1, c5)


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


def test_visee_aux_trois_quarts():
    ctx = _contexte_complet(np.random.default_rng(3))
    pp = F.params()
    part = R.VARIANTES["f-181_arcana_trois_quarts"][1]
    assert part == 0.25
    w, info = EA.cibles_partielles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp, part=part)
    Aa, A0 = ctx["arcana"].T, np.vstack([np.nan_to_num(ctx["beta_ex_ante"], nan=1.0), ctx["styles_f04"].T])
    tenus = np.flatnonzero(w)
    s = np.sign(w[tenus])
    inv = 1.0 / ctx["vol"][tenus]
    w_ref = np.zeros_like(w)
    w_ref[tenus[s > 0]] = PF.plafonner(inv[s > 0], np.full((s > 0).sum(), 0.05), pp.brut_cible / 2)
    w_ref[tenus[s < 0]] = -PF.plafonner(inv[s < 0], np.full((s < 0).sum(), 0.05), pp.brut_cible / 2)
    w_ref[tenus] = PF.ajuster_facteurs(w_ref[tenus], A0[:, tenus], np.full(len(tenus), 0.05),
                                       float(np.abs(w_ref).sum()))
    assert np.abs(A0 @ w).max() < 1e-3
    assert np.allclose(Aa @ w, 0.75 * (Aa @ w_ref), atol=1e-3) and np.abs(Aa @ w_ref).max() > 0.3
    assert info["n_long"] == pp.n_long and info["n_short"] == pp.n_short


def test_contextes_des_variantes():
    rng = np.random.default_rng(4)
    nJ, f = 300, 500
    styles = rng.normal(0, 1, (nJ, 4))
    prep = {"formations": {f: {"styles": styles, "univers": np.ones(nJ, bool), "signal": rng.normal(0, 1, nJ)}}}
    B0, B1, B2 = (rng.normal(0, 1, (nJ, 14)).astype(np.float32) for _ in range(3))
    n = np.full(nJ, 252, dtype=np.int16)
    est = {f: (B0, n)}
    dec = {f: {21: (B1, n), 42: (B2, n)}}
    p2 = R.enrichir(prep, "f-182_arcana_qg_moitie", est, None)["formations"][f]
    assert p2["arcana"].shape[1] == 2 and p2["styles"].shape[1] == 6 and np.array_equal(p2["styles_f04"], styles)
    assert np.allclose(p2["arcana"], EA.colonnes(B0.astype(float), n.astype(int), np.ones(nJ, bool),
                                                 ("Quality", "Growth"))[0])
    assert p2["cibles"].keywords == {"part": 0.5}
    p1 = R.enrichir(prep, "f-181_arcana_trois_quarts", est, None)["formations"][f]
    assert p1["arcana"].shape[1] == 4 and p1["cibles"].keywords == {"part": 0.25}
    p0 = R.enrichir(prep, "f-180_arcana_lisse", est, dec)["formations"][f]
    attendu = R.colonnes_depuis(R.lisser([b.astype(float) for b in (B0, B1, B2)], [n.astype(int)] * 3, EA.QUATRE),
                                n.astype(int), np.ones(nJ, bool))[0]
    assert np.allclose(p0["arcana"], attendu) and not np.allclose(p0["arcana"], p1["arcana"])
    assert "cibles" not in prep["formations"][f]          # le contexte d'origine n'est pas modifié


def _table(**valeurs) -> pd.DataFrame:
    base = {"IR_net": -1.21, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 262.0, "t_diff": np.nan,
            "R2_%_14": 47.7, "part_propre_%/an_14": 0.9, "expo_elargie_max": 0.0, "note": ""}
    lignes = [{"ligne": n, **base, **valeurs.get(n, {})} for n in R.LIGNES]
    return pd.DataFrame(lignes)


def test_choix_suit_la_regle():
    n0, n1, n2 = R.CANDIDATS
    c172 = {R.COMPARAISON: {"IR_net": -0.90, "t_diff": 3.0, "R2_%_14": 20.0}}
    ch = R.choisir(_table(**c172, **{n0: {"IR_net": -1.05, "t_diff": 1.6}, n2: {"IR_net": -1.00, "t_diff": 1.7}}))
    assert ch["ligne"] == n2 and ch["statut"].startswith("désignée") and ch["export"] == n2
    assert ch["comparaison"][R.COMPARAISON]["critere_a"] and R.COMPARAISON not in ch["candidats"]
    ch = R.choisir(_table(**{n0: {"IR_net": -1.05, "t_diff": 1.2, "R2_%_14": 36.0},
                              n1: {"IR_net": -1.28, "R2_%_14": 30.0}, n2: {"IR_net": -1.40, "R2_%_14": 20.0}}))
    assert ch["ligne"] == n1 and ch["statut"].startswith("candidate produit") and ch["export"] == n1
    ch = R.choisir(_table(**c172, **{n0: {"R2_%_14": 30.0, "beta_mensuel": -0.15},
                                     n1: {"R2_%_14": 25.0, "rotation_9.3_%/an": 400.0},
                                     n2: {"R2_%_14": 20.0, "note": "refusé par les contrôles : x"}}))
    assert ch["ligne"] == "F04" and ch["export"] is None and ch["candidats"][n2]["refuse"]
