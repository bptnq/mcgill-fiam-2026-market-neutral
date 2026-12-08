"""Leviers doux sur la part factorielle de f-132 (règle du 25/10, 07:14, commit 1c4ebb8) : contrôles synthétiques.

(a) Part 0 et plafond infini : la cible est exactement celle de portefeuille.cibles (F04), livre vide ou tenu.
(b) Part 0,5 et plafond infini : la cible est exactement celle de expositions_arcana.cibles_partielles (f-172).
(c) Plafond à 5 % du brut : chaque groupe sectoriel (titres sans GICS compris) reste sous le plafond, le bêta et les
    styles restent nuls, les noms ne changent pas ; un plafond infini ne touche à rien.
(d) Tranches : part 0 et plafond infini rendent exactement les tranches de f04.EtaleEquilibre ; avec le plafond,
    chaque tranche reste sous le plafond et la dernière atteint la cible.
(e) Choix : (a) d'abord, sinon (b) (plus forte baisse du R²), sinon f-132.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from kit import expositions_arcana as EA
from kit import f04 as F
from kit import facteurs_f132 as FF
from kit import portefeuille as PF

NJ = 900
SECTEURS = np.array([0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], dtype=np.int16)


def _contexte(rng, decalage: float = 0.0) -> dict:
    """Contexte de formation synthétique ; le signal penche vers le secteur 45 et contre le secteur 10."""
    sect = SECTEURS[rng.integers(0, len(SECTEURS), NJ)]
    styles = rng.normal(0, 1, (NJ, 4))
    arcana = rng.normal(0, 1, (NJ, 4)) + 0.5 * rng.normal(0, 1, (NJ, 1))
    signal = (rng.normal(0, 1, NJ) + 1.5 * (sect == 45) - 1.5 * (sect == 10) + 0.4 * arcana[:, 0]
              - 0.3 * arcana[:, 1] + decalage)
    me = np.where(rng.uniform(size=NJ) < 0.8, 5e4, 100.0)
    return {"formation": True, "seance": 10, "date": pd.Timestamp("2019-03-01"), "fin_info": 9, "signal": signal,
            "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": styles, "arcana": arcana,
            "me_formation": me, "me_eom": me, "adv": np.full(NJ, 1e10), "vol": rng.uniform(0.01, 0.04, NJ),
            "groupe": np.zeros(NJ, dtype=np.int8), "cote": np.ones(NJ, dtype=bool), "univers": np.ones(NJ, dtype=bool),
            "secteur": sect}


def _sans_arcana(ctx: dict) -> dict:
    return {k: v for k, v in ctx.items() if k != "arcana"}


def _enrichi(ctx: dict) -> dict:
    """Contexte de f-172 (expositions_arcana.enrichir) : styles élargis, styles de F04 à part."""
    return {**ctx, "styles_f04": ctx["styles"], "styles": np.column_stack([ctx["styles"], ctx["arcana"]])}


def _livre_tenu(ctx: dict, rng) -> np.ndarray:
    """Un livre tenu : la cible de F04 d'un signal voisin, dérivée par les cours."""
    w, _ = PF.cibles(_sans_arcana({**ctx, "signal": ctx["signal"] + rng.normal(0, 0.8, NJ)}), np.zeros(NJ), 1e9,
                     F.params())
    return w * rng.uniform(0.85, 1.15, NJ)


def test_neutre_redonne_f04():
    rng = np.random.default_rng(1)
    ctx = _contexte(rng)
    pp = F.params()
    for w_act in (np.zeros(NJ), _livre_tenu(ctx, rng)):
        ref, _ = PF.cibles(_sans_arcana(ctx), w_act, 1e9, pp)
        w, info = FF.cibles_doux(ctx, w_act, 1e9, pp, reglage=FF.Reglage())
        assert np.array_equal(ref, w)
        assert info["groupes_plafonnes_cible"] == 0 and not np.isfinite(info["plafond_secteur"])


def test_moitie_redonne_f172():
    rng = np.random.default_rng(2)
    ctx = _contexte(rng)
    pp = F.params()
    for w_act in (np.zeros(NJ), _livre_tenu(ctx, rng)):
        ref, _ = EA.cibles_partielles(_enrichi(ctx), w_act, 1e9, pp, part=0.5)
        w, _ = FF.cibles_doux(ctx, w_act, 1e9, pp, reglage=FF.Reglage(part=0.5))
        assert np.array_equal(ref, w)


def test_plafond_sectoriel():
    rng = np.random.default_rng(3)
    ctx = _contexte(rng)
    pp = F.params()
    neutre, _ = FF.cibles_doux(ctx, np.zeros(NJ), 1e9, pp, reglage=FF.Reglage())
    w, info = FF.cibles_doux(ctx, np.zeros(NJ), 1e9, pp, reglage=FF.Reglage(plafond=0.05))
    L = info["plafond_secteur"]
    assert abs(L - 0.05 * info["brut_depart"]) < 1e-12 and info["secteur_max_avant"] > L + 0.02
    assert info["groupes_plafonnes_cible"] >= 2
    nets = FF.nets_secteurs(w, ctx["secteur"])
    assert 0 in nets and max(abs(v) for v in nets.values()) <= L + 1e-6
    A0 = F.matrice_expositions(ctx)
    assert np.abs(A0 @ w).max() < 1e-3
    assert np.array_equal(np.flatnonzero(w > 0), np.flatnonzero(neutre > 0))
    assert np.array_equal(np.flatnonzero(w < 0), np.flatnonzero(neutre < 0))
    assert abs(np.abs(w).sum() - np.abs(neutre).sum()) < 1e-3
    # livre tenu : la bande et sa correction gardent le plafond
    w2, info2 = FF.cibles_doux(ctx, _livre_tenu(ctx, rng), 1e9, pp, reglage=FF.Reglage(plafond=0.05))
    assert FF.max_secteur(w2, ctx["secteur"]) <= info2["plafond_secteur"] + 1e-4
    # les deux leviers ensemble : visée Arcana tenue, plafond tenu
    w3, info3 = FF.cibles_doux(ctx, np.zeros(NJ), 1e9, pp, reglage=FF.Reglage(part=0.25, plafond=0.05))
    assert FF.max_secteur(w3, ctx["secteur"]) <= info3["plafond_secteur"] + 1e-6


def test_plafond_infini_ne_touche_a_rien():
    x = np.array([0.3, -0.1, 0.2, -0.4])
    sect = np.array([1, 1, 2, 2], dtype=np.int16)
    appels = []
    y, actifs = FF.plafonner_secteurs(x, sect, np.inf, lambda S, b: appels.append(1))
    assert y is x and actifs == {} and appels == []
    y, actifs = FF.plafonner_secteurs(x, sect, 0.15, lambda S, b: x * 0.5)
    assert actifs == {1: 0.15, 2: -0.15} and np.allclose(y, x * 0.5)
    y, actifs = FF.plafonner_secteurs(x, sect, 0.25, lambda S, b: appels.append(1))
    assert y is x and actifs == {} and appels == []


def _tranches(obj, ctx_f, w0) -> list[np.ndarray]:
    out, w = [], w0.copy()
    for k in (1, 2, 3):
        ctx = ctx_f if k == 1 else {**ctx_f, "formation": False, "seance": ctx_f["seance"] + k - 1}
        w, info = obj.regle(ctx, w, 1e9, F.params())
        assert info["execution"]
        out.append(w.copy())
    return out


def test_tranches():
    rng = np.random.default_rng(4)
    ctx_f = _contexte(rng)
    w0 = _livre_tenu(ctx_f, rng)
    ref = _tranches(F.EtaleEquilibre(3), _sans_arcana(ctx_f), w0)
    neutre = _tranches(FF.EtaleDoux(3, FF.Reglage()),
                       {**ctx_f, "cibles": partial(FF.cibles_doux, reglage=FF.Reglage())}, w0)
    assert all(np.array_equal(a, b) for a, b in zip(ref, neutre))
    R = FF.Reglage(part=0.25, plafond=0.05)
    obj = FF.EtaleDoux(3, R)
    plaf = _tranches(obj, {**ctx_f, "cibles": partial(FF.cibles_doux, reglage=R)}, w0)
    assert np.allclose(plaf[-1], obj.cible)
    assert all(FF.max_secteur(w, ctx_f["secteur"]) <= obj.L + FF.TOL_PLAFOND
               for w in plaf)
    assert FF.max_secteur(w0, ctx_f["secteur"]) > obj.L and len(obj.secteurs) == 3


def test_choix():
    def ligne(n, ir, t, r2, bq=0.0, bm=0.0, rot=300.0, note=""):
        return {"ligne": n, "IR_net": ir, "t_diff": t, "R2_%_14": r2, "beta_quotidien": bq, "beta_mensuel": bm,
                "rotation_9.3_%/an": rot, "part_propre_%/an_14": 1.0, "frais_%VL/an": 1.5, "note": note}
    f132 = ligne("f-132", -0.65, np.nan, 40.0)
    reg = pd.DataFrame([f132, ligne("f-290_arcana_trois_quarts", -0.50, 1.6, 35.0),
                        ligne("f-291_secteurs_plafond5", -0.40, 1.7, 39.0), ligne("f-292_les_deux", -0.70, 0.2, 25.0)])
    ch = FF.choisir(reg)
    assert ch["ligne"] == "f-291_secteurs_plafond5" and ch["passent_a"] == ["f-290_arcana_trois_quarts",
                                                                            "f-291_secteurs_plafond5"]
    reg = pd.DataFrame([f132, ligne("f-290_arcana_trois_quarts", -0.70, 0.5, 29.0),
                        ligne("f-291_secteurs_plafond5", -0.60, 0.5, 39.0),
                        ligne("f-292_les_deux", -0.72, 0.5, 26.0, bm=-0.12)])
    ch = FF.choisir(reg)
    assert ch["ligne"] == "f-290_arcana_trois_quarts" and ch["statut"].startswith("candidate produit")
    assert ch["export"] == "f-290_arcana_trois_quarts"
    reg = pd.DataFrame([f132, ligne("f-290_arcana_trois_quarts", -0.80, 0.5, 29.0),
                        ligne("f-291_secteurs_plafond5", -0.60, 0.5, 39.0, note="refusé"),
                        ligne("f-292_les_deux", -0.72, 0.5, 26.0, rot=401.0)])
    ch = FF.choisir(reg)
    assert ch["ligne"] == "f-132" and ch["export"] is None
