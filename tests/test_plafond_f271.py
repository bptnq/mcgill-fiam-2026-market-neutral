"""Plafond sectoriel de equipe branché dans f-271 (kit.plafond_f271, décision du 28/10) : contrôles synthétiques.

(a) Le plafond tient à la formation et à chaque tranche, y compris quand une ligne radiée est mise à zéro.
(b) Sans la reprojection, la mise à zéro du moteur fait dépasser le plafond (défaut du balayage du 28/10).
(c) Plafond infini : les tranches sont exactement celles de f04.EtaleEquilibre avec portefeuille.cibles.
(d) Paramètres : None redonne les paramètres gelés de F04 à 271 lignes ; le défaut lit config.py ; T71 sans plafond.
"""
from __future__ import annotations

from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import contraintes_finale as CF
from kit import controles as K
from kit import f04 as F4
from kit import facteurs_f132 as FF
from kit import pipeline_modeles as PM
from kit import plafond_f271 as PL
from kit import portefeuille as PF

NJ = 900
SECTEURS = np.array([0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], dtype=np.int16)
L = 0.03
SEANCE = 10


def _contexte(rng) -> dict:
    """Formation synthétique ; le signal penche vers le secteur 45 et contre le secteur 10."""
    sect = SECTEURS[rng.integers(0, len(SECTEURS), NJ)]
    signal = rng.normal(0, 1, NJ) + 1.5 * (sect == 45) - 1.5 * (sect == 10)
    me = np.where(rng.uniform(size=NJ) < 0.8, 5e4, 100.0)
    return {"formation": True, "seance": SEANCE, "date": pd.Timestamp("2019-03-01"), "fin_info": SEANCE - 1,
            "signal": signal, "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, 4)),
            "me_formation": me, "me_eom": me, "adv": np.full(NJ, 1e10), "vol": rng.uniform(0.01, 0.04, NJ),
            "groupe": np.zeros(NJ, dtype=np.int8), "cote": np.ones(NJ, dtype=bool), "univers": np.ones(NJ, dtype=bool),
            "secteur": sect}


def _livre_tenu(ctx: dict, rng) -> np.ndarray:
    """Livre tenu avant la formation : cible sans plafond d'un signal voisin, dérivée par les cours."""
    w, _ = PF.cibles({**ctx, "signal": ctx["signal"] + rng.normal(0, 0.8, NJ)}, np.zeros(NJ), 1e9, PM.parametres_271()[0])
    return w * rng.uniform(0.85, 1.15, NJ)


def _tranches(obj, ctx_f, w0, derniere=None) -> list[np.ndarray]:
    """Trois exécutions ; comme le moteur, une ligne tenue déjà radiée est soldée avant la séance."""
    out, w = [], w0.copy()
    pp = PM.parametres_271()[0]
    for k in (1, 2, 3):
        ctx = ctx_f if k == 1 else {**ctx_f, "formation": False, "seance": SEANCE + k - 1}
        if derniere is not None:
            w = np.where(ctx["seance"] > derniere, 0.0, w)
        w, info = obj.regle(ctx, w, 1e9, pp)
        assert info["execution"]
        out.append(w.copy())
    return out


def _cas(graine: int):
    rng = np.random.default_rng(graine)
    ctx = _contexte(rng)
    return {**ctx, "cibles": lambda c, w, nav, pp, m=C.MANDAT: CF.cibles_plafonnees(c, w, nav, pp, m, L=L)}, \
        _livre_tenu(ctx, rng)


def _radiee_qui_mord(ctx_f, w0) -> int:
    """Ligne de la deuxième tranche dont la mise à zéro pousse son secteur au-delà du plafond (plus forte poussée)."""
    livres = _tranches(FF.EtaleDoux(3, FF.Reglage()), ctx_f, w0)
    w, sect = livres[1], ctx_f["secteur"]
    nets = FF.nets_secteurs(w, sect)
    poussee = np.array([abs(nets.get(int(sect[j]), 0.0) - w[j]) if w[j] != 0 else 0.0 for j in range(NJ)])
    return int(np.argmax(poussee))


def test_plafond_tenu_formation_et_tranches_avec_radiee():
    ctx_f, w0 = _cas(4)
    assert FF.max_secteur(w0, ctx_f["secteur"]) > L + 0.01          # le livre tenu dépasse nettement
    i = _radiee_qui_mord(ctx_f, w0)
    derniere = np.full(NJ, 10 ** 6)
    derniere[i] = SEANCE                                              # radié après la formation, avant la tranche 2
    obj = PL.EtalePlafond(3, derniere, PF.cibles, exclure_radies=True)
    livres = _tranches(obj, ctx_f, w0, derniere)
    for w in livres:
        assert FF.max_secteur(w, ctx_f["secteur"]) <= L + 1e-6
    assert livres[0][i] != 0 and livres[1][i] == 0 and livres[2][i] == 0
    assert obj.L == L and len(obj.secteurs) == 3
    assert any(r[2] > 0 for r in obj.radiees)                         # la reprojection a servi
    for w in livres:
        K.verifier_neutralite(w, ctx_f, "facteurs", ctx_f["date"], C.TOLERANCE_NEUTRALITE)


def test_sans_reprojection_le_plafond_saute():
    """Le défaut corrigé : EtaleDoux puis mise à zéro du moteur, sans reprojeter."""
    ctx_f, w0 = _cas(4)
    i = _radiee_qui_mord(ctx_f, w0)
    derniere = np.full(NJ, 10 ** 6)
    derniere[i] = SEANCE
    brut = _tranches(FF.EtaleDoux(3, FF.Reglage()), ctx_f, w0, derniere)
    w2 = np.where(SEANCE + 1 > derniere, 0.0, brut[1])                # ce que faisait moteur_rythmes
    assert FF.max_secteur(w2, ctx_f["secteur"]) > L + 1e-4


def test_plafond_infini_redonne_f271():
    rng = np.random.default_rng(5)
    ctx = _contexte(rng)
    w0 = _livre_tenu(ctx, rng)
    ref = _tranches(F4.EtaleEquilibre(3), ctx, w0)
    infini = {**ctx, "cibles": lambda c, w, nav, pp, m=C.MANDAT: CF.cibles_plafonnees(c, w, nav, pp, m)}
    derniere = np.full(NJ, 10 ** 6)
    neutre = _tranches(PL.EtalePlafond(3, derniere, PF.cibles, exclure_radies=True), infini, w0)
    assert all(np.array_equal(a, b) for a, b in zip(ref, neutre))


def test_parametres():
    assert asdict(PM.params_f271(None)) == asdict(PM.parametres_271()[0])
    assert PM.params_f271(None).plafond_secteur is None
    with patch.object(C, "PLAFOND_SECTEUR_F271", 0.10):
        assert PM.params_f271().plafond_secteur == 0.10
    assert PM.params_f271().plafond_secteur == C.PLAFOND_SECTEUR_F271
    with pytest.raises(ValueError):
        PM.params_f271(1.5)
    with pytest.raises(ValueError, match="T71"):
        PM.simuler("f-271", "test", exclure_radies=False, plafond=0.11)
    livre = {"formations": {1: {"a": 1}}}
    assert set(PL.avec_plafond(livre, 0.11)["formations"][1]) == {"a", "cibles"}


# --- f-271-SB : bêta ex ante visé (equipe, kit.beta_vise, 28/10) ---------------------------------------------------

def test_parametres_beta_vise():
    """Le bêta visé de config.py s'applique avec le plafond ; sans plafond, il vaut 0 (f-271 publié)."""
    assert PM.params_f271().beta_vise == C.BETA_VISE_F271
    assert PM.params_f271(None).beta_vise == 0.0
    assert PM.params_f271(0.10, 0.0).beta_vise == 0.0
    assert PM.parametres_271()[0].beta_vise == 0.0
    with pytest.raises(ValueError, match="plafond"):
        PM.params_f271(None, 0.04)
    with pytest.raises(ValueError, match="tolérance"):
        PM.params_f271(0.10, 0.06)
    livre = {"formations": {1: {"a": 1}}}
    cib = PL.avec_plafond(livre, 0.10, 0.04)["formations"][1]["cibles"]
    assert cib.keywords == {"L": 0.10, "b_vise": 0.04}


def _beta(w, ctx):
    return float(w @ np.nan_to_num(ctx["beta_ex_ante"], nan=1.0))


def test_beta_vise_tenu_formation_et_tranches_avec_radiee():
    """Bêta ex ante du livre à b* à la cible et à chaque tranche, plafond tenu, styles à zéro, radiée reprojetée."""
    b = 0.04
    rng = np.random.default_rng(4)
    ctx = _contexte(rng)
    w0 = _livre_tenu(ctx, rng)
    ctx_f = {**ctx, "cibles": lambda c, w, nav, pp, m=C.MANDAT: CF.cibles_plafonnees(c, w, nav, pp, m, L=L, b_vise=b)}
    i = _radiee_qui_mord(ctx_f, w0)
    derniere = np.full(NJ, 10 ** 6)
    derniere[i] = SEANCE
    obj = PL.EtalePlafond(3, derniere, PF.cibles, exclure_radies=True, b_vise=b)
    livres = _tranches(obj, ctx_f, w0, derniere)
    assert abs(_beta(obj.cible, ctx_f) - b) < 1e-6
    for w in livres:
        assert FF.max_secteur(w, ctx_f["secteur"]) <= L + 1e-6
        e = K.expositions_livre(w, ctx_f)
        assert abs(e["beta"] - b) < 1e-6, e
        assert all(abs(v) < 1e-6 for k, v in e.items() if k not in ("net", "beta")), e
    assert livres[1][i] == 0 and any(r[2] > 0 for r in obj.radiees)


def test_beta_vise_nul_redonne_le_plafond_seul():
    """b* = 0 : tranches identiques à celles du plafond seul (contrôle de equipe, REGLE.md)."""
    rng = np.random.default_rng(4)
    ctx = _contexte(rng)
    w0 = _livre_tenu(ctx, rng)
    derniere = np.full(NJ, 10 ** 6)
    seul = {**ctx, "cibles": lambda c, w, nav, pp, m=C.MANDAT: CF.cibles_plafonnees(c, w, nav, pp, m, L=L)}
    nul = {**ctx, "cibles": lambda c, w, nav, pp, m=C.MANDAT: CF.cibles_plafonnees(c, w, nav, pp, m, L=L, b_vise=0.0)}
    a = _tranches(PL.EtalePlafond(3, derniere, PF.cibles, exclure_radies=True), seul, w0)
    z = _tranches(PL.EtalePlafond(3, derniere, PF.cibles, exclure_radies=True, b_vise=0.0), nul, w0)
    assert all(np.array_equal(x, y) for x, y in zip(a, z))
