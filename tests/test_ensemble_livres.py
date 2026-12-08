"""Mélange de livres cibles (règle du 25/10, « 06:10 ») : contrôles sur données synthétiques.

(a) La répartition du livre tenu entre les composantes redonne le livre ; à 100 % d'une composante, son livre virtuel
    est le livre tenu, bit pour bit.
(b) Le mélange à λ = (1, 0, 0) est la cible de la première composante bit pour bit ; à (0, 1, 0), celle de la seconde.
(c) La garde du nombre de lignes coupe seulement des lignes nouvelles, tient 490 lignes pendant les tranches, ramène
    chaque jambe à son total puis garde le brut, les côtés et le plafond, et rend le bêta et les styles nuls.
(d) Sur deux formations avec dérive des prix, le mélange à 100 % F04 rend exactement la cible de F04 calculée sur le
    livre tenu ; à 1/2 - 1/2, chaque composante voit son propre livre, pas le livre commun.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kit import config as C
from kit import controles as K
from kit import ensemble_livres as E
from kit import f04 as F
from kit import portefeuille as PF

NJ = 800
PP = C.ParamsPortefeuille(neutralite="facteurs", n_long=136, n_short=135, tampon=5.0, taille_risque=True,
                          bande="partielle", bande_valeur=0.5)


def _contexte(rng, seance: int, signal: np.ndarray | None = None) -> dict:
    return {"formation": True, "seance": seance, "date": pd.Timestamp("2019-03-01") + pd.Timedelta(days=seance),
            "fin_info": seance - 1, "signal": rng.normal(0, 1, NJ) if signal is None else signal,
            "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, 4)),
            "me_formation": np.full(NJ, 5e4), "me_eom": np.full(NJ, 5e4), "adv": np.full(NJ, 1e10),
            "vol": rng.uniform(0.01, 0.04, NJ), "groupe": np.zeros(NJ, dtype=np.int8), "cote": np.ones(NJ, dtype=bool),
            "univers": np.ones(NJ, dtype=bool), "secteur": np.zeros(NJ, dtype=np.int16)}


def _livre(rng, n: int, total: float = 0.95) -> np.ndarray:
    w = np.zeros(NJ)
    o = rng.permutation(NJ)[:n]
    w[o[: n // 2]] = rng.uniform(0.5, 1.5, n // 2)
    w[o[n // 2:]] = -rng.uniform(0.5, 1.5, n - n // 2)
    w[w > 0] *= total / w[w > 0].sum()
    w[w < 0] *= total / -w[w < 0].sum()
    return w


def test_repartition_redonne_le_livre():
    rng = np.random.default_rng(1)
    cibles = np.array([_livre(rng, 271), _livre(rng, 271), _livre(rng, 271)])
    lam = np.array([0.5, 0.3, 0.2])
    m = E.melanger(lam, cibles)
    w = m * rng.uniform(0.8, 1.2, NJ)                 # dérive ligne par ligne
    v = E.repartir(w, cibles, m)
    nz = m != 0
    assert np.allclose((lam[:, None] * v).sum(axis=0)[nz], w[nz], rtol=0, atol=1e-15)
    assert (v[:, ~nz] == 0).all()
    # à 100 % d'une composante, son livre virtuel est le livre tenu, bit pour bit
    un = np.array([1.0, 0.0, 0.0])
    m1 = E.melanger(un, cibles)
    w1 = m1 * rng.uniform(0.8, 1.2, NJ)
    assert np.array_equal(E.repartir(w1, cibles, m1)[0], w1)
    assert E.repartir(w1, None, None).shape == (0, NJ)


def test_melange_a_cent_pour_cent_bit_pour_bit():
    rng = np.random.default_rng(2)
    cibles = np.array([_livre(rng, 271), _livre(rng, 271), _livre(rng, 271)])
    assert np.array_equal(E.melanger(np.array([1.0, 0.0, 0.0]), cibles), cibles[0])
    assert np.array_equal(E.melanger(np.array([0.0, 1.0, 0.0]), cibles), cibles[1])
    m = E.melanger(np.array([E.TIERS] * 3), cibles)
    assert np.allclose(m, cibles.mean(axis=0), atol=1e-15)


def test_garde_du_nombre_de_lignes():
    rng = np.random.default_rng(3)
    ctx = _contexte(rng, 10)
    tenu = _livre(rng, 300)
    nouv = np.flatnonzero(tenu == 0)[:250]
    m = tenu.copy()
    m[np.flatnonzero(tenu)[:100]] = 0.0               # 100 lignes sortent
    m[nouv[:125]] = rng.uniform(0.001, 0.004, 125)    # 250 lignes entrent
    m[nouv[125:]] = -rng.uniform(0.001, 0.004, 125)
    A = F.matrice_expositions(ctx)
    tenus = np.flatnonzero(m)
    m[tenus] = PF.ajuster_facteurs(m[tenus], A[:, tenus], np.full(len(tenus), 0.05), float(np.abs(m).sum()))
    union = int(((m != 0) | (tenu != 0)).sum())
    assert union == 550
    out, coupees = E.garder_lignes(m, tenu, ctx, 1e9, PP)
    assert coupees == 60
    assert int(((out != 0) | (tenu != 0)).sum()) == E.GARDE_LIGNES
    retirees = (m != 0) & (out == 0)
    assert int(retirees.sum()) == 60 and (tenu[retirees] == 0).all()
    # les coupées sont les plus petites des nouvelles
    nouvelles = (m != 0) & (tenu == 0)
    assert np.abs(m[retirees]).max() <= np.abs(m[nouvelles & ~retirees]).min()
    garde = out != 0
    assert (np.sign(out[garde]) == np.sign(m[garde])).all()
    # jambes ramenées à leur total avant la correction, puis brut gardé par f04.equilibrer
    assert np.isclose(np.abs(out).sum(), np.abs(m).sum(), atol=1e-6)
    assert abs(out[out > 0].sum() - m[m > 0].sum()) < 0.01 and abs(out[out < 0].sum() - m[m < 0].sum()) < 0.01
    assert np.abs(A @ out).max() < 1e-3 and np.abs(out).max() <= C.MANDAT.poids_max + 1e-12
    # sous la limite, rien ne change ; sans ligne nouvelle à couper, refus
    pareil, z = E.garder_lignes(tenu, tenu, ctx, 1e9, PP)
    assert z == 0 and pareil is tenu
    gros = _livre(rng, 520)
    try:
        E.garder_lignes(gros, gros, ctx, 1e9, PP)
        assert False, "garde impossible non refusée"
    except K.Violation:
        pass


def test_melange_suit_les_livres_virtuels():
    rng = np.random.default_rng(4)
    c1a, c1b = _contexte(rng, 10), None
    c1b = {**c1a, "signal": rng.normal(0, 1, NJ)}
    c2a = _contexte(rng, 40)
    c2b = {**c2a, "signal": rng.normal(0, 1, NJ)}
    ctxs = {"F04": {10: c1a, 40: c2a}, "f-132": {10: c1b, 40: c2b}}
    nav = 1e9
    # 100 % F04 : la cible mélangée est celle de F04 calculée sur le livre tenu, bit pour bit
    mel = E.Melange({"F04": 1.0, "f-132": 0.0}, ctxs)
    m1, _ = mel.cibler(c1a, np.zeros(NJ), nav, PP)
    ref1, _ = PF.cibles(c1a, np.zeros(NJ), nav, PP)
    assert np.array_equal(m1, ref1)
    w = m1 * rng.uniform(0.9, 1.1, NJ)
    m2, _ = mel.cibler(c2a, w, nav, PP)
    ref2, _ = PF.cibles(c2a, w, nav, PP)
    assert np.array_equal(m2, ref2)
    # 1/2 - 1/2 : chaque composante calcule sa cible sur sa part du livre, pas sur le livre commun
    mel = E.Melange({"F04": 0.5, "f-132": 0.5}, ctxs)
    m1, _ = mel.cibler(c1a, np.zeros(NJ), nav, PP)
    ca, _ = PF.cibles(c1a, np.zeros(NJ), nav, PP)
    cb, _ = PF.cibles(c1b, np.zeros(NJ), nav, PP)
    assert np.allclose(m1, 0.5 * ca + 0.5 * cb, atol=1e-15)
    w = m1.copy()                                      # cycle terminé, sans dérive
    m2, _ = mel.cibler(c2a, w, nav, PP)
    va, vb = E.repartir(w, np.array([ca, cb]), m1)
    assert np.allclose(va, ca, atol=1e-12) and np.allclose(vb, cb, atol=1e-12)
    ra, _ = PF.cibles(c2a, va, nav, PP)
    rb, _ = PF.cibles(c2b, vb, nav, PP)
    assert np.allclose(m2, 0.5 * ra + 0.5 * rb, atol=1e-12)
    commun, _ = PF.cibles(c2a, w, nav, PP)
    assert not np.allclose(ra, commun, atol=1e-6)     # le livre commun donnerait une autre cible
    assert mel.journal[-1][1] == int((m2 != 0).sum())
