"""F04, tranches équilibrées de f-110 (règle du 24/10, 23:19) : équilibre des tranches sur données synthétiques.

(a) La correction annule le bêta et les styles, garde les côtés, le brut des lignes libres et les lignes fixes.
(b) Un livre de départ exposé et une cible neutre : f-051 garde une partie de l'exposition dans ses livres
    intermédiaires, f-110 reste dans la tolérance à chaque tranche, fait le même pas que f-051 sur chaque ligne
    avant correction et atteint la cible à la dernière tranche.
(c) Une exposition que seules des lignes gelées portent ne se corrige pas : la tranche est refusée.
(d) Dans le moteur, avec des prix qui dérivent entre les tranches, aucune tranche de f-110 ne sort de la tolérance.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import controles as K
from kit import f04 as F
from kit import lot_construction as LC
from kit import moteur_rythmes as MR
from kit import portefeuille as PF
from kit import rythmes as RY

NJ = 300
PP = C.ParamsPortefeuille(neutralite="facteurs")


def _contexte(rng, formation: bool, seance: int) -> dict:
    return {"formation": formation, "seance": seance, "date": pd.Timestamp("2019-03-01") + pd.Timedelta(days=seance),
            "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, 4)),
            "me_formation": np.full(NJ, 5e4), "me_eom": np.full(NJ, 5e4), "adv": np.full(NJ, 1e10),
            "vol": np.full(NJ, 0.02), "groupe": np.zeros(NJ, dtype=np.int8)}


def _cible_neutre(ctx, rng, decalage: int = 0) -> np.ndarray:
    """135 longs et 135 shorts tirés au hasard, rendus neutres par la correction de F03 (portefeuille.ajuster_facteurs)."""
    o = rng.permutation(NJ)
    c = np.zeros(NJ)
    c[o[:135]] = 0.95 / 135
    c[o[135:270]] = -0.95 / 135
    tenus = np.flatnonzero(c)
    A = F.matrice_expositions(ctx)[:, tenus]
    c[tenus] = PF.ajuster_facteurs(c[tenus], A, np.full(len(tenus), 0.05), float(np.abs(c).sum()))
    return c


def _expo(w, ctx) -> float:
    e = K.expositions_livre(w, ctx)
    return max(abs(v) for k, v in e.items() if k != "net")


def test_correction_annule_les_expositions():
    rng = np.random.default_rng(1)
    ctx = _contexte(rng, True, 0)
    A = F.matrice_expositions(ctx)
    w = np.where(rng.random(NJ) < 0.5, 1, -1) * rng.uniform(0.002, 0.01, NJ)
    w[:20] = 0.0
    fixes = np.zeros(NJ, dtype=bool)
    fixes[20:30] = True
    assert np.abs(A @ w).max() > 0.1
    x = F.equilibrer(w, fixes, A, np.full(NJ, 0.05))
    assert np.abs(A @ x).max() < 1e-3
    assert np.array_equal(x[fixes], w[fixes]) and (x[:20] == 0).all()
    libres = (w != 0) & ~fixes
    assert (np.sign(x[libres]) == np.sign(w[libres])).all()
    assert np.isclose(np.abs(x[libres]).sum(), np.abs(w[libres]).sum(), atol=1e-6)
    assert (np.abs(x[libres]) >= 0.25 * np.abs(w[libres]) - 1e-12).all() and (np.abs(x) <= 0.05 + 1e-12).all()


def test_tranches_equilibrees_dans_la_tolerance():
    rng = np.random.default_rng(2)
    ctx_f = _contexte(rng, True, 10)
    w0 = _cible_neutre(ctx_f, np.random.default_rng(3))
    w0[w0 > 0] *= 1.2                                       # livre de départ exposé : jambe longue gonflée
    w0[w0 < 0] *= 0.8
    cible = _cible_neutre(ctx_f, np.random.default_rng(4))
    assert _expo(w0, ctx_f) > 0.15 and _expo(cible, ctx_f) < 0.01
    cibler = lambda ctx, w, nav, pp: (cible.copy(), {})
    ancien, nouveau = LC.Etale(3, cibler), F.EtaleEquilibre(3, cibler)
    wa, wb = w0.copy(), w0.copy()
    for k in (1, 2, 3):
        ctx = ctx_f if k == 1 else {**ctx_f, "formation": False, "seance": 10 + k - 1}
        avant = wb.copy()
        pas, _ = F.pas_de_tranche(avant, cible, 3, k, ctx)
        # même fraction de chaque ordre, long ou court, avant la correction
        assert np.allclose(pas - avant, (cible - avant) / (3 - k + 1))
        wa, _ = ancien.regle(ctx, wa, 1e9, PP)
        if k == 1:
            assert np.allclose(wa, pas)                     # le pas de f-110 est celui de f-051
        wb, info = nouveau.regle(ctx, wb, 1e9, PP)
        assert info["execution"] and _expo(wb, ctx_f) <= C.TOLERANCE_NEUTRALITE + 1e-9
        if k < 3:
            assert _expo(wa, ctx_f) > C.TOLERANCE_NEUTRALITE   # f-051 garde l'exposition du livre de départ
            assert (np.sign(wb[pas != 0]) == np.sign(pas[pas != 0])).all()
    assert np.allclose(wb, cible) and np.allclose(wa, cible)
    assert [k for _, k, _ in nouveau.tranches] == [1, 2, 3]
    assert max(e for _, k, e in nouveau.tranches if k < 3) <= C.TOLERANCE_NEUTRALITE


def test_tranche_refusee_hors_tolerance():
    rng = np.random.default_rng(5)
    ctx_f = _contexte(rng, True, 0)
    ctx_f["styles"][:] = 0.0
    ctx_f["beta_ex_ante"][:] = 0.0
    gele = np.arange(10)
    ctx_f["beta_ex_ante"][gele] = 1.0                        # seules les lignes gelées portent du bêta
    ctx_f["me_formation"][gele] = 100.0                      # sous le plancher de 500 M$ : gelées
    w0 = np.zeros(NJ)
    w0[gele] = -0.02
    w0[10:200] = 0.005
    cible = np.zeros(NJ)
    cible[gele] = -0.01
    cible[10:200] = 0.004
    r = F.EtaleEquilibre(3, lambda ctx, w, nav, pp: (cible.copy(), {}))
    r.cible, r.k, r.ctx_f = cible, 1, ctx_f
    with pytest.raises(K.Violation):
        r.regle({**ctx_f, "formation": False, "seance": 1}, w0, 1e9, PP)


def test_moteur_tranches_equilibrees_avec_derive():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2019-01-02", periods=70)
    R = rng.normal(0.0003, 0.02, size=(len(dates), NJ)).astype(np.float32)
    per = dates.to_period("M")
    premieres = [0] + [int(i) for i in np.flatnonzero(per[1:] != per[:-1]) + 1]
    formations = {}
    for f in premieres:
        c = _contexte(np.random.default_rng(100 + f), True, f)
        c.update({"signal": rng.normal(size=NJ), "cote": np.ones(NJ, dtype=bool), "fin_info": f - 1, "date": dates[f]})
        formations[f] = c
    bm = pd.DataFrame({"rf": 0.0001, "bench": 0.0002, "spx": rng.normal(0, 0.01, len(dates))}, index=dates)
    prep = {"dates": dates, "R": R, "derniere": np.full(NJ, len(dates) - 1), "bm": bm, "debut": str(dates[0].date()),
            "sortie": np.full(NJ, np.nan), "formations": formations}
    cibles = {f: _cible_neutre(formations[f], np.random.default_rng(200 + f)) for f in premieres}
    obj = F.EtaleEquilibre(3, lambda ctx, w, nav, pp: (cibles[ctx["seance"]].copy(), {}))
    mensuel = LC.formations_periode(prep)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    seances = LC.seances_tranches(mensuel, 3, len(dates) - 1)
    res = MR.simuler(prep, [{"part": 1.0, "calendrier": RY.Calendrier(seances, leger), "regle": obj.regle}],
                     replace(PP, n_long=135, n_short=135), C.ParamsCouts(), fin=str(dates[-1].date()),
                     rendement_total=False)
    assert len(obj.tranches) == 3 * len(premieres)
    assert max(e for _, _, e in obj.tranches) <= C.TOLERANCE_NEUTRALITE + 1e-9
    assert len(res["formations"]) == 3 * len(premieres)
