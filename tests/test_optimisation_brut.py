"""Optimisation à brut imposé de 190 % (règle du 24/10, 14:24) : égalité du brut, bêta de 60 mois nul, volatilité
historique sans séance après la formation."""
import numpy as np

from kit import config as C
from kit import controles as K
from kit import optimisation as O
from kit import optimisation_brut as OB

from test_optimisation_poids import N, ctx_synthetique, params, probleme, rendements


def preparer():
    ctx, R = ctx_synthetique(), rendements()
    rm, d = probleme(ctx, R)
    rm["lambda"] = O.calibrer_lambda(d)
    ctx["risque"] = rm
    return ctx, R


def test_brut_tenu_quand_les_frais_voudraient_reduire_le_livre():
    ctx, _ = preparer()
    pc = C.ParamsCouts()
    w0, _ = O.cibles_optimisees(ctx, np.zeros(N), 1e9, params(), kappa=0.0, vol_max=None, pc=pc)
    tenu = 0.5 * w0                                           # livre tenu à 95 % de brut
    libre, _ = O.cibles_optimisees(ctx, tenu, 1e9, params(), kappa=8.0, vol_max=None, pc=pc)
    impose, info = OB.cibles_brut190(ctx, tenu, 1e9, params(), kappa=8.0, b60=None, pc=pc)
    assert np.abs(libre).sum() < O.BRUT - 0.05                # avec un plafond, les frais gardent un livre plus petit
    assert info["passe"] == 1 and abs(np.abs(impose).sum() - O.BRUT) < 1e-3
    K.verifier_livre(impose, ctx["me_formation"], "2020-01-02")
    K.verifier_neutralite(impose, ctx, "facteurs", "2020-01-02")


def test_beta_60_mois_du_livre_nul():
    ctx, _ = preparer()
    b60 = np.random.default_rng(5).uniform(0.3, 1.8, N)
    w, info = OB.cibles_brut190(ctx, np.zeros(N), 1e9, params(), kappa=2.0, b60=b60, pc=C.ParamsCouts())
    sans, _ = OB.cibles_brut190(ctx, np.zeros(N), 1e9, params(), kappa=2.0, b60=None, pc=C.ParamsCouts())
    assert info["passe"] == 1 and abs(w @ b60) < 1e-3 < abs(sans @ b60)
    assert abs(np.abs(w).sum() - O.BRUT) < 1e-3 and abs(w @ np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)) < 1e-3


def test_vol_historique_sans_futur():
    _, R = preparer()
    w = np.zeros(N)
    w[:10], w[10:20] = 0.05, -0.05
    f = 280
    R2 = R.copy()
    R2[f + 1:] = 0.5
    assert OB.vol_historique(w, R, f) == OB.vol_historique(w, R2, f)
    # dix longs et dix shorts indépendants à 2 % par séance : 0,05 x 0,02 x √20 x √252
    assert 0.6 < OB.vol_historique(w, R, f) / (0.05 * 0.02 * np.sqrt(20 * 252)) < 1.4


def test_noms_des_lignes():
    assert list(OB.LIGNES) == ["f-015_mv190_k1", "f-015_mv190_k2", "f-015_mv190_k4", "f-015_mv190_k8",
                               "f-016_mv190_b60_k1", "f-016_mv190_b60_k2", "f-016_mv190_b60_k4",
                               "f-016_mv190_b60_k8"]
