"""Contrôles synthétiques des réglages de f-271."""
import numpy as np
import pandas as pd
import pytest

from kit import controles as K
from kit import f271_reglages as F
from kit import skfolio_f132 as SK


def test_fenetre_504_point_dans_le_temps():
    R = np.random.default_rng(7).normal(0, .01, (700, 8))
    Rb = R.copy()
    Rb[600:] = 9
    a, _ = SK.fenetre(R, 599, 600, np.arange(8), n=504)
    b, _ = SK.fenetre(Rb, 599, 600, np.arange(8), n=504)
    assert np.array_equal(a, b)
    assert np.allclose(a[0], R[96] - R[96:600].mean(axis=0), atol=1e-16)
    with pytest.raises(K.Violation):
        SK.fenetre(R, 600, 600, np.arange(8), n=504)


def test_reglages_et_choix():
    assert F.REGLAGES[F.ORIGINE] == (5, .5, 252)
    assert len(F.VARIANTES) == 3
    lignes = []
    for nom, ir, t in ((F.REFERENCE, 0.1, np.nan), (F.ORIGINE, .25, 1.8),
                       ("f-275_bande_tiers", .19, 1.6), ("f-276_tampon3", .25, 1.7),
                       ("f-277_fenetre504", .3, 1.4)):
        lignes.append({"ligne": nom, "IR_net": ir, "t_diff": t, "beta_quotidien": .01,
                       "beta_mensuel": .02, "rotation_9.3_%/an": 200,
                       "frais_%VL/an": 1.5, "note": ""})
    assert F.choisir(pd.DataFrame(lignes))["ligne"] == "f-276_tampon3"
