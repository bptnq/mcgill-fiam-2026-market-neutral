"""Options neutre_secteur et taille_risque de portefeuille.cibles, sur un univers synthétique."""
from dataclasses import replace

import numpy as np
import pytest

from kit import config as C
from kit import portefeuille as PF


def contexte(n=1200, graine=0):
    """Univers synthétique : 11 secteurs plus des inconnus, gros volumes, capitalisations au-dessus du plancher."""
    g = np.random.default_rng(graine)
    return {
        "signal": g.normal(size=n),
        "me_eom": np.full(n, 5e3), "me_formation": np.full(n, 5e3),
        "adv": np.full(n, 1e9),
        "beta_ex_ante": g.uniform(0.5, 1.5, n),
        "cote": np.ones(n, dtype=bool), "univers": np.ones(n, dtype=bool),
        "styles": g.normal(size=(n, 4)),
        "vol": g.uniform(0.01, 0.05, n),
        "secteur": g.choice([0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], n).astype(np.int16),
    }


@pytest.mark.parametrize("neutralite", ["dollar", "facteurs"])
def test_somme_par_secteur_nulle(neutralite):
    ctx = contexte()
    pp = replace(C.ParamsPortefeuille(), neutralite=neutralite, tampon=1.0, neutre_secteur=True)
    w, info = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    for s in np.unique(ctx["secteur"][w != 0]):
        assert abs(w[ctx["secteur"] == s].sum()) < 1e-9
    assert info["secteurs_d_un_seul_cote"] == 0
    assert set(ctx["secteur"][w > 0]) == set(ctx["secteur"][w < 0])
    assert np.abs(w).sum() == pytest.approx(pp.brut_cible, abs=1e-6)
    assert (np.abs(w) <= C.MANDAT.poids_max + 1e-12).all()


def test_secteur_absent_d_un_cote_est_complete():
    sect = np.array([10, 10, 10, 20, 20, 30, 30, 30], dtype=np.int16)
    s = np.array([3.0, 2.0, -1.0, 1.0, -2.0, 0.5, -0.5, -3.0])
    elig = np.ones(8, dtype=bool)
    longs, shorts = np.array([0, 1, 3]), np.array([4, 6, 7])   # pas de short en 10, pas de long en 30
    l2, s2, seuls = PF.completer_secteurs(longs, shorts, sect, s, elig.copy(), elig.copy())
    assert seuls == 0 and len(l2) == 3 and len(s2) == 3
    assert set(sect[l2]) == set(sect[s2])
    assert 2 in s2                                             # le plus faible du secteur 10 entre en short


def test_taille_au_risque_meme_risque_par_ligne():
    ctx = contexte()
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0, taille_risque=True)
    w, _ = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    for cote in (w > 0, w < 0):
        risque = np.abs(w[cote]) * ctx["vol"][cote]
        assert risque.max() / risque.min() == pytest.approx(1.0, abs=1e-9)
    assert (np.abs(w) <= C.MANDAT.poids_max + 1e-12).all()


def test_taille_au_risque_respecte_le_volume():
    ctx = contexte()
    ctx["adv"][:] = 4e8                                # 0,25 jour de volume = 1e8 $, soit 10 % du fonds
    ctx["adv"][np.argsort(ctx["vol"])[:200]] = 3e7     # les plus calmes : plafond de volume à 0,75 %
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0, taille_risque=True)
    w, _ = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    plafond = np.minimum(C.MANDAT.poids_max, pp.max_jours_adv * ctx["adv"] / 1e9)
    assert (np.abs(w) <= plafond + 1e-12).all()
