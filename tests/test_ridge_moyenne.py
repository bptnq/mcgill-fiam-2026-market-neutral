"""Calendrier et prévisions point dans le temps de la moyenne Ridge."""
import numpy as np

from kit import ridge_moyenne as RM
from kit import variantes_ridge as VR


def test_calendrier_et_moyenne():
    """Chaque choix précède l'année prédite et la moyenne garde les unités."""
    for annee in range(2017, 2027):
        fin, dv, fv = RM.calendrier(annee)
        assert fin < dv <= fv < VR.m(f"{annee}-01")
        assert RM.entrainement_grille(annee) < VR.m(f"{annee}-01")
    Z = np.array([[1.0, 2.0], [2.0, 3.0]])
    mods = [{"mu": np.zeros(2), "sd": np.ones(2), "b": np.array([1.0, 0.0]), "ym": 0.0},
            {"mu": np.zeros(2), "sd": np.ones(2), "b": np.array([0.0, 1.0]), "ym": 0.0}]
    assert np.array_equal(RM.moyenne_previsions(Z, np.arange(2), mods), np.array([1.5, 2.5]))


def test_cibles_futures_ne_modifient_pas_prevision():
    """Perturber les cibles de 2019-2020 ne change pas une estimation disponible en 2019."""
    mois = np.arange(VR.m("2015-02"), VR.m("2021-01"), dtype="datetime64[M]")
    mc = np.repeat(mois, 4)
    rng = np.random.default_rng(130)
    Z = rng.normal(size=(len(mc), 3))
    y = Z @ np.array([0.01, -0.02, 0.03]) + rng.normal(scale=0.01, size=len(mc))
    y2 = y.copy()
    y2[mc >= VR.m("2019-01")] += 10.0
    S1 = VR.Sommes(Z, y, np.ones(len(y)), mc)
    S2 = VR.Sommes(Z, y2, np.ones(len(y)), mc)
    idx = np.arange(8)
    for fenetre in (None, 10, 5):
        p1 = VR.prevoir(Z, idx, RM.apprendre(S1, 2019, fenetre))
        p2 = VR.prevoir(Z, idx, RM.apprendre(S2, 2019, fenetre))
        assert np.allclose(p1, p2, atol=1e-12)
    fin = RM.entrainement_grille(2019)
    p1 = VR.prevoir(Z, idx, RM.modele_grille(S1.total(VR.DEBUT_TRAIN, fin)))
    p2 = VR.prevoir(Z, idx, RM.modele_grille(S2.total(VR.DEBUT_TRAIN, fin)))
    assert np.allclose(p1, p2, atol=1e-12)
