"""Listes d'estimations, poids, moyenne et point dans le temps des variantes f-260 à f-262."""
import numpy as np
import pandas as pd

from kit import ridge_moyenne as RM
from kit import variantes_ridge as VR
from kit import vintages_f132 as VF

ATTENDU = {  # année prédite -> nombre d'estimations, règle du 25/10 « 06:52 »
    "f-132_controle": {2017: 1, 2018: 2, 2019: 3, 2020: 3, 2021: 3, 2026: 3},
    "f-260_deux": {2017: 1, 2018: 2, 2019: 2, 2020: 2, 2021: 2, 2026: 2},
    "f-261_cinq": {2017: 1, 2018: 2, 2019: 3, 2020: 4, 2021: 5, 2026: 5},
    "f-262_ponderee": {2017: 1, 2018: 2, 2019: 3, 2020: 3, 2021: 3, 2026: 3},
}


def test_listes_et_poids():
    """Nombre d'estimations par année, renormalisation de f-262 quand il en manque."""
    for ligne, par_annee in ATTENDU.items():
        for annee, n in par_annee.items():
            ans, poids = VF.estimations(ligne, annee)
            assert len(ans) == n and ans == sorted(ans) and ans[-1] == annee and ans[0] >= VF.PREMIERE
            if ligne != "f-262_ponderee":
                assert poids is None
    assert VF.estimations("f-262_ponderee", 2017)[1].tolist() == [1.0]
    assert np.allclose(VF.estimations("f-262_ponderee", 2018)[1], [2 / 5, 3 / 5])
    assert np.allclose(VF.estimations("f-262_ponderee", 2019)[1], [1 / 6, 1 / 3, 1 / 2])
    assert np.allclose(VF.estimations("f-262_ponderee", 2026)[1], [1 / 6, 1 / 3, 1 / 2])
    assert VF.estimations("f-132_controle", 2021)[0] == [2019, 2020, 2021]
    assert VF.estimations("f-261_cinq", 2023)[0] == [2019, 2020, 2021, 2022, 2023]


def test_calendrier_avant_l_annee_predite():
    """Chaque estimation moyennée a fini de lire ses cibles avant le premier mois cible prédit."""
    for ligne in VF.CALCULEES:
        for annee in range(2017, 2027):
            ans, _ = VF.estimations(ligne, annee)
            assert VF.fin_cibles_utilisees(ans) < VR.m(f"{annee}-01")


def test_moyenne_equiponderee_comme_ridge_moyenne():
    """La liste de f-132 redonne bit pour bit la moyenne de ridge_moyenne ; f-262 pondère."""
    rng = np.random.default_rng(132)
    Z = rng.normal(size=(50, 4))
    mods = [{"mu": rng.normal(size=4), "sd": rng.uniform(0.5, 2, 4), "b": rng.normal(size=4), "ym": rng.normal()}
            for _ in range(3)]
    idx = np.arange(50)
    prevs = [VR.prevoir(Z, idx, m) for m in mods]
    assert np.array_equal(VF.combiner(prevs, None), RM.moyenne_previsions(Z, idx, mods))
    w = np.array([1 / 6, 1 / 3, 1 / 2])
    assert np.allclose(VF.combiner(prevs, w), w[0] * prevs[0] + w[1] * prevs[1] + w[2] * prevs[2])


def panel_synthetique(n: int = 30, p: int = 3, graine: int = 260):
    """Panel mensuel synthétique de 2015-01 à 2022-11 (cibles de 2015-02 à 2022-12)."""
    rng = np.random.default_rng(graine)
    eoms = pd.date_range("2015-01-31", "2022-11-30", freq="ME")
    cles = pd.DataFrame({"permno": np.tile(np.arange(n), len(eoms)), "eom": np.repeat(eoms, n)})
    Z = rng.uniform(-1, 1, size=(len(cles), p)).astype(np.float32)
    cles["ret_exc_lead1m"] = Z.astype(np.float64) @ rng.normal(scale=0.01, size=p) + rng.normal(scale=0.05,
                                                                                                 size=len(cles))
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    return cles, Z, mc


def test_cibles_futures_ne_changent_pas_les_previsions():
    """Remplacer les cibles postérieures à 2020-12 par du bruit ne change aucune prévision de 2017-2020."""
    cles, Z, mc = panel_synthetique()
    S = VF.sommes(cles, Z, mc, masque="2020-12")
    S_b = VF.sommes(cles, Z, mc, bruit_des="2021-01")
    for periode in VF.VALIDATION:
        a, _ = VF.predire(periode, cles, Z, mc, S)
        b, _ = VF.predire(periode, cles, Z, mc, S_b)
        for ligne in VF.CALCULEES:
            assert VF.ecart_previsions(a[ligne], b[ligne]) == 0.0
            assert len(a[ligne]) == 30 * 24
    # une variante qui moyenne plus d'estimations change bien la prévision
    a, _ = VF.predire("v1920", cles, Z, mc, S)
    assert VF.ecart_previsions(a["f-261_cinq"], a["f-132_controle"]) > 0
    assert VF.ecart_previsions(a["f-261_cinq"].iloc[:30 * 12], a["f-132_controle"].iloc[:30 * 12]) == 0.0
