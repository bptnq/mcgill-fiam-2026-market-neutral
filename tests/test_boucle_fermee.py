"""Boucle fermée (kit.boucle_fermee) : plafond par secteur, espace d'action, diagnostic au point dans le temps."""
import pickle

import numpy as np
import pytest

from kit import boucle_fermee as B
from kit import facteurs_f132 as FF


def projeteur(x0):
    """Projection de test : chaque groupe fixé est décalé uniformément jusqu'à sa borne, le reste ne bouge pas."""
    def proj(S, bornes):
        x = x0.copy()
        for s, b in zip(S, bornes):
            i = s > 0
            x[i] += (b - x[i].sum()) / i.sum()
        return x
    return proj


def livre_test(seed=0, n=60):
    rng = np.random.default_rng(seed)
    sect = rng.choice(np.array(B.GICS), size=n)
    x = rng.normal(0, 0.02, size=n)
    for g in (20, 55):                       # deux secteurs nettement hors de ±10 %
        x[sect == g] += 0.18 / max(1, (sect == g).sum()) * (1 if g == 20 else -1)
    return x, sect


def test_plafond_uniforme_identique_a_l_original():
    x, sect = livre_test()
    a, act_a = FF.plafonner_secteurs(x, sect, 0.10, projeteur(x))
    b, act_b = B.plafonner_secteurs(x, sect, B.Plafonds({}), projeteur(x))
    assert np.array_equal(a, b) and act_a == act_b
    assert float(B.Plafonds({})) == 0.10 and B.Plafonds({55: 0.10}).uniforme()


def test_plafond_par_secteur_respecte():
    x, sect = livre_test()
    L = B.Plafonds({55: B.SERRE, 20: B.LARGE})
    y, actifs = B.plafonner_secteurs(x, sect, L, projeteur(x))
    assert B.depassement(y, sect, L) <= 1e-9
    assert abs(y[sect == 55].sum()) == pytest.approx(0.05)
    assert float(L) == B.LARGE and L.de(55) == B.SERRE and L.de(10) == B.DEFAUT


def test_plafonds_se_picklent():
    L = B.Plafonds({55: 0.05, 40: 0.15})
    M = pickle.loads(pickle.dumps(L))
    assert isinstance(M, B.Plafonds) and M.caps == L.caps and float(M) == float(L)


def test_valider_reponse():
    assert B.valider_reponse({"changes": []}) == {}
    assert B.valider_reponse({"changes": [{"sector": "S3", "cap_pct": 15}, {"sector": "s4", "cap_pct": 5},
                                          {"sector": "S1", "cap_pct": 10}]}) == {55: 0.15, 40: 0.05}
    for mauvais in ({"changes": [{"sector": "S12", "cap_pct": 5}]},
                    {"changes": [{"sector": "S3", "cap_pct": 20}]},
                    {"changes": [{"sector": "S3", "cap_pct": 5}, {"sector": "S3", "cap_pct": 15}]},
                    {"changes": [{"sector": f"S{i}", "cap_pct": 5} for i in range(1, 5)]},
                    {"changes": "S3"}, ["S3"]):
        with pytest.raises(ValueError):
            B.valider_reponse(mauvais)


def test_etiquettes_fixes():
    assert sorted(B.ETIQUETTE) == list(B.GICS) and sorted(B.ETIQUETTE.values(), key=lambda s: int(s[1:])) == B.ORDRE
    assert B.ETIQUETTE[B.UTILITIES] == "S3"
    perm = np.random.default_rng(B.GRAINE_ETIQUETTES).permutation(11)
    assert {B.GICS[i]: f"S{k + 1}" for k, i in enumerate(perm)} == B.ETIQUETTE


def test_regle_fixe():
    assert B.regle_fixe({55: -0.002, 40: -0.001, 20: 0.003, 0: -0.01}) == {55: B.SERRE}
    assert B.regle_fixe({55: 0.002, 40: 0.001}) == {}


def test_placebo_meme_frequence():
    dem = [{}, {55: 0.05}, {}, {40: 0.15, 20: 0.05}, {10: 0.05, 15: 0.05, 60: 0.15}]
    p = B.programme_placebo(dem, 0, 1)
    assert [len(x) for x in p] == [len(x) for x in dem]
    assert [sorted(x.values()) for x in p] == [sorted(x.values()) for x in dem]
    assert p == B.programme_placebo(dem, 0, 1) and p != B.programme_placebo(dem, 1, 1)


def test_fenetre_ne_lit_rien_apres_fin_info():
    sect = np.array([55, 55, 40, 40])
    lignes = [(t, np.arange(4), np.array([0.05, -0.05, 0.05, -0.05]), np.full(4, 0.01 * t)) for t in range(100, 110)]
    a = B.fenetre(lignes, 100, 102, 105, sect)
    futur = lignes[:6] + [(t, idx, w, r * 1000) for t, idx, w, r in lignes[6:]]
    b = B.fenetre(futur, 100, 102, 105, sect)
    assert a == b and a["seances"] == 3
    assert a["long"][55] == pytest.approx(0.05 * 0.01 * (103 + 104 + 105))
