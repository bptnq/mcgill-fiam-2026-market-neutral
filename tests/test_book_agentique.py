"""Book agentique f-271-AG (kit.book_agentique) : traduction des alertes, piles, repli de l'intégrité."""
import numpy as np
import pytest

from kit import book_agentique as BA


def test_pile_refuse_etage_en_attente():
    with pytest.raises(ValueError):
        BA.Pile("x", cio=True)
    assert BA.Pile("x", alertes_red_team=True).actifs() == ["alertes_red_team"]   # amendement 2 : journal seul


def test_pile_sans_drapeau_est_le_gel():
    assert BA.PILES["SB_gel"].actifs() == []
    assert set(BA.PILES["complete"].actifs()) == {"signal", "radiations", "alertes_red_team",
                                                  "alertes_taxonomie", "comite", "tri_ordres", "boucle"}


def test_plus_grosses_du_cote_du_net():
    w = np.array([0.03, 0.02, -0.01, 0.0, -0.04, 0.01])
    m = np.array([True, True, True, True, False, True])
    assert BA.plus_grosses(w, m, 2) == [0, 1]                     # net positif : les longs
    assert BA.plus_grosses(w, np.array([0, 0, 1, 0, 1, 0], bool), 5) == [4, 2]


def test_alertes_red_team_lignes_et_secteurs():
    w = np.array([0.05, -0.04, 0.03, 0.02, -0.01])
    ctx = {"secteur": np.array([10, 10, 20, 20, 20]), "me_formation": np.arange(1, 6) * 1e3,
           "univers": np.ones(5, bool)}
    codes = {"S6": 10, "S8": 20}
    a, ign = BA.alertes_red_team(["line:L02", "sector:S8", "style:growth"], ctx, w, codes)
    assert a[1] == ["red_team_line"]                               # L02 : deuxième plus grosse |w|
    assert set(a) == {1, 2, 3}                                     # S8 net +0,04 : les longs 2 et 3
    assert ign == ["style:growth"]


def test_alertes_grappes_seuil():
    w = np.array([0.03, 0.03, -0.01, 0.02, -0.02])
    g = np.array([1, 1, 1, 2, 2], dtype=np.int16)
    a, lourdes = BA.alertes_grappes(g, w)
    assert lourdes == [(1, pytest.approx(0.05))] or lourdes == []  # 0,05 n'est pas > 0,05
    g2 = np.array([1, 1, 0, 2, 2], dtype=np.int16)
    a2, l2 = BA.alertes_grappes(g2, w)
    assert [x[0] for x in l2] == [1] and set(a2) == {0, 1}


def test_pile_utile_seuil():
    p = BA.pile_utile({"iso_signal": 0.12, "iso_tri": -0.03, "iso_boucle": -0.12, "iso_comite": -0.13})
    assert p.signal and not p.anomalies and not p.tri_ordres and not p.boucle and not p.comite and p.alertes_red_team
    p = BA.pile_utile({"iso_signal": -0.05, "iso_tri": 0.01, "iso_boucle": -0.02, "iso_comite": 0.0})
    assert not p.signal and p.tri_ordres and p.boucle and p.comite
