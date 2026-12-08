"""Tests de la poche POS sur données synthétiques : sélection, plancher des shorts, comptabilité, bootstrap."""
import numpy as np
import pandas as pd
import pytest

from kit import poche_pos as PP


def _ctx(n, me=1e4):
    return {"me_formation": np.full(n, me), "me_eom": np.full(n, me), "adv": np.full(n, 1e9), "vol": np.full(n, 0.02),
            "groupe": np.zeros(n, dtype=np.int8)}


def test_selection_tiers_et_egalites():
    n = 40
    f1 = np.arange(n, dtype=float)
    f1[:4] = np.nan                      # 36 couverts
    f1[38] = f1[39]                      # égalité en tête, départagée par PERMNO croissant
    perm = np.arange(1000, 1000 + n)
    sel = PP.selection(f1, np.ones(n, dtype=bool), perm)
    assert sel["N"] == 36 and len(sel["p1"]) == 12 and len(sel["longs"]) == 12 and len(sel["courts"]) == 12
    assert sel["longs"][0] == 38 and sel["longs"][1] == 39
    assert set(sel["courts"]) == set(range(4, 16))


def test_quinze_noms_au_dela_de_45():
    f1 = np.random.default_rng(0).normal(size=60)
    sel = PP.selection(f1, np.ones(60, dtype=bool), np.arange(60))
    assert len(sel["p1"]) == 15 and len(sel["longs"]) == 20
    assert set(sel["p1"]) == set(np.argsort(-f1)[:15])


def test_pas_de_poche_sous_12_couverts():
    f1 = np.full(20, np.nan)
    f1[:11] = 1.0
    sel = PP.selection(f1, np.ones(20, dtype=bool), np.arange(20))
    assert len(sel["p1"]) == 0
    w = PP.poids(sel, 20, _ctx(20))
    assert all(np.all(v == 0) for v in w.values())


def test_poids_neutres_et_plancher():
    f1 = np.arange(36, dtype=float)
    sel = PP.selection(f1, np.ones(36, dtype=bool), np.arange(36))
    w = PP.poids(sel, 36, _ctx(36))
    assert abs(w["P2"].sum()) < 1e-12 and abs(np.abs(w["P2"]).sum() - 2.0) < 1e-12
    assert abs(w["P1"].sum() - 1.0) < 1e-12 and abs(w["B"].sum() - 1.0) < 1e-12
    ctx = _ctx(36)
    ctx["me_formation"][0] = 100.0       # un short sous 500 M$
    with pytest.raises(ValueError):
        PP.poids(sel, 36, ctx)


def _prep(R, der, sortie, rf=0.0):
    nT = R.shape[0]
    return {"R": R, "R_total": R, "derniere": np.asarray(der), "sortie": np.asarray(sortie, dtype=float),
            "bm": pd.DataFrame({"rf": np.full(nT, rf)})}


def test_comptabilite_long_short_et_radiation():
    R = np.array([[0.0, 0.0, 0.0], [0.10, -0.05, 0.02], [0.0, 0.0, np.nan], [0.0, 0.0, np.nan]])
    # titre 2 radié après la séance 1 : rendement de sortie -0,5 compté à la séance 2
    p = PP.Poche(_prep(R, [3, 3, 1], [np.nan, np.nan, -0.5]), 100.0, frais=False)
    p.former(np.array([0.5, -1.0, 0.5]), _ctx(3))
    p.seance(1)
    assert p.nav == pytest.approx(100 + 50 * 0.10 + 100 * 0.05 + 50 * 0.02)
    p.seance(2)
    assert p.nav == pytest.approx(111 - 51 * 0.5)
    assert p.h[2] == 0.0


def test_sortie_inconnue_prudente_pour_un_long():
    R = np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]])
    p = PP.Poche(_prep(R, [1, 1], [np.nan, np.nan]), 100.0, frais=False)
    p.former(np.array([0.5, -0.5]), _ctx(2))
    p.seance(1)
    p.seance(2)
    assert p.nav == pytest.approx(100 - 50 * 0.30)


def test_couts_et_emprunt_du_kit():
    R = np.zeros((3, 2))
    p = PP.Poche(_prep(R, [2, 2], [np.nan, np.nan]), 1e8)
    info = p.former(np.array([1.0, -1.0]), _ctx(2))
    assert info["cout"] > 0 and info["rotation"] == pytest.approx(1.0)
    s = p.seance(1)
    assert s["emprunt"] == pytest.approx(1e8 * 0.0025 / 252)


def test_bootstrap_constante():
    lo, hi = PP.bootstrap_moyenne(np.full(30, 0.01))
    assert lo == pytest.approx(0.01) and hi == pytest.approx(0.01)
