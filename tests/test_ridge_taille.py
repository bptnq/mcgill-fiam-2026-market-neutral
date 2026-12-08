"""Tests de kit.ridge_taille sur données synthétiques : segments, rangs, sommes, calendrier, point dans le temps."""
import numpy as np
import pandas as pd
import pytest

from kit import ridge_taille as RT
from kit import variantes_ridge as VR


def synthetique(n_titres: int = 40, graine: int = 3) -> dict:
    """Panel mensuel de 2015-01 à 2026-08, six rangs dont la taille ; la cible dépend d'une interaction avec la taille."""
    rng = np.random.default_rng(graine)
    eoms = pd.date_range("2015-01-31", "2026-08-31", freq="ME")
    cles = pd.DataFrame({"permno": np.tile(np.arange(n_titres), len(eoms)), "eom": np.repeat(eoms, n_titres)})
    caracs = ["a", "b", "c", "d", "e", RT.TAILLE]
    X = rng.uniform(-1, 1, (len(cles), len(caracs))).astype(np.float32)
    y = 0.01 * X[:, 0] + 0.02 * X[:, 1] * X[:, 5] + rng.normal(0, 0.05, len(cles))
    y[rng.random(len(cles)) < 0.03] = np.nan
    cles["ret_exc_lead1m"] = y
    eom = VR.mois(cles["eom"])
    return {"cles": cles, "X": X, "caracs": caracs, "me": np.exp(7 + 2 * X[:, 5].astype(np.float64)), "eom": eom,
            "mc": eom + np.timedelta64(1, "M"), "y": y.astype(np.float64), "k_taille": caracs.index(RT.TAILLE)}


def test_grande_moitie_mediane_du_mois():
    eom = np.array(["2020-01"] * 4 + ["2020-02"] * 3, dtype="datetime64[M]")
    me = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 1.0])
    assert RT.grande_moitie(me, eom).tolist() == [False, False, True, True, True, True, False]


def test_rang_centre_dans_chaque_groupe():
    s = np.array([3.0, 1.0, 2.0, 10.0, -5.0])
    g = np.array(["x", "x", "x", "y", "y"])
    r = RT.rang_centre(s, g)
    assert r.tolist() == [1.0, -1.0, 0.0, 1.0, -1.0]


def test_sommes_identiques_a_variantes_ridge():
    d = synthetique()
    garder = RT.grande_moitie(d["me"], d["eom"])
    S = RT.sommes(d["X"], d["k_taille"], d["y"], d["mc"], garder)
    i = np.flatnonzero(garder)
    Z = RT.elargir(d["X"], d["k_taille"], np.arange(len(d["y"])))
    y = np.where(garder, d["y"], np.nan)
    R = VR.Sommes(Z, y, np.ones(len(y)), d["mc"])
    a, b = S.total(VR.m("2015-02"), VR.m("2019-12")), R.total(VR.m("2015-02"), VR.m("2019-12"))
    assert len(i) > 0
    for k in ("n", "sy", "syy"):
        assert a[k] == pytest.approx(b[k], rel=1e-9)
    for k in ("sx", "sxy", "sxx"):
        assert np.allclose(a[k], b[k], rtol=1e-6, atol=1e-6)


def test_calendrier_de_f04():
    c = RT.calendrier(2017)
    assert str(c["fin_train"]) == "2016-12" and c["penalite_de"] == 2021
    c = RT.calendrier(2020)
    assert (str(c["fin_train"]), str(c["debut_val"]), str(c["fin_val"])) == ("2018-12", "2019-01", "2020-12")
    c = RT.calendrier(2024)
    assert (str(c["fin_train"]), str(c["debut_val"]), str(c["fin_val"])) == ("2021-12", "2022-01", "2023-12")


@pytest.mark.parametrize("ligne", (RT.KIT,) + RT.VARIANTES)
def test_previsions_insensibles_au_futur(ligne):
    d = synthetique()
    ref = RT.Parties(d, "2020-12")
    brt = RT.Parties(RT.bruiter(d, "2020-12", "2020-11"), "2026-08")
    for periode in RT.VALIDATION:
        a, _ = RT.previsions_parties(ref, periode, ligne)
        b, _ = RT.previsions_parties(brt, periode, ligne)
        assert RT.ecart_previsions(a, b) <= RT.TOL_PIT
    brt21 = RT.Parties(RT.bruiter(d, "2020-12", "2020-12"), "2026-08")
    a, _ = RT.previsions_parties(ref, "test", ligne, (2021,))
    b, _ = RT.previsions_parties(brt21, "test", ligne, (2021,))
    premier = a["eom"].min()
    assert RT.ecart_previsions(a[a["eom"] == premier], b[b["eom"] == premier]) <= RT.TOL_PIT


def test_interactions_ne_lisent_que_l_entrainement():
    d = synthetique()
    ref = RT.Parties(d, "2026-08")
    brt = RT.Parties(RT.bruiter(d, "2016-12", "2026-08"), "2026-08")
    for p in (ref, brt):
        p.modeles[("tous", RT.KIT, 2021)] = {"alpha": 5.0}
    assert RT.importance(ref, 2017) == RT.importance(brt, 2017)
    assert d["k_taille"] not in RT.importance(ref, 2017)


def test_f201_rangs_par_segment_et_f202_interactions():
    d = synthetique()
    parts = RT.Parties(d, "2020-12")
    p, _ = RT.previsions_parties(parts, "v1920", RT.VARIANTES[1])
    for _, g in p.groupby(["eom", "grande_moitie"]):
        assert g["ridge"].max() == pytest.approx(1.0) and g["ridge"].min() == pytest.approx(-1.0)
    _, j = RT.previsions_parties(parts, "v1920", RT.VARIANTES[2])
    assert all(RT.TAILLE not in x["interactions"] and len(x["interactions"]) == 5 for x in j)


def test_choisir_applique_les_cinq_portes():
    base = {"t_diff": 2.0, "beta_quotidien": 0.0, "beta_mensuel": 0.05, "rotation_9.3_%/an": 300.0,
            "frais_%VL/an": 1.5, "IR_cash_net": 0.0, "note": ""}
    reg = pd.DataFrame([
        {"ligne": RT.F04, "IR_net": -1.0, **base},
        {"ligne": RT.VARIANTES[0], "IR_net": -0.8, **base},
        {"ligne": RT.VARIANTES[1], "IR_net": -0.5, **{**base, "t_diff": 1.4}},
        {"ligne": RT.VARIANTES[2], "IR_net": -0.85, **{**base, "beta_mensuel": 0.11}},
    ])
    ch = RT.choisir(reg)
    assert ch["ligne"] == RT.VARIANTES[0]
    reg.loc[1, "IR_net"] = -0.95
    assert RT.choisir(reg)["ligne"] == RT.F04
