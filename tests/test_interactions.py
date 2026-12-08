"""Interactions et horizons : rangs dans la cellule, point dans le temps, départage des perdants peu échangés,
score à un et trois mois, fenêtres des étiquettes à trois mois."""
import numpy as np
import pandas as pd

from kit import interactions as IN


def _donnees(n=40, mois=("2019-01-31", "2019-02-28", "2019-03-31"), graine=0):
    rng = np.random.default_rng(graine)
    chars, quot = [], []
    for k, eom in enumerate(pd.to_datetime(list(mois))):
        chars.append(pd.DataFrame({
            "permno": np.arange(1, n + 1), "eom": eom, "me": rng.lognormal(7, 1, n),
            "dolvol": rng.lognormal(18, 1, n), "ret_1_0": rng.normal(0, 0.08, n),
            "gics": np.where(np.arange(n) % 2 == 0, 45102010, 20101010)}))
        jours = pd.bdate_range(eom.to_period("M").to_timestamp(), eom)
        for j in jours:
            quot.append(pd.DataFrame({"permno": np.arange(1, n + 1), "date": j, "prc": rng.lognormal(3, 0.2, n)}))
    return pd.concat(chars, ignore_index=True), pd.concat(quot, ignore_index=True)


def test_rangs_cellule_centres_et_trous():
    x = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 7.0])
    cell = np.array([0, 0, 0, 0, 1, 2])
    r = IN.rangs_cellule(x, cell)
    assert np.allclose(r[:3], [-1, 0, 1]) and r[3] == 0          # trou : 0
    assert r[4] == 0 and r[5] == 0                              # cellule d'une seule valeur : 0


def test_quintiles_par_mois_seulement():
    me = np.array([1.0, 2, 3, 4, 5, 100, 200, 300, 400, 500])
    eom = np.array([0] * 5 + [1] * 5)
    q = IN.quintiles_mois(me, eom)
    assert (q[:5] == q[5:]).all()                               # chaque mois a ses propres bornes
    me2 = me.copy()
    me2[5:] *= 1000
    assert (IN.quintiles_mois(me2, eom)[:5] == q[:5]).all()


def test_variables_point_dans_le_temps():
    chars, quot = _donnees()
    v = IN.calculer_variables(chars, IN.prix_du_mois(quot))
    fin = pd.Timestamp("2019-01-31")
    a = v[v["eom"] == fin].reset_index(drop=True)
    # coupé à la fin du mois
    b = IN.calculer_variables(chars[chars["eom"] <= fin], IN.prix_du_mois(quot[quot["date"] <= fin]))
    # mois suivants perturbés
    ch2 = IN.perturber_apres(chars, fin, ["me", "dolvol", "ret_1_0"], "eom")
    q2 = IN.perturber_apres(quot, fin, ["prc"], "date")
    c = IN.calculer_variables(ch2, IN.prix_du_mois(q2))
    for x in (b, c):
        x = x[x["eom"] == fin].reset_index(drop=True)
        for col in IN.VARIABLES:
            assert np.allclose(a[col].to_numpy(), x[col].to_numpy(), equal_nan=True), col


def test_stmn_et_perdants_calmes():
    chars, quot = _donnees(n=60)
    v = IN.calculer_variables(chars, IN.prix_du_mois(quot))
    assert np.allclose(v["stmn"], v["r_c"] * v["tau_c"])
    pc = (v["r_c"] < 0) & (v["tau_c"] < 0)
    assert (v["perdant_calme"].astype(bool) == pc).all()
    assert v["r_c"].between(-1, 1).all() and v["tau_c"].between(-1, 1).all()
    # neutre par cellule : la moyenne de r_c dans chaque cellule secteur x quintile du mois est nulle
    m = v.groupby(["eom", "secteur", "cellule_quintile"])["r_c"].mean()
    assert np.allclose(m, 0, atol=1e-12)


def test_reclasser_perdants():
    s = np.array([-5.0, -4, -3, -2, -1, 0, 1, 2, np.nan])
    E = np.array([True] * 8 + [True])
    perdant = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    out = IN.reclasser_perdants(s, E, perdant, m=5)
    # groupe : les 5 plus faibles (-5 à -1) ; perdants -5 et -3 passent derrière, valeurs du groupe gardées
    assert sorted(out[:5]) == sorted(s[:5])
    ordre = np.argsort(out[:5])
    assert list(ordre) == [1, 3, 4, 0, 2]
    assert np.array_equal(out[5:8], s[5:8]) and np.isnan(out[8])
    assert np.array_equal(IN.reclasser_perdants(s, E, np.zeros(9), 5)[:8], s[:8])


def test_score_horizons_affine_redonne_le_classement():
    rng = np.random.default_rng(1)
    eom = pd.to_datetime(["2019-01-31"] * 50 + ["2019-02-28"] * 50)
    p1 = pd.DataFrame({"permno": np.tile(np.arange(50), 2), "eom": eom, "date": eom, "ret_exc_lead1m": 0.0,
                       "mois_cible": eom, "ridge": rng.normal(0, 0.01, 100)})
    p3 = p1[["permno", "eom"]].assign(prev3=3 * p1["ridge"] + 0.02)
    s = IN.score_horizons(p1, p3)
    for _, g in s.groupby("eom"):
        assert (g["ridge"].rank() == g["ridge_kit"].rank()).all()
        assert abs(g["z1"].mean()) < 1e-12 and abs(g["z1"].std(ddof=0) - 1) < 1e-12
    assert np.allclose(s["ridge"], s["z1"])


def test_bornes_trois_mois():
    b = IN.bornes_trois_mois(2021)
    assert b["train"] == (np.datetime64("2015-04", "M"), np.datetime64("2018-12", "M"))
    # validation : premier mois cible 2019-01 (dernier 2019-03) jusqu'au dernier 2020-12
    assert b["val"] == (np.datetime64("2019-03", "M"), np.datetime64("2020-12", "M"))


def test_choisir_regle():
    base = {"beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 300.0, "note": ""}
    reg = pd.DataFrame([
        {"ligne": "F03", "IR_net": -1.35, **base},
        {"ligne": "f-150_stm_ridge", "IR_net": -1.20, "t_diff": 1.6, **base},
        {"ligne": "f-151_perdants_calmes", "IR_net": -1.00, "t_diff": 1.4, **base},
        {"ligne": "f-152_horizons_1_3", "IR_net": -1.10, "t_diff": 2.0, **{**base, "beta_mensuel": 0.12}},
    ])
    ch = IN.choisir(reg)
    assert ch["ligne"] == "f-150_stm_ridge"
    assert not ch["candidats"]["f-151_perdants_calmes"]["eligible"]      # t sous 1,5
    assert not ch["candidats"]["f-152_horizons_1_3"]["eligible"]         # bêta mensuel
