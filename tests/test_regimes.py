"""Régimes de marché : point dans le temps du régime de Markov et du momentum des facteurs, règle de choix."""
import numpy as np
import pandas as pd

from kit import regimes as RG


def rendements_synthetiques(n=900, graine=3):
    """Rendements en pour cent avec deux états persistants (calme 0,6 %, agité 2,5 %)."""
    rng = np.random.default_rng(graine)
    etat, r = 0, []
    for _ in range(n):
        if rng.random() < (0.02 if etat == 0 else 0.05):
            etat = 1 - etat
        r.append(rng.normal(0.05, 0.6) if etat == 0 else rng.normal(-0.1, 2.5))
    return pd.Series(r, index=pd.bdate_range("2015-01-05", periods=n))


def facteurs_synthetiques(debut="2017-01-03", n=700, graine=5):
    rng = np.random.default_rng(graine)
    idx = pd.bdate_range(debut, periods=n)
    return pd.DataFrame({"Growth": rng.normal(0.0004, 0.004, n), "Quality": rng.normal(-0.0003, 0.003, n)}, index=idx)


def test_regime_inchange_sans_donnees_futures():
    r = rendements_synthetiques()
    d = r.index[700]
    a = RG.etat_markov(r, d)
    assert not a["echec_markov"] and a["n_markov"] == 700
    assert a["fin_fenetre"] == r.index[699]
    for x in (r[r.index < d], RG.perturber(r, d)):
        b = RG.etat_markov(x, d)
        assert b["p_agite"] == a["p_agite"] and b["agite"] == a["agite"]
    # la séance de la formation elle-même n'est pas lue
    r2 = r.copy()
    r2.loc[d] = 50.0
    assert RG.etat_markov(r2, d)["p_agite"] == a["p_agite"]


def test_regime_reconnait_l_etat_agite():
    r = rendements_synthetiques()
    r.iloc[680:700] = np.random.default_rng(1).normal(0, 4.0, 20)
    a = RG.etat_markov(r, r.index[700])
    assert a["vol_agite"] > a["vol_calme"] and a["agite"] and a["p_agite"] > 0.5


def test_momentum_douze_mois_civils_et_coupure():
    fac = facteurs_synthetiques()
    d = pd.Timestamp("2018-01-02")
    m = RG.momentum_facteurs(fac, d)
    fen = fac[(fac.index >= "2017-01-01") & (fac.index < d)]
    assert m["n_momentum"] == len(fen) >= RG.MIN_SEANCES_MOMENTUM
    assert np.isclose(m["growth_12m"], (1 + fen["Growth"]).prod() - 1)
    assert m["mom_f080"] == bool(m["growth_12m"] > 0 and m["quality_12m"] < 0)
    for x in (fac[fac.index < d], RG.perturber(fac, d)):
        mx = RG.momentum_facteurs(x, d)
        assert mx["growth_12m"] == m["growth_12m"] and mx["quality_12m"] == m["quality_12m"]
    # moins de 240 séances : pas de décision, F03
    tot = RG.momentum_facteurs(fac, pd.Timestamp("2017-12-01"))
    assert not tot["mom_f080"] and np.isnan(tot["growth_12m"])


def test_construction_selon_le_regime():
    dates = pd.DatetimeIndex(["2019-01-02", "2019-02-01", "2019-03-01"])
    prep = {"dates": dates, "formations": {0: {"nom": "f03"}, 1: {"nom": "f03"}, 2: {"nom": "f03"}}}
    f080 = {0: {"nom": "f080"}, 1: {"nom": "f080"}, 2: {"nom": "f080"}}
    sig = pd.DataFrame({"agite": [True, False, False], "echec_markov": [False, False, True],
                        "mom_f080": [False, True, False]}, index=dates)
    pp = RG.O.params_f03()
    f91 = RG.formations_ligne(prep, f080, sig, "f-091_agite_f080", pp)["formations"]
    assert [f91[i]["nom"] for i in range(3)] == ["f080", "f03", "f03"]
    f92 = RG.formations_ligne(prep, f080, sig, "f-092_mom_facteurs", pp)["formations"]
    assert [f92[i]["nom"] for i in range(3)] == ["f03", "f080", "f03"]
    f90 = RG.formations_ligne(prep, f080, sig, "f-090_moitie", pp)["formations"]
    assert f90[0]["cibles"].keywords == {"brut_cible": pp.brut_cible / 2} and "cibles" not in f90[1]
    f93 = RG.formations_ligne(prep, f080, sig, "f-093_asym_calme", pp)["formations"]
    # calme : livre asymétrique ; agité ou échec de l'estimation : F03
    assert "cibles" not in f93[0] and "cibles" not in f93[2]
    assert f93[1]["cibles"].keywords == {"n_long": 100, "n_short": 250}
    assert RG.formations_ligne(prep, f080, sig, "F03", pp) is prep


def test_regle_de_choix():
    base = {"refuse": "", "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 300.0}
    t = pd.DataFrame([
        {"ligne": "F03", **base, "IR_net": -1.35, "t_difference_F03": np.nan},
        {"ligne": "f-090_moitie", **base, "IR_net": -1.10, "t_difference_F03": 1.4},       # t trop faible
        {"ligne": "f-091_agite_f080", **base, "IR_net": -1.20, "t_difference_F03": 1.6},   # éligible
        {"ligne": "f-092_mom_facteurs", **base, "IR_net": -1.00, "t_difference_F03": 2.0,
         "beta_mensuel": -0.12},                                                           # bêta mensuel
        {"ligne": "f-093_asym_calme", **base, "IR_net": -1.30, "t_difference_F03": 1.8},   # marge 0,05 < 0,10
    ])
    ch = RG.choisir(t)
    assert ch["ligne"] == "f-091_agite_f080" and ch["eligibles"] == ["f-091_agite_f080"]
    t.loc[t["ligne"] == "f-091_agite_f080", "refuse"] = "5 % dépassé"
    assert RG.choisir(t)["ligne"] == "F03"
