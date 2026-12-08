"""Expositions de neutralité Arcana et coupure point dans le temps."""
import numpy as np
import pandas as pd

from kit import attribution as AT
from kit import neutralite_arcana as N


def test_expositions_formation_sans_donnees_futures():
    dates = pd.bdate_range("2018-12-03", periods=130)
    f = 125
    r = np.tile(np.linspace(-0.02, 0.02, len(dates))[:, None], (1, 24)).astype(float)
    spx = np.linspace(-0.01, 0.01, len(dates))
    eom = pd.Timestamp("2019-04-30")
    ctx = {"styles": np.zeros((24, 4)), "univers": np.ones(24, dtype=bool),
           "secteur": np.array([10] * 12 + [20] * 12), "beta_ex_ante": np.ones(24)}
    prep = {"dates": dates, "permnos": np.arange(24), "R": r,
            "bm": pd.DataFrame({"spx": spx}, index=dates), "formations": {f: ctx}}
    panel = pd.DataFrame({"permno": np.arange(24), "eom": eom,
                          "date": pd.Timestamp("2019-04-30"),
                          "qmj": np.arange(24, dtype=float), "ni_me": np.arange(24, dtype=float)[::-1]})
    # La formation synthétique appartient au mois qui suit eom.
    prep["dates"] = pd.DatetimeIndex(list(dates[:f]) + [pd.Timestamp("2019-05-01")] + list(dates[f + 1:]))
    prep["bm"] = pd.DataFrame({"spx": spx}, index=prep["dates"])
    a = N.enrichir(prep, "f-082", panel)["formations"][f]
    futur = {**prep, "R": r.copy()}
    futur["R"][f + 1:] *= -100
    b = N.enrichir(futur, "f-082", panel)["formations"][f]
    assert np.allclose(a["styles"], b["styles"])
    assert np.allclose(a["beta_ex_ante"], b["beta_ex_ante"], equal_nan=True)
    assert a["styles"].shape == (24, 8)
    assert np.allclose(a["styles"][:, 4:6], AT.scores_style(
        panel[["qmj", "ni_me"]].to_numpy(), ctx["univers"]))


def test_regle_choix_sans_test():
    cols = {"ligne": list(N.LIGNES), "part_factorielle_%": [80, 68, 60, 55],
            "IR_net": [-1.0, -1.05, -1.15, -1.08], "beta_quotidien": [0, 0, 0, 0.12],
            "beta_mensuel": [0, 0, 0, 0], "rotation_9.3_%/an": [250, 300, 300, 300]}
    choix = N.choisir(pd.DataFrame(cols))
    assert choix["ligne"] == "f-080"
    assert choix["meilleure_baisse"] == "f-082"


def test_r2_arcana_identique_aux_moindres_carres(tmp_path, monkeypatch):
    dates = pd.bdate_range("2017-01-03", periods=40)
    x = np.linspace(-0.02, 0.02, len(dates))
    pd.DataFrame({"date": dates, "Market": x}).to_csv(
        tmp_path / "facteurs_quotidiens_arcana_us.csv", index=False)
    monkeypatch.setattr(N, "ARCANA", tmp_path)
    y = 0.001 + 2 * x + np.sin(np.arange(len(x))) * 0.003
    dec = pd.DataFrame({"total_avant_couts": y}, index=dates)
    attendu = 1 - np.var(y - np.polyval(np.polyfit(x, y, 1), x)) / np.var(y)
    assert np.isclose(N.r2_arcana(dec), attendu)
