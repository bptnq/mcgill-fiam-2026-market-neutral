"""Variables de marché reconstruites (kit.historique.marche) et actions point-in-time, sur données synthétiques."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kit.historique import lien as L
from kit.historique import marche as MA


def test_regression_retrouve_les_coefficients_et_l_ivol_de_jkp():
    g = np.random.default_rng(0)
    T, N = 200, 5
    X = g.normal(size=(T, 2))
    b = g.normal(size=(N, 2))
    y = 0.01 + X @ b.T + 0.02 * g.normal(size=(T, N))
    y[:30, 0] = np.nan                                      # un titre avec des trous
    coef, res, n = MA._regression(y, X, 15)
    assert np.allclose(coef[:, 1:], b, atol=0.01)
    assert n[0] == T - 30
    # ivol de JKP : sqrt(SSE / (edf + 1)), edf = n - k - 1
    j = 1
    Z = np.column_stack([np.ones(T), X])
    bb, *_ = np.linalg.lstsq(Z, y[:, j], rcond=None)
    sse = np.sum((y[:, j] - Z @ bb) ** 2)
    assert MA._ivol(res, n, 2)[j] == pytest.approx(np.sqrt(sse / (T - 2)))


def test_regression_refuse_trop_peu_d_observations():
    y = np.full((20, 2), np.nan)
    y[:10, 0] = np.arange(10.0)
    y[:, 1] = np.arange(20.0)
    coef, res, n = MA._regression(y, np.arange(20.0)[:, None], 15)
    assert np.isnan(coef[0]).all() and np.isnan(res[:, 0]).all()
    assert np.isfinite(coef[1]).all()


def test_asymetrie_comme_proc_means():
    g = np.random.default_rng(1)
    x = g.standard_t(4, size=(60, 3))
    x[:5, 2] = np.nan
    s = MA._skew_sas(x)
    for j in range(3):
        v = x[:, j][~np.isnan(x[:, j])]
        assert s[j] == pytest.approx(stats.skew(v, bias=False))


def _mensuel_synthetique(r: np.ndarray) -> MA.Mensuel:
    M, N = r.shape
    mois = pd.date_range("2005-01-31", periods=M, freq="ME")
    un = np.ones((M, N))
    return MA.Mensuel(mois=mois, permnos=np.arange(N), ret=r, prc=un * 10, shares=un * 5, me=un * 50,
                      div=un * 0, ajust=un, date=np.array([mois.to_numpy()] * N).T, present=un.astype(bool),
                      cnt=np.cumsum(un, axis=0).astype(int))


def test_momentum_et_saisonnalite_suivent_les_definitions(monkeypatch):
    g = np.random.default_rng(2)
    M = 80
    r = g.normal(0.01, 0.05, size=(M, 2))
    fm = pd.DataFrame({"mktrf": 0.005, "smb_ff": 0.0, "hml": 0.0, "rf": 0.001},
                      index=pd.date_range("2005-01-31", periods=M, freq="ME"))
    fm["mktrf"] = g.normal(0.005, 0.04, size=M)
    monkeypatch.setattr(MA, "facteurs_mensuels", lambda: fm)
    v = MA.variables_mensuelles(_mensuel_synthetique(r))
    t = 70
    assert v["ret_12_1"][t, 0] == pytest.approx(np.prod(1 + r[t - 11:t, 0]) - 1)    # mois t-11 à t-1
    assert v["ret_1_0"][t, 0] == pytest.approx(r[t, 0])
    assert v["ret_12_7"][t, 1] == pytest.approx(np.prod(1 + r[t - 11:t - 6, 1]) - 1)
    assert v["seas_1_1an"][t, 0] == pytest.approx(r[t - 11, 0])
    assert v["seas_1_1na"][t, 0] == pytest.approx(r[t - 10:t + 1, 0].mean())
    assert v["seas_2_5an"][t, 0] == pytest.approx(np.mean([r[t - k, 0] for k in (23, 35, 47, 59)]))
    assert np.isnan(v["ret_12_1"][11, 0]) and np.isfinite(v["ret_12_1"][12, 0])  # count > 12
    assert np.isnan(v["ret_60_12"][59, 0]) and np.isfinite(v["ret_60_12"][60, 0])
    # aucune valeur d'un mois ne dépend des rendements des mois suivants
    r2 = r.copy()
    r2[t + 1:] = 0.5
    v2 = MA.variables_mensuelles(_mensuel_synthetique(r2))
    for k in ("ret_12_1", "ret_60_12", "seas_2_5na", "beta_60m", "resff3_12_1"):
        assert v2[k][t, 0] == pytest.approx(v[k][t, 0], nan_ok=True)


def test_beta_60m_sur_rendements_simules(monkeypatch):
    g = np.random.default_rng(3)
    M = 70
    mk = g.normal(0.005, 0.04, size=M)
    fm = pd.DataFrame({"mktrf": mk, "smb_ff": g.normal(0, 0.02, M), "hml": g.normal(0, 0.02, M), "rf": 0.0},
                      index=pd.date_range("2005-01-31", periods=M, freq="ME"))
    monkeypatch.setattr(MA, "facteurs_mensuels", lambda: fm)
    r = np.column_stack([1.5 * mk + 0.01 * g.normal(size=M), 0.5 * mk + 0.01 * g.normal(size=M)])
    v = MA.variables_mensuelles(_mensuel_synthetique(r))
    assert v["beta_60m"][69, 0] == pytest.approx(1.5, abs=0.1)
    assert v["beta_60m"][69, 1] == pytest.approx(0.5, abs=0.1)
    assert np.isnan(v["beta_60m"][34, 0]) and np.isfinite(v["beta_60m"][35, 0])     # 36 mois au moins


def test_actions_point_in_time_et_ajustees_des_splits():
    dates = pd.bdate_range("2014-01-01", "2014-12-31")
    T = len(dates)
    ajust = np.ones((T, 1))
    i_split = dates.get_loc(pd.Timestamp("2014-06-02"))
    ajust[:i_split, 0] = 2.0          # split 2 pour 1 le 2 juin : actions x ajust constant
    faits = pd.DataFrame({"cik": [7, 7], "fin": pd.to_datetime(["2014-03-31", "2014-09-30"]),
                          "valeur": [1e8, 2.1e8], "depose": pd.to_datetime(["2014-05-01", "2014-11-01"]),
                          "accn": ["a", "b"]})
    lien = pd.DataFrame({"permno": [1], "eom": [pd.Timestamp("2015-01-31")], "cik": [7], "cik_premier": [7]})
    a = L.matrice_actions(dates, np.array([1]), ajust, cik_par_mois=lien, faits=faits)
    assert np.isnan(a[dates.get_loc(pd.Timestamp("2014-04-30")), 0])         # rien n'est déposé encore
    assert a[dates.get_loc(pd.Timestamp("2014-05-01")), 0] == pytest.approx(100.0)
    assert a[dates.get_loc(pd.Timestamp("2014-06-02")), 0] == pytest.approx(200.0)  # split appliqué
    assert a[dates.get_loc(pd.Timestamp("2014-10-31")), 0] == pytest.approx(200.0)  # dépôt de novembre pas encore là
    assert a[dates.get_loc(pd.Timestamp("2014-11-03")), 0] == pytest.approx(210.0)


def test_rang_fractionnaire_decroissant():
    r = MA._rangs_fractionnaires_desc(np.array([3.0, 1.0, np.nan, 2.0, 2.0]))
    assert r[0] == pytest.approx(0.25) and r[1] == pytest.approx(1.0)
    assert r[3] == pytest.approx(0.625) and np.isnan(r[2])
